# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project

from dataclasses import dataclass
from typing import Protocol

import torch


class DCPGroup(Protocol):
    def all_gather(self, tensor: torch.Tensor, dim: int = 0) -> torch.Tensor: ...


def _to_device(tensor: torch.Tensor, device: torch.device) -> torch.Tensor:
    if tensor.device == device:
        return tensor
    return tensor.pin_memory().to(device, non_blocking=True)


@dataclass(frozen=True)
class _PagePlan:
    """Shared logical coordinates. Physical page IDs belong to one cache group only."""

    indices: torch.Tensor
    block_table: torch.Tensor

    @staticmethod
    def positions(active, source):
        rows, cols = active.nonzero(as_tuple=True)
        return _to_device(rows * source.size(1) + cols, source.device)

    def select(self, source):
        return source.reshape(-1).index_select(0, self.indices).long()


@dataclass(frozen=True)
class DCPReadLayout:
    """A request's sharded physical pages and its dense global attention page table.

    With one full physical block per DCP stripe, ranks store alternating
    logical pages. The materialized read view is transient; connector and
    scheduler block IDs always address the original rank-local cache.
    """

    local_page_ids: torch.Tensor
    block_table: torch.Tensor

    @classmethod
    def build(cls, local_block_table, seq_lens, max_seq_len: int, block_size: int, world_size: int, *, plans=None):
        """Each batch owns its plans. All ranks use the original global sequence lengths."""
        stripe = block_size * world_size
        width = (max_seq_len + stripe - 1) // stripe
        if width > local_block_table.size(1):
            raise ValueError("DCP block table does not cover the global sequence length")
        key = (cls, local_block_table.device, local_block_table.shape, width, block_size, world_size)
        plan = plans.get(key) if plans is not None else None
        if plan is None:
            counts = (seq_lens.to(torch.long) + stripe - 1) // stripe
            active = torch.arange(width, device=seq_lens.device) < counts[:, None]
            # all_gather concatenates rank buffers in rank order.
            offsets = counts.cumsum(dim=0) - counts
            logical = torch.arange(width * world_size, device=seq_lens.device)
            valid = logical * block_size < seq_lens[:, None]
            indices = _PagePlan.positions(active, local_block_table)
            table = offsets[:, None] + logical // world_size + (logical % world_size) * indices.numel()
            device = local_block_table.device
            plan = _PagePlan(indices, _to_device(table.masked_fill(~valid, 0).int(), device))
            if plans is not None:
                plans[key] = plan
        return cls(plan.select(local_block_table), plan.block_table)

    def for_query_rows(self, rows: tuple[int, ...] | torch.Tensor, padded_rows: int) -> "DCPReadLayout":
        indices = torch.as_tensor(rows, device=self.block_table.device, dtype=torch.long)
        num_rows = indices.size(0)
        if num_rows > padded_rows:
            raise ValueError(f"DCP query table has {num_rows} rows for {padded_rows} request slots.")
        table = self.block_table.index_select(0, indices)
        if padded_rows > num_rows:
            table = torch.cat((table, table.new_zeros((padded_rows - num_rows, table.size(1)))))
        return DCPReadLayout(self.local_page_ids, table)

    def gather(self, cache: torch.Tensor, group: DCPGroup) -> torch.Tensor:
        local = cache.index_select(0, self.local_page_ids)
        # Global sequence lengths give every rank the same page count, even for an empty local query view.
        if not local.size(0):
            return local
        return group.all_gather(local, dim=0)


@dataclass(frozen=True)
class PackedPageReadLayout:
    """A5 read view in logical token order, independent of pool allocation and DCP rank."""

    page_ids: torch.Tensor
    block_table: torch.Tensor

    @classmethod
    def build(cls, table, seq_lens, query_start_loc, max_seq_len, block_size, window_size=None, *, plans=None):
        width = min(table.shape[1], (max_seq_len + block_size - 1) // block_size)
        key = (cls, table.device, table.shape, width, block_size, window_size)
        plan = plans.get(key) if plans is not None else None
        if plan is None:
            columns = torch.arange(width, device=seq_lens.device)
            qlens = query_start_loc[1:] - query_start_loc[:-1]
            active = (columns * block_size < seq_lens[:, None]) & (qlens[:, None] > 0)
            if window_size is not None:
                # The first query also needs the preceding window across a chunk boundary.
                first = (seq_lens - qlens - window_size + 1).clamp_min(0) // block_size
                active &= columns >= first[:, None]
            dense = active.flatten().cumsum(0, dtype=torch.int32).reshape_as(active) - 1
            plan = _PagePlan(
                _PagePlan.positions(active, table), _to_device(dense.masked_fill(~active, 0), table.device)
            )
            if plans is not None:
                plans[key] = plan
        return cls(plan.select(table), plan.block_table)

    def gather(self, cache):
        from vllm_ascend.ops.triton.gather_packed_pages import gather_packed_pages

        return gather_packed_pages(cache, self.page_ids)
