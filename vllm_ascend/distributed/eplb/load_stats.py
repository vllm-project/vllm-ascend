# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project

"""Pack local EPLB statistics by planning rank and reduce each layer to its owner."""

from dataclasses import dataclass

import numpy as np
import torch
from torch.distributed import ProcessGroup, ReduceOp, reduce_scatter_tensor

from vllm_ascend.distributed.eplb.policy import PreparedLoadShard, PreparedLoadStats


@dataclass(frozen=True)
class _OwnerShard:
    block: slice
    capacity: int
    indices: np.ndarray


@dataclass(frozen=True)
class OwnerLayout:
    """One packed chunk per rank, with model blocks in input order."""

    rank: int
    size: int
    shapes: tuple[torch.Size, ...]
    shards: tuple[_OwnerShard, ...]
    chunk_size: int

    @classmethod
    def build(cls, rank: int, size: int, shapes: tuple[torch.Size, ...]) -> "OwnerLayout":
        shards = []
        offset = 0
        total_raw = 0
        for bins, layers, experts in shapes:
            capacity = (layers + size - 1) // size
            end = offset + capacity * bins * experts
            indices: np.ndarray = np.arange(rank, layers, size, dtype=np.int64)
            indices.setflags(write=False)
            shards.append(_OwnerShard(slice(offset, end), capacity, indices))
            offset = end
            total_raw += bins * layers * experts

        # Prefer aligned chunks but keep the existing 2x padding limit.
        chunk = ((offset + 7) // 8) * 8
        if size * chunk >= 2 * total_raw:
            chunk = offset
        if size * chunk >= 2 * total_raw:
            chunk = 0  # Use AllReduce and slice locally.
        return cls(rank, size, shapes, tuple(shards), chunk)


@dataclass
class OwnerWorkspace:
    """Foreground buffers shared by all models in one asynchronous publication."""

    group: ProcessGroup
    layout: OwnerLayout
    send: torch.Tensor
    recv: torch.Tensor

    @classmethod
    def acquire(
        cls,
        values: torch.Tensor,
        layout: OwnerLayout,
        group: ProcessGroup,
        previous: "OwnerWorkspace | None",
    ) -> "OwnerWorkspace":
        """Reuse storage only when the caller has retired all views of the previous result."""
        send_size = layout.size * layout.chunk_size
        if (
            previous is None
            or previous.group is not group
            or previous.send.device != values.device
            or previous.send.dtype != values.dtype
            or previous.send.numel() < send_size
            or previous.recv.numel() < layout.chunk_size
        ):
            # The next cycle can write these buffers outside inference mode.
            with torch.inference_mode(False):
                return cls(group, layout, values.new_zeros((send_size,)), values.new_empty((layout.chunk_size,)))
        if previous.layout is not layout:
            # A changed bin count can turn previously valid rows into padding.
            previous.send[:send_size].zero_()
            previous.layout = layout
        return previous

    def reduce_scatter(
        self,
        items: list[tuple[str, PreparedLoadStats]],
        generations: dict[str, int] | None,
    ) -> dict[str, PreparedLoadStats | PreparedLoadShard]:
        """Pack each model in [rank, bins, layers, experts] order for a single collective."""
        layout = self.layout
        ep_size = layout.size
        send_buf = self.send[: ep_size * layout.chunk_size].view(ep_size, layout.chunk_size)
        recv_buf = self.recv[: layout.chunk_size]
        for (_, stats), shard in zip(items, layout.shards):
            bins, layers, experts = stats.values.shape
            dst = send_buf[:, shard.block].view(ep_size, bins, shard.capacity, experts)
            rounds, rem = divmod(layers, ep_size)
            if rounds:
                full = stats.values[:, : rounds * ep_size].reshape(bins, rounds, ep_size, experts)
                dst[:, :, :rounds].copy_(full.permute(2, 0, 1, 3))
            if rem:
                dst[:rem, :, rounds].copy_(stats.values[:, rounds * ep_size :].transpose(0, 1))

        reduce_scatter_tensor(recv_buf, send_buf.view(-1), op=ReduceOp.SUM, group=self.group)

        reduced_owned: dict[str, PreparedLoadStats | PreparedLoadShard] = {}
        for (model_key, stats), shard in zip(items, layout.shards):
            bins, layers, experts = stats.values.shape
            # Full owners already have the contiguous [bins, layers, experts] D2H layout.
            block = recv_buf[shard.block].view(bins, shard.capacity, experts)
            reduced_owned[model_key] = PreparedLoadShard(
                values=block[:, : shard.indices.size].contiguous(),
                layer_indices=shard.indices,
                num_layers=layers,
                sample_counts=stats.sample_counts,
                generation=None if generations is None else generations.get(model_key),
            )
        return reduced_owned


def gather_physical_samples(window: torch.Tensor, slots: torch.Tensor) -> torch.Tensor:
    """Read chronological samples, filling missing local steps with zeros."""
    count = slots.numel()
    valid = slots >= 0
    if count and valid.all():
        start = int(slots[0])
        end = start + count
        if torch.equal(slots, torch.arange(start, end, dtype=slots.dtype) % window.shape[0]):
            if end <= window.shape[0]:
                return window[start:end].contiguous()
            return torch.cat((window[start:], window[: end - window.shape[0]]))
        return window.index_select(0, slots.to(window.device, non_blocking=True))

    samples = window.new_zeros((count, *window.shape[1:]))
    if valid.any():
        # Each asynchronous copy owns its source. A second model must not
        # overwrite a shared host index buffer while the first copy is in flight.
        indices = slots[valid].to(window.device, non_blocking=True)
        samples[valid.to(window.device, non_blocking=True)] = window.index_select(0, indices)
    return samples
