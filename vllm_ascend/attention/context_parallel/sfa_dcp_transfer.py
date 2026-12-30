# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""Build SFA DCP addresses and transfer Full pages and Selected rows.

Each owner packs its local KV into the same wire layout. Both gathers
restore into the original compact dictionary so SFA can reuse its indices.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import torch
from vllm.utils.math_utils import cdiv

from vllm_ascend.device.hardware_profile import HardwareCapability, get_current_hardware_profile
from vllm_ascend.distributed.utils import all_gather_async

BLOCK_SIZE = 128
_SPLIT_WIDTHS = (512, 64)
_MAIN_ROPE_RATIO = _SPLIT_WIDTHS[0] // _SPLIT_WIDTHS[1]
# Keep small Selected transfers on Triton and cap their BF16 RoPE copy at 64 MiB.
_MIN_SK_ROWS = 14 * 1024
_MAX_SK_ROWS = 64 * 1024
# A Full page has eight groups of 16 rows. Limit the DCP8 RoPE copy to 10 MiB.
_FULL_SK_GROUP = 16
_MAX_FULL_SK_PAGES = 80
_MIN_ALIGNED_ROWS = 16384
_MAX_POOL_BYTES = 1 << 30


def _full_slots(indices: torch.Tensor, pages: int, owners: int, group: int) -> torch.Tensor:
    # Each sender packs a subset, but the output retains the original owner pitch.
    ranks = torch.arange(owners, dtype=torch.int32, device=indices.device)
    addresses = ranks[:, None] * pages + indices.int()
    offsets = torch.arange(BLOCK_SIZE // group, dtype=torch.int32, device=indices.device)
    return (addresses.reshape(-1, 1) * (BLOCK_SIZE // group) + offsets).flatten()


def _pad_main(dest: torch.Tensor, owners: int) -> torch.Tensor:
    # Each owner's RoPE plane occupies R/8 Main rows (or row groups).
    # Skip those addresses so SK can consume the wire without repacking Main.
    rows = dest.numel() // owners
    padded = dest.new_full((owners, rows + rows // _MAIN_ROPE_RATIO), -1)
    padded[:, :rows].copy_(dest.view(owners, rows))
    return padded


@dataclass(slots=True)
class FullPlan:
    """Cache only the Full layouts used by this batch, independently of TopK publications."""

    ids: torch.Tensor  # Physical pages to gather.
    indices: torch.Tensor  # Their positions in the compact dictionary.
    slots: torch.Tensor | None = None
    grouped: tuple[torch.Tensor, torch.Tensor] | None = None


def _gather_rows(max_hits: int) -> int:
    if max_hits >= _MIN_ALIGNED_ROWS:
        # CountAndScan counts each row at most once. Rounding up cannot exceed
        # the owner's whole pages and adds at most 127 rows per sender.
        return cdiv(max_hits, BLOCK_SIZE) * BLOCK_SIZE
    # Even an empty union participates in the collective with -1 slots.
    return max(1, max_hits)


@dataclass(slots=True)
class KVPlan:
    """Only addresses survive across consecutive followers of one IndexCache."""

    local: torch.Tensor
    dest: torch.Tensor
    live: int
    main_dest: torch.Tensor | None = None


@dataclass(slots=True)
class PendingPlan:
    """Device work and the pinned count copy for one TopK generation."""

    mask: torch.Tensor
    tile_ends: torch.Tensor
    owner_totals: torch.Tensor
    host_counts: torch.Tensor
    event: Any
    stream: Any

    @classmethod
    def start(cls, mask: torch.Tensor, host_counts: torch.Tensor | None, event, stream) -> PendingPlan:
        """Scan the binary union and enqueue one INT32 count per owner."""
        from vllm_ascend.ops.triton.dcp.sfa_on_demand import SCAN_TILE, count_and_scan

        owners, rows = mask.shape
        tile_ends = mask.new_empty((owners, cdiv(rows, SCAN_TILE)))
        owner_totals = mask.new_empty((owners,))
        count_and_scan(mask, tile_ends, owner_totals, binary=True)
        if host_counts is None:
            event = torch.npu.Event()
            host_counts = torch.empty(owners, device="cpu", dtype=torch.int32, pin_memory=True)
        try:
            host_counts.copy_(owner_totals, non_blocking=True)
            event.record(stream)
        except BaseException:
            # Without a recorded event the copy may still own both buffers.
            stream.synchronize()
            raise
        return cls(mask, tile_ends, owner_totals, host_counts, event, stream)

    def wait(self) -> None:
        if self.event is not None:
            event, self.event = self.event, None
            event.synchronize()

    def finish(self, ids: torch.Tensor, rank: int, stream) -> KVPlan:
        from vllm_ascend.ops.triton.dcp.sfa_on_demand import build_slots

        self.wait()
        if stream != self.stream:
            # The count event covers the mask and tile ends. Retain their
            # storage until the consuming stream has finished building slots.
            self.mask.record_stream(stream)
            self.tile_ends.record_stream(stream)
        counts = self.host_counts.tolist()
        rows = _gather_rows(max(counts))
        local = self.mask.new_empty((rows,), dtype=torch.int64)
        dest = self.mask.new_empty((self.mask.shape[0] * rows,))
        build_slots(self.mask, self.tile_ends, ids, rank, local, dest)
        return KVPlan(local, dest, counts[rank])


class WireBufferPool:
    """One same-stream send/receive pair, owned by a single metadata step."""

    def __init__(self, dcp_size: int, max_bytes: int = _MAX_POOL_BYTES) -> None:
        self.dcp_size = dcp_size
        self.max_bytes = max_bytes
        self.idle: tuple[torch.Tensor, torch.Tensor, Any] | None = None

    def borrow(
        self, rows: int, width: int, dtype: torch.dtype, device: torch.device, stream
    ) -> tuple[torch.Tensor, torch.Tensor]:
        entry, self.idle = self.idle, None
        if entry is not None:
            send, recv, previous = entry
            if (
                previous == stream
                and send.device == device
                and send.dtype == dtype
                and send.shape[-1] == width
                and send.shape[0] >= rows
            ):
                return send, recv
            del send, recv, entry
        send = torch.empty((rows, 1, width), device=device, dtype=dtype)
        return send, send.new_empty((self.dcp_size * rows, 1, width))

    def release(self, send: torch.Tensor, recv: torch.Tensor, stream) -> None:
        # Keep the original allocations. A smaller intervening layer uses
        # prefix views only for its collective and must not shrink capacity.
        if send.nbytes + recv.nbytes <= self.max_bytes:
            self.idle = (send, recv, stream)


def _get_scatter_sk(device: torch.device) -> Callable | None:
    # The builder already restricts on-demand transfers to A3. Use only a
    # registered SK kernel: generic scatter need not skip negative indices.
    if device.type != "npu" or not get_current_hardware_profile().supports(HardwareCapability.SCATTER_ND_CACHE_STORE):
        return None
    return getattr(torch.ops._C_ascend, "npu_scatter_nd_update_sk", None)


class KVTransfer:
    """A layer's HCCL buffers and handles, retained through the last consumer."""

    def __init__(self, fields: tuple[torch.Tensor, ...], local_pages: int, pool: WireBufferPool, stream) -> None:
        self.stream = stream
        self.pool = pool
        self.pages = pool.dcp_size * local_pages
        self.device = fields[0].device
        self.dtype = fields[0].dtype
        self.widths = tuple(x.shape[-1] for x in fields)
        self.field_major = self.widths == _SPLIT_WIDTHS
        self.full_send: torch.Tensor | None = None
        self.full_recv: torch.Tensor | None = None
        self.full_plan: FullPlan
        self._full_sk: Callable | None = None
        self.full_work: torch.distributed.Work | None = None
        self.work: torch.distributed.Work | None = None
        self.send: torch.Tensor
        self.recv: torch.Tensor
        self.plan: KVPlan
        self._selected_sk: Callable | None = None

    def start_full(self, fields: tuple[torch.Tensor, ...], plan: FullPlan, group) -> None:
        self.full_plan = plan
        blocks = [x.index_select(0, plan.ids) for x in fields]
        if self.field_major:
            # Each owner sends all of its Main rows before its RoPE rows.
            # Gather in 2D so the receive buffer is ND even for NCHW caches.
            self.full_send = torch.cat([x.flatten() for x in blocks]).view(plan.ids.numel(), -1)
        else:
            self.full_send = torch.cat(blocks, dim=-1).contiguous()
        self.full_recv, self.full_work = all_gather_async(self.full_send, group)
        self._prepare_full(plan)

    def _split_sk(self) -> Callable | None:
        if self.pool.dcp_size == 8 and self.field_major and self.dtype == torch.bfloat16:
            return _get_scatter_sk(self.device)
        return None

    def _prepare_full(self, plan: FullPlan) -> None:
        owners = self.pool.dcp_size
        pages = self.pages // owners
        if 0 < plan.indices.numel() <= _MAX_FULL_SK_PAGES:
            self._full_sk = self._split_sk()
        if self._full_sk is not None:
            if plan.grouped is None:
                # Whole pages always contain an integral number of Main and RoPE groups.
                dest = _full_slots(plan.indices, pages, owners, _FULL_SK_GROUP)
                plan.grouped = (dest, _pad_main(dest, owners))
        elif plan.slots is None:
            plan.slots = _full_slots(plan.indices, pages, owners, 1)

    def start_selected(self, fields: tuple[torch.Tensor, ...], plan: KVPlan, group) -> None:
        from vllm_ascend.ops.triton.dcp.sfa_on_demand import copy_kv

        self.plan = plan
        rows = plan.local.numel()
        self.send, self.recv = self.pool.borrow(rows, sum(self.widths), self.dtype, self.device, self.stream)
        wire = self.send[:rows]
        copy_kv(fields, plan.local, wire, pack=True, field_major=self.field_major, owners=1, live=plan.live)
        _, self.work = all_gather_async(wire, group, output=self.recv[: plan.dest.numel()])
        self._prepare_sk()

    def _prepare_sk(self) -> None:
        """Pad the Selected destinations once per plan while HCCL gathers the wire."""
        rows = self.plan.local.numel()
        if not _MIN_SK_ROWS <= rows <= _MAX_SK_ROWS or rows % _MAIN_ROPE_RATIO:
            return
        self._selected_sk = self._full_sk or self._split_sk()
        if self._selected_sk is not None and self.plan.main_dest is None:
            self.plan.main_dest = _pad_main(self.plan.dest, self.pool.dcp_size)

    def finish(self, consumer, *, restore: bool = True) -> tuple[torch.Tensor, ...]:
        # Work.wait() orders its calling stream. Both scatters must run there
        # before the consumer reads the restored cache.
        if consumer == self.stream:
            return self._finish_on_launch_stream(restore)
        with torch.npu.stream(self.stream):
            fields = self._finish_on_launch_stream(restore)
        consumer.wait_stream(self.stream)
        return fields

    def _restore_full(self, fields: tuple[torch.Tensor, ...], plan: FullPlan, wire: torch.Tensor) -> None:
        if self._full_sk is not None:
            assert plan.grouped is not None
            self._scatter_split(self._full_sk, fields, wire, *plan.grouped, _FULL_SK_GROUP)
        else:
            assert plan.slots is not None
            self._scatter_rows(fields, plan.slots, wire.view(-1, 1, sum(self.widths)))

    def _restore_selected(self, fields: tuple[torch.Tensor, ...], wire: torch.Tensor) -> None:
        if self._selected_sk is not None:
            assert self.plan.main_dest is not None
            self._scatter_split(self._selected_sk, fields, wire, self.plan.dest, self.plan.main_dest, 1)
        else:
            self._scatter_rows(fields, self.plan.dest, wire)

    def _scatter_rows(self, fields: tuple[torch.Tensor, ...], slots: torch.Tensor, wire: torch.Tensor) -> None:
        from vllm_ascend.ops.triton.dcp.sfa_on_demand import copy_kv

        copy_kv(fields, slots, wire, pack=False, field_major=self.field_major, owners=self.pool.dcp_size)

    def _scatter_split(
        self,
        op: Callable,
        fields: tuple[torch.Tensor, ...],
        wire: torch.Tensor,
        dest: torch.Tensor,
        main_dest: torch.Tensor,
        group: int,
    ) -> None:
        # Both plans emit unique in-range INT32 indices or -1. The arch22 HP
        # kernel skips negatives and widens each index before scaling by width.
        main, rope = self.widths[0] * group, self.widths[1] * group
        op(fields[0].view(-1, main), main_dest.view(-1, 1), wire.view(-1, main))
        split = dest.numel() // self.pool.dcp_size * main
        updates = wire.view(self.pool.dcp_size, -1)[:, split:].contiguous()
        op(fields[1].view(-1, rope), dest.view(-1, 1), updates.view(-1, rope))

    def _finish_on_launch_stream(self, restore: bool) -> tuple[torch.Tensor, ...]:
        try:
            if self.full_work is not None:
                self.full_work.wait()
            if not restore:
                return ()  # Drain on error, even if packing never started.
            # Allocate ND planes separately for the scatter.
            fields = tuple(
                self.recv.new_empty((self.pages * BLOCK_SIZE, width)).view(self.pages, BLOCK_SIZE, 1, width)
                for width in self.widths
            )
            if self.full_recv is not None:
                self._restore_full(fields, self.full_plan, self.full_recv)
        finally:
            self.full_send = self.full_recv = None
            if self.work is not None:
                self.work.wait()
        self._restore_selected(fields, self.recv[: self.plan.dest.numel()])
        return fields
