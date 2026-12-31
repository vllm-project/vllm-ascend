# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project
"""A5 HiSparse follower prefetch. Device descriptors use Host VA for mapped Host KV."""

import mmap
import os
import weakref
from dataclasses import dataclass

import torch
from vllm.logger import logger

from vllm_ascend.hisparse.urma import sync
from vllm_ascend.hisparse.urma.layout import MAX_BATCH, NUM_FOLLOWERS, urma_packet_layout


class UrmaDescriptorFrame:
    """Views of a single device descriptor packet."""

    def __init__(self, npu, capacity):
        self.capacity = capacity
        self.layout = urma_packet_layout(capacity)
        self.npu = npu[: self.layout.used_bytes]
        src, dst, sizes, counts = self.columns(self.npu)
        self.batches = [
            (src[i : i + MAX_BATCH], dst[i : i + MAX_BATCH], sizes[i : i + MAX_BATCH], counts[j : j + 1])
            for j, i in enumerate(range(0, capacity, MAX_BATCH))
        ]

    def columns(self, raw):
        layout = self.layout
        return (
            raw[layout.src_offset_bytes : layout.dst_offset_bytes].view(torch.int64),
            raw[layout.dst_offset_bytes : layout.sizes_offset_bytes].view(torch.int64),
            raw[layout.sizes_offset_bytes : layout.counts_offset_bytes].view(torch.int32),
            raw[layout.counts_offset_bytes : layout.used_bytes].view(torch.int32),
        )


def allocate_descriptor_bank(device, capacity: int) -> torch.Tensor:
    """Allocate one aligned packet per follower, independently of the Host KV pool."""
    layout = urma_packet_layout(capacity)
    return torch.empty((NUM_FOLLOWERS, layout.aligned_stride_bytes), dtype=torch.uint8, device=device)


class UrmaPrefetchResources:
    """Own the pool's prefetch stream. WorkspaceManager owns the descriptor banks."""

    def __init__(self, device):
        # Use the priority stream pool so prefetch never aliases the plan producer.
        self.stream = torch.npu.Stream(device=device, priority=-1)
        sync._pointer(self.stream)
        self.device = device
        self._closed = False

    def close(self):
        if not self._closed:
            torch.npu.synchronize(self.device)
            self._closed = True


def capture_device(ws, rows, topk, bindings, stream, build, *, limit: int | None = None):
    """Build all follower packets on the producer, then submit on one URMA stream."""
    lane = ws.urma_resources.stream
    producer = sync._pointer(stream)
    if sync._pointer(lane) == producer:
        raise RuntimeError("The plan producer shares an ACL stream with the URMA prefetch lane")
    if producer != ws.descriptor_producer_ptr:
        raise RuntimeError("The producer differs from the stream that owns the descriptor bank")
    bank = ws.descriptor_bank
    slots = rows * topk
    ticket = sync.capture_device_waits(stream, bank)
    build(bank, slots)
    descriptor_ready = torch.npu.Event()
    descriptor_ready.record(stream)
    ticket.descriptor_ready = descriptor_ready
    lane.wait_event(descriptor_ready)
    events = []
    # Keep full packet offsets and one empty submission for the zero-budget control.
    batches = None if limit is None else max(1, (limit + MAX_BATCH - 1) // MAX_BATCH)
    with torch.npu.stream(lane):
        for layer, (arena, *_addresses) in enumerate(bindings):
            frame = UrmaDescriptorFrame(bank[layer], slots)
            for args in frame.batches[:batches]:
                rc = arena.sparse_copy(*args, frame.npu.device)
                if rc != 0:
                    raise RuntimeError(f"A5 AICPU follower {layer + 2} sparse_copy returned {rc}")
            finished = torch.npu.Event()
            finished.record(lane)
            events.append([finished])
    ticket.payload_events = events
    return ticket


_urma_resources: weakref.WeakSet[UrmaPrefetchResources] = weakref.WeakSet()


MAX_URMA_ROWS = 1024

# Per-follower URMA row budget for eligible C8 groups. None restores full prefetch.
_C8_SPLIT_LIMIT: int | None = 2048
_C8_SPLIT_BY_REQUEST = False
_C8_REQUEST_TRACE = False
# Each worker records diagnostics on its serialized producer stream and
# drains the rings once, after synchronizing all URMA work at shutdown.
_request_traces: dict[tuple, torch.Tensor] = {}
_MAX_SPLIT_HOT_ROWS = 1 << 22


@dataclass(frozen=True)
class _SplitWorkspace:
    limit: int
    residual: torch.Tensor
    # Only the exact-row control needs a destination table.
    owner: torch.Tensor | None = None


@dataclass(frozen=True)
class _ProfiledBank:
    producer_ptr: int
    capacity: int
    tensor: torch.Tensor
    split: _SplitWorkspace | None = None


def profile_descriptor_bank(group, manager, *, split_eligible=False, group_index=0) -> None:
    """Cache allocation failures too, so another group with the same key cannot retry."""
    plan = group.shared_topk.swap_host_physical_rows
    rows, topk = plan.shape
    capacity = min(rows, MAX_URMA_ROWS) * topk
    stream = group.copy_stream
    limit = _C8_SPLIT_LIMIT if split_eligible and topk == 2048 else None
    by_request = limit is not None and _C8_SPLIT_BY_REQUEST
    group._ascend_urma_trace = None
    if limit is not None and not 0 <= limit < 2**31:
        raise ValueError("Invalid HiSparse URMA C8 row budget")
    try:
        producer_ptr = sync._pointer(stream)
    except (RuntimeError, OSError) as exc:
        logger.warning_once("HiSparse URMA producer unavailable (%s).", str(exc))
        group._ascend_urma_bank = None
        return

    def allocate() -> _ProfiledBank | None:
        try:
            with stream:
                bank = allocate_descriptor_bank(plan.device, capacity)
                split = None
                if limit is not None:
                    # One workspace per bank. Hot capacity is unknown until KV binding.
                    from vllm_ascend.hisparse.cache_ops import HOST_PLAN_BITMAP_WORDS

                    residual = torch.full(
                        (capacity // topk, topk + HOST_PLAN_BITMAP_WORDS), -1, dtype=torch.int32, device=plan.device
                    )
                    # Each request-split replay can skip rows already in the all-hit state.
                    owner = None
                    if by_request:
                        residual[:, topk:].zero_()
                    else:
                        owner = torch.empty(_MAX_SPLIT_HOT_ROWS, dtype=torch.int32, device=plan.device)
                    split = _SplitWorkspace(limit, residual, owner)
        except (RuntimeError, MemoryError, OSError) as exc:
            logger.warning_once("HiSparse URMA descriptor allocation failed (%s).", str(exc))
            return None
        return _ProfiledBank(producer_ptr, capacity, bank, split)

    # Group identity would allocate the same 120 MiB bank once per group.
    # capture_device_waits serializes reuse on this producer via bank_release.
    key = ("ascend_hisparse_urma_bank", plan.device, producer_ptr, capacity, limit, by_request)
    group._ascend_urma_bank = manager.get_persistent_resource(key, allocate)
    if by_request and _C8_REQUEST_TRACE and group._ascend_urma_bank is not None:
        # Separate per-group rings. Only the count publisher writes a sample.
        trace_key = ("ascend_hisparse_request_trace", plan.device, producer_ptr, group_index, limit)
        with stream:
            trace = manager.get_persistent_resource(
                trace_key, lambda: torch.zeros((1025, 4), dtype=torch.int32, device=plan.device)
            )
        group._ascend_urma_trace = trace
        _request_traces[trace_key] = trace


class UrmaPrefetchWorkspace:
    """Keep device descriptor packets alive for one HiSparse index group."""

    def __init__(self, pool, topk, bank: _ProfiledBank):
        if torch.npu.is_current_stream_capturing():
            raise RuntimeError("Allocate the URMA workspace before graph capture")
        if pool.device != torch.device("npu", torch.npu.current_device()):
            raise ValueError("URMA requires the local pool's active NPU context")
        self.pool = pool
        self.topk = topk
        self.capacity = bank.capacity
        self.descriptor_bank = bank.tensor
        self.split = bank.split
        self.descriptor_producer_ptr = bank.producer_ptr
        if pool.urma_resources is None:
            pool.urma_resources = UrmaPrefetchResources(pool.device)
            _urma_resources.add(pool.urma_resources)
        self.urma_resources = pool.urma_resources


def prepare_prefetch(runtime) -> UrmaPrefetchWorkspace:
    """Only consume profiled storage. Never grow the KV budget at bind or rebind."""
    group = runtime.index_group
    bank = group._ascend_urma_bank
    rows, topk = group.shared_topk.swap_host_physical_rows.shape
    pool = runtime.registered_host_pool._hisparse_registration._urma_pool
    if pool is None or pool.device != bank.tensor.device:
        raise RuntimeError("HiSparse URMA requires an AICPU host pool on the descriptor bank's device")
    if bank.producer_ptr != sync._pointer(group.copy_stream):
        raise RuntimeError("HiSparse URMA copy stream changed since profiling")
    capacity = min(rows, MAX_URMA_ROWS) * topk
    if bank.capacity != capacity:
        raise RuntimeError(f"HiSparse URMA descriptor bank capacity changed from {bank.capacity} to {capacity}")
    return UrmaPrefetchWorkspace(pool, topk, bank)


def has_active_resources() -> bool:
    """Return whether any rank-local URMA prefetch workspace is active."""
    return bool(_urma_resources)


def shutdown():
    """Drain graph work before KV transfer releases the Host pools."""
    for res in list(_urma_resources):
        res.close()
    _urma_resources.clear()
    # Read only after draining the graphs. Keep diagnostics out of timing runs.
    for (_, device, _, group, limit), trace in _request_traces.items():
        data = trace.cpu().tolist()
        seen = data[0][0]
        for offset in range(max(0, seen - 1024), seen, 64):
            samples = [data[1 + i % 1024] for i in range(offset, min(offset + 64, seen))]
            logger.info(
                "HiSparse request samples pid=%d device=%s group=%d K=%d seen=%d offset=%d [N,U,valid,rows]=%s",
                os.getpid(),
                device,
                group,
                limit,
                seen,
                offset,
                samples,
            )
    _request_traces.clear()


def prefetch_followers(runtime, followers, source, destination, counts, copy_stream, *, c8_inputs=None):
    """Capture Triton descriptor build and single-stream URMA sparse_copy for three followers."""
    from vllm_ascend.hisparse.cache_ops import _cache_layout, _check_tensor
    from vllm_ascend.ops.triton.hisparse import build_urma_c8_residual, build_urma_descriptors

    ws = runtime.cache_ops.urma_prefetch_workspace
    pool = ws.pool
    if not sync.capturing():
        raise RuntimeError("URMA follower prefetch requires a tracked FULL graph capture")
    rows, topk = source.shape
    if len(followers) != 3 or topk != ws.topk or copy_stream.device != pool.device:
        raise ValueError("URMA plan differs from the bound three-follower index group")
    if source.device != pool.device:
        raise ValueError("URMA plan must be on the local pool's device")
    if rows * topk > ws.capacity:
        raise ValueError("URMA workspace is too small for this plan")
    layouts = []
    bindings = []
    for follower in followers:
        host, hot = follower.host_cache, follower.hot.cache
        mapping = follower.registered_host_pool._hisparse_registration
        if getattr(mapping, "_urma_pool", None) is not pool or hot.device != pool.device:
            raise ValueError("URMA followers must share the leader's rank-local pool and NPU")
        width, page, hot_rows, stride = _cache_layout(host, hot)
        if width > getattr(pool, "zero_size", mmap.PAGESIZE):
            raise ValueError("URMA zero row must cover a full packed cache row")
        mapping.address_of(host)  # Check bounds and lifetime; MemFabric takes original Host VA.
        layouts.append((host.shape[0], hot_rows, width, page, stride))
        bindings.append((pool.arena, host.data_ptr(), hot.data_ptr(), pool.zero_address))
    producer = torch.npu.current_stream()
    if (producer.stream_id, producer.device) != (copy_stream.stream_id, copy_stream.device):
        raise RuntimeError("Record device descriptors on the group's producer stream")

    split = ws.split if c8_inputs is not None else None
    if split is not None and getattr(runtime.index_group, "_ascend_gather_plan", False):
        split = None
    request_split = row_split = trace = None
    if split is not None:
        hr, dr, width, page, stride_bytes = layouts[0]
        stride = runtime.cache_ops.attention_block_stride
        leader_layout = _cache_layout(runtime.host_cache, runtime.hot.cache)
        # Require identical row IDs, page geometry and addressable bounds for
        # every layer before shortening even one of the three packets.
        if (
            (split.owner is not None and dr > split.owner.numel())
            or any(layout != layouts[0] for layout in layouts)
            or leader_layout != (width, page, dr, stride_bytes)
            or runtime.host_cache.shape[0] != hr
            or stride is None
            or stride < page
            or stride * width != stride_bytes
            or any(f.cache_ops.overlap_host_cache is None for f in followers)
        ):
            logger.warning_once("HiSparse C8 split layout unsupported. Keeping the complete URMA packets.")
            split = None
        else:
            original, mapped, request_ids, num_valid_rows = c8_inputs
            residual = split.residual[:rows]
            if split.owner is None:
                request_split = request_ids, num_valid_rows, original, residual, split.limit
                trace = runtime.index_group._ascend_urma_trace
            else:
                _check_tensor(original, "C8 plan", pool.device, (torch.int32,), shape=residual.shape)
                _check_tensor(mapped, "C8 indices", pool.device, (torch.int32,), shape=(rows, topk))
                row_split = split.owner, split.limit

    def build(bank, slots):
        build_urma_descriptors(
            source,
            destination,
            counts,
            bank,
            bindings,
            layouts,
            request_split=request_split,
            row_split=row_split,
            request_trace=trace,
        )

    # Apply the budget only after every layout fallback has been resolved.
    limit = split.limit if split is not None else None
    ticket = capture_device(ws, rows, topk, bindings, producer, build, limit=limit)
    if split is None:
        return ticket

    ticket.c8_plan = residual
    if split.owner is None:
        logger.info_once("HiSparse request split captured (budget=%d, rows=%d).", limit, rows, scope="process")
    else:
        # Exact-row mode finishes the shared plan concurrently with F1.
        build_urma_c8_residual(original, mapped, split.owner, residual, dr, stride, page)
        ready = torch.npu.Event()
        ready.record(producer)
        assert ticket.payload_events is not None
        for events in ticket.payload_events:
            events.append(ready)
        logger.info_once("HiSparse C8 split captured (budget=%d, rows=%d).", limit, rows, scope="process")
    return ticket
