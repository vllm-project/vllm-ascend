# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project
"""A5 HiSparse follower prefetch. Device descriptors use Host VA for mapped Host KV."""

import mmap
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


def capture_device(ws, rows, topk, bindings, stream, build):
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
    with torch.npu.stream(lane):
        for layer, (arena, *_addresses) in enumerate(bindings):
            frame = UrmaDescriptorFrame(bank[layer], slots)
            for args in frame.batches:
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


@dataclass(frozen=True)
class _ProfiledBank:
    producer_ptr: int
    capacity: int
    tensor: torch.Tensor


def profile_descriptor_bank(group, manager) -> None:
    """Cache allocation failures too, so another group with the same key cannot retry."""
    plan = group.shared_topk.swap_host_physical_rows
    rows, topk = plan.shape
    capacity = min(rows, MAX_URMA_ROWS) * topk
    stream = group.copy_stream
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
        except (RuntimeError, MemoryError, OSError) as exc:
            logger.warning_once("HiSparse URMA descriptor allocation failed (%s).", str(exc))
            return None
        return _ProfiledBank(producer_ptr, capacity, bank)

    # Group identity would allocate the same 120 MiB bank once per group.
    # capture_device_waits serializes reuse on this producer via bank_release.
    key = ("ascend_hisparse_urma_bank", plan.device, producer_ptr, capacity)
    group._ascend_urma_bank = manager.get_persistent_resource(key, allocate)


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


def prefetch_followers(runtime, followers, source, destination, counts, copy_stream):
    """Capture Triton descriptor build and single-stream URMA sparse_copy for three followers."""
    from vllm_ascend.hisparse.cache_ops import _cache_layout, _check_tensor
    from vllm_ascend.ops.triton.hisparse import build_urma_descriptors

    ws = runtime.cache_ops.urma_prefetch_workspace
    pool = ws.pool
    if not sync.capturing():
        raise RuntimeError("URMA follower prefetch requires a tracked FULL graph capture")
    rows, topk = source.shape
    if len(followers) != 3 or topk != ws.topk or copy_stream.device != pool.device:
        raise ValueError("URMA plan differs from the bound three-follower index group")
    for tensor, shape in ((source, (rows, topk)), (destination, (rows, topk)), (counts, (rows,))):
        _check_tensor(tensor, "URMA plan", pool.device, (torch.int32,), shape=shape)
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

    def build(bank, slots):
        build_urma_descriptors(source, destination, counts, bank, bindings, layouts)

    return capture_device(ws, rows, topk, bindings, producer, build)
