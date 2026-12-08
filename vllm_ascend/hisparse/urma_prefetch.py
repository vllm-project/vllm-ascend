# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project
"""A5 HiSparse follower prefetch. CPU descriptors use CPU VA for mapped Host KV."""

import ctypes as C
import mmap
import weakref
from functools import lru_cache
from pathlib import Path

import numpy as np
import torch

from vllm_ascend.hisparse import urma_sync
from vllm_ascend.hisparse.urma_copy import Resources, capture, capture_device

_transports = weakref.WeakSet()
_ZERO = np.iinfo(np.uintp).max
_EMPTY = np.empty(0, dtype=np.uintp)
_EMPTY.flags.writeable = False
_EMPTY_SHARD = (_EMPTY, _EMPTY, _EMPTY)


class _LayerLayout(C.Structure):
    _fields_ = [
        ("host_base", C.c_uint64),
        ("hot_base", C.c_uint64),
        ("host_rows", C.c_uint64),
        ("hot_rows", C.c_uint64),
        ("hot_stride", C.c_uint64),
        ("width", C.c_uint32),
        ("page", C.c_uint32),
    ]


@lru_cache(maxsize=1)
def _device_builder():
    try:
        launch = library().a5_build_urma_descriptors_lanes
    except AttributeError as exc:
        raise RuntimeError("Rebuild libhisparse_urma_plan.so with configurable SIMT descriptor lanes") from exc
    p, u, q = C.c_void_p, C.c_uint32, C.c_uint64
    launch.argtypes = [p, p, p, p, p, u, u, u, u, q, q, C.POINTER(_LayerLayout)]
    launch.restype = C.c_int
    return launch


@lru_cache(maxsize=1)
def library():
    path = Path(__file__).resolve().parents[1] / "libhisparse_urma_plan.so"
    try:
        lib = C.CDLL(str(path))
    except OSError as exc:
        raise RuntimeError(f"HiSparse URMA could not load the Ascend 950 plan exporter at {path}") from exc
    p, u, n = C.c_void_p, C.c_uint32, C.c_size_t
    lib.a5_plan_mailbox_bytes.argtypes = [u, u]
    lib.a5_plan_mailbox_bytes.restype = C.c_uint64
    lib.a5_export_compact_plan.argtypes = [p, p, p, p, p, C.c_uint64, u, u]
    lib.a5_export_compact_plan.restype = C.c_int
    lib.a5_build_spans.argtypes = [p, u, u, C.c_uint64, C.c_uint64, u, u, C.c_uint64, p, p, p, n, C.POINTER(n)]
    lib.a5_build_spans.restype = C.c_int
    return lib


def shard_spans(src, dst, sizes, width, num_streams):
    """Snapshot one disjoint, row-balanced slice per configured payload stream."""
    # a5_build_spans emits positive, whole-row lengths; merged spans have
    # physically consecutive source AND destination addresses. A synthetic
    # zero source is always a single row. Offsets here are relative bytes.
    if not sizes.size:
        return (_EMPTY_SHARD,) * num_streams
    ends = np.cumsum(sizes, dtype=np.uintp)
    total = int(ends[-1])
    rows, remainder = divmod(total, width)
    if remainder:
        raise ValueError("Plan contains a fractional KV row")
    quota, extra = divmod(rows, num_streams)
    pieces = []
    begin = 0
    for lane in range(num_streams):
        stop = begin + (quota + (lane < extra)) * width
        if stop == begin:
            pieces.append(_EMPTY_SHARD)
            continue
        first = int(ends.searchsorted(begin, side="right"))
        last = int(ends.searchsorted(stop, side="left"))
        subset = slice(first, last + 1)
        # Own a snapshot: shared scratch is recycled on the next plan-ready.
        sources, destinations, lengths = (a[subset].copy() for a in (src, dst, sizes))
        skip = begin - (int(ends[first - 1]) if first else 0)
        if skip:
            sources[0] += np.uintp(skip)
            destinations[0] += np.uintp(skip)
            lengths[0] -= np.uintp(skip)
        lengths[-1] -= np.uintp(int(ends[last]) - stop)
        for column in (sources, destinations, lengths):
            column.flags.writeable = False
        pieces.append((sources, destinations, lengths))
        begin = stop
    return tuple(pieces)


class Workspace:
    """Keep the Host mailbox or device packets alive for this index group."""

    def __init__(self, pool, rows, topk, copy_stream):
        from vllm_ascend.hisparse.host_pool import allocate_mapped_host

        if torch.npu.is_current_stream_capturing():
            raise RuntimeError("Allocate the URMA workspace before graph capture")
        if pool.device != torch.device("npu", torch.npu.current_device()):
            raise ValueError("URMA requires the local pool's active NPU context")
        self.pool = pool
        self.topk = topk
        self.capacity = rows * topk
        self.device_descriptors = pool.descriptor_backend == "device"
        if pool.transport is None:
            pool.transport = Resources(pool.device, pool.num_streams)
            _transports.add(pool.transport)
        self.payload = pool.transport
        if self.device_descriptors:
            if rows > 1024:
                raise ValueError("The HiSparse SIMT descriptor backend supports at most 1024 decode rows")
            _device_builder()
            # Core can supply a generic torch.Stream. Bind its ACL pointer
            # through the torch_npu wrapper while it is current.
            with copy_stream:
                producer = torch.npu.current_stream()
                self.bank = self.payload.device_bank(producer, self.capacity)
                self.bank_producer = urma_sync._pointer(producer)
            return
        self.size = library().a5_plan_mailbox_bytes(rows, topk)
        if not self.size:
            raise ValueError("Invalid URMA plan mailbox geometry")
        self.payload.reserve(self.capacity)
        mail = allocate_mapped_host((self.size // 4,), torch.int32)
        self.mapping = mail._hisparse_registration
        try:
            self.alias = self.mapping.address_of(mail)
            self.words = mail.numpy()
            self.scratch = {}
            self.payload.workspaces.add(self)
        except BaseException:
            self.mapping.close()
            raise


def prepare_prefetch(runtime):
    mapping = runtime.registered_host_pool._hisparse_registration
    group = runtime.index_group
    rows, topk = group.shared_topk.swap_host_physical_rows.shape
    return Workspace(mapping._urma_pool, rows, topk, group.copy_stream)


def shutdown():
    """Drain graph work before closing mapped mailboxes and descriptor packets."""
    for device in {transport.device for transport in _transports}:
        torch.npu.synchronize(device)
    urma_sync.close_workers()
    for transport in list(_transports):
        transport.close()
    _transports.clear()


def prepare_spans(ws, rows, k, layout):
    hrows, drows, width, page, stride = layout
    # Reserve once per group/layout, outside the device allocator. np.empty
    # reserves virtual memory; only the live prefixes get touched.
    cap = rows * k
    storage = ws.scratch.get(layout)
    if storage is None or storage.shape[1] < cap:
        storage = ws.scratch[layout] = np.empty((3, cap), dtype=np.uintp)
    used = C.c_size_t()
    rc = library().a5_build_spans(
        ws.words.ctypes.data,
        rows,
        k,
        hrows,
        drows,
        width,
        page,
        stride,
        *(a.ctypes.data for a in storage),
        cap,
        C.byref(used),
    )
    if rc:
        raise ValueError(f"Invalid compact H2D plan (build_spans status {rc}, layout {layout})")
    return shard_spans(*storage[:, : used.value], width, len(ws.payload.streams))


def prefetch_followers(runtime, followers, source, destination, counts, copy_stream):
    """Capture one resolver publication and the payload lanes for three followers."""
    from vllm_ascend.hisparse.cache_ops import _cache_layout, _check_tensor

    ws = runtime.cache_ops.urma_prefetch_resources
    pool = ws.pool
    if not urma_sync.capturing():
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
        mapping.address_of(host)  # Check bounds and lifetime. The SDK takes the original Host VA.
        layouts.append((host.shape[0], hot_rows, width, page, stride))
        bindings.append((pool.arena, host.data_ptr(), hot.data_ptr(), pool.zero_address))
    if ws.device_descriptors:
        # Core calls compact gather from the group's producer stream.
        producer = torch.npu.current_stream()
        if (producer.stream_id, producer.device) != (copy_stream.stream_id, copy_stream.device):
            raise RuntimeError("Record device descriptors on the group's producer stream")
        # Core's resolver assigns a distinct slot to each first-reference miss.
        # HiSparseHotManager owns private writable pages for each request.
        geometry = (_LayerLayout * 3)(
            *(
                _LayerLayout(host, hot, host_rows, hot_rows, stride, width, page)
                for (_, host, hot, _), (host_rows, hot_rows, width, page, stride) in zip(bindings, layouts, strict=True)
            )
        )

        def build(bank, slots):
            status = _device_builder()(
                urma_sync._pointer(producer),
                source.data_ptr(),
                destination.data_ptr(),
                counts.data_ptr(),
                bank.data_ptr(),
                rows,
                topk,
                slots,
                len(ws.payload.streams),
                bank.shape[-1],
                pool.zero_address,
                geometry,
            )
            if status:
                raise RuntimeError(f"SIMT URMA descriptor build returned ACL error {status}")

        return capture_device(ws, rows, topk, bindings, producer, build)
    lib = library()
    needed = lib.a5_plan_mailbox_bytes(rows, topk)
    if not needed or needed > ws.size or ws.mapping.closed:
        raise ValueError("URMA mailbox is closed or too small for this plan")
    status = lib.a5_export_compact_plan(
        copy_stream.npu_stream,
        source.data_ptr(),
        destination.data_ptr(),
        counts.data_ptr(),
        ws.alias,
        ws.size,
        rows,
        topk,
    )
    if status:
        raise RuntimeError(f"URMA plan export returned ACL error {status}")
    return capture(ws, rows, topk, layouts, bindings, copy_stream, prepare_spans)
