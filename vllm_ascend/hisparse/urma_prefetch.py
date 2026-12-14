# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project
"""A5 HiSparse follower prefetch. CPU descriptors use CPU VA for mapped Host KV."""

import ctypes as C
import mmap
import weakref
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import torch
from vllm.logger import logger

from vllm_ascend.hisparse import urma_sync
from vllm_ascend.hisparse.urma_copy import UrmaPrefetchResources, allocate_descriptor_bank, capture_device

_urma_resources = weakref.WeakSet()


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
    path = Path(__file__).resolve().parents[1] / "libhisparse_urma_plan.so"
    try:
        lib = C.CDLL(str(path))
    except OSError as exc:
        raise RuntimeError(f"HiSparse URMA could not load the Ascend 950 descriptor library at {path}") from exc
    try:
        launch = lib.a5_build_urma_descriptors
    except AttributeError as exc:
        raise RuntimeError("Rebuild libhisparse_urma_plan.so with SIMT descriptor support") from exc
    p, u, q = C.c_void_p, C.c_uint32, C.c_uint64
    launch.argtypes = [p, p, p, p, p, u, u, u, q, q, C.POINTER(_LayerLayout)]
    launch.restype = C.c_int
    return launch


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
        producer_ptr = urma_sync._pointer(stream)
    except (RuntimeError, OSError) as exc:
        logger.warning_once("HiSparse URMA producer unavailable (%s), using AIV gather.", str(exc))
        group._ascend_urma_bank = None
        return

    def allocate() -> _ProfiledBank | None:
        try:
            with stream:
                bank = allocate_descriptor_bank(plan.device, capacity)
        except (RuntimeError, MemoryError, OSError) as exc:
            logger.warning_once("HiSparse URMA descriptor allocation failed (%s), using AIV gather.", str(exc))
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
        _device_builder()
        if pool.urma_resources is None:
            pool.urma_resources = UrmaPrefetchResources(pool.device)
            _urma_resources.add(pool.urma_resources)
        self.urma_resources = pool.urma_resources


def prepare_prefetch(runtime) -> UrmaPrefetchWorkspace | None:
    """Only consume profiled storage. Never grow the KV budget at bind or rebind."""
    group = runtime.index_group
    bank = getattr(group, "_ascend_urma_bank", None)
    if bank is None:
        return None
    rows, topk = group.shared_topk.swap_host_physical_rows.shape
    pool = runtime.registered_host_pool._hisparse_registration._urma_pool
    if (
        pool is None
        or pool.device != bank.tensor.device
        or bank.producer_ptr != urma_sync._pointer(group.copy_stream)
        or bank.capacity != min(rows, MAX_URMA_ROWS) * topk
    ):
        return None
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
    """Capture SIMT descriptor build and single-stream URMA sparse_copy for three followers."""
    from vllm_ascend.hisparse.cache_ops import _cache_layout, _check_tensor

    ws = runtime.cache_ops.urma_prefetch_workspace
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
        mapping.address_of(host)  # Check bounds and lifetime; MemFabric takes original Host VA.
        layouts.append((host.shape[0], hot_rows, width, page, stride))
        bindings.append((pool.arena, host.data_ptr(), hot.data_ptr(), pool.zero_address))
    producer = torch.npu.current_stream()
    if (producer.stream_id, producer.device) != (copy_stream.stream_id, copy_stream.device):
        raise RuntimeError("Record device descriptors on the group's producer stream")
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
            bank.shape[-1],
            pool.zero_address,
            geometry,
        )
        if status:
            raise RuntimeError(f"SIMT URMA descriptor build returned ACL error {status}")

    return capture_device(ws, rows, topk, bindings, producer, build)
