# SPDX-License-Identifier: Apache-2.0
"""Per-worker memfabric host storage. A sparse transfer owns its pointer tensors until drain."""

from __future__ import annotations

import os
import threading
from functools import partial

import torch
from vllm.logger import logger

from .expert_offload_manager import MXFPExpertAdapter
from .expert_offload_utils import registered_view
from .expert_weight_transfer import ACL_MEMCPY_HOST_TO_DEVICE

GIB = 1 << 30
POOL_ALIGNMENT = 2 << 20
MAX_COPY_BYTES = (1 << 31) - 512  # positive int32, aligned split boundary
MAX_RECORDS = 65536
STAGING_NAMES = MXFPExpertAdapter.tensor_names


def _hugetlb_regions(smaps):
    """Yield only explicit 2 MiB HugeTLB mappings. THP and alignment are insufficient."""
    start = stop = 0
    huge = False
    for line in smaps:
        key, _, value = line.partition(" ")
        if "-" in key:
            start, stop = (int(x, 16) for x in key.split("-"))
            huge = False
        elif key == "KernelPageSize:":
            huge = value.split() == ["2048", "kB"]
        elif key == "VmFlags:" and huge and "ht" in value.split():
            yield start, stop


def verify_hugetlb(buffers: dict[int, torch.Tensor]) -> None:
    """Check complete byte ranges in a single smaps pass before writing the first shard."""
    try:
        with open("/proc/self/smaps", encoding="ascii", errors="replace") as smaps:
            regions = _hugetlb_regions(smaps)
            start = stop = 0
            for address, buf in sorted(buffers.items()):
                end = address + buf.numel()
                while address < end:
                    while stop <= address:
                        start, stop = next(regions, (end, end))
                    if start > address:
                        raise RuntimeError(f"memfabric requires 2 MiB HugeTLB backing, unverified address {address:#x}")
                    address = stop
    except (OSError, ValueError) as exc:
        raise RuntimeError("Cannot verify memfabric HugeTLB backing from /proc/self/smaps") from exc


def copy_records(spans):
    """Split byte regions without int32 overflow; never derive bytes from dtype names."""
    rows = []
    for src, dst, nbytes in spans:
        if any(type(x) is not int for x in (src, dst, nbytes)) or min(src, dst, nbytes) <= 0:
            raise ValueError("copy spans require positive integer addresses and byte lengths")
        for offset in range(0, nbytes, MAX_COPY_BYTES):
            rows.append((src + offset, dst + offset, min(MAX_COPY_BYTES, nbytes - offset)))
            if len(rows) > MAX_RECORDS:
                raise ValueError("memfabric sparse_copy exceeds 65536 records")
    if not rows:
        raise ValueError("empty expert copy batch")
    return rows


class MemfabricPool:
    """One LOCAL pool per model worker. Views keep the original allocation alive."""

    def __init__(self, size_gb):
        self.capacity = int(size_gb * GIB)
        if self.capacity <= 0 or self.capacity % POOL_ALIGNMENT:
            raise ValueError("memfabric capacity must be aligned to 2 MiB")
        self.pool = None
        self.pid = os.getpid()
        self.device_id = None
        self._lock = threading.RLock()
        self._buffers = {}
        self._used = 0
        self._bound = False
        self._closed = False
        self._failed = False
        self._unreleased_bytes = 0

    def _open(self):
        if self._closed or self.pid != os.getpid() or self._failed:
            raise RuntimeError("memfabric pool is closed, failed or belongs to another process")
        if self.pool is not None:
            return self.pool
        from memfabric_hybrid import offload

        config = offload.OffloadConfig()
        self.device_id = config.device_id = torch.npu.current_device()
        config.reserve_size = config.alloc_size = self.capacity
        config.scene = offload.Scene.LOCAL
        config.executor = offload.Executor.AICPU
        pool = offload.Offload()
        ret = pool.initialize(config)
        if ret != 0:
            pool.uninitialize()
            raise RuntimeError(f"memfabric initialize failed: {ret}")
        self.pool = pool
        return pool

    def allocate(self, size):
        with self._lock:
            if self._bound:
                raise RuntimeError("memfabric allocations are fixed after HugeTLB verification")
            if size <= 0 or self._used + size > self.capacity:
                raise MemoryError("not enough memfabric host storage for expert weights")
            pool = self._open()
            original = pool.empty([size], dtype=torch.uint8)
            address = original.data_ptr()
            if (
                not address
                or original.device.type != "cpu"
                or original.dtype != torch.uint8
                or not original.is_contiguous()
                or original.numel() != size
                or address in self._buffers
            ):
                raise RuntimeError("invalid memfabric allocation")
            self._buffers[address] = original
            self._used += size
            return registered_view(address, size, partial(self._free, address))

    def _free(self, address):
        with self._lock:
            if self.pid != os.getpid() or address not in self._buffers:
                return
            try:
                if self.pool is None or self.pool.free(address) != 0:
                    raise RuntimeError("memfabric free failed")
            except Exception:
                # A failed free need not be safe to retry. Keep its allocation alive.
                self._failed = True
                self._unreleased_bytes += self._buffers[address].numel()
                logger.exception("Unreleased memfabric expert memory totals %d bytes", self._unreleased_bytes)
                return
            self._used -= self._buffers.pop(address).numel()
            self._maybe_close()

    def _maybe_close(self):
        if self._closed and not self._buffers and self.pool is not None:
            self.pool.uninitialize()
            self.pool = None

    def close(self):
        # The manager drains both producer streams and all readers before closing.
        with self._lock:
            self._closed = True
            self._maybe_close()
            if self._unreleased_bytes:
                raise RuntimeError(f"memfabric could not release {self._unreleased_bytes} bytes of expert memory")

    def bind_staging(self, modules, num_rotating):
        """Rebind Parameter storage before the first shard, retaining loader identity."""
        entries = {}
        total = 0
        for mid, module in modules.items():
            params = dict(module.named_parameters())
            if set(params) != set(STAGING_NAMES):
                raise ValueError(f"unexpected W4A8 MXFP staging layout for layer {mid}")
            for name, param in params.items():
                # Native FP8 checkpoints expose MXFP scales as E8M0 instead of raw bytes.
                is_e8m0_scale = name.endswith("_scale") and param.dtype == torch.float8_e8m0fnu
                if (
                    param.device.type != "cpu"
                    or (param.dtype != torch.uint8 and not is_e8m0_scale)
                    or not param.is_contiguous()
                    or param.storage_offset()
                    or param.shape[0] != num_rotating
                ):
                    raise ValueError("incompatible direct-pool staging parameter")
                total += param.numel()
        if self._used + total > self.capacity:
            raise MemoryError(f"memfabric weights and verification require {self._used + total} bytes per worker")
        for mid, module in modules.items():
            entries[mid] = {name: self.allocate(getattr(module, name).numel()) for name in STAGING_NAMES}
        verify_hugetlb(self._buffers)
        self._bound = True
        logger.info("Verified %d bytes of memfabric expert storage on 2 MiB HugeTLB pages", self._used)
        for mid, module in modules.items():
            for name, buffer in entries[mid].items():
                param = getattr(module, name)
                param.data = buffer.view(param.dtype).view(param.shape)
        return entries

    def prepare(self, records, device, *, sparse=True):
        """Records already respect allocation boundaries in the common expert planner."""
        if not self._bound:
            raise RuntimeError("memfabric staging has not passed HugeTLB verification")
        self._open()
        if device.type != "npu" or device.index != self.device_id:
            raise ValueError("memfabric copy targets the wrong worker device")
        spans = []
        for dst, src, size, direction in records:
            if direction != ACL_MEMCPY_HOST_TO_DEVICE:
                raise ValueError("memfabric only handles host-to-device expert copies")
            if not any(base <= src and src + size <= base + buf.numel() for base, buf in self._buffers.items()):
                raise ValueError("source is outside live memfabric storage")
            spans.append((src, dst, size))
        if not sparse:
            return records
        rows = copy_records(spans)
        srcs, dsts, sizes = zip(*rows)
        return (
            torch.tensor(srcs, dtype=torch.int64, device=device),
            torch.tensor(dsts, dtype=torch.int64, device=device),
            torch.tensor(sizes, dtype=torch.int32, device=device),
            torch.tensor([len(rows)], dtype=torch.int32, device=device),
        )

    def submit(self, tensors, device):
        pool = self._open()
        if device.type != "npu" or device.index != self.device_id:
            raise ValueError("memfabric copy targets the wrong worker device")
        ret = pool.sparse_copy(*tensors, device)
        if ret != 0:
            self._failed = True
            raise RuntimeError(f"memfabric sparse_copy failed: {ret}")
