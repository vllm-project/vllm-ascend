# SPDX-License-Identifier: Apache-2.0
"""Per-worker memfabric host storage. A sparse transfer owns its pointer tensors until drain."""

import ctypes
import os
import threading
import weakref
from typing import Any

import torch
from vllm.logger import logger

from .expert_offload_manager import MXFPExpertAdapter

MAX_COPY_BYTES = (1 << 31) - 512  # positive int32, aligned split boundary
STAGING_NAMES = MXFPExpertAdapter.tensor_names


def verify_hugetlb(buffers):
    """Walk smaps once, requiring explicit 2 MiB HugeTLB for every byte (including VMA boundaries)."""
    pending = iter(sorted((addr, addr + buf.numel()) for addr, buf in buffers.items()))
    address, end = next(pending)
    try:
        with open("/proc/self/smaps", errors="replace") as mappings:
            for line in mappings:
                key, _, value = line.partition(" ")
                if "-" in key:
                    start, stop = (int(x, 16) for x in key.split("-"))
                    huge = False
                elif key == "KernelPageSize:":
                    huge = value.split() == ["2048", "kB"]
                elif key == "VmFlags:" and huge and "ht" in value.split():
                    while start <= address and end <= stop:
                        address, end = next(pending, (0, 0))
                        if not end:
                            return
                    if start <= address < stop:
                        address = stop
    except OSError as exc:
        raise RuntimeError("Cannot verify memfabric HugeTLB backing") from exc
    raise RuntimeError(f"memfabric requires 2 MiB HugeTLB backing at {address:#x}")


def copy_records(spans):
    rows = []
    for src, dst, nbytes in spans:
        for offset in range(0, nbytes, MAX_COPY_BYTES):
            rows.append((src + offset, dst + offset, min(MAX_COPY_BYTES, nbytes - offset)))
    if not 0 < len(rows) <= 65536:
        raise ValueError("invalid memfabric sparse_copy record count")
    return rows


class MemfabricPool:
    """One LOCAL pool per model worker. Views keep the original allocation alive."""

    def __init__(self, size_gb):
        self.capacity = int(size_gb * (1 << 30))
        self.pool: Any = None  # Optional memfabric_hybrid extension, loaded on first allocation.
        self.pid = os.getpid()
        self._lock = threading.RLock()
        self._buffers = {}
        self._bound = self._closed = False
        self._used = self._unreleased_bytes = 0

    def _open(self):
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
        return pool

    def allocate(self, size):
        if self._bound or self._closed or self.pid != os.getpid():
            raise RuntimeError("memfabric allocations are fixed after HugeTLB verification")
        if self._used + size > self.capacity:
            raise MemoryError("memfabric staging and verification exceed capacity")
        if self.pool is None:
            self.pool = self._open()
        original = self.pool.empty([size], dtype=torch.uint8)
        address = original.data_ptr()
        if not address or original.device.type != "cpu" or original.dtype != torch.uint8 or original.numel() != size:
            raise RuntimeError("invalid memfabric allocation")
        self._buffers[address] = original
        self._used += size
        # A Parameter.data alias can outlive the tensor returned here.
        buf = (ctypes.c_uint8 * size).from_address(address)
        weakref.finalize(buf, self._free, address).atexit = False
        return torch.frombuffer(buf, dtype=torch.uint8)

    def _free(self, address):
        with self._lock:
            if self.pid != os.getpid():
                return
            try:
                if self.pool.free(address) != 0:
                    raise RuntimeError("memfabric free failed")
            except Exception:
                # A failed free need not be safe to retry. Keep its allocation alive.
                self._unreleased_bytes += self._buffers[address].numel()
                logger.exception("Unreleased memfabric expert memory totals %d bytes", self._unreleased_bytes)
                return
            self._used -= self._buffers.pop(address).numel()
            if self._closed:
                self.close()

    def close(self):
        with self._lock:
            self._closed = True
            if not self._buffers and self.pool is not None:
                self.pool.uninitialize()
                self.pool = None
            if self._unreleased_bytes:
                raise RuntimeError(f"memfabric could not release {self._unreleased_bytes} bytes of expert memory")

    def bind_staging(self, modules, num_rotating):
        """Rebind Parameter storage before the first shard, retaining loader identity."""
        entries: dict[int, dict[str, torch.Tensor]] = {}
        for mid, module in modules.items():
            params = dict(module.named_parameters())
            if params.keys() != set(STAGING_NAMES):
                raise ValueError(f"unexpected MXFP staging layout for layer {mid}")
            entries[mid] = {}
            for name, param in params.items():
                scale = name.endswith("_scale") and param.dtype == torch.float8_e8m0fnu
                if (param.dtype != torch.uint8 and not scale) or param.shape[0] != num_rotating:
                    raise ValueError("incompatible direct-pool staging parameter")
                entries[mid][name] = self.allocate(param.numel())
        verify_hugetlb(self._buffers)
        self._bound = True
        logger.info("Verified %d bytes of memfabric expert storage on 2 MiB HugeTLB pages", self._used)
        for mid, buffers in entries.items():
            for name, buffer in buffers.items():
                param = getattr(modules[mid], name)
                param.data = buffer.view(param.dtype).view_as(param)
        return entries

    def prepare(self, records, device, *, sparse=True):
        if not self._bound or device.index != self.device_id:
            raise RuntimeError("unverified memfabric staging or wrong worker device")
        for _, src, size, _ in records:
            if src not in self._buffers or size > self._buffers[src].numel():
                raise ValueError("source is outside live memfabric storage")
        if not sparse:
            return records
        rows = copy_records((src, dst, size) for dst, src, size, _ in records)
        fields = (*zip(*rows), [len(rows)])
        types = (torch.int64, torch.int64, torch.int32, torch.int32)
        return tuple(torch.tensor(v, dtype=t, device=device) for v, t in zip(fields, types))

    def submit(self, tensors, device):
        ret = self.pool.sparse_copy(*tensors, device)
        if ret != 0:
            raise RuntimeError(f"memfabric sparse_copy failed: {ret}")
