# SPDX-License-Identifier: Apache-2.0
"""Per-worker memfabric host storage. A sparse transfer owns its pointer tensors until drain."""

from __future__ import annotations

import ctypes
import os
import threading
import weakref

import torch
from vllm.logger import logger

from .expert_weight_transfer import ACL_MEMCPY_HOST_TO_DEVICE

GIB = 1 << 30
POOL_ALIGNMENT = 2 << 20
MAX_COPY_BYTES = (1 << 31) - 512  # positive int32, aligned split boundary
MAX_RECORDS = 65536
STAGING_NAMES = ("w13_weight", "w2_weight", "w13_weight_scale", "w2_weight_scale")


def record(event, **fields):
    logger.debug("Expert memfabric %s %s", event, fields)


def copy_records(spans):
    """Split byte regions without int32 overflow; never derive bytes from dtype names."""
    rows = []
    for src, dst, nbytes in spans:
        if any(type(x) is not int for x in (src, dst, nbytes)) or min(src, dst, nbytes) <= 0:
            raise ValueError("copy spans require positive integer addresses and byte lengths")
        offset = 0
        while offset < nbytes:
            count = min(MAX_COPY_BYTES, nbytes - offset)
            rows.append((src + offset, dst + offset, count))
            offset += count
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
        self._closed = False
        self._failed = False
        self._reported = False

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
        record("pool_initialized", device_id=self.device_id, scene="LOCAL", executor="AICPU", alloc_size=self.capacity)
        return pool

    def allocate(self, size):
        with self._lock:
            if size <= 0 or self._used + size > self.capacity:
                raise MemoryError("not enough memfabric host storage for expert weights")
            pool = self._open()
            original = pool.empty([size], dtype=torch.uint8)
            address = original.data_ptr()
            if not address or original.device.type != "cpu" or original.numel() != size or address in self._buffers:
                raise RuntimeError("invalid memfabric allocation")
            self._buffers[address] = original
            self._used += size
            try:
                buf = (ctypes.c_uint8 * size).from_address(address)
            except BaseException:
                self._free(address)
                raise
            weakref.finalize(buf, self._free, address).atexit = False
            return torch.frombuffer(buf, dtype=torch.uint8)

    def _free(self, address):
        with self._lock:
            if self.pid != os.getpid() or address not in self._buffers:
                return
            if self.pool is None or self.pool.free(address) != 0:
                self._failed = True
                logger.error("Could not free a memfabric expert allocation")
                return
            self._used -= self._buffers.pop(address).numel()
            self._maybe_close()

    def _maybe_close(self):
        if self._closed and not self._buffers and self.pool is not None:
            self.pool.uninitialize()
            self.pool = None
            record("pool_closed")

    def close(self):
        # The manager drains both producer streams and all readers before closing.
        with self._lock:
            self._closed = True
            self._maybe_close()

    def bind_staging(self, modules, num_rotating):
        """Rebind Parameter storage before the first shard, retaining loader identity."""
        entries = {}
        total = 0
        for mid, module in modules.items():
            params = dict(module.named_parameters())
            if set(params) != set(STAGING_NAMES):
                raise ValueError(f"unexpected W4A8 MXFP staging layout for layer {mid}")
            for param in params.values():
                if (
                    param.device.type != "cpu"
                    or param.dtype != torch.uint8
                    or not param.is_contiguous()
                    or param.storage_offset()
                    or param.shape[0] != num_rotating
                ):
                    raise ValueError("incompatible direct-pool staging parameter")
                total += param.numel()
        if total > self.capacity:
            raise MemoryError(f"memfabric direct pool loading requires {total} bytes per worker")
        for mid, module in modules.items():
            entries[mid] = {name: self.allocate(getattr(module, name).numel()) for name in STAGING_NAMES}
        for mid, module in modules.items():
            for name, buffer in entries[mid].items():
                param = getattr(module, name)
                param.data = buffer.view(param.shape)
            record(
                "staging_bound",
                layer=mid,
                storage="memfabric",
            )
        record("staging_ready", layers=len(entries), payload_bytes=total, ordinary_weight_staging_bytes=0)
        return entries

    def prepare(self, records, device):
        """Records already respect allocation boundaries in the common expert planner."""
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
        rows = copy_records(spans)
        tensors = (
            torch.tensor([r[0] for r in rows], dtype=torch.int64, device=device),
            torch.tensor([r[1] for r in rows], dtype=torch.int64, device=device),
            torch.tensor([r[2] for r in rows], dtype=torch.int32, device=device),
            torch.tensor([len(rows)], dtype=torch.int32, device=device),
        )
        return tensors

    def submit(self, tensors, device):
        pool = self._open()
        if device.type != "npu" or device.index != self.device_id:
            raise ValueError("memfabric copy targets the wrong worker device")
        ret = pool.sparse_copy(*tensors, device)
        if ret != 0:
            self._failed = True
            raise RuntimeError(f"memfabric sparse_copy failed: {ret}")
        if not self._reported:
            self._reported = True
            record("first_sparse_copy_submitted", device_id=self.device_id, records=tensors[0].numel(), return_code=ret)
