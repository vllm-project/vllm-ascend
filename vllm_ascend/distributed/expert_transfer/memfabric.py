# SPDX-License-Identifier: Apache-2.0
"""Per-worker memfabric host storage. A sparse transfer owns its pointer tensors until drain."""

import ctypes
import os
import weakref

import torch
from vllm.logger import logger
from vllm.utils.math_utils import round_up

from .expert_offload_manager import MXFPExpertAdapter

MAX_COPY_BYTES = (1 << 31) - 512  # positive int32, aligned split boundary
HUGE_PAGE = 2 << 20


def verify_hugetlb(address, size):
    """Require explicit 2 MiB HugeTLB across the entire allocation, including VMA boundaries."""
    end = address + size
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
                    if start <= address < stop:
                        if end <= stop:
                            return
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

    @staticmethod
    def _release(pool, address, pid):
        # The last Parameter.data alias can outlive the model's host-offload scope.
        if os.getpid() == pid:
            if pool.free(address) != 0:
                logger.error("Failed to free memfabric expert storage at %#x", address)
                return
            pool.uninitialize()

    def _allocate(self, size):
        from memfabric_hybrid import offload

        config = offload.OffloadConfig()
        config.device_id = torch.npu.current_device()
        config.reserve_size = config.alloc_size = size
        config.scene = offload.Scene.LOCAL
        config.executor = offload.Executor.AICPU
        self.pool = offload.Offload()
        try:
            ret = self.pool.initialize(config)
            if ret != 0:
                raise RuntimeError(f"memfabric initialize failed for {size} bytes: {ret}")
            address = self.pool.malloc(size)
            if not address:
                raise MemoryError(f"memfabric failed to allocate {size} bytes")
        except Exception:
            self.pool.uninitialize()
            raise
        buf = (ctypes.c_uint8 * size).from_address(address)
        weakref.finalize(buf, self._release, self.pool, address, os.getpid()).atexit = False
        verify_hugetlb(address, size)
        logger.info("Allocated %d bytes for prefill experts on 2 MiB HugeTLB pages", size)
        return buf

    def bind_staging(self, modules):
        """Size one worker-local allocation from the actual offloaded weights and scales."""
        layout = []
        offset = 0
        for mid, module in modules.items():
            params = dict(module.named_parameters())
            if params.keys() != set(MXFPExpertAdapter.tensor_names):
                raise ValueError(f"unexpected MXFP staging layout for layer {mid}")
            for name, param in params.items():
                layout.append((mid, name, param, offset))
                offset += round_up(param.nbytes, 512)

        buf = self._allocate(round_up(offset, HUGE_PAGE))
        entries: dict[int, dict[str, torch.Tensor]] = {}
        for mid, name, param, offset in layout:
            data = torch.frombuffer(buf, dtype=torch.uint8, count=param.nbytes, offset=offset)
            param.data = data.view(param.dtype).view_as(param)
            entries.setdefault(mid, {})[name] = data
        return entries

    def prepare(self, records, device):
        rows = copy_records((src, dst, size) for dst, src, size, _ in records)
        fields = (*zip(*rows), [len(rows)])
        types = (torch.int64, torch.int64, torch.int32, torch.int32)
        return tuple(torch.tensor(v, dtype=t, device=device) for v, t in zip(fields, types))

    def submit(self, tensors, device):
        ret = self.pool.sparse_copy(*tensors, device)
        if ret != 0:
            raise RuntimeError(f"memfabric sparse_copy failed: {ret}")
