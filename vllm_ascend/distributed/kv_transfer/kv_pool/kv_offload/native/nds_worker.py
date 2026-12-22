# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project
"""Ascend Direct Storage for vLLM's native filesystem offloading spec."""

from __future__ import annotations

import os
import tempfile
from collections.abc import Iterator, Mapping
from dataclasses import dataclass
from typing import Any

import torch
from vllm.v1.kv_offload.base import CanonicalKVCaches, DevicePointers, IOCompletion, KVCacheAccess, OffloadKey
from vllm.v1.kv_offload.file_mapper import FileMapper
from vllm.v1.kv_offload.fs.worker import DirectIOFSWorker, FileOp
from vllm.v1.kv_offload.pointer_utils import iter_pointer_groups

from vllm_ascend.device.hardware_profile import HardwareCapability, get_current_hardware_profile

from .nds_driver import NDSDriver

# Conservative alignment for direct filesystem I/O. The driver also checks
# the actual filesystem and DMA requirements. P2P_MAX_IO_BYTES is the
# openEuler nds_p2p UAPI limit for a single scatter/gather operation.
_ALIGNMENT = 4096
_MAX_BYTES = 0x7FFFF000


@dataclass(slots=True)
class _VectorOp(FileOp):
    vectors: list[tuple[int, int]]


def _file_ops(ptrs: DevicePointers, blocks_per_file: int, max_iov: int) -> Iterator[list[FileOp]]:
    """Group scattered HBM pages into contiguous file runs.

    Upstream multiplies the ref index by the current page size. Split Ascend
    caches can have unequal sizes, so accumulate the preceding slot lengths.
    A partial chunk can leave a hole between refs. Start a new I/O at each
    hole, never overwrite or load the skipped slots.
    """
    for group in iter_pointer_groups(ptrs, blocks_per_file):
        first = 0
        for chunk in range(group.n_chunks):
            skip = group.skip if chunk == 0 else 0
            count = min(blocks_per_file - skip, group.group_size - first)
            ops: list[FileOp] = []
            run = None
            slot = 0
            for ref in range(group.n_data_refs):
                start = group.dev_ptr_offset + ref * group.group_size + first
                size = int(ptrs.sizes[start])
                for i in range(count):
                    address = int(ptrs.ptrs[start + i])
                    offset = slot + (skip + i) * size
                    if (
                        run is None
                        or run.file_offset + run.size_bytes != offset
                        or run.size_bytes + size > _MAX_BYTES
                        or len(run.vectors) == max_iov
                    ):
                        run = _VectorOp(address, 0, offset, [])
                        ops.append(run)
                    # Merge only inside one ref, never across allocations.
                    run.size_bytes += size
                    if i and run.vectors:
                        base, length = run.vectors[-1]
                        if base + length == address:
                            run.vectors[-1] = (base, length + size)
                            continue
                    run.vectors.append((address, size))
                slot += blocks_per_file * size
            yield ops
            first += count


class NDSOffloadingWorker(DirectIOFSWorker):
    """Use the upstream event fence, I/O pool, atomic publication and job tracking."""

    api_name = "NDS"
    probe_hint = "Check NDS direct I/O support for this NPU, mount and KV allocation."
    extra_config_keys = frozenset({"nds_max_io_threads"})

    @classmethod
    def kv_cache_access(cls, extra_config: Mapping[str, Any]) -> KVCacheAccess:
        return KVCacheAccess.REGISTERS

    def __init__(
        self,
        file_mapper: FileMapper,
        blocks_per_file: int,
        device: torch.device,
        kv_caches: CanonicalKVCaches,
        root_dir: str,
        extra_config: dict[str, Any],
    ):
        if device.type != "npu" or not get_current_hardware_profile().supports(HardwareCapability.NDS_DIRECT_STORAGE):
            raise RuntimeError("NDS requires an Ascend 950 NPU")
        if not hasattr(os, "O_DIRECT"):
            raise RuntimeError("NDS requires O_DIRECT")
        threads = extra_config.get("nds_max_io_threads", 8)
        if type(threads) is not int or threads <= 0:
            raise ValueError("nds_max_io_threads must be a positive integer")
        if not any(kv_caches.group_data_refs):
            raise ValueError("NDS requires at least one KV page")
        self._driver = NDSDriver()
        self._root_dir = root_dir
        self._storages: dict[int, torch.UntypedStorage] = {}
        for cache in kv_caches.tensors:
            tensor = cache.tensor
            if tensor.device != device or tensor.dtype != torch.int8 or tensor.stride(1) != 1:
                raise ValueError("NDS requires byte-contiguous KV rows on the worker NPU")
            if tensor.data_ptr() % _ALIGNMENT or tensor.stride(0) % _ALIGNMENT:
                raise ValueError(f"NDS requires {_ALIGNMENT}-byte aligned KV pointers and row strides")
            storage = tensor.untyped_storage()
            self._storages[storage.data_ptr()] = storage
        for refs in kv_caches.group_data_refs:
            for ref in refs:
                page = kv_caches.tensors[ref.tensor_idx]
                if not 0 < ref.page_size_bytes <= min(page.tensor.shape[1], _MAX_BYTES):
                    raise ValueError("NDS transfer size exceeds its KV row or direct I/O limit")
                if ref.page_size_bytes % _ALIGNMENT:
                    raise ValueError(f"NDS requires KV transfer sizes divisible by {_ALIGNMENT}")
        super().__init__(file_mapper, blocks_per_file, device, kv_caches, root_dir, threads)

    def _probe_direct_path(self, device: torch.device, kv_caches: CanonicalKVCaches, root_dir: str) -> None:
        # Probe through the actual registration. Keep the original page intact
        # even when the read fails, and detect successful but ineffective reads.
        ref = next(ref for refs in kv_caches.group_data_refs for ref in refs)
        row = kv_caches.tensors[ref.tensor_idx].tensor[0, : ref.page_size_bytes]
        ops = [FileOp(row.data_ptr(), ref.page_size_bytes, 0)]
        os.makedirs(root_dir, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=root_dir) as scratch:
            path = os.path.join(scratch, "probe")
            saved = row.clone()
            try:
                row.fill_(85)
                torch.npu.current_stream(device).synchronize()
                self._write(path, ops)
                row.zero_()
                torch.npu.current_stream(device).synchronize()
                self.read_block(path, ops)
                if not torch.equal(row, torch.full_like(row, 85)):
                    raise RuntimeError("KV bytes changed during the NDS round trip")
            except Exception as exc:
                raise RuntimeError(f"NDS probe failed under {root_dir}. {self.probe_hint}") from exc
            finally:
                row.copy_(saved)
                torch.npu.current_stream(device).synchronize()

    def _submit_io(
        self, device_ptrs: DevicePointers, keys: list[OffloadKey], is_store: bool
    ) -> tuple[list[IOCompletion], int]:
        file_ops = [
            (self._file_mapper.get_file_name(key), ops)
            for key, ops in zip(
                keys, _file_ops(device_ptrs, self._blocks_per_file, self._driver.lib.NDS_IO_MAX_IOV), strict=True
            )
        ]
        ready = torch.Event()
        ready.record()
        return self.submit_io(file_ops, is_store, ready), int(device_ptrs.sizes.sum())

    def open_driver(self) -> None:
        self._driver.open(self._root_dir, [(ptr, storage.nbytes()) for ptr, storage in self._storages.items()])

    def close_driver(self) -> None:
        self._driver.close()
        self._storages.clear()

    def register_handle(self, fd: int) -> int:
        # v2 registers the filesystem once and accepts the open file fd.
        return fd

    def deregister_handle(self, handle: int) -> None:
        pass

    def _transfer(self, fd: int, op: FileOp, store: bool) -> int:
        vectors = op.vectors if isinstance(op, _VectorOp) else [(op.device_ptr, op.size_bytes)]
        self._driver.transfer(fd, vectors, op.file_offset, store)
        # NDS v2 reports a short transfer as a nonzero event result.
        return op.size_bytes

    def write_op(self, handle: int, op: FileOp) -> int:
        return self._transfer(handle, op, True)

    def read_op(self, handle: int, op: FileOp) -> int:
        return self._transfer(handle, op, False)
