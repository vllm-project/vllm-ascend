# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project
"""Ascend Direct Storage for vLLM's native filesystem offloading spec."""

from __future__ import annotations

import errno
import json
import os
import tempfile
from collections.abc import Iterator, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
from vllm.v1.kv_offload.base import (
    CanonicalKVCaches,
    DevicePointers,
    IOCompletion,
    KVCacheAccess,
    OffloadKey,
    TransferResult,
)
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
                offset = slot + skip * size
                # Consecutive pages of the same ref can extend the last
                # vector even when the IOV count is already at the limit.
                next_address = None
                for i in range(count):
                    address = int(ptrs.ptrs[start + i])
                    if (
                        run is None
                        or run.file_offset + run.size_bytes != offset
                        or run.size_bytes + size > _MAX_BYTES
                        or (address != next_address and len(run.vectors) == max_iov)
                    ):
                        run = _VectorOp(address, 0, offset, [])
                        ops.append(run)
                    if run.vectors and address == next_address:
                        base, length = run.vectors[-1]
                        run.vectors[-1] = (base, length + size)
                    else:
                        run.vectors.append((address, size))
                    run.size_bytes += size
                    next_address = address + size
                    offset += size
                slot += blocks_per_file * size
            yield ops
            first += count


def _check_file_layout(mapper: FileMapper, caches: CanonicalKVCaches) -> None:
    """Bind the upstream rank directory to one ordered NDS page layout."""
    # FileMapper identifies the model and groups, but split K/V boundaries
    # also determine file offsets. Exclude transient addresses and pool size.
    layout = {
        "version": 1,
        "groups": [[[ref.tensor_idx, int(ref.page_size_bytes)] for ref in refs] for refs in caches.group_data_refs],
    }
    rank_dir = Path(f"{mapper.base_path}_r{mapper.rank}")
    marker = rank_dir / ".nds-layout.json"
    if not rank_dir.exists():
        # Publish a nonempty directory atomically. Concurrent initializers
        # (including replicated ranks) must agree with the winning layout.
        rank_dir.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=rank_dir.parent) as scratch:
            stage = Path(scratch) / "rank"
            stage.mkdir()
            (stage / marker.name).write_text(json.dumps(layout), encoding="utf-8")
            try:
                stage.rename(rank_dir)
            except OSError as exc:
                if exc.errno not in (errno.EEXIST, errno.ENOTEMPTY):
                    raise

    try:
        existing = json.loads(marker.read_text(encoding="utf-8"))
    except (FileNotFoundError, ValueError) as exc:
        raise ValueError(f"Missing or invalid NDS layout in {rank_dir}. Use a fresh root_dir.") from exc
    if existing != layout:
        raise ValueError(f"Incompatible NDS layout in {rank_dir}. Use a fresh root_dir.")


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
        for idx, cache in enumerate(kv_caches.tensors):
            tensor = cache.tensor
            if tensor.ndim != 2 or not tensor.shape[0] or tensor.stride(0) < tensor.shape[1]:
                raise ValueError(f"NDS tensor {idx} must contain non-overlapping KV rows")
            if tensor.device != device or tensor.dtype != torch.int8 or tensor.stride(1) != 1:
                raise ValueError("NDS requires byte-contiguous KV rows on the worker NPU")
            if tensor.data_ptr() % _ALIGNMENT or tensor.stride(0) % _ALIGNMENT:
                raise ValueError(f"NDS tensor {idx} requires {_ALIGNMENT}-byte aligned KV pointers and row strides")
            storage = tensor.untyped_storage()
            end = tensor.data_ptr() + (tensor.shape[0] - 1) * tensor.stride(0) + tensor.shape[1]
            if tensor.data_ptr() < storage.data_ptr() or end > storage.data_ptr() + storage.nbytes():
                raise ValueError(f"NDS tensor {idx} extends outside its HBM allocation")
            self._storages[storage.data_ptr()] = storage
        for group, refs in enumerate(kv_caches.group_data_refs):
            for ref in refs:
                page = kv_caches.tensors[ref.tensor_idx]
                if not 0 < ref.page_size_bytes <= min(page.tensor.shape[1], _MAX_BYTES):
                    raise ValueError("NDS transfer size exceeds its KV row or direct I/O limit")
                if ref.page_size_bytes % _ALIGNMENT:
                    raise ValueError(
                        f"NDS group {group} tensor {ref.tensor_idx} page size {ref.page_size_bytes} "
                        f"must be divisible by {_ALIGNMENT}"
                    )
        _check_file_layout(file_mapper, kv_caches)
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
                self._driver.check_health()
                row.copy_(saved)
                torch.npu.current_stream(device).synchronize()

    def _submit_io(
        self, device_ptrs: DevicePointers, keys: list[OffloadKey], is_store: bool
    ) -> tuple[list[IOCompletion], int]:
        self._driver.check_health()
        file_ops = [
            (self._file_mapper.get_file_name(key), ops)
            for key, ops in zip(
                keys, _file_ops(device_ptrs, self._blocks_per_file, self._driver.lib.NDS_IO_MAX_IOV), strict=True
            )
        ]
        ready = torch.Event()
        ready.record()
        return self.submit_io(file_ops, is_store, ready), int(device_ptrs.sizes.sum())

    def make_compute_wait(self, job_ids: set[int]) -> None:
        # A reuse fence must wait for *all* files even if the first failed.
        # get_finished reports ordinary errors. Synchronous loads still use
        # the upstream wait(), which propagates failures before forward.
        for job_id in job_ids:
            transfer = self._transfers.get(job_id)
            if transfer is not None:
                for completion in transfer.completions:
                    try:
                        completion.result()
                    except Exception:
                        self._driver.check_health()
        self._driver.check_health()

    def get_finished(self) -> list[TransferResult]:
        results = super().get_finished()
        # The base worker turns all Future exceptions into cache misses.
        # Never let the scheduler reuse pages after an unconfirmed drain.
        self._driver.check_health()
        return results

    def shutdown_backend(self) -> None:
        # Upstream logs and drops close errors. Keep ownership on failure.
        if self._driver_open:
            self.close_driver()
            self._driver_open = False

    def open_driver(self) -> None:
        self._driver.open(self._root_dir, self._storages)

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
