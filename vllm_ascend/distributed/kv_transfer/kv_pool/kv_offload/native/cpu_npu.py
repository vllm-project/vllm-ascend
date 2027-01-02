# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project
"""Ascend worker for vLLM's native CPU KV-cache offloading."""

from __future__ import annotations

import ctypes
import os
import sys
import time
import weakref
from collections import deque
from collections.abc import Callable
from dataclasses import dataclass
from threading import Lock
from typing import TYPE_CHECKING, ClassVar

import numpy as np
import torch
from vllm.logger import logger
from vllm.utils.math_utils import cdiv
from vllm.utils.platform_utils import is_pin_memory_available
from vllm.v1.kv_offload.base import (
    BlockIDsLoadStoreSpec,
    CanonicalKVCacheRef,
    CanonicalKVCaches,
    GPULoadStoreSpec,
    LoadStoreSpec,
    OffloadingWorker,
    TransferResult,
)
from vllm.v1.kv_offload.cpu.rows import TensorRows
from vllm.v1.kv_offload.cpu.shared_offload_region import SharedOffloadRegion

from vllm_ascend.cpu_binding import register_pinned_host_memory
from vllm_ascend.utils import vllm_version_is

if TYPE_CHECKING:
    from vllm.v1.kv_offload.base import DevicePointers

# Direction codes shared with csrc/torch_binding.cpp::swap_blocks_batch.
DIRECTION_H2D = 0
DIRECTION_D2H = 1

# Align per-tensor views inside an exact-size pinned slab to a 4 KiB boundary.
_EXACT_PINNED_VIEW_ALIGNMENT = 4096


@dataclass(frozen=True)
class _AclHostRuntime:
    """Thin wrapper around CANN's aclrtMallocHost / aclrtFreeHost entry points."""

    malloc_host: Callable[[int], int]
    free_host: Callable[[int], int]

    _lock: ClassVar[Lock] = Lock()
    _instance: ClassVar[_AclHostRuntime | None] = None
    _loaded: ClassVar[bool] = False


def _get_acl_host_runtime() -> _AclHostRuntime | None:
    """Lazily resolve aclrtMallocHost / aclrtFreeHost from libascendcl.so."""
    with _AclHostRuntime._lock:
        if _AclHostRuntime._loaded:
            return _AclHostRuntime._instance
        _AclHostRuntime._loaded = True
        try:
            lib = ctypes.CDLL("libascendcl.so")
            c_malloc = lib.aclrtMallocHost
            c_malloc.argtypes = [ctypes.POINTER(ctypes.c_void_p), ctypes.c_size_t]
            c_malloc.restype = ctypes.c_int
            c_free = lib.aclrtFreeHost
            c_free.argtypes = [ctypes.c_void_p]
            c_free.restype = ctypes.c_int
        except (OSError, AttributeError):
            logger.debug(
                "libascendcl.so aclrtMallocHost/aclrtFreeHost unavailable; falling back to PyTorch host allocator",
                exc_info=True,
            )
            _AclHostRuntime._instance = None
            return None

        def _malloc_host(num_bytes: int) -> int:
            ptr = ctypes.c_void_p()
            rc = int(c_malloc(ctypes.byref(ptr), ctypes.c_size_t(num_bytes)))
            if rc != 0 or not ptr.value:
                raise RuntimeError(f"aclrtMallocHost(size={num_bytes}) failed with error code {rc}")
            return int(ptr.value)

        def _free_host(addr: int) -> int:
            return int(c_free(ctypes.c_void_p(addr)))

        _AclHostRuntime._instance = _AclHostRuntime(malloc_host=_malloc_host, free_host=_free_host)
        return _AclHostRuntime._instance


def _free_exact_pinned_ptr(
    addr: int,
    free_host: Callable[[int], int],
    _is_finalizing: Callable[[], bool] | None = sys.is_finalizing,
    _logger=logger,
) -> None:
    """Release an exact-size ACL pinned host buffer once its last tensor view dies."""
    try:
        rc = int(free_host(addr))
    except Exception:
        if (_is_finalizing is None or not _is_finalizing()) and _logger is not None:
            _logger.warning("aclrtFreeHost(0x%x) raised during release", addr, exc_info=True)
        return
    if rc != 0 and (_is_finalizing is None or not _is_finalizing()) and _logger is not None:
        _logger.warning("aclrtFreeHost(0x%x) failed with error code %d", addr, rc)


def _align_up(value: int, alignment: int) -> int:
    return (value + alignment - 1) & ~(alignment - 1)


def _plan_exact_slab_layout(
    num_cpu_blocks: int,
    cpu_page_sizes: list[int],
    alignment: int = _EXACT_PINNED_VIEW_ALIGNMENT,
) -> tuple[int, list[tuple[int, int]]]:
    """Compute non-overlapping aligned (offset, nbytes) slices inside one slab."""
    slices: list[tuple[int, int]] = []
    cursor = 0
    for page_size in cpu_page_sizes:
        nbytes = num_cpu_blocks * page_size
        if nbytes == 0:
            slices.append((cursor, 0))
            continue
        cursor = _align_up(cursor, alignment)
        slices.append((cursor, nbytes))
        cursor += nbytes
    total_bytes = _align_up(cursor, alignment) if cursor > 0 else 0
    return total_bytes, slices


def _allocate_exact_pinned_buffer(
    num_bytes: int,
    runtime: _AclHostRuntime,
) -> torch.Tensor:
    """Allocate an exact-size ACL pinned 1D int8 CPU tensor freed when its last view dies."""
    if num_bytes <= 0:
        raise ValueError(f"Exact pinned host buffer must be non-empty, got {num_bytes}")
    addr = runtime.malloc_host(num_bytes)
    finalizer: weakref.finalize | None = None
    try:
        raw_buf = (ctypes.c_int8 * num_bytes).from_address(addr)
        finalizer = weakref.finalize(raw_buf, _free_exact_pinned_ptr, addr, runtime.free_host)
        return torch.frombuffer(raw_buf, dtype=torch.int8)
    except Exception:
        if finalizer is not None:
            finalizer.detach()
        _free_exact_pinned_ptr(addr, runtime.free_host)
        raise


def _allocate_torch_cpu_tensors(
    num_cpu_blocks: int,
    cpu_page_sizes: list[int],
    pin_memory: bool,
) -> list[torch.Tensor]:
    cpu_tensors: list[torch.Tensor] = []
    for cpu_page_size_bytes in cpu_page_sizes:
        start_time = time.monotonic()
        cpu_tensor = torch.zeros(
            (num_cpu_blocks, cpu_page_size_bytes),
            dtype=torch.int8,
            device="cpu",
            pin_memory=pin_memory,
        )
        logger.debug(
            "Allocated pinned CPU tensor %d x %d (%.2f GB): %.3f s",
            num_cpu_blocks,
            cpu_page_size_bytes,
            num_cpu_blocks * cpu_page_size_bytes / 1e9,
            time.monotonic() - start_time,
        )
        cpu_tensors.append(cpu_tensor)
    return cpu_tensors


def _allocate_per_tensor_exact_pinned(
    num_cpu_blocks: int,
    cpu_page_sizes: list[int],
    runtime: _AclHostRuntime,
) -> list[torch.Tensor]:
    """Allocate one exact-size ACL pinned tensor per KV cache entry.

    Isolated in its own frame so any partial allocations are released when the
    helper unwinds before a caller enters a PyTorch fallback path.
    """
    per_tensor_views: list[torch.Tensor] = []
    try:
        for page_size in cpu_page_sizes:
            nbytes = num_cpu_blocks * page_size
            if nbytes == 0:
                per_tensor_views.append(torch.empty((num_cpu_blocks, page_size), dtype=torch.int8, device="cpu"))
            else:
                per_tensor_views.append(_allocate_exact_pinned_buffer(nbytes, runtime).view(num_cpu_blocks, page_size))
        return per_tensor_views
    except Exception:
        per_tensor_views.clear()
        raise


def _allocate_private_cpu_tensors(
    num_cpu_blocks: int,
    cpu_page_sizes: list[int],
    pin_memory: bool,
) -> list[torch.Tensor]:
    """Allocate private single-tier CPU KV buffers without power-of-two pinning bloat.

    torch_npu's CachingHostAllocator rounds each pinned tensor up to the next power
    of two and retains freed blocks. For long-lived KV offload pools, allocate one
    exact-size slab via aclrtMallocHost and slice aligned 2D views that release the
    backing buffer automatically once the last view is dropped.
    """
    if not cpu_page_sizes:
        return []
    if not pin_memory or num_cpu_blocks <= 0 or all(size == 0 for size in cpu_page_sizes):
        return _allocate_torch_cpu_tensors(num_cpu_blocks, cpu_page_sizes, pin_memory=False)

    runtime = _get_acl_host_runtime()
    if runtime is None:
        return _allocate_torch_cpu_tensors(num_cpu_blocks, cpu_page_sizes, pin_memory=pin_memory)

    total_bytes, slices = _plan_exact_slab_layout(num_cpu_blocks, cpu_page_sizes)
    start_time = time.monotonic()
    try:
        slab = _allocate_exact_pinned_buffer(total_bytes, runtime)
        cpu_tensors: list[torch.Tensor] = []
        for page_size, (offset, nbytes) in zip(cpu_page_sizes, slices):
            if nbytes == 0:
                cpu_tensors.append(torch.empty((num_cpu_blocks, page_size), dtype=torch.int8, device="cpu"))
            else:
                cpu_tensors.append(slab[offset : offset + nbytes].view(num_cpu_blocks, page_size))
        logger.info(
            "Allocated exact-size pinned CPU KV slab %.2f GiB for %d tensor(s) in %.3f s",
            total_bytes / (1 << 30),
            len(cpu_tensors),
            time.monotonic() - start_time,
        )
        return cpu_tensors
    except Exception:
        logger.warning(
            "Single-slab aclrtMallocHost(%.2f GiB) failed; retrying per-tensor exact allocation",
            total_bytes / (1 << 30),
            exc_info=True,
        )

    per_tensor_start = time.monotonic()
    try:
        per_tensor_views = _allocate_per_tensor_exact_pinned(num_cpu_blocks, cpu_page_sizes, runtime)
        logger.info(
            "Allocated %d exact-size pinned CPU KV tensors (%.2f GiB total) in %.3f s",
            len(per_tensor_views),
            sum(num_cpu_blocks * page_size for page_size in cpu_page_sizes) / (1 << 30),
            time.monotonic() - per_tensor_start,
        )
        return per_tensor_views
    except Exception:
        logger.warning(
            "Exact-size aclrtMallocHost allocation failed; falling back to PyTorch pinned allocator",
            exc_info=True,
        )

    return _allocate_torch_cpu_tensors(num_cpu_blocks, cpu_page_sizes, pin_memory=pin_memory)


def _unlink_created_region_files(mmap_region: SharedOffloadRegion | None) -> None:
    """Detach creator-owned names on abort/shutdown without unmapping pins."""
    if mmap_region is None:
        return
    if not vllm_version_is("0.36.0"):
        if mmap_region._created_for_peers:
            # Use upstream's inode check without closing a still-pinned mapping.
            try:
                mmap_region._unlink()
            except OSError:
                logger.warning("Failed to unlink shared offload files", exc_info=True)
            else:
                mmap_region._created_for_peers = False
        return
    if not getattr(mmap_region, "_creator", False):
        return
    segments = getattr(mmap_region, "_segments", None)
    paths = [entry[0] for entry in segments] if segments is not None else [mmap_region.mmap_path]
    unlinked = True
    for path in paths:
        try:
            os.unlink(path)
        except FileNotFoundError:
            pass
        except OSError:
            unlinked = False
            logger.warning("Failed to unlink shared offload file %s", path, exc_info=True)
    if unlinked:
        # A later cleanup must not unlink a replacement using the same name.
        mmap_region._creator = False


@dataclass(eq=False)
class _PinnedMmapRegistration:
    """Own the mapping even when its worker never finishes construction."""

    mmap_region: SharedOffloadRegion
    tensors: list[torch.Tensor]

    def unregister(self) -> None:
        if self.tensors:
            # A failed sync/unregister must leave both ownership and the
            # remaining range list intact so a later attempt can retry.
            torch.npu.synchronize()
            while self.tensors:
                torch.ops._C_ascend.unregister_pinned_host_mmap(self.tensors[-1])
                self.tensors.pop()
        with _PINNED_MMAP_REGISTRATIONS_LOCK:
            _PINNED_MMAP_REGISTRATIONS.discard(self)


# A native registration outlives Python worker ownership on failed rollback.
# Keep a process-scoped root until successful unregister, or process exit.
# The lock protects registry membership; ACL calls run outside the lock.
_PINNED_MMAP_REGISTRATIONS: set[_PinnedMmapRegistration] = set()
_PINNED_MMAP_REGISTRATIONS_LOCK = Lock()


@dataclass
class Transfer:
    job_id: int
    stream: torch.npu.Stream
    start_event: torch.npu.Event
    end_event: torch.npu.Event
    num_bytes: int
    batch_src: torch.Tensor
    batch_dst: torch.Tensor
    batch_sizes: torch.Tensor
    failed: bool = False
    use_stream_fence: bool = False

    @property
    def fence(self) -> torch.npu.Stream | torch.npu.Event:
        return self.stream if self.use_stream_fence else self.end_event

    def synchronize(self) -> None:
        if self.use_stream_fence:
            self.stream.synchronize()
            return
        try:
            self.end_event.synchronize()
        except RuntimeError:
            self.drain_after_event_error()

    def drain_after_event_error(self) -> None:
        logger.exception("KV offload completion failed for job %d", self.job_id)
        self.failed = True
        self.use_stream_fence = True
        # If the stream itself cannot be drained, propagate the device error.
        self.stream.synchronize()


def _new_descriptor_buffers(
    num_copy_ops: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    pin_memory = is_pin_memory_available()
    return (
        torch.empty(num_copy_ops, dtype=torch.int64, pin_memory=pin_memory),
        torch.empty(num_copy_ops, dtype=torch.int64, pin_memory=pin_memory),
        torch.empty(num_copy_ops, dtype=torch.int64, pin_memory=pin_memory),
    )


def _get_worker_view_factory(
    mmap_region: SharedOffloadRegion,
) -> Callable[[int], torch.Tensor]:
    create_view = getattr(mmap_region, "create_next_worker_view", None)
    if create_view is None:
        create_view = mmap_region.create_next_view  # type: ignore[attr-defined]
    return create_view


class SingleDirectionNPUOffloadingHandler:
    """Transfer blocks in one direction using an ordered NPU DMA stream."""

    def __init__(
        self,
        npu_tensors: list[torch.Tensor],
        cpu_tensors: list[torch.Tensor],
        blocks_per_chunk: int,
        kv_cache_groups_data_refs: list[list[CanonicalKVCacheRef]],
        npu_to_cpu: bool,
    ) -> None:
        assert len(npu_tensors) == len(cpu_tensors)
        assert npu_tensors

        for npu_tensor, cpu_tensor in zip(npu_tensors, cpu_tensors):
            assert npu_tensor.dtype == torch.int8
            assert npu_tensor.ndim == 2
            assert npu_tensor.device.type == "npu"
            assert cpu_tensor.dtype == torch.int8
            assert cpu_tensor.ndim == 2
            assert cpu_tensor.device.type == "cpu"
            assert cpu_tensor.shape[1] == npu_tensor.shape[1] * blocks_per_chunk

        # Each direction owns its list containers. Clearing one handler during
        # shutdown must not release tensors still used by the other direction.
        self.src_tensors = list(npu_tensors if npu_to_cpu else cpu_tensors)
        self.dst_tensors = list(cpu_tensors if npu_to_cpu else npu_tensors)
        self.npu_to_cpu = npu_to_cpu
        self.kv_cache_groups_data_refs = kv_cache_groups_data_refs
        self.src_blocks_per_chunk = 1 if npu_to_cpu else blocks_per_chunk
        self.dst_blocks_per_chunk = blocks_per_chunk if npu_to_cpu else 1
        self.direction = DIRECTION_D2H if npu_to_cpu else DIRECTION_H2D

        self._transfers_by_id: dict[int, Transfer] = {}
        self._transfers: deque[Transfer] = deque()
        self._stream_pool: list[torch.npu.Stream] = []
        self._event_pool: list[torch.npu.Event] = []
        self._buffer_pool: list[tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = []

    def transfer_async(
        self,
        job_id: int,
        src_spec: LoadStoreSpec,
        dst_spec: LoadStoreSpec,
    ) -> bool:
        device_ptrs = src_spec if self.npu_to_cpu else dst_spec
        cpu_spec = dst_spec if self.npu_to_cpu else src_spec
        batch_src, batch_dst, batch_sizes, num_copy_ops, num_transfer_bytes = self._pointer_descriptors(
            device_ptrs, cpu_spec
        )
        src = batch_src[:num_copy_ops]
        dst = batch_dst[:num_copy_ops]
        sizes = batch_sizes[:num_copy_ops]

        stream = self._stream_pool.pop() if self._stream_pool else torch.npu.Stream()
        start_event = self._event_pool.pop() if self._event_pool else torch.npu.Event(enable_timing=True)
        end_event = self._event_pool.pop() if self._event_pool else torch.npu.Event(enable_timing=True)

        if self.npu_to_cpu:
            # KV writes happen on the model stream. D2H must not observe a
            # partially written block.
            stream.wait_stream(torch.npu.current_stream())
        if self._transfers:
            previous = self._transfers[-1]
            if previous.use_stream_fence:
                stream.wait_stream(previous.stream)
            else:
                stream.wait_event(previous.end_event)

        transfer = Transfer(
            job_id=job_id,
            stream=stream,
            start_event=start_event,
            end_event=end_event,
            num_bytes=num_transfer_bytes,
            batch_src=batch_src,
            batch_dst=batch_dst,
            batch_sizes=batch_sizes,
        )
        self._transfers_by_id[job_id] = transfer
        self._transfers.append(transfer)
        try:
            with torch.npu.stream(stream):
                start_event.record(stream)
                if num_copy_ops > 0:
                    torch.ops._C_ascend.swap_blocks_batch(src, dst, sizes, self.direction)
                end_event.record(stream)
        except RuntimeError:
            logger.exception(
                "KV offload %s submission failed for job %d", "NPU->CPU" if self.npu_to_cpu else "CPU->NPU", job_id
            )
            transfer.failed = True
            # Fence any copies submitted before the batch failed. A later
            # job or a store flush must still wait for those copies.
            try:
                end_event.record(stream)
            except RuntimeError:
                transfer.drain_after_event_error()
        return True

    def _pointer_descriptors(self, device_ptrs: DevicePointers, cpu_spec: LoadStoreSpec):
        """Translate #56076's resolved device addresses into NPU DMA descriptors.

        Keep group/ref/block order, including empty groups and partial chunks.
        CPU chunks retain the original physical stride; copy sizes are unpadded.
        """
        assert isinstance(cpu_spec, BlockIDsLoadStoreSpec)
        cpu_blocks = cpu_spec.block_ids
        num_copy_ops = len(device_ptrs.ptrs)
        batch_src, batch_dst, batch_sizes = (
            self._buffer_pool.pop() if self._buffer_pool else _new_descriptor_buffers(num_copy_ops)
        )
        if batch_src.numel() < num_copy_ops:
            batch_src, batch_dst, batch_sizes = _new_descriptor_buffers(num_copy_ops)
        all_src = batch_src[:num_copy_ops].numpy()
        all_dst = batch_dst[:num_copy_ops].numpy()
        all_sizes = batch_sizes[:num_copy_ops].numpy()
        npu_out, cpu_out = (all_src, all_dst) if self.npu_to_cpu else (all_dst, all_src)
        npu_out[:] = device_ptrs.ptrs
        all_sizes[:] = device_ptrs.sizes
        blocks_per_chunk = self.dst_blocks_per_chunk if self.npu_to_cpu else self.src_blocks_per_chunk
        cpu_offset = 0
        op_offset = 0
        assert len(device_ptrs.group_block_counts) == len(self.kv_cache_groups_data_refs)
        for group_size, n_refs, block_idx, refs in zip(
            device_ptrs.group_block_counts,
            device_ptrs.group_data_ref_counts,
            device_ptrs.block_indices,
            self.kv_cache_groups_data_refs,
        ):
            assert n_refs == len(refs)
            if group_size == 0:
                continue
            skip = block_idx % blocks_per_chunk
            num_chunks = cdiv(group_size + skip, blocks_per_chunk)
            group_blocks = cpu_blocks[cpu_offset : cpu_offset + num_chunks]
            assert len(group_blocks) == num_chunks
            for ref in refs:
                end = op_offset + group_size
                tensor = (self.dst_tensors if self.npu_to_cpu else self.src_tensors)[ref.tensor_idx]
                # The NPU handler builds DMA descriptors from local CPU blocks;
                # upstream folded compute_sub_block_ptrs into CopyPlanner, so inline
                # the same sub-block pointer expansion here.
                rows = TensorRows.of(tensor)
                num_sub_blocks = end - op_offset
                assert skip < blocks_per_chunk
                group_blocks_np = np.asarray(group_blocks, dtype=np.uint64)
                if blocks_per_chunk == 1:
                    cpu_out[op_offset:end] = rows.base + group_blocks_np[:num_sub_blocks] * rows.stride
                else:
                    assert rows.size % blocks_per_chunk == 0
                    block_page_size = rows.size // blocks_per_chunk
                    sub_offsets = np.arange(blocks_per_chunk, dtype=np.uint64) * block_page_size
                    all_ptrs = (rows.base + group_blocks_np[:, np.newaxis] * rows.stride) + sub_offsets[np.newaxis, :]
                    flat = all_ptrs.ravel()
                    cpu_out[op_offset:end] = flat[skip : skip + num_sub_blocks]
                op_offset = end
            cpu_offset += num_chunks
        assert cpu_offset == len(cpu_blocks)
        assert op_offset == num_copy_ops
        return batch_src, batch_dst, batch_sizes, num_copy_ops, int(device_ptrs.sizes.sum())

    def get_finished(self) -> list[TransferResult]:
        results: list[TransferResult] = []
        while self._transfers:
            transfer = self._transfers[0]
            transfer_time = None
            try:
                if not transfer.fence.query():
                    break
                if not transfer.failed:
                    transfer_time = transfer.start_event.elapsed_time(transfer.end_event) * 1e-3
            except RuntimeError:
                transfer.drain_after_event_error()
            self._transfers.popleft()
            del self._transfers_by_id[transfer.job_id]
            # The fence or stream drain has finished all DMA reads of these descriptors.
            self._buffer_pool.append((transfer.batch_src, transfer.batch_dst, transfer.batch_sizes))
            if transfer.failed:
                results.append(TransferResult(job_id=transfer.job_id, success=False))
                continue
            results.append(
                TransferResult(
                    job_id=transfer.job_id,
                    success=True,
                    transfer_size=transfer.num_bytes,
                    transfer_time=transfer_time,
                )
            )
            self._stream_pool.append(transfer.stream)
            self._event_pool.extend((transfer.end_event, transfer.start_event))
        return results

    def wait(self, job_ids: set[int]) -> None:
        for job_id in job_ids:
            transfer = self._transfers_by_id.get(job_id)
            if transfer is None:
                continue
            transfer.synchronize()
            # Only step-synchronous loads are waited on before model execution.
            if transfer.failed and not self.npu_to_cpu:
                raise RuntimeError(f"KV offload sync load job {job_id} failed")

    def make_compute_wait(self, job_ids: set[int]) -> None:
        # Transfers in one direction are chained, including stream fences
        # used when recording a completion event failed.
        for transfer in reversed(self._transfers):
            if transfer.job_id in job_ids:
                compute = torch.npu.current_stream()
                if transfer.use_stream_fence:
                    compute.wait_stream(transfer.stream)
                else:
                    compute.wait_event(transfer.end_event)
                return

    def shutdown(self) -> None:
        while self._transfers:
            self._transfers[0].synchronize()
            self._transfers.popleft()
        self._transfers_by_id.clear()
        self._stream_pool.clear()
        self._event_pool.clear()
        self._buffer_pool.clear()
        self.src_tensors = []
        self.dst_tensors = []


class NPUOffloadingWorker(OffloadingWorker):
    """Native CPU offloading worker backed by Ascend batched DMA."""

    def __init__(
        self,
        kv_caches: CanonicalKVCaches,
        blocks_per_chunk: int,
        num_cpu_blocks: int,
        mmap_region: SharedOffloadRegion | None = None,
        pin_shared_mmap: bool = False,
        worker_slot_only: bool = False,
    ) -> None:
        self._mmap_region = mmap_region
        self._mmap_pinned = False
        self._pinned_tensors: list[torch.Tensor] = []
        self._pinned_registration: _PinnedMmapRegistration | None = None
        pin_memory = is_pin_memory_available()
        logger.info("Allocating %d CPU tensors...", len(kv_caches.tensors))

        npu_tensors: list[torch.Tensor] = []
        cpu_page_sizes: list[int] = []
        cpu_tensors: list[torch.Tensor] = []
        try:
            for kv_cache_tensor in kv_caches.tensors:
                npu_page_size_bytes = kv_cache_tensor.page_size_bytes
                npu_tensor = kv_cache_tensor.tensor
                if npu_tensor.dtype != torch.int8 or npu_tensor.ndim != 2:
                    raise ValueError(
                        "Canonical NPU KV cache tensors must be two-dimensional "
                        f"int8 views, got shape={tuple(npu_tensor.shape)}, "
                        f"dtype={npu_tensor.dtype}"
                    )
                if npu_tensor.shape[1] != npu_page_size_bytes:
                    raise ValueError(
                        "Canonical NPU KV cache page size mismatch: "
                        f"shape[1]={npu_tensor.shape[1]}, "
                        f"page_size_bytes={npu_page_size_bytes}"
                    )
                npu_tensors.append(npu_tensor)
                cpu_page_sizes.append(npu_page_size_bytes * blocks_per_chunk)

            if mmap_region is not None:
                create_worker_view = _get_worker_view_factory(mmap_region)
                cpu_tensors = [create_worker_view(page_size) for page_size in cpu_page_sizes]
            else:
                cpu_tensors = _allocate_private_cpu_tensors(
                    num_cpu_blocks=num_cpu_blocks,
                    cpu_page_sizes=cpu_page_sizes,
                    pin_memory=pin_memory,
                )

            self._pin_shared_region(pin_shared_mmap, worker_slot_only)
            if mmap_region is None and pin_memory and cpu_tensors:
                # Both exact-size ACL slabs and PyTorch's pinned allocator
                # register host memory; a later process-wide migratepages
                # must skip it as well.
                register_pinned_host_memory()

            self._store_handler = SingleDirectionNPUOffloadingHandler(
                npu_tensors=npu_tensors,
                cpu_tensors=cpu_tensors,
                blocks_per_chunk=blocks_per_chunk,
                kv_cache_groups_data_refs=kv_caches.group_data_refs,
                npu_to_cpu=True,
            )
            self._load_handler = SingleDirectionNPUOffloadingHandler(
                npu_tensors=npu_tensors,
                cpu_tensors=cpu_tensors,
                blocks_per_chunk=blocks_per_chunk,
                kv_cache_groups_data_refs=kv_caches.group_data_refs,
                npu_to_cpu=False,
            )
            # Own stream queue so step-synchronous expedited loads do not
            # serialize behind regular asynchronous loads.
            self._expedited_load_handler = SingleDirectionNPUOffloadingHandler(
                npu_tensors=npu_tensors,
                cpu_tensors=cpu_tensors,
                blocks_per_chunk=blocks_per_chunk,
                kv_cache_groups_data_refs=kv_caches.group_data_refs,
                npu_to_cpu=False,
            )
        except Exception:
            # Initialization has aborted, so no scheduler should attach later.
            # Unlink separately: failed handler/unpin cleanup must not leak
            # named shm files, while native registrations still need the mmap.
            _unlink_created_region_files(mmap_region)
            # Construction failed before worker ownership became visible to
            # the connector. Drop any handler-owned tensor views before
            # closing the mapping, otherwise mmap.close() can fail with an
            # exported-buffer error and leave a stale shm file behind.
            for handler_name in ("_store_handler", "_load_handler", "_expedited_load_handler"):
                handler = getattr(self, handler_name, None)
                if handler is not None:
                    handler.shutdown()
            # Failed sync/unregister must skip mmap cleanup: native registrations
            # still need the mapping, retained by the process-scoped owner.
            self._unpin_shared_region()
            if mmap_region is not None:
                mmap_region.cleanup()
                self._mmap_region = None
            raise

    def _pin_shared_region(self, pin_shared_mmap: bool, worker_slot_only: bool) -> None:
        if self._mmap_region is None or not pin_shared_mmap:
            return
        try:
            supported = torch.ops._C_ascend.supports_eccpu_offload()
        except Exception:
            logger.warning(
                "KV offload shared mmap pinning is unavailable; using pageable mmap",
                exc_info=True,
            )
            return
        if not supported:
            logger.warning(
                "KV offload shared mmap pinning requires aclrtMemcpyBatchAsync "
                "and aclrtHostRegisterV2; using pageable mmap"
            )
            return

        slot_ranges = getattr(self._mmap_region, "iter_worker_slot_ranges", None)
        use_worker_slots = bool(worker_slot_only and self._mmap_region.rank is not None and slot_ranges is not None)
        if use_worker_slots and slot_ranges is not None:
            try:
                tensors = [self._mmap_region.base_tensor[offset : offset + length] for offset, length in slot_ranges()]
            except Exception:
                logger.warning(
                    "Failed to build worker slot ranges; pinning the whole region",
                    exc_info=True,
                )
                use_worker_slots = False
                tensors = [self._mmap_region.base_tensor]
        else:
            tensors = [self._mmap_region.base_tensor]

        if self._pinned_registration is None:
            registration = _PinnedMmapRegistration(self._mmap_region, self._pinned_tensors)
            with _PINNED_MMAP_REGISTRATIONS_LOCK:
                _PINNED_MMAP_REGISTRATIONS.add(registration)
            self._pinned_registration = registration

        try:
            for tensor in tensors:
                torch.ops._C_ascend.register_pinned_host_mmap(tensor)
                # Retain each registered view until unregister succeeds.
                self._pinned_tensors.append(tensor)
                self._mmap_pinned = True
        except Exception:
            logger.warning(
                "Failed to pin shared offload mmap; rolling back registrations",
                exc_info=True,
            )
            self._unpin_shared_region()
            return

        # The shared mmap is pinned now: a later process-wide migratepages must
        # leave it alone (see cpu_binding.bind_memory).
        register_pinned_host_memory()
        pinned_bytes = sum(tensor.numel() * tensor.element_size() for tensor in self._pinned_tensors)
        logger.info(
            "Pinned shared offload mmap %s %.2f GB in %d range(s)",
            "worker slots" if use_worker_slots else "whole region",
            pinned_bytes / 1e9,
            len(self._pinned_tensors),
        )

    def _unpin_shared_region(self) -> None:
        if self._pinned_registration is None:
            return
        self._pinned_registration.unregister()
        self._pinned_registration = None
        self._mmap_pinned = False
        logger.info("Unpinned shared offload mmap")

    def submit_store(
        self,
        job_id: int,
        device_ptrs: DevicePointers | GPULoadStoreSpec,
        dst_spec: LoadStoreSpec,
    ) -> bool:
        return self._store_handler.transfer_async(job_id, device_ptrs, dst_spec)

    def submit_load(
        self,
        job_id: int,
        src_spec: LoadStoreSpec,
        device_ptrs: DevicePointers | GPULoadStoreSpec,
        expedited: bool = False,
    ) -> bool:
        handler = self._expedited_load_handler if expedited else self._load_handler
        return handler.transfer_async(job_id, src_spec, device_ptrs)

    def get_finished(self) -> list[TransferResult]:
        results = self._store_handler.get_finished() + self._load_handler.get_finished()
        expedited_handler = getattr(self, "_expedited_load_handler", None)
        if expedited_handler is not None:
            results += expedited_handler.get_finished()
        return results

    def wait(self, job_ids: set[int]) -> None:
        self._store_handler.wait(job_ids)
        self._load_handler.wait(job_ids)
        expedited_handler = getattr(self, "_expedited_load_handler", None)
        if expedited_handler is not None:
            expedited_handler.wait(job_ids)

    def make_compute_wait(self, job_ids: set[int]) -> None:
        self._store_handler.make_compute_wait(job_ids)
        self._load_handler.make_compute_wait(job_ids)
        expedited_handler = getattr(self, "_expedited_load_handler", None)
        if expedited_handler is not None:
            expedited_handler.make_compute_wait(job_ids)

    def shutdown(self) -> None:
        # No new scheduler/worker attachment is needed during shutdown.
        # Existing mappings remain valid even if releasing a pin fails below.
        _unlink_created_region_files(self._mmap_region)
        first_error: Exception | None = None
        try:
            for handler_name in ("_store_handler", "_load_handler", "_expedited_load_handler"):
                handler = getattr(self, handler_name, None)
                if handler is None:
                    continue
                try:
                    handler.shutdown()
                except Exception as exc:
                    if first_error is None:
                        first_error = exc
        finally:
            # Failed sync/unregister intentionally skips cleanup below.
            # The registration owner keeps the mmap alive for retry or exit.
            self._unpin_shared_region()
            # Drop all mmap-backed tensor views before closing the mapping.
            if self._mmap_region is not None:
                self._mmap_region.cleanup()
                self._mmap_region = None
        if first_error is not None:
            raise first_error
