# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project
"""Ascend worker ownership, selected by the external connector factory."""

from __future__ import annotations

from collections import deque
from concurrent.futures import Future, ThreadPoolExecutor
from copy import copy
from functools import partial

import numpy as np
import torch
from vllm.distributed.kv_transfer.kv_connector.v1.hisparse import worker as _core

from vllm_ascend.hisparse.backend import initialize_worker_dma
from vllm_ascend.hisparse.host_pool import AscendHiSparseOffloadManager, uses_memfabric_pd
from vllm_ascend.utils import vllm_version_is


def _device_caches(worker):
    return worker.resident_caches if vllm_version_is("0.35.0") else worker.device_caches


def _runtime_source_index(runtime) -> int:
    return runtime.resident_source_index if vllm_version_is("0.35.0") else runtime.device_group_index


def _transfer_device_block_ids(transfer):
    return transfer.resident_block_ids if hasattr(transfer, "resident_block_ids") else transfer.device_block_ids


def compressed_row_mirror_spans(
    source_starts: np.ndarray,
    destination_starts: np.ndarray,
    counts: np.ndarray,
    *,
    logical_block_size: int,
    storage_block_size: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Map logical token spans to completed compressed rows, excluding partial groups."""
    if logical_block_size % storage_block_size:
        raise ValueError("HiSparse physical rows must divide the logical block.")
    ratio = logical_block_size // storage_block_size
    if np.any(source_starts % ratio != destination_starts % ratio):
        raise ValueError("HiSparse mirror spans have mismatched compression offsets.")
    physical_counts = (destination_starts + counts) // ratio - destination_starts // ratio
    valid = physical_counts > 0
    physical_sources = source_starts[valid] // ratio
    blocks = physical_sources // storage_block_size
    offsets = physical_sources % storage_block_size
    return (blocks, offsets, destination_starts[valid] // ratio, physical_counts[valid])


def _ascend_storage_block_size(cache, default: int) -> int:
    storage = getattr(cache.runtime, "_ascend_storage_block_size", None)
    if storage is not None:
        return storage
    return cache.view.block_size if getattr(cache, "view", None) is not None else default


def _invalidate_written_storage_rows(invalidate, ratios, leaders, logical_slots, req_id_per_token):
    """Invalidate only the physical Host rows written by each source."""
    groups = {}
    for runtime in leaders:
        groups.setdefault(ratios.get(id(runtime), 1), []).append(runtime)
    for ratio, runtimes in groups.items():
        slots = logical_slots
        if ratio != 1:
            # The last token of a compression group completes its stored row.
            written = (slots >= 0) & (slots.remainder(ratio) == ratio - 1)
            slots = torch.where(written, slots // ratio, -1)
        invalidate(runtimes, slots, req_id_per_token)


class AscendHiSparseConnectorWorker(_core.HiSparseConnectorWorker):
    async_restore = False
    _restore_executor = None

    def initialize(
        self,
        cache_handles,
        cache_layer_names,
        max_num_reqs,
        host_num_blocks,
        device,
        pinned_host_pools,
        *,
        shared_host_region=None,
        is_host_writer=True,
        host_leader_rank=0,
    ):
        pool = cache_handles[0].runtime.host_pool
        manager = None
        if shared_host_region is not None or uses_memfabric_pd(pool.vllm_config.kv_transfer_config):
            manager = AscendHiSparseOffloadManager.from_host_pool(pool)
            is_host_writer = manager.is_host_writer
        host_leader_kwargs = {"host_leader_rank": host_leader_rank}
        super().initialize(
            cache_handles,
            cache_layer_names,
            max_num_reqs,
            host_num_blocks,
            device,
            pinned_host_pools,
            shared_host_region=None,
            is_host_writer=is_host_writer,
            **host_leader_kwargs,
        )
        ratios = {}
        for cache in cache_handles:
            runtime = cache.runtime
            storage_rows = getattr(runtime, "_ascend_storage_block_size", None)
            logical_rows = getattr(runtime, "_ascend_logical_block_size", None)
            if storage_rows and logical_rows and storage_rows != logical_rows:
                ratios[id(runtime)] = logical_rows // storage_rows
        if ratios:
            self._invalidate_written_slots = partial(
                _invalidate_written_storage_rows, self._invalidate_written_slots, ratios
            )
        self.cache_layer_names = tuple(cache_layer_names)
        self.shared_host_region = manager.shared_region if manager is not None else None
        self._host_write_sync = (
            torch.zeros(1, dtype=torch.int32, device=device) if self.shared_host_region is not None else None
        )

    def _uses_ascend_compressed_dma(self) -> bool:
        return any(
            getattr(cache.runtime, "_ascend_storage_block_size", None) is not None
            for cache in getattr(self, "cache_handles", ())
        )

    def _init_dma(self):
        if not self._uses_ascend_compressed_dma():
            super()._init_dma()
            initialize_worker_dma(self)
            return
        if any(c.view is None or c.slot_mapping is None for c in self.cache_handles):
            raise RuntimeError("HiSparse compressed DMA requires bound cache views and slot mappings.")
        self.host_caches = tuple(c.runtime.host_cache for c in self.cache_handles)
        device_caches = tuple(c.view.cache for c in self.cache_handles)
        if vllm_version_is("0.35.0"):
            self.resident_caches = device_caches
        else:
            self.device_caches = device_caches
        for cache, resident, host in zip(self.cache_handles, device_caches, self.host_caches, strict=True):
            page_rows = _ascend_storage_block_size(cache, self.kernel_block_size)
            row_bytes = resident.shape[-1] * resident.element_size()
            if (
                resident.ndim != 3
                or resident.shape[1] != page_rows
                or resident.stride(1) * resident.element_size() != row_bytes
            ):
                raise RuntimeError("HiSparse DMA requires contiguous resident rows.")
            if host.ndim != 2 or not host.is_contiguous() or host.shape[1] * host.element_size() != row_bytes:
                raise RuntimeError("HiSparse DMA requires contiguous host rows.")
        initialize_worker_dma(self)

    def _enqueue_row_dma(self, layer_indices, ready_event=None) -> None:
        if not self._uses_ascend_compressed_dma():
            return super()._enqueue_row_dma(layer_indices, ready_event=ready_event)
        if not layer_indices or not self._row_mirror_num_rows or not self.is_host_writer:
            return
        destination_starts = self._row_mirror_destination_starts
        row_counts = self._row_mirror_counts
        spans: list[tuple[np.ndarray, np.ndarray, np.ndarray]] = []
        device_caches = _device_caches(self)
        for layer_index in layer_indices:
            cache = self.cache_handles[layer_index]
            source_index = _runtime_source_index(cache.runtime)
            if source_index >= self._row_mirror_source_starts.shape[1]:
                raise RuntimeError("HiSparse row DMA source index is out of range.")
            source_rows = self._row_mirror_source_starts[:, source_index]
            source = device_caches[layer_index]
            destination = self.host_caches[layer_index]
            storage_rows = _ascend_storage_block_size(cache, self.kernel_block_size)
            logical_rows = getattr(cache.runtime, "_ascend_logical_block_size", None) or storage_rows
            if storage_rows == logical_rows:
                blocks, offsets = source_rows // storage_rows, source_rows % storage_rows
                dst_rows, counts = destination_starts, row_counts
            else:
                blocks, offsets, dst_rows, counts = compressed_row_mirror_spans(
                    source_rows,
                    destination_starts,
                    row_counts,
                    logical_block_size=logical_rows,
                    storage_block_size=storage_rows,
                )
            if not len(counts):
                continue
            if (
                np.any(blocks < 0)
                or np.any(blocks >= source.shape[0])
                or np.any(offsets + counts > storage_rows)
                or np.any(dst_rows < 0)
                or np.any(dst_rows + counts > destination.shape[0])
            ):
                raise RuntimeError("HiSparse compressed row DMA is out of range.")
            row_bytes = source.shape[-1] * source.element_size()
            spans.append(
                (
                    source.data_ptr() + blocks * source.stride(0) * source.element_size() + offsets * row_bytes,
                    destination.data_ptr() + dst_rows * row_bytes,
                    counts * row_bytes,
                )
            )
        descriptor_count = sum(len(span[0]) for span in spans)
        if not descriptor_count:
            return
        descriptors = self._acquire_dma_descriptors(descriptor_count)
        cursor = 0
        for src, dst, sizes in spans:
            end = cursor + len(src)
            descriptors.src_np[cursor:end] = src
            descriptors.dst_np[cursor:end] = dst
            descriptors.sizes_np[cursor:end] = sizes
            cursor = end
        self._submit_dma_descriptors(descriptors, descriptor_count, ready_event=ready_event)

    def _build_page_dma_descriptors(self, transfers, *, restore: bool):
        num_layers = len(self.cache_handles)
        descriptor_count = len(transfers) * num_layers
        descriptors = self._acquire_dma_descriptors(descriptor_count)
        host_blocks = np.fromiter((t.host_block_id for t in transfers), dtype=np.int64, count=len(transfers))
        resident_blocks_by_transfer = np.asarray([_transfer_device_block_ids(t) for t in transfers], dtype=np.int64)
        if resident_blocks_by_transfer.ndim != 2:
            raise RuntimeError("HiSparse page DMA source mappings must be rectangular.")
        device_caches = _device_caches(self)
        for layer_index, cache in enumerate(self.cache_handles):
            page_rows = _ascend_storage_block_size(cache, self.kernel_block_size)
            host_rows = host_blocks * page_rows
            source_index = _runtime_source_index(cache.runtime)
            if source_index >= resident_blocks_by_transfer.shape[1]:
                raise RuntimeError("HiSparse page DMA source index is out of range.")
            resident_blocks = resident_blocks_by_transfer[:, source_index]
            resident, host = device_caches[layer_index], self.host_caches[layer_index]
            if np.any(resident_blocks < 0) or np.any(resident_blocks >= resident.shape[0]):
                raise RuntimeError("HiSparse page DMA resident block is out of range.")
            if np.any(host_rows < 0) or np.any(host_rows + page_rows > host.shape[0]):
                raise RuntimeError("HiSparse page DMA host row is out of range.")
            row_bytes = resident.shape[-1] * resident.element_size()
            resident_ptrs = resident.data_ptr() + resident_blocks * resident.stride(0) * resident.element_size()
            host_ptrs = host.data_ptr() + host_rows * row_bytes
            s = slice(layer_index, descriptor_count, num_layers)
            descriptors.src_np[s], descriptors.dst_np[s] = (
                (host_ptrs, resident_ptrs) if restore else (resident_ptrs, host_ptrs)
            )
            descriptors.sizes_np[s] = page_rows * row_bytes
        return descriptors, descriptor_count

    def _enqueue_transfers(self, transfers) -> None:
        if not self._uses_ascend_compressed_dma():
            return super()._enqueue_transfers(transfers)
        if not transfers or not self.is_host_writer:
            return
        descriptors, descriptor_count = self._build_page_dma_descriptors(transfers, restore=False)
        self._submit_dma_descriptors(
            descriptors, descriptor_count, transfer_ids=tuple(t.transfer_id for t in transfers)
        )

    def _restore_pages(self, transfers):
        if transfers and self.async_restore:
            if self._restore_executor is None:
                self._restore_futures: deque[Future[tuple[torch.Event, tuple[int, ...]]]] = deque()
                self._restore_stream = torch.npu.Stream()
                # Only the descriptor/event queues are mutable during Core's
                # restore. Keep them private to the submitter, sharing KV storage.
                self._restore_worker = copy(self)
                self._restore_worker._dma_free_descriptors = []
                self._restore_worker._pending_dma_descriptors = deque()
                self._restore_worker._pending_transfer_events = deque()
                self._restore_worker._enqueued_transfer_ids = []
                self._restore_executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="HiSparseRestore")
            ready = torch.npu.Event()
            ready.record()
            future = self._restore_executor.submit(self._restore_worker._submit_restore, transfers, ready)
            self._restore_futures.append(future)
            self._enqueued_transfer_ids.extend(t.transfer_id for t in transfers)
            return
        self._copy_pages(transfers)

    def take_transfer_updates(self) -> tuple[list[int], list[int]]:
        enqueued, completed = super().take_transfer_updates()
        # Each stream is ordered independently. A pending H2D must not pin a completed spill.
        if self._restore_executor is not None:
            while self._restore_futures and self._restore_futures[0].done():
                event, ids = self._restore_futures[0].result()
                if not event.query():
                    break
                self._restore_futures.popleft()
                completed.extend(ids)
        return enqueued, completed

    def _submit_restore(self, transfers, ready):
        torch.npu.set_device(self._restore_stream.device)
        with torch.npu.stream(self._restore_stream):
            self._restore_stream.wait_event(ready)
            self._release_completed_dma_descriptors()
            self._copy_pages(transfers)
            self._enqueued_transfer_ids.clear()
            return self._pending_transfer_events.popleft()

    def shutdown(self) -> None:
        if self._restore_executor is not None:
            self._restore_executor.shutdown()
            self._restore_stream.synchronize()
            del self._restore_worker
            self._restore_executor = None
        super().shutdown()

    def _copy_pages(self, transfers):
        mapping = None
        if self.shared_host_region is not None and not self.is_host_writer:
            mapping = self.shared_host_region.base_tensor._hisparse_registration
        with self.backend.host_to_device_dma(mapping):
            if not self._uses_ascend_compressed_dma():
                super()._restore_pages(transfers)
                return
            if not transfers:
                return
            descriptors, descriptor_count = self._build_page_dma_descriptors(transfers, restore=True)
            stream = torch.accelerator.current_stream()
            self.backend.swap_blocks_batch(
                descriptors.src[:descriptor_count],
                descriptors.dst[:descriptor_count],
                descriptors.sizes[:descriptor_count],
            )
            completion_event = torch.Event()
            completion_event.record(stream)
            self._pending_dma_descriptors.append((completion_event, descriptors))
            self._record_transfer_completion(transfers, stream=stream)

    def _invalidate_compressed_blocks(self, block_ids, request_state_indices) -> bool:
        """Invalidate leader runtimes grouped by their per-layer storage_block_size."""
        by_stride: dict[int, list] = {}
        for _, cache in getattr(self, "_group_leaders", ()):
            by_stride.setdefault(_ascend_storage_block_size(cache, self.kernel_block_size), []).append(cache.runtime)
        if not (len(by_stride) > 1 or (by_stride and next(iter(by_stride)) != self.kernel_block_size)):
            return False
        if not block_ids:
            return True
        device = self.request_state_indices.device
        blocks = (
            torch.tensor(block_ids, dtype=torch.int32, device=device)
            if device.type == "cpu"
            else torch.tensor(block_ids, dtype=torch.int64, pin_memory=True).to(
                device, dtype=torch.int32, non_blocking=True
            )
        )
        state_indices = request_state_indices.to(device=device, dtype=torch.long)
        for stride, runtimes in by_stride.items():
            offsets = torch.arange(stride, dtype=torch.int32, device=device)
            sorted_slots = torch.sort((blocks[:, None] * stride + offsets).flatten()).values
            for runtime in runtimes:
                runtime.invalidate_sorted_slots(sorted_slots, state_indices)
        return True

    def invalidate_blocks(self, block_ids, request_state_indices):
        if self._uses_ascend_compressed_dma() and self._invalidate_compressed_blocks(block_ids, request_state_indices):
            return
        owner = getattr(self, "_ascend_recycled_invalidator", None)
        if owner is None or not owner.try_call(self, block_ids, request_state_indices):
            return super().invalidate_blocks(block_ids, request_state_indices)

    def _finish_previous_step(self) -> None:
        super()._finish_previous_step()
        if self.shared_host_region is not None:
            # All ranks must observe TP0's completed local Host writes before reading Source.
            torch.accelerator.current_stream().wait_event(self.host_write_event)
            _core.get_tp_group().broadcast(self._host_write_sync, src=0)
