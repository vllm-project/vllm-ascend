# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Ascend worker ownership, selected by the external connector factory."""

from __future__ import annotations

from collections import deque
from concurrent.futures import Future, ThreadPoolExecutor
from copy import copy

import numpy as np
import torch
from vllm.distributed.kv_transfer.kv_connector.v1.hisparse import worker as _core

from vllm_ascend.hisparse.backend import initialize_worker_dma
from vllm_ascend.hisparse.host_pool import AscendHiSparseOffloadManager, uses_memfabric_pd


class _RestoreEvent:
    """Poll the background submission and its device event without blocking."""

    def __init__(self, submission: Future):
        self.submission = submission

    def query(self) -> bool:
        return self.submission.done() and self.submission.result().query()


class AscendHiSparseConnectorWorker(_core.HiSparseConnectorWorker):
    async_restore = False
    _restore_executor = None

    _promote_imports = False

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
    ):
        pool = cache_handles[0].runtime.host_pool
        manager = None
        if shared_host_region is not None or uses_memfabric_pd(pool.vllm_config.kv_transfer_config):
            manager = AscendHiSparseOffloadManager.from_host_pool(pool)
            is_host_writer = manager.is_host_writer
        super().initialize(
            cache_handles,
            cache_layer_names,
            max_num_reqs,
            host_num_blocks,
            device,
            pinned_host_pools,
            shared_host_region=None,
            is_host_writer=is_host_writer,
        )
        self.cache_layer_names = tuple(cache_layer_names)
        self.shared_host_region = manager.shared_region if manager is not None else None
        self._host_write_sync = (
            torch.zeros(1, dtype=torch.int32, device=device) if self.shared_host_region is not None else None
        )

    def _init_dma(self):
        super()._init_dma()
        initialize_worker_dma(self)

    def _restore_pages(self, transfers):
        if transfers and self.async_restore:
            if self._restore_executor is None:
                self._restore_events: deque[tuple[_RestoreEvent, tuple[int, ...]]] = deque()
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
            ids = tuple(t.transfer_id for t in transfers)
            self._restore_events.append((_RestoreEvent(future), ids))
            self._enqueued_transfer_ids.extend(ids)
            return
        self._copy_pages(transfers)

    def take_transfer_updates(self) -> tuple[list[int], list[int]]:
        enqueued, completed = super().take_transfer_updates()
        # Each stream is ordered independently. A pending H2D must not pin a completed spill.
        if self._restore_executor is not None:
            while self._restore_events and self._restore_events[0][0].query():
                _, ids = self._restore_events.popleft()
                completed.extend(ids)
        return enqueued, completed

    def _submit_restore(self, transfers, ready):
        torch.npu.set_device(self._restore_stream.device)
        with torch.npu.stream(self._restore_stream):
            self._restore_stream.wait_event(ready)
            self._release_completed_dma_descriptors()
            self._copy_pages(transfers)
            event, _ = self._pending_transfer_events.popleft()
            self._enqueued_transfer_ids.clear()
            return event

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
            if self._promote_imports:
                self._restore_import_batch(transfers)
            else:
                super()._restore_pages(transfers)

    # Adapted from vllm-project/vllm#65888 (Apache-2.0), HiSparseConnectorWorker._restore_pages.
    def _restore_import_batch(self, transfers) -> None:
        """Copy host pages into resident pages on every rank before its forward.

        Covers imported tails and promoted imports. One batched H2D call per
        step, instead of one copy per page and layer, keeps a long promoted
        import from flooding the stream with launches.
        """
        if not transfers:
            return
        num_layers = len(self.cache_handles)
        descriptor_count = len(transfers) * num_layers
        descriptors = self._acquire_dma_descriptors(descriptor_count)
        host_rows = np.fromiter(
            (transfer.host_block_id * self.kernel_block_size for transfer in transfers),
            dtype=np.int64,
            count=len(transfers),
        )
        resident_blocks_by_transfer = np.asarray(
            [transfer.resident_block_ids for transfer in transfers], dtype=np.int64
        )
        for layer_index, cache in enumerate(self.cache_handles):
            resident_blocks = resident_blocks_by_transfer[:, cache.runtime.resident_source_index]
            source = self.host_caches[layer_index]
            destination = self.resident_caches[layer_index]
            if np.any(resident_blocks < 0) or np.any(resident_blocks >= destination.shape[0]):
                raise RuntimeError("HiSparse restore destination is out of range.")
            if np.any(host_rows < 0) or np.any(host_rows + self.kernel_block_size > source.shape[0]):
                raise RuntimeError("HiSparse restore source is out of range.")
            row_bytes = destination.shape[-1] * destination.element_size()
            descriptor_slice = slice(layer_index, descriptor_count, num_layers)
            descriptors.src_np[descriptor_slice] = source.data_ptr() + host_rows * row_bytes
            descriptors.dst_np[descriptor_slice] = (
                destination.data_ptr() + resident_blocks * destination.stride(0) * destination.element_size()
            )
            descriptors.sizes_np[descriptor_slice] = self.kernel_block_size * row_bytes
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

    def invalidate_blocks(self, block_ids, request_state_indices):
        owner = getattr(self, "_ascend_recycled_invalidator", None)
        if owner is None or not owner.try_call(self, block_ids, request_state_indices):
            return super().invalidate_blocks(block_ids, request_state_indices)

    def _finish_previous_step(self) -> None:
        super()._finish_previous_step()
        if self.shared_host_region is not None:
            # All ranks must observe TP0's completed local Host writes before reading Source.
            torch.accelerator.current_stream().wait_event(self.host_write_event)
            _core.get_tp_group().broadcast(self._host_write_sync, src=0)
