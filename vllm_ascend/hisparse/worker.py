# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project
"""Ascend worker ownership, selected by the external connector factory."""

from __future__ import annotations

from collections import deque
from concurrent.futures import Future, ThreadPoolExecutor
from copy import copy
from dataclasses import replace

import torch
from vllm.distributed.kv_transfer.kv_connector.v1.hisparse import worker as _core
from vllm.utils.torch_utils import async_tensor_h2d

from vllm_ascend.hisparse.backend import initialize_worker_dma
from vllm_ascend.hisparse.host_pool import AscendHiSparseOffloadManager, uses_memfabric_pd


def _update_residency(residency, updates, request_ids, request_state_indices):
    """Use scatter_ to avoid a crash in aclnnIndexPutImplGetWorkspaceSize on multi-page updates."""
    # TODO: Return to Core's indexed update once multi-page residency writes pass on NPU.
    groups, _, pages_per_row = residency.shape
    batch_rows = {req_id: i for i, req_id in enumerate(request_ids)}
    rows, pages = [], []
    blocks = [[] for _ in range(groups)]
    for req_id, update in updates.items():
        rows.extend([batch_rows[req_id]] * len(update.pages))
        pages.extend(update.pages)
        for target, source in zip(blocks, update.block_ids, strict=True):
            if len(source) != len(update.pages):
                raise ValueError("HiSparse residency needs one block per updated page")
            target.extend(source)
    if not pages:
        return
    if min(pages) < 0 or max(pages) >= pages_per_row:
        raise ValueError("HiSparse residency page is outside the request row")
    # One H2D copy. Keep the request-slot mapping on the device and update
    # every resident group in-place, including zero IDs for host-only pages.
    data = async_tensor_h2d([rows, pages, *blocks], device=residency.device, dtype=torch.int32)
    states = request_state_indices.index_select(0, data[0].long())
    columns = states.long() * pages_per_row + data[1]
    residency.view(groups, -1).scatter_(1, columns.expand(groups, -1).contiguous(), data[2:])


class AscendHiSparseConnectorWorker(_core.HiSparseConnectorWorker):
    async_restore = False
    _restore_executor = None

    def start_step(self, metadata, request_state_indices, request_ids=None, num_tokens=0):
        updates = metadata.residency_updates
        if updates:
            # Core still owns DMA, fences and request registration. Only
            # replace its final index_put_ on the residency table.
            metadata = replace(metadata, residency_updates={})
        super().start_step(metadata, request_state_indices, request_ids, num_tokens)
        if updates:
            assert self.residency is not None and request_state_indices is not None and request_ids is not None
            _update_residency(self.residency, updates, request_ids, request_state_indices)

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
            super()._restore_pages(transfers)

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
