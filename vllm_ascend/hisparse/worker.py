# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project
"""Ascend worker ownership, selected by the external connector factory."""

from __future__ import annotations

from collections import deque
from collections.abc import Sequence
from concurrent.futures import Future, ThreadPoolExecutor
from copy import copy

import numpy as np
import torch
from vllm.distributed.kv_transfer.kv_connector.v1.hisparse import worker as _core
from vllm.distributed.kv_transfer.kv_connector.v1.hisparse.stats import HiSparseKVConnectorStats
from vllm.logger import logger

from vllm_ascend.hisparse.backend import initialize_worker_dma
from vllm_ascend.hisparse.host_pool import AscendHiSparseOffloadManager, uses_memfabric_pd
from vllm_ascend.hisparse.tiered.runtime import (
    AscendHiSparseSlotInvalidator,
    ResidencyClass,
    residency_classes_of,
)


class AscendHiSparseConnectorWorker(_core.HiSparseConnectorWorker):
    async_restore = False
    _restore_executor = None
    # Core's metrics bookkeeping, typed for the snapshot below.
    _metrics_pending: bool
    _metrics_calls: int
    _metrics_event: torch.Event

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

    def register_kv_caches(self, kv_caches: dict[str, torch.Tensor]) -> None:
        super().register_kv_caches(kv_caches)
        if getattr(self, "_initialized", False) and residency_classes_of(self.leader_runtimes):
            # Every residency class owns a slot map; Core's invalidator hands
            # the kernel only the index-group leaders' tables and would leave
            # a follower class's hot copies of rewritten host slots in place.
            # Layers on Core's runtime keep Core's invalidator.
            self._invalidate_written_slots = AscendHiSparseSlotInvalidator(self.request_state_indices)

    def _all_handles(self):
        return (*self.cache_handles, *self.kv_sharing_handles)

    def mark_pages_on_device_by_class(self, by_class: dict[str, bool]) -> None:
        """Flag each handle from its class; a KV-sharing reader shares its
        target's block tables, hence its class."""
        for handle in self._all_handles():
            handle.all_context_pages_on_device = by_class.get(handle.runtime.residency_class_name, False)

    def get_kv_connector_stats(self) -> HiSparseKVConnectorStats | None:
        """Core's snapshot over every residency class: each owns a stats
        counter, written by its resolver on the stream its class resolved on.
        Layers on Core's runtime report through Core."""
        if not residency_classes_of(self.leader_runtimes):
            return super().get_kv_connector_stats()
        stats = None
        if self._metrics_pending and self._metrics_event.query():
            stats = HiSparseKVConnectorStats()
            per_class = _read_swap_stats(residency_classes_of(self.leader_runtimes))
            hits, misses, miss_bytes = _sum_swap_stats(per_class)
            if hits or misses:
                stats.record_snapshot(hits, misses, miss_bytes)
            # One line per snapshot on rank 0: the per-class hit/miss split
            # says which layers read host, which the engine-wide sum hides.
            if (hits or misses) and _core.get_tensor_model_parallel_rank() == 0:
                logger.info(
                    "HiSparse hot-buffer by class: %s",
                    " ".join(f"{cls.name}#{i}:{m}/{h + m}" for i, (cls, h, m) in enumerate(per_class)),
                )
            self._metrics_pending = False
            if stats.is_empty():
                stats = None

        self._metrics_calls += 1
        if (
            self._metrics_calls % _STATS_INTERVAL == 0
            and not self._metrics_pending
            and not self.backend.is_current_stream_capturing()
        ):
            compute_stream = torch.accelerator.current_stream()
            for cls in residency_classes_of(self.leader_runtimes):
                # Leader classes resolve on the compute stream; a follower
                # class lives in one index group, whose copy stream wrote its
                # stats. One wait on the first member's copy stream orders both.
                copy_stream = cls.members[0].index_group.copy_stream
                compute_stream.wait_stream(copy_stream)
                cls.swap_stats_host.copy_(cls.swap_stats, non_blocking=True)
                cls.swap_stats.zero_()
                copy_stream.wait_stream(compute_stream)
            self._metrics_event.record()
            self._metrics_pending = True
        return stats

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
            if getattr(self, "leader_runtimes", None) and residency_classes_of(self.leader_runtimes):
                _restore_pages_by_group(self, transfers)
            else:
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


def _restore_pages_by_group(worker: AscendHiSparseConnectorWorker, transfers) -> None:
    """Core's batched H2D restore, skipping the groups a page was not promoted for.

    A role-tiered import promotes a page for the leader groups first and leaves
    the other groups at the null block; copying host rows into block 0 for them
    would spend most of the DMA on nothing. One batched call per step as in
    Core, descriptors grouped by layer.
    """
    if not transfers:
        return
    host_rows = np.fromiter(
        (transfer.host_block_id * worker.kernel_block_size for transfer in transfers),
        dtype=np.int64,
        count=len(transfers),
    )
    if np.any(host_rows < 0):
        raise RuntimeError("HiSparse restore source is out of range.")
    device_blocks = np.asarray([transfer.device_block_ids for transfer in transfers], dtype=np.int64)
    plan = []
    for layer_index, cache in enumerate(worker.cache_handles):
        column = device_blocks[:, cache.runtime.device_group_index]
        rows = np.nonzero(column > 0)[0]
        blocks = column[rows]
        destination = worker.device_caches[layer_index]
        source = worker.host_caches[layer_index]
        if np.any(blocks >= destination.shape[0]) or np.any(
            host_rows[rows] + worker.kernel_block_size > source.shape[0]
        ):
            raise RuntimeError("HiSparse restore source or destination is out of range.")
        plan.append((layer_index, rows, blocks))
    total = sum(len(rows) for _, rows, _ in plan)
    if not total:
        worker._record_transfer_completion(transfers)
        return
    descriptors = worker._acquire_dma_descriptors(total)
    offset = 0
    for layer_index, rows, blocks in plan:
        count = len(rows)
        if not count:
            continue
        source = worker.host_caches[layer_index]
        destination = worker.device_caches[layer_index]
        row_bytes = destination.shape[-1] * destination.element_size()
        descriptors.src_np[offset : offset + count] = source.data_ptr() + host_rows[rows] * row_bytes
        descriptors.dst_np[offset : offset + count] = (
            destination.data_ptr() + blocks * destination.stride(0) * destination.element_size()
        )
        descriptors.sizes_np[offset : offset + count] = worker.kernel_block_size * row_bytes
        offset += count
    stream = torch.accelerator.current_stream()
    worker.backend.swap_blocks_batch(descriptors.src[:total], descriptors.dst[:total], descriptors.sizes[:total])
    completion_event = torch.Event()
    completion_event.record(stream)
    worker._pending_dma_descriptors.append((completion_event, descriptors))
    worker._record_transfer_completion(transfers, stream=stream)


# Core reads the hot-buffer counters every 2000 steps, which a decode-only
# engine's batch rarely reaches; its per-class snapshot is cheap enough to
# read ten times as often.
_STATS_INTERVAL = 200


def _read_swap_stats(classes: Sequence[ResidencyClass]) -> list[tuple[ResidencyClass, int, int]]:
    """The host copy of each class's hits and misses since its last read."""
    return [(cls, *cls.swap_stats_host.tolist()) for cls in classes]


def _sum_swap_stats(per_class: Sequence[tuple[ResidencyClass, int, int]]) -> tuple[int, int, int]:
    """Hits, misses and missed bytes across residency classes."""
    hits = misses = miss_bytes = 0
    for cls, cls_hits, cls_misses in per_class:
        hits += cls_hits
        misses += cls_misses
        miss_bytes += cls_misses * cls.stats_row_bytes
    return hits, misses, miss_bytes
