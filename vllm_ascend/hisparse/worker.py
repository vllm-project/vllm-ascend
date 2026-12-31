# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project
"""Ascend worker ownership, selected by the external connector factory."""

from __future__ import annotations

from collections import deque
from collections.abc import Callable
from concurrent.futures import Future, ThreadPoolExecutor
from copy import copy

import torch
from vllm.distributed.kv_transfer.kv_connector.v1.hisparse import worker as _core

from vllm_ascend.hisparse.backend import initialize_worker_dma
from vllm_ascend.hisparse.host_pool import AscendHiSparseOffloadManager, uses_memfabric_pd


def _resolve_slot_invalidator(invalidate):
    """Keep the Core hot-slot tags current only for groups still using Resolve."""

    def invalidate_resolve_groups(leaders, dst_slots, req_id_per_token):
        # Inspect actual bindings at mirror time, including deferred draft writes.
        # LIM owns a separate source -> hot map. Host DMA and page recycling
        # remain the responsibility of the Core worker for every group.
        resolve = [leader for leader in leaders if getattr(getattr(leader, "cache_ops", None), "fused", None) is None]
        if resolve:
            invalidate(resolve, dst_slots, req_id_per_token)

    return invalidate_resolve_groups


class AscendHiSparseConnectorWorker(_core.HiSparseConnectorWorker):
    async_restore = False
    _restore_executor = None
    # vllm's worker builds it in its __init__. Declared here because mypy does not
    # follow vllm, and __init__ replaces it with a wrapper of the same shape.
    _invalidate_written_slots: Callable[..., None]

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
        from vllm_ascend.hisparse.fused_ops import fused_ops_enabled

        if fused_ops_enabled():
            self._invalidate_written_slots = _resolve_slot_invalidator(self._invalidate_written_slots)
        self.cache_layer_names = tuple(cache_layer_names)
        self.shared_host_region = manager.shared_region if manager is not None else None
        self._host_write_sync = (
            torch.zeros(1, dtype=torch.int32, device=device) if self.shared_host_region is not None else None
        )

    def reset_hot_state(self) -> None:
        super().reset_hot_state()
        # Core calls this once the graphs are captured, which ran it with dummy rows.
        for runtime in self.leader_runtimes:
            fused = getattr(getattr(runtime, "cache_ops", None), "fused", None)
            if fused is not None and fused.qlih_fe is not None:
                fused.qlih_fe.invalidate()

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
