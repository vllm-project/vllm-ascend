# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project
"""Keep recurrent checkpoints aligned with reusable pooled-indexer prefixes."""

from copy import copy

from vllm.v1.core.sched.async_scheduler import AsyncScheduler
from vllm.v1.core.sched.scheduler import Scheduler
from vllm.v1.request import RequestStatus


class PooledHiSparseScheduler(Scheduler):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._pending_publications = {}
        # EngineCore exposes the smallest physical page to the scheduler.
        # A recurrent checkpoint at that boundary can miss the indexer group.
        # Only the scheduler's prefill split needs the common hit alignment.
        alignment = self.kv_cache_config.cache_hit_alignment_tokens
        if self.need_mamba_block_aligned_split and alignment and alignment > self.cache_config.block_size:
            self.cache_config = copy(self.cache_config)
            self.cache_config.block_size = alignment

    def _connector_finished(self, request):
        delay, params = super()._connector_finished(request)
        if delay or self.ec_connector is not None or self.connector is None:
            return delay, params
        if request.status not in (RequestStatus.FINISHED_STOPPED, RequestStatus.FINISHED_LENGTH_CAPPED):
            return False, params

        # A short completion can finish before the last prefill write-back.
        # Keep the request attached so Core publishes both the host hashes and
        # their resident copies. Detached publication only records host hashes.
        coordinator = self.connector.connector_scheduler.coordinator
        state = coordinator.request_states.get(request.request_id)
        if getattr(state, "pending_publication", None) is not None and state.in_flight_transfers:
            checkpoint = self.kv_cache_manager.get_state_checkpoint_tokens(request.num_prompt_tokens)
            if state.num_host_synced_prefix_pages * coordinator.host_manager.block_size < checkpoint:
                self._pending_publications[request.request_id] = request, state.in_flight_transfers
                return True, params
        return False, params

    def _update_from_kv_xfer_finished(self, kv_connector_output):
        super()._update_from_kv_xfer_finished(kv_connector_output)
        if not self._pending_publications:
            return
        # Core removes each transfer only after all workers have acknowledged.
        for rid, (request, transfers) in tuple(self._pending_publications.items()):
            if not transfers:
                del self._pending_publications[rid]
                if self.requests.get(rid) is request:
                    self._free_blocks(request)


class PooledHiSparseAsyncScheduler(AsyncScheduler, PooledHiSparseScheduler):
    """Use Core's async bookkeeping with the same prefill alignment."""
