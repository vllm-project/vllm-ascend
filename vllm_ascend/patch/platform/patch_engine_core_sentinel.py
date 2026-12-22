# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Reset the affected DP prefix cache inside the upstream recovery vote."""

import torch
import torch.distributed as dist
from vllm.v1.engine import EngineStatusType
from vllm.v1.fault_tolerance.engine_core_sentinel import EngineCoreSentinel
from vllm.v1.request import RequestStatus


class AscendEngineCoreSentinel(EngineCoreSentinel):
    def __init__(self, engine, parallel_config):
        self._prefix_reset_failed = False
        super().__init__(engine, parallel_config)

    def _recover_and_vote(self, ft_request, terminal):
        engine = self.engine
        if hasattr(engine, "step_counter"):
            engine.step_counter = 0
        local_error = None
        try:
            self._reinit_groups(ft_request)
            if self._prefix_reset_failed:
                raise RuntimeError("Previous HBM prefix reset failed; engine restart required")
            is_retry = ft_request.instruction == "retry"
            try:
                results = engine.model_executor.collective_rpc("handle_ft_command", args=(ft_request,))
            except Exception:
                # A retry may have repaired UCE before a peer's result was lost.
                # Without the complete results, cache invalidation cannot be ruled out.
                self._prefix_reset_failed = is_retry and (
                    bool(ft_request.params.get("abort")) or self._is_recompute_retry(ft_request)
                )
                raise
            if is_retry:
                if not results or any(
                    any(
                        type(getattr(result, field, None)) is not bool
                        for field in ("reset_prefix_cache", "kv_transfer_recovered")
                    )
                    or (getattr(result, "error", None) is not None and not isinstance(result.error, str))
                    for result in results
                ):
                    self._prefix_reset_failed = True
                    raise RuntimeError("Missing worker recovery result")
                # Latch before draining outputs or refreshing metadata can fail.
                self._prefix_reset_failed = any(result.reset_prefix_cache for result in results)
                errors = [result.error for result in results if result.error is not None]
                if errors:
                    raise RuntimeError("; ".join(errors))
            self._drain_batch_queue()
            if is_retry:
                engine._set_kv_connector_handshake_metadata()
                transfers_recovered = all(result.kv_transfer_recovered for result in results)
                self._finalize_retry_kv_state(ft_request, transfers_recovered)
        except Exception as exc:
            local_error = exc

        success = torch.tensor([local_error is None], dtype=torch.int32)
        if self._initial_dp_size > 1:
            try:
                dist.all_reduce(success, op=dist.ReduceOp.MIN, group=engine.dp_group)
            except Exception:
                success.zero_()
        if success.item():
            return
        if terminal:
            self.status_type = EngineStatusType.DEAD
            self.fault_info = "Recovery failed; full restart required"
            self._push_status()
        if local_error is not None:
            raise local_error
        raise RuntimeError("[FT] Recovery vote failed")

    def _is_recompute_retry(self, ft_request):
        return (
            ft_request.params.get("abort") is False
            and getattr(self.parallel_config.fault_tolerance_config, "request_failure_policy", None) == "recompute"
        )

    def _finalize_retry_kv_state(self, ft_request, transfers_recovered):
        abort = bool(ft_request.params.get("abort", False))
        if self._prefix_reset_failed and not abort:
            if not self._is_recompute_retry(ft_request) or not transfers_recovered or self.engine.scheduler.running:
                raise RuntimeError("HBM prefix reset requires abort=True or a fully preempted recompute retry")
        # Transfer ownership is retired on every retry, independently of UCE.
        if transfers_recovered:
            self._release_cancelled_transfer_requests(abort)
        self._release_cancelled_step_blocks()
        if self._prefix_reset_failed and not self.engine.scheduler.reset_prefix_cache():
            raise RuntimeError("Failed to reset the affected DP prefix cache")
        self._prefix_reset_failed = False

    def _release_cancelled_transfer_requests(self, abort=True):
        """Retire scheduler ownership after worker retry drained old transfers."""
        scheduler = self.engine.scheduler
        connector = scheduler.connector
        if connector is None:
            return
        if abort and any(not request.is_finished() for request in scheduler.requests.values()):
            raise RuntimeError("Active requests remain after abort recovery")
        if scheduler.requests and getattr(scheduler, "ec_connector", None) is not None:
            raise RuntimeError("Cancelled encoder transfers require separate recovery")
        self._retire_pool_save_events(connector)
        self._clear_connector_request_tracking(connector)
        self._clear_transfer_completion_outputs()
        self._free_cancelled_requests()

    def _retire_pool_save_events(self, connector):
        """Release save-event pins only after workers stopped I/O and outputs drained."""
        for child in getattr(connector, "sub_connectors", (connector,)):
            state = getattr(child, "connector_scheduler", None)
            tracker = getattr(state, "_in_flight_save_blocks", None)
            if state is not None and tracker is not None:
                # Retire ownership, not a successful save; never publish cache hits.
                tracker.complete(
                    {event: tracker.expected_worker_count for event in tracker.sending_events}, state._block_pool
                )

    def _clear_connector_request_tracking(self, connector):
        """Retire scheduler-side PD leases, notifications and pending submissions."""
        for child in getattr(connector, "sub_connectors", (connector,)):
            state = getattr(child, "connector_scheduler", None)
            if state is None:
                continue
            if hasattr(state, "_in_flight_save_blocks"):
                for name in ("_finished_partial_tail_metas", "_async_loading_req_ids", "load_specs"):
                    pending = getattr(state, name, None)
                    if pending is not None:
                        pending.clear()
            if not hasattr(state, "_reqs_in_batch"):
                continue
            # V2 owns producer leases and consumer heartbeats in EngineCore.
            for req_id, remote in getattr(state, "_reqs_recv_info", {}).items():
                if state._heartbeat_thread is not None:
                    state._heartbeat_thread.remove_request(req_id)
                state._recving_thread.add_request(*remote)
            sender = getattr(state, "_sending_thread", None)
            if sender is not None:
                with sender.state_lock:
                    sender.delayed_free_requests.clear()
                    sender.renewed_requests.clear()
                    while not sender.finished_requests.empty():
                        sender.finished_requests.get_nowait()
            for name in ("_reqs_need_recv", "_reqs_need_send", "_reqs_in_batch", "_reqs_recv_info"):
                pending = getattr(state, name, None)
                if pending is not None:
                    pending.clear()

    def _clear_transfer_completion_outputs(self):
        """Discard failed-batch completions and partial worker counts before freeing requests."""
        aggregator = getattr(self.engine.model_executor, "kv_output_aggregator", None)
        if aggregator is not None:
            aggregator._recv_remaining_count.clear()
            aggregator._send_remaining_count.clear()
            aggregator._failed_recving_pending.clear()
            aggregator._salvaged_outputs.clear()

    def _free_cancelled_requests(self):
        """Return finished requests' blocks through the scheduler's normal free path."""
        scheduler = self.engine.scheduler
        scheduler.finished_recving_kv_req_ids.clear()
        scheduler.failed_recving_kv_req_ids.clear()
        for request in list(scheduler.requests.values()):
            if request.is_finished():
                scheduler._free_blocks(request)
            elif request.status == RequestStatus.WAITING_FOR_REMOTE_KVS:
                # Recompute retries retain requests, but their old loads are gone.
                request.num_computed_tokens = 0
                scheduler.failed_recving_kv_req_ids.add(request.request_id)
                scheduler.finished_recving_kv_req_ids.add(request.request_id)
        scheduler._aborted_kv_loads.clear()
        # Newer schedulers also track outstanding producer/consumer transfers.
        if hasattr(scheduler, "_kv_transfer_req_ids"):
            scheduler._kv_transfer_req_ids.clear()

    def _release_cancelled_step_blocks(self):
        # Retry stopped old writes; failed futures left their release fences pending.
        scheduler = self.engine.scheduler
        if not getattr(scheduler, "defer_block_free", False):
            return
        pending = scheduler.deferred_frees
        # Include CoW fences at sched_step_seq + 1; keep future step IDs ahead.
        scheduler.processed_step_seq = scheduler.sched_step_seq = max(
            scheduler.processed_step_seq,
            scheduler.sched_step_seq,
            max((fence for fence, _ in pending), default=0),
        )
        scheduler._drain_deferred_frees()
        if pending:
            raise RuntimeError("Cancelled-step KV blocks remain after recovery drain")
