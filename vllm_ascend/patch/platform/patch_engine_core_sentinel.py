# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Reset the affected DP prefix cache inside the upstream recovery vote."""

from vllm.v1.fault_tolerance.engine_core_sentinel import EngineCoreSentinel


def take_prefix_reset_required(worker):
    # A worker may finish before a peer fails. Keep its fault visible until EngineCore drains the round.
    sentinel = worker.worker_sentinel
    required = sentinel.prefix_reset_required
    sentinel.prefix_reset_required = False
    return required


def clear_cancelled_transfer_requests(worker):
    worker.worker_sentinel.clear_cancelled_transfer_requests()


class AscendEngineCoreSentinel(EngineCoreSentinel):
    def __init__(self, engine, parallel_config):
        self._check_prefix_cache = False
        self._prefix_reset_failed = False
        self._refresh_connector_metadata = False
        super().__init__(engine, parallel_config)

    def _recover_and_vote(self, ft_request, terminal):
        self._refresh_connector_metadata = ft_request.instruction == "retry"
        self._check_prefix_cache = self._refresh_connector_metadata and ft_request.params.get("abort", False)
        try:
            return super()._recover_and_vote(ft_request, terminal)
        finally:
            self._check_prefix_cache = False
            self._refresh_connector_metadata = False

    def _drain_batch_queue(self):
        if self._prefix_reset_failed:
            raise RuntimeError("Previous HBM prefix reset failed; engine restart required")
        super()._drain_batch_queue()
        # Only retry rebuilds transfers and changes their endpoints.
        if self._refresh_connector_metadata:
            self.engine._set_kv_connector_handshake_metadata()
        if not self._check_prefix_cache:
            return
        try:
            hits = self.engine.model_executor.collective_rpc(take_prefix_reset_required)
            if not hits or any(type(hit) is not bool for hit in hits):
                raise RuntimeError("Missing local KV UCE status")
        except Exception:
            # A partial RPC may already have consumed some workers' reset flags.
            self._prefix_reset_failed = True
            raise
        self._prefix_reset_failed = any(hits)
        self._release_cancelled_transfer_requests()
        self._release_cancelled_step_blocks()
        if any(hits):
            if not self.engine.scheduler.reset_prefix_cache():
                raise RuntimeError("Failed to reset the affected DP prefix cache")
        self._prefix_reset_failed = False

    def _release_cancelled_transfer_requests(self):
        """Retire aborted PD ownership after workers have drained old transfers."""
        scheduler = self.engine.scheduler
        connector = scheduler.connector
        if connector is None:
            return
        # Abort must precede this cleanup; never free an active/recomputed request.
        if any(not request.is_finished() for request in scheduler.requests.values()):
            raise RuntimeError("Active requests remain after abort recovery")
        if scheduler.requests and getattr(scheduler, "ec_connector", None) is not None:
            raise RuntimeError("Cancelled encoder transfers require separate recovery")
        self.engine.model_executor.collective_rpc(clear_cancelled_transfer_requests)
        self._clear_connector_request_tracking(connector)
        self._clear_transfer_completion_outputs()
        self._free_cancelled_requests()

    def _clear_connector_request_tracking(self, connector):
        """Retire scheduler-side PD leases, notifications and pending submissions."""
        for child in getattr(connector, "sub_connectors", (connector,)):
            state = getattr(child, "connector_scheduler", None)
            if state is None or not hasattr(state, "_reqs_in_batch"):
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
        for request in list(scheduler.requests.values()):
            scheduler._free_blocks(request)
        scheduler._aborted_kv_loads.clear()
        scheduler.finished_recving_kv_req_ids.clear()
        scheduler.failed_recving_kv_req_ids.clear()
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
