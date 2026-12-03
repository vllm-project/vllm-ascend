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


class AscendEngineCoreSentinel(EngineCoreSentinel):
    def _recover_and_vote(self, ft_request, terminal):
        self._retry_request = ft_request if ft_request.instruction == "retry" else None
        try:
            return super()._recover_and_vote(ft_request, terminal)
        finally:
            self._retry_request = None

    def _drain_batch_queue(self):
        if getattr(self, "_prefix_reset_failed", False):
            raise RuntimeError("Previous HBM prefix reset failed; engine restart required")
        request = self._retry_request
        self._prefix_reset_failed = request is not None
        super()._drain_batch_queue()
        if request is None:
            return
        hits = self.engine.model_executor.collective_rpc(take_prefix_reset_required)
        if not hits or any(type(hit) is not bool for hit in hits):
            raise RuntimeError("Missing local KV UCE status")
        if any(hits):
            if not request.params.get("abort", False):
                raise RuntimeError("HBM prefix recovery requires retry with abort=True")
            if not self.engine.scheduler.reset_prefix_cache():
                raise RuntimeError("Failed to reset the affected DP prefix cache")
        self._prefix_reset_failed = False
