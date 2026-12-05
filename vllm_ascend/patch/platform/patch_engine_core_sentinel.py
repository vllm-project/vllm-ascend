# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Reset the affected DP prefix cache inside the upstream recovery vote."""

from vllm.logger import logger
from vllm.v1.fault_tolerance.engine_core_sentinel import EngineCoreSentinel


def take_prefix_reset_required(worker):
    # A worker may finish before a peer fails. Keep its fault visible until EngineCore drains the round.
    sentinel = worker.worker_sentinel
    required = sentinel.prefix_reset_required
    sentinel.prefix_reset_required = False
    return required


class AscendEngineCoreSentinel(EngineCoreSentinel):
    def __init__(self, engine, parallel_config):
        self._check_prefix_cache = False
        self._prefix_reset_failed = False
        super().__init__(engine, parallel_config)

    def _recover_and_vote(self, ft_request, terminal):
        self._check_prefix_cache = ft_request.instruction == "retry" and ft_request.params.get("abort", False)
        try:
            return super()._recover_and_vote(ft_request, terminal)
        finally:
            self._check_prefix_cache = False

    def _drain_batch_queue(self):
        if self._prefix_reset_failed:
            raise RuntimeError("Previous HBM prefix reset failed; engine restart required")
        self._prefix_reset_failed = self._check_prefix_cache
        super()._drain_batch_queue()
        if not self._check_prefix_cache:
            return
        hits = self.engine.model_executor.collective_rpc(take_prefix_reset_required)
        if not hits or any(type(hit) is not bool for hit in hits):
            raise RuntimeError("Missing local KV UCE status")
        if any(hits):
            self._release_cancelled_step_blocks()
            if not self.engine.scheduler.reset_prefix_cache():
                raise RuntimeError("Failed to reset the affected DP prefix cache")
        self._prefix_reset_failed = False

    def _release_cancelled_step_blocks(self):
        # Every local Worker has completed retry, including transport recovery,
        # and the old batch queue is drained. Failed futures cannot advance the
        # scheduler's normal output fence, but their writes have now stopped.
        scheduler = self.engine.scheduler
        if not getattr(scheduler, "defer_block_free", False):
            return
        pending = scheduler.deferred_frees
        count = sum(len(blocks) for _, blocks in pending)
        # Cancelled CoW can retain blocks at sched_step_seq + 1. Advance both
        # counters so the next real step still receives a fresh fence.
        completed = max(
            scheduler.processed_step_seq,
            scheduler.sched_step_seq,
            max((fence for fence, _ in pending), default=0),
        )
        scheduler.processed_step_seq = scheduler.sched_step_seq = completed
        scheduler._drain_deferred_frees()
        if pending:
            raise RuntimeError("Cancelled-step KV blocks remain after recovery drain")
        logger.info("[FT] Drained cancelled-step KV blocks: references=%d completed_step=%d", count, completed)
