# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Evict damaged local prefixes inside the upstream recovery vote."""

from vllm.v1.fault_tolerance.engine_core_sentinel import EngineCoreSentinel


def get_hbm_cache_plan(worker):
    return worker.worker_sentinel.retry_cache_plan


class AscendEngineCoreSentinel(EngineCoreSentinel):
    def _recover_and_vote(self, ft_request, terminal):
        self._retry_request = ft_request if ft_request.instruction == "retry" else None
        try:
            return super()._recover_and_vote(ft_request, terminal)
        finally:
            self._retry_request = None

    def _drain_batch_queue(self):
        if getattr(self, "_prefix_eviction_failed", False):
            raise RuntimeError("Previous HBM prefix eviction failed; engine restart required")
        request = self._retry_request
        # Upstream calls this after worker recovery, inside its vote's error handler.
        # A later retry must not skip eviction if collecting or applying this plan fails.
        self._prefix_eviction_failed = request is not None
        super()._drain_batch_queue()
        if request is None:
            return
        plans = self.engine.model_executor.collective_rpc(get_hbm_cache_plan)
        if not plans or not isinstance(plans[0], dict) or any(plan != plans[0] for plan in plans):
            raise RuntimeError("Missing or inconsistent HBM cache plans")
        plan = plans[0]
        if plan["request_id"] != request.request_id:
            raise RuntimeError("Stale HBM cache plan")
        if plan["hbm_detected"]:
            if not request.params.get("abort", False):
                raise RuntimeError("HBM prefix recovery requires retry with abort=True")
            manager = self.engine.scheduler.kv_cache_manager
            blocks = set(plan["blocks"])
            if any(type(block) is not int or not 0 <= block < len(manager.block_pool.blocks) for block in blocks):
                raise RuntimeError("Invalid block IDs in HBM prefix eviction plan")
            manager.evict_blocks(blocks)
        self._prefix_eviction_failed = False
