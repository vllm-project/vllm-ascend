# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from vllm.utils.math_utils import cdiv
from vllm.v1.core.sched.async_scheduler import AsyncScheduler
from vllm.v1.core.sched.output import SchedulerOutput
from vllm.v1.core.sched.scheduler import Scheduler, SpecDecodingStats
from vllm.v1.core.single_type_kv_cache_manager import MambaManager
from vllm.v1.request import Request

from vllm_ascend.attention.tree_attention.common_tree import TreeShape


class TreeScheduler(Scheduler):
    """Reserve target tree rows while keeping the DFlash2 draft depth unchanged."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        shape = TreeShape.from_config(self.vllm_config)
        assert shape is not None
        self.tree_shape = shape
        # Scheduler.num_spec_tokens is the number of target placeholders, including
        # those published by AsyncScheduler._update_after_schedule.
        self.num_spec_tokens = shape.draft_node_budget

        # DFlash2 drafts beyond the target query rows. The KV admission
        # estimate covers both widths, and Mamba accounts for its own states.
        step_tokens = shape.target_verification_width + self.num_lookahead_tokens
        self._spec_decode_step_blocks = sum(
            cdiv(step_tokens, manager.block_size)
            for manager in self.kv_cache_manager.coordinator.single_type_managers
            if not isinstance(manager, MambaManager)
        )

    def schedule(self, throttle_prefills: bool = False) -> SchedulerOutput:
        output = super().schedule(throttle_prefills=throttle_prefills)
        # Only the worker-facing proposal count is in DFlash2 draft positions.
        output.num_spec_tokens_to_schedule = self.tree_shape.draft_depth
        return output

    def add_request(self, request: Request) -> None:
        super().add_request(request)
        # The optional per-request histogram counts path length, not siblings.
        metrics = getattr(request, "spec_decode_metrics", None)
        if metrics is not None and metrics.num_spec_tokens != self.tree_shape.draft_depth:
            request.spec_decode_metrics = metrics.new(self.tree_shape.draft_depth)

    def make_spec_decoding_stats(
        self,
        spec_decoding_stats: SpecDecodingStats | None,
        num_draft_tokens: int,
        num_accepted_tokens: int,
        num_verified_tokens: int,
    ) -> SpecDecodingStats | None:
        # Parent stats index per-position arrays by draft depth. Count the
        # remaining tree nodes in the scalar totals only.
        depth = self.tree_shape.draft_depth
        if self.collect_stats and spec_decoding_stats is None:
            spec_decoding_stats = SpecDecodingStats.new(depth)
        draft_positions = min(num_draft_tokens, depth)
        verified_positions = min(num_verified_tokens, depth)
        stats = super().make_spec_decoding_stats(
            spec_decoding_stats,
            num_draft_tokens=draft_positions,
            num_accepted_tokens=num_accepted_tokens,
            num_verified_tokens=verified_positions,
        )
        if stats is not None:
            stats.num_draft_tokens += num_draft_tokens - draft_positions
            stats.num_verified_tokens += num_verified_tokens - verified_positions
        return stats


class TreeAsyncScheduler(AsyncScheduler, TreeScheduler):
    """Combine native asynchronous request publication with Tree scheduling."""
