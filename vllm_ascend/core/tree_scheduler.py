# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""Schedule the verification budget while the draft model still owns K steps."""

from vllm.v1.core.sched.async_scheduler import AsyncScheduler
from vllm.v1.core.sched.scheduler import Scheduler, SpecDecodingStats

from vllm_ascend.tree_config import TreeSpecDecodeConfig


class _TreeBudget:
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        tree = TreeSpecDecodeConfig.parse(self.vllm_config.additional_config["tree_spec_decode"])
        tree.validate_backend(self.vllm_config.speculative_config)
        self.tree_depth = self.vllm_config.speculative_config.num_speculative_tokens
        # AsyncScheduler creates this many placeholders. Draft lookahead is
        # model-owned and must remain independent of the number of siblings.
        self.num_spec_tokens = tree.budget
        self._decode_step_tokens = 1 + self.num_spec_tokens + self.num_lookahead_tokens

    def schedule(self, throttle_prefills: bool = False):
        # Async placeholders have already been created by _update_after_schedule.
        output = super().schedule(throttle_prefills=throttle_prefills)
        output.num_spec_tokens_to_schedule = self.tree_depth
        return output

    def add_request(self, request) -> None:
        super().add_request(request)
        metrics = getattr(request, "spec_decode_metrics", None)
        if metrics is not None and metrics.num_spec_tokens != self.tree_depth:
            request.spec_decode_metrics = metrics.new(self.tree_depth)

    def make_spec_decoding_stats(
        self, spec_decoding_stats, num_draft_tokens: int, num_accepted_tokens: int, num_verified_tokens: int
    ) -> SpecDecodingStats | None:
        if not self.collect_stats:
            return None
        if spec_decoding_stats is None:
            spec_decoding_stats = SpecDecodingStats.new(self.tree_depth)
        # Per-position arrays count depths. Scalar totals also include siblings.
        drafted = min(num_draft_tokens, self.tree_depth)
        verified = min(num_verified_tokens, self.tree_depth)
        stats = super().make_spec_decoding_stats(
            spec_decoding_stats,
            num_draft_tokens=drafted,
            num_accepted_tokens=num_accepted_tokens,
            num_verified_tokens=verified,
        )
        if stats is not None:
            stats.num_draft_tokens += num_draft_tokens - drafted
            stats.num_verified_tokens += num_verified_tokens - verified
        return stats


class TreeScheduler(_TreeBudget, Scheduler):
    """Synchronous tree scheduler."""


class TreeAsyncScheduler(_TreeBudget, AsyncScheduler):
    """Asynchronous tree scheduler."""
