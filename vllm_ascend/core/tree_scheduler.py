# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from vllm.utils.math_utils import cdiv
from vllm.v1.core.sched.async_scheduler import AsyncScheduler
from vllm.v1.core.sched.scheduler import Scheduler, SpecDecodingStats
from vllm.v1.core.single_type_kv_cache_manager import MambaManager

from vllm_ascend.attention.tree_attention.common_tree import get_tree_spec_config


# TODO(vllm-project/vllm): [PATCH] Remove this override when Scheduler sizes tree budget and draft depth separately.
class TreeScheduler(Scheduler):
    """Reserve target tree rows while keeping the DFlash2 draft depth unchanged."""

    num_spec_tokens: int

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.draft_depth = self.num_spec_tokens
        tree_cfg = get_tree_spec_config(self.vllm_config)
        assert tree_cfg is not None and tree_cfg.budget is not None
        self.num_spec_tokens = tree_cfg.budget
        # Keep DFlash2's original KV lookahead beyond the target query.
        assert self.num_lookahead_tokens is not None
        step_tokens = 1 + self.num_spec_tokens + self.num_lookahead_tokens
        self._spec_decode_step_blocks = sum(
            cdiv(step_tokens, block_size)
            for group, block_size in zip(
                self.kv_cache_config.kv_cache_groups,
                self.kv_cache_manager.coordinator.group_block_sizes,
                strict=True,
            )
            if not issubclass(group.manager_cls, MambaManager)
        )

    # TODO(vllm-project/vllm): [PATCH] Delegate once vLLM separates tree totals from per-depth counters.
    def make_spec_decoding_stats(
        self,
        spec_decoding_stats: SpecDecodingStats | None,
        num_draft_tokens: int,
        num_accepted_tokens: int,
        num_verified_tokens: int,
    ) -> SpecDecodingStats | None:
        # Parent stats index per-position arrays by draft depth. Count the
        # remaining tree nodes in the scalar totals only.
        depth = self.draft_depth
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
