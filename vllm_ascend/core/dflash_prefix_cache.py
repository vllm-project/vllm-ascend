# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Ascend project
"""DFlash-only adaptation of vllm-project/vllm#67547 (2e6655c9a6).

Keep the upstream placement, allocation and window lifetime. Retire this
adapter when the supported vLLM versions provide fine-grained DFlash hits.
"""

from collections.abc import Sequence
from dataclasses import replace
from typing import ClassVar

from vllm.config import VllmConfig
from vllm.utils.math_utils import cdiv
from vllm.v1.core.block_pool import BlockPool
from vllm.v1.core.kv_cache_utils import BlockHashList, KVCacheBlock, is_mamba_prefix_caching_group
from vllm.v1.core.single_type_kv_cache_manager import DFlashSlidingWindowManager
from vllm.v1.kv_cache_interface import KVCacheGroup, ManagerConfig, get_reusable_prefix_length
from vllm.v1.request import Request


def enable_dflash_prefix_hits(config: VllmConfig, groups: list[KVCacheGroup]) -> list[KVCacheGroup]:
    """Opt in after page unification, without changing the planner's groups."""
    cache = config.cache_config
    unit = cache.prefix_match_unit
    if (
        DFlashSlidingWindowManager.supports_fine_grained_hash_lookup
        or unit != 64
        or not cache.enable_prefix_caching
        or config.parallel_config.decode_context_parallel_size != 1
        or not any(is_mamba_prefix_caching_group(group) for group in groups)
    ):
        return groups

    return [
        replace(group, manager_config=replace(group.manager_config, manager_cls=AscendDFlashSlidingWindowManager))
        if group.manager_cls is DFlashSlidingWindowManager and group.prefix_cacheable and group.block_size > unit
        else group
        for group in groups
    ]


class AscendDFlashSlidingWindowManager(DFlashSlidingWindowManager):
    """Support prompt-tail hits inside a physical draft block."""

    supports_fine_grained_hash_lookup: ClassVar[bool] = True

    def cache_blocks(
        self,
        request: Request,
        num_tokens: int,
        retention_interval: int | None = None,
        *,
        replay_boundaries: Sequence[int],
    ) -> None:
        unit = self.block_pool.hash_block_size
        if self.cache_hit_alignment_tokens != unit or unit >= self.block_size:
            return super().cache_blocks(request, num_tokens, retention_interval, replay_boundaries=replay_boundaries)

        # Match the target's last reusable prompt boundary, including hash
        # lookahead. Retain the full blocks leading up to that partial tail
        # even if the current prefill chunk has not reached it yet.
        tail = min(
            get_reusable_prefix_length(request.num_prompt_tokens, self.block_pool.num_hash_lookahead_tokens, unit),
            len(request.block_hashes) * unit,
        )
        boundaries = (*replay_boundaries, tail)
        if retention_interval is not None:
            # Keep the old whole-block replay points too. A missing partial
            # state in another group can shorten the joint hit to one of them.
            coarse = tuple(b - b % self.scheduler_block_size for b in boundaries)
            boundaries += coarse
        super().cache_blocks(request, num_tokens, retention_interval, replay_boundaries=boundaries)
        if tail > num_tokens or tail % self.block_size == 0:
            return
        blocks = self.req_to_blocks[request.request_id]
        index = tail // self.block_size
        if index < len(blocks) and not blocks[index].is_null:
            self.block_pool.cache_partial_block(
                request=request,
                block=blocks[index],
                num_tokens=tail,
                kv_cache_group_id=self.kv_cache_group_id,
                block_size=self.block_size,
            )

    def _has_partial_local_hit(
        self, new_computed_blocks: Sequence[KVCacheBlock], num_local_computed_tokens: int
    ) -> bool:
        # Only materialized tails need a private copy before appending.
        return (
            super()._has_partial_local_hit(new_computed_blocks, num_local_computed_tokens)
            and not new_computed_blocks[-1].is_null
        )

    @classmethod
    def find_longest_cache_hit(
        cls,
        block_hashes: BlockHashList,
        max_length: int,
        kv_cache_group_ids: list[int],
        block_pool: BlockPool,
        block_size: int,
        manager_config: ManagerConfig,
        alignment_tokens: int,
        dcp_world_size: int = 1,
        num_request_tokens: int | None = None,
    ) -> tuple[tuple[list[KVCacheBlock], ...], int]:
        if alignment_tokens >= block_size:
            return super().find_longest_cache_hit(
                block_hashes,
                max_length,
                kv_cache_group_ids,
                block_pool,
                block_size,
                manager_config,
                alignment_tokens,
                dcp_world_size,
                num_request_tokens,
            )
        assert dcp_world_size == 1
        assert alignment_tokens == block_pool.hash_block_size and block_size % alignment_tokens == 0
        assert isinstance(block_hashes, Sequence)
        limit = min(max_length // alignment_tokens, len(block_hashes))
        units = block_size // alignment_tokens
        # Unlike ordinary SWA, the first read is fixed by the request end,
        # even when another group shortens the candidate hit. Skip whole
        # blocks below it, never just the unwritten head of a readable block.
        length = max_length if num_request_tokens is None else num_request_tokens
        first_read = max(length - cls.sliding_window_reach(manager_config), 0)
        end = cdiv(limit, units)
        first = min(first_read // block_size, end)
        result = tuple([block_pool.null_block] * first for _ in kv_cache_group_ids)

        # Every block from first to the hit must be present. A longer cached
        # entry in the same block also proves a shorter prefix. Only the first
        # missing full block needs the descending partial-boundary search.
        for i in range(first, end):
            start = i * units
            for stop in range(min(start + units, len(block_hashes)), start, -1):
                cached = block_pool.get_cached_block(block_hashes[stop - 1], kv_cache_group_ids)
                if cached:
                    for blocks, block in zip(result, cached, strict=True):
                        blocks.append(block)
                    if stop < start + units:
                        return result, min(limit, stop) * alignment_tokens
                    break
            else:
                return result, i * block_size
        return result, limit * alignment_tokens
