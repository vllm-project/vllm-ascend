# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Enable partial prefix hits within the readable DFlash sliding window."""

from __future__ import annotations

from vllm.utils.math_utils import cdiv, round_down
from vllm.v1.core.block_pool import BlockPool
from vllm.v1.core.kv_cache_utils import BlockHashList, KVCacheBlock
from vllm.v1.core.single_type_kv_cache_manager import DFlashSlidingWindowManager, FullAttentionManager
from vllm.v1.kv_cache_interface import ManagerConfig, get_reusable_prefix_length


def _cache_window_blocks(self, request, num_tokens, retention_interval=None, *, replay_boundaries):
    pool = self.block_pool
    unit = pool.hash_block_size
    partial = self.cache_hit_alignment_tokens == unit and unit < self.block_size
    if partial and retention_interval is not None:
        # Retain whole blocks for both the fine hit and scheduler-aligned fallback.
        tail = min(
            get_reusable_prefix_length(request.num_prompt_tokens, pool.num_hash_lookahead_tokens, unit),
            len(request.block_hashes) * unit,
        )
        replay_boundaries = (*replay_boundaries, tail)
        replay_boundaries += tuple(round_down(b, self.scheduler_block_size) for b in replay_boundaries)
    _native_cache_blocks(self, request, num_tokens, retention_interval, replay_boundaries=replay_boundaries)
    if partial:
        FullAttentionManager._cache_partial_tail_block(self, request, num_tokens)


def _has_materialized_tail(self, new_computed_blocks, num_local_computed_tokens):
    # A skipped tail has no source for copy-on-write.
    return (
        _native_partial_hit(self, new_computed_blocks, num_local_computed_tokens)
        and not new_computed_blocks[-1].is_null
    )


def _find_window_hit(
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
    lookup = (kv_cache_group_ids, block_pool, block_size, manager_config, alignment_tokens)
    if alignment_tokens >= block_size:
        return _native_window_hit(block_hashes, max_length, *lookup, dcp_world_size, num_request_tokens)

    # The request end fixes the draft window even if another group
    # shortens the candidate. A longer cached tail can cover that candidate.
    assert dcp_world_size == 1 and alignment_tokens == block_pool.hash_block_size
    length = max_length if num_request_tokens is None else num_request_tokens
    limit = min(round_down(max_length, alignment_tokens), len(block_hashes) * alignment_tokens)
    end = cdiv(limit, block_size)
    first = min(end, max(0, length - cls.sliding_window_reach(manager_config)) // block_size)
    stride = block_size // alignment_tokens
    blocks, hit = FullAttentionManager.find_longest_cache_hit(
        block_hashes[first * stride : end * stride], (end - first) * block_size, *lookup
    )
    tables = tuple([block_pool.null_block] * first + group for group in blocks)
    return tables, min(limit, first * block_size + hit)


DFLASH_WINDOW_HITS_PATCHED = not DFlashSlidingWindowManager.supports_fine_grained_hash_lookup
if DFLASH_WINDOW_HITS_PATCHED:
    _native_cache_blocks = DFlashSlidingWindowManager.cache_blocks
    _native_partial_hit = DFlashSlidingWindowManager._has_partial_local_hit
    _native_window_hit = DFlashSlidingWindowManager.find_longest_cache_hit
    DFlashSlidingWindowManager.cache_blocks = _cache_window_blocks
    DFlashSlidingWindowManager._has_partial_local_hit = _has_materialized_tail
    DFlashSlidingWindowManager.find_longest_cache_hit = classmethod(_find_window_hit)
    DFlashSlidingWindowManager.supports_fine_grained_hash_lookup = True
