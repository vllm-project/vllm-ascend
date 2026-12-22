# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
from __future__ import annotations

import sys
from dataclasses import replace
from math import lcm

import vllm.v1.core.kv_cache_coordinator as upstream
from vllm.config import VllmConfig
from vllm.utils.math_utils import cdiv, round_down
from vllm.v1.core.block_pool import BlockPool
from vllm.v1.core.kv_cache_coordinator import get_kv_cache_coordinator as _native_factory
from vllm.v1.core.kv_cache_utils import BlockHash, BlockHashList, KVCacheBlock, is_mamba_prefix_caching_group
from vllm.v1.core.single_type_kv_cache_manager import DFlashSlidingWindowManager, FullAttentionManager
from vllm.v1.kv_cache_interface import KVCacheGroup, ManagerConfig, get_reusable_prefix_length


def configure_dflash_prefix_cache(config: VllmConfig, groups: list[KVCacheGroup]) -> None:
    """Select the window lookup policy before vLLM validates the hash granularity."""
    cache = config.cache_config
    if (
        DFlashSlidingWindowManager.supports_fine_grained_hash_lookup
        or not cache.enable_prefix_caching
        or cache.prefix_match_unit != 64
        or config.parallel_config.decode_context_parallel_size != 1
        or not any(is_mamba_prefix_caching_group(group) for group in groups)
    ):
        return
    for group in groups:
        if group.manager_cls is DFlashSlidingWindowManager and group.prefix_cacheable and group.block_size > 64:
            group.manager_config = replace(group.manager_config, manager_cls=_DFlashPrefixManager)


class _DFlashPrefixManager(DFlashSlidingWindowManager):
    """Keep DFlash allocation and eviction. Only the readable suffix needs a dense lookup."""

    supports_fine_grained_hash_lookup = True

    def cache_blocks(self, request, num_tokens, retention_interval=None, *, replay_boundaries):
        pool = self.block_pool
        unit = pool.hash_block_size
        tail = min(
            get_reusable_prefix_length(request.num_prompt_tokens, pool.num_hash_lookahead_tokens, unit),
            len(request.block_hashes) * unit,
        )
        # Sparse retention needs both the partial tail and the whole-block
        # fallback when another group lacks the corresponding checkpoint.
        if retention_interval is not None and self.cache_hit_alignment_tokens == unit:
            replay_boundaries = (*replay_boundaries, tail)
            replay_boundaries += tuple(round_down(b, self.scheduler_block_size) for b in replay_boundaries)
        super().cache_blocks(request, num_tokens, retention_interval, replay_boundaries=replay_boundaries)
        if self.cache_hit_alignment_tokens != unit or tail > num_tokens or tail % self.block_size == 0:
            return
        blocks = self.req_to_blocks[request.request_id]
        index = tail // self.block_size
        if index < len(blocks):
            pool.cache_partial_block(request, blocks[index], tail, self.kv_cache_group_id, self.block_size)

    def _has_partial_local_hit(self, new_computed_blocks, num_local_computed_tokens):
        # A skipped tail has no source for copy-on-write.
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
        lookup = (kv_cache_group_ids, block_pool, block_size, manager_config, alignment_tokens)
        if alignment_tokens >= block_size:
            return super().find_longest_cache_hit(block_hashes, max_length, *lookup, dcp_world_size, num_request_tokens)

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


class AscendHybridKVCacheCoordinator(upstream.HybridKVCacheCoordinator):
    """Use native cache managers with Ascend's prefix lookup policy."""

    @property
    def _cache_hit_alignment_tokens(self) -> int:
        tail_alignment = lcm(
            1,
            *(
                getattr(spec, "compress_ratio", 1)
                for group in self.kv_cache_config.kv_cache_groups
                if not group.prefix_cacheable
                for spec in group.kv_cache_specs.values()
            ),
        )
        return lcm(super()._cache_hit_alignment_tokens, tail_alignment)

    def find_longest_cache_hit_per_group(
        self, block_hashes: list[BlockHash], max_cache_hit_length: int, num_request_tokens: int | None = None
    ) -> tuple[tuple[list[KVCacheBlock], ...], tuple[int, ...]]:
        blocks, hits = super().find_longest_cache_hit_per_group(block_hashes, max_cache_hit_length, num_request_tokens)
        if not self.enable_partial_hash_hits:
            return blocks, hits
        # A connector may skip blocks shared by a local hit. A shorter
        # DFlash hit would then leave the end of its shared block stale.
        # Reconcile locally instead of assuming the connector fills it.
        full = self.full_attention_group_id
        if full is not None and any(
            hit < hits[full] and isinstance(manager, _DFlashPrefixManager)
            for hit, manager in zip(hits, self.single_type_managers)
        ):
            blocks, common, _ = self.find_longest_cache_hit(block_hashes, max_cache_hit_length, num_request_tokens)
            hits = tuple(common if group.prefix_cacheable else 0 for group in self.kv_cache_config.kv_cache_groups)
        return blocks, hits


def get_kv_cache_coordinator(
    kv_cache_config,
    max_model_len,
    max_in_flight_tokens,
    enable_caching,
    enable_kv_cache_events,
    dcp_world_size,
    scheduler_block_size,
    hash_block_size,
    metrics_collector=None,
    num_hash_lookahead_tokens=0,
    allow_partial_hash_hits=True,
):
    # Bounded-replay SWA can allocate private pages without caching a prefix.
    has_cacheable_groups = any(group.prefix_cacheable for group in kv_cache_config.kv_cache_groups)
    return _native_factory(
        kv_cache_config,
        max_model_len,
        max_in_flight_tokens,
        enable_caching and has_cacheable_groups,
        enable_kv_cache_events,
        dcp_world_size,
        scheduler_block_size,
        hash_block_size,
        metrics_collector,
        num_hash_lookahead_tokens,
        allow_partial_hash_hits,
    )


upstream.get_kv_cache_coordinator = get_kv_cache_coordinator
_kv_cache_manager = sys.modules.get("vllm.v1.core.kv_cache_manager")
if _kv_cache_manager is not None:
    _kv_cache_manager.get_kv_cache_coordinator = get_kv_cache_coordinator  # type: ignore[attr-defined]
upstream.HybridKVCacheCoordinator = AscendHybridKVCacheCoordinator
