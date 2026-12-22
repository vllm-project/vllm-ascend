# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
from __future__ import annotations

import sys
from math import lcm

import vllm.v1.core.kv_cache_coordinator as upstream
from vllm.v1.core.kv_cache_coordinator import get_kv_cache_coordinator as _native_factory
from vllm.v1.core.kv_cache_utils import BlockHash, KVCacheBlock
from vllm.v1.core.single_type_kv_cache_manager import DFlashSlidingWindowManager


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
        if not self.enable_partial_hash_hits or DFlashSlidingWindowManager.supports_fine_grained_hash_lookup:
            return blocks, hits
        # A connector may skip blocks shared by a local hit. A shorter
        # DFlash hit would then leave the end of its shared block stale.
        # Reconcile locally instead of assuming the connector fills it.
        full = self.full_attention_group_id
        if full is not None and any(
            hit < hits[full]
            and isinstance(manager, DFlashSlidingWindowManager)
            and manager.supports_fine_grained_hash_lookup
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
