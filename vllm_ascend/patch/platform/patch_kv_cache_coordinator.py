# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
from __future__ import annotations

import sys
from math import lcm

import vllm.v1.core.kv_cache_coordinator as upstream
from vllm.v1.core.kv_cache_coordinator import get_kv_cache_coordinator as _native_factory
from vllm.v1.core.single_type_kv_cache_manager import DFlashSlidingWindowManager, MambaManager

from vllm_ascend.patch.platform.patch_single_type_kv_cache_manager import DFLASH_WINDOW_HITS_PATCHED
from vllm_ascend.utils import vllm_version_is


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


def _get_computed_blocks_for_connector(self, request, max_cache_hit_length=None):
    """Backport vLLM #66132 for fine-grained DFlash hits on v0.35.0."""
    coordinator = self.coordinator
    if not (
        coordinator.enable_partial_hash_hits
        and coordinator.full_attention_group_id is not None
        and any(isinstance(manager, DFlashSlidingWindowManager) for manager in coordinator.single_type_managers)
        and self.prefix_cache_lookup_enabled(request)
    ):
        return _native_connector_lookup(self, request, max_cache_hit_length)

    limit = request.get_max_cache_hit_length(max_cache_hit_length)
    blocks, hits = coordinator.find_longest_cache_hit_per_group(request.block_hashes, limit, request.num_tokens)
    local = hits[coordinator.full_attention_group_id]
    # Only Mamba state can be restored independently. Joint lookup also
    # returns the shared prefix boundary needed to publish a new checkpoint.
    if any(
        hit > local or (hit < local and group.prefix_cacheable and not issubclass(group.manager_cls, MambaManager))
        for hit, group in zip(hits, self.kv_cache_config.kv_cache_groups, strict=True)
    ):
        return *self.get_computed_blocks(request, limit), False
    return self.create_kv_cache_blocks(blocks), local, 0, min(hits) < local


if DFLASH_WINDOW_HITS_PATCHED and vllm_version_is("0.35.0"):
    from vllm.v1.core.kv_cache_manager import KVCacheManager

    _native_connector_lookup = KVCacheManager.get_computed_blocks_for_connector
    KVCacheManager.get_computed_blocks_for_connector = _get_computed_blocks_for_connector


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
