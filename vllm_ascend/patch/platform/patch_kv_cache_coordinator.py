# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
from __future__ import annotations

import sys
from math import lcm

import vllm.v1.core.kv_cache_coordinator as upstream
from vllm.v1.core.kv_cache_coordinator import get_kv_cache_coordinator as _native_factory

from vllm_ascend.core.kv_cache_compat import get_dcp_pool_storage_formats
from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.layerwise.layerwise_cache_layout import (
    get_layerwise_reuse_backing_bytes,
)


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
    if (
        dcp_world_size > 1
        and get_layerwise_reuse_backing_bytes(kv_cache_config) is not None
        and "glm-kpool-dcp-sharded" in get_dcp_pool_storage_formats(kv_cache_config)
    ):
        # Reused layers must reload the same KDA endpoint that Core admits.
        # A longer local tail leaves the last complete DCP page's state slot empty.
        allow_partial_hash_hits = False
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
