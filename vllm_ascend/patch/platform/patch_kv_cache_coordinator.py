# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
from __future__ import annotations

import sys
from math import lcm

import vllm.v1.core.kv_cache_coordinator as upstream
from vllm.v1.core.kv_cache_coordinator import get_kv_cache_coordinator as _native_factory

from vllm_ascend.utils import vllm_version_is


def _add_deferred_device_blocks(coordinator, deferred_blocks):
    # Deferred packed indexer pages pin device slabs without being blocks of
    # the device pool. Include slabs only those pages still reference so the
    # device pool can tell they are eligible for reset.
    extra = []
    for manager in coordinator.single_type_managers:
        deferred_device_blocks = getattr(manager.block_pool, "deferred_device_blocks", None)
        if deferred_device_blocks is not None:
            extra.extend(deferred_device_blocks(deferred_blocks))
    if extra:
        deferred_blocks = [*deferred_blocks, *extra]
    return deferred_blocks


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

    if not vllm_version_is("0.36.0"):

        def reset_prefix_cache(self, deferred_blocks=()):
            return super().reset_prefix_cache(_add_deferred_device_blocks(self, deferred_blocks))


if not vllm_version_is("0.36.0"):
    _native_no_prefix_reset = upstream.KVCacheCoordinatorNoPrefixCache.reset_prefix_cache

    def _reset_no_prefix_cache(self, deferred_blocks=()):
        return _native_no_prefix_reset(self, _add_deferred_device_blocks(self, deferred_blocks))

    upstream.KVCacheCoordinatorNoPrefixCache.reset_prefix_cache = _reset_no_prefix_cache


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
