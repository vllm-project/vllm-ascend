# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from __future__ import annotations

from dataclasses import replace
from functools import wraps

from vllm.utils.math_utils import cdiv, round_down
from vllm.v1.core.block_pool import BlockPool
from vllm.v1.core.kv_cache_manager import KVCacheManager
from vllm.v1.core.kv_cache_utils import BlockHashList, KVCacheBlock, is_mamba_group
from vllm.v1.core.single_type_kv_cache_manager import DFlashSlidingWindowManager, FullAttentionManager
from vllm.v1.kv_cache_interface import ManagerConfig

from vllm_ascend.core.kv_cache_interface import AscendIndexerKPoolSpec
from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.layerwise.cache_planner import (
    get_layerwise_offload_config,
)
from vllm_ascend.utils import vllm_version_is


class _FineGrainedDFlashManager(DFlashSlidingWindowManager):
    supports_fine_grained_hash_lookup = True

    def cache_blocks(self, request, num_tokens, retention_interval=None, *, replay_boundaries):
        unit = self.block_pool.hash_block_size
        partial = self.cache_hit_alignment_tokens == unit < self.block_size
        if partial and retention_interval is not None:
            # Keep the coordinator's replay points at both fine and fallback alignment.
            hashed = len(request.block_hashes) * unit
            boundaries = replay_boundaries or (request.num_prompt_tokens,)
            alignments = (unit, self.scheduler_block_size)
            replay_boundaries = sorted({round_down(min(b, hashed), step) for b in boundaries for step in alignments})
        super().cache_blocks(request, num_tokens, retention_interval, replay_boundaries=replay_boundaries)
        if partial:
            FullAttentionManager._cache_partial_tail_block(self, request, num_tokens)

    def _has_partial_local_hit(self, new_computed_blocks, num_local_computed_tokens):
        partial = super()._has_partial_local_hit(new_computed_blocks, num_local_computed_tokens)
        return partial and not new_computed_blocks[-1].is_null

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

        # A shorter hit in another group must not move the draft window.
        assert dcp_world_size == 1 and alignment_tokens == block_pool.hash_block_size
        length = max_length if num_request_tokens is None else num_request_tokens
        limit = min(round_down(max_length, alignment_tokens), len(block_hashes) * alignment_tokens)
        end = cdiv(limit, block_size)
        first = min(end, max(0, length - cls.sliding_window_reach(manager_config)) // block_size)
        stride = block_size // alignment_tokens
        window_hashes = block_hashes[first * stride : end * stride]
        blocks, hit = FullAttentionManager.find_longest_cache_hit(window_hashes, (end - first) * block_size, *lookup)
        tables = tuple([block_pool.null_block] * first + group for group in blocks)
        return tables, min(limit, first * block_size + hit)


class _KPoolFullAttentionManager(FullAttentionManager):
    """Use scheduler-block-aligned lookup for sharded GLM KPool pages.

    A sharded KPool page cannot be restored from an arbitrary hash-granularity
    prefix when layerwise shared buffers are active.  Keep this policy on the
    manager that owns the group instead of changing the global coordinator's
    alignment or the scheduler's cache configuration.
    """

    supports_fine_grained_hash_lookup = False


def _disable_kpool_fine_grained_lookup(groups, vllm_config):
    """Bind the non-fine-grained manager only to GLM's pooled DCP group."""

    transfer = getattr(vllm_config, "kv_transfer_config", None)
    store = get_layerwise_offload_config(transfer)
    if store is None or store.get("backend") != "memcache":
        return groups

    updated = []
    for group in groups:
        is_kpool_group = (
            getattr(group, "dcp_sharded", False)
            and getattr(group, "manager_cls", None) is FullAttentionManager
            and any(isinstance(spec, AscendIndexerKPoolSpec) for spec in group.kv_cache_specs.values())
        )
        if is_kpool_group:
            group = replace(
                group,
                manager_config=replace(group.manager_config, manager_cls=_KPoolFullAttentionManager),
            )
        updated.append(group)
    return updated


def _get_computed_blocks_for_connector(self, request, max_cache_hit_length=None):
    """Backport vLLM #66132 for fine-grained DFlash hits on v0.35.0 and v0.36.0."""
    coordinator = self.coordinator
    if not (
        coordinator.enable_partial_hash_hits
        and coordinator.full_attention_group_id is not None
        and any(isinstance(manager, _FineGrainedDFlashManager) for manager in coordinator.single_type_managers)
        and self.prefix_cache_lookup_enabled(request)
    ):
        return _native_connector_lookup(self, request, max_cache_hit_length)

    limit = request.get_max_cache_hit_length(max_cache_hit_length)
    blocks, hits = coordinator.find_longest_cache_hit_per_group(request.block_hashes, limit, request.num_tokens)
    local = hits[coordinator.full_attention_group_id]
    # Only Mamba can lag without forcing a joint lookup for the shared boundary.
    for hit, group in zip(hits, self.kv_cache_config.kv_cache_groups, strict=True):
        if hit > local or (hit < local and group.prefix_cacheable and not is_mamba_group(group)):
            return *self.get_computed_blocks(request, limit), False
    return self.create_kv_cache_blocks(blocks), local, 0, min(hits) < local


from vllm_ascend.core.kv_cache_config_builder import AscendKVCacheConfigBuilder  # noqa: E402

_native_get_groups = AscendKVCacheConfigBuilder.get_kv_cache_groups


@wraps(_native_get_groups)
def _get_kv_cache_groups(self, vllm_config, *args, **kwargs):
    groups = _native_get_groups(self, vllm_config, *args, **kwargs)
    # An inferred GCD can equal an explicit unit. Only opt in for this engine's explicit setting.
    cache_config = getattr(vllm_config, "cache_config", None)
    if (
        not DFlashSlidingWindowManager.supports_fine_grained_hash_lookup
        and getattr(cache_config, "prefix_match_unit", None) is not None
    ):
        for group in groups:
            if group.manager_cls is DFlashSlidingWindowManager:
                group.manager_config = replace(group.manager_config, manager_cls=_FineGrainedDFlashManager)
    return _disable_kpool_fine_grained_lookup(groups, vllm_config)


AscendKVCacheConfigBuilder.get_kv_cache_groups = _get_kv_cache_groups  # type: ignore[method-assign]

if not DFlashSlidingWindowManager.supports_fine_grained_hash_lookup:
    if vllm_version_is("0.35.0") or vllm_version_is("0.36.0"):
        _native_connector_lookup = KVCacheManager.get_computed_blocks_for_connector
        KVCacheManager.get_computed_blocks_for_connector = _get_computed_blocks_for_connector
