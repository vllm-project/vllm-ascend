# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
from __future__ import annotations

import sys
from copy import copy
from math import lcm

import vllm.v1.core.kv_cache_coordinator as upstream
from vllm.v1.core.kv_cache_coordinator import get_kv_cache_coordinator as _native_factory
from vllm.v1.core.kv_cache_utils import KVCacheBlock
from vllm.v1.request import Request


def _verified_prefix(request: Request, scheduled: int, lookahead: int, page_size: int) -> int:
    params = request.kv_transfer_params
    if not lookahead or not params:
        return scheduled
    limit = params.get("_ascend_mtp_cache_limit")
    if params.get("_ascend_defer_mtp_tail_cache"):
        # A retry can import a private tail after an earlier replay decision.
        # Finishing the in-flight work cannot lift that publication limit.
        processed = request.num_computed_tokens - request.num_in_flight_tokens
        ready = max(0, processed - lookahead)
        limit = ready if limit is None else min(limit, ready)
    if limit is None:
        return scheduled
    if scheduled <= limit:
        return scheduled
    # A publication limit is not a computed Mamba checkpoint. Passing a
    # synthetic partial boundary to cache_blocks would schedule a copy of
    # a state that has already advanced, possibly even after its page retired.
    return limit // page_size * page_size


def _release_request(request: Request, lookahead: int, hash_size: int) -> Request:
    # Sparse Mamba retention may register the last decode boundary before
    # connector save or on free. Limit the hash chain without changing the request's
    # progress, shared hash list or the block tables used for cleanup.
    if not lookahead or not request.kv_transfer_params:
        return request
    hashed = len(request.block_hashes) * hash_size
    verified = _verified_prefix(request, hashed, lookahead, hash_size)
    if verified == hashed:
        return request
    view = copy(request)
    view.block_hashes = request.block_hashes[: verified // hash_size]
    return view


class _ReleaseGuard(upstream.KVCacheCoordinator):
    # v0.36.0 publishes retained Mamba states on free. Core main also
    # publishes them before connector save while the request still owns the blocks.
    if hasattr(upstream.KVCacheCoordinator, "cache_retained_blocks"):

        def cache_retained_blocks(self, request: Request) -> None:
            pool = self.block_pool
            super().cache_retained_blocks(
                _release_request(request, pool.num_hash_lookahead_tokens, pool.hash_block_size)
            )

    def free(self, request: Request) -> None:
        pool = self.block_pool
        super().free(_release_request(request, pool.num_hash_lookahead_tokens, pool.hash_block_size))

    def pop_blocks_for_free(self, request: Request) -> list[KVCacheBlock]:
        pool = self.block_pool
        return super().pop_blocks_for_free(
            _release_request(request, pool.num_hash_lookahead_tokens, pool.hash_block_size)
        )


class _AscendUnitaryKVCacheCoordinator(_ReleaseGuard, upstream.UnitaryKVCacheCoordinator):
    """Guard single-group draft pages that can cross a boundary on decode."""

    def cache_blocks(self, request: Request, num_computed_tokens: int) -> None:
        verified = _verified_prefix(
            request, num_computed_tokens, self.block_pool.num_hash_lookahead_tokens, self.block_size
        )
        super().cache_blocks(request, verified)


class AscendHybridKVCacheCoordinator(_ReleaseGuard, upstream.HybridKVCacheCoordinator):
    """Use native cache managers with Ascend's prefix lookup policy."""

    def cache_blocks(self, request: Request, num_computed_tokens: int) -> None:
        verified = _verified_prefix(
            request, num_computed_tokens, self.block_pool.num_hash_lookahead_tokens, self.scheduler_block_size
        )
        super().cache_blocks(request, verified)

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
upstream.UnitaryKVCacheCoordinator = _AscendUnitaryKVCacheCoordinator
upstream.HybridKVCacheCoordinator = AscendHybridKVCacheCoordinator
