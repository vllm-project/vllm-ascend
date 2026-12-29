# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Platform bridge patch decoupling prefix hashing (H), compression-aligned
recovery (A), and physical page size (B) for local non-Mamba compressed hybrid
KV caches (e.g., DeepSeek-V4 C4/C128 + SWA on Ascend).

Design goals:
- Thin wrappers over upstream vLLM core methods: non-compressed, Mamba,
  connector-enabled, and KV-event paths delegate directly to upstream originals.
- Upgrade-safe symbol probing: if a future vLLM release (e.g., KV Cache Manager
  overhaul RFC #75715) removes or renames patched internals, `_apply_patch()`
  logs once and degrades cleanly to a no-op instead of failing at import time.
"""

from __future__ import annotations

import itertools
import math
import sys
from collections.abc import Sequence
from typing import Any

from vllm.logger import logger
from vllm.utils.math_utils import cdiv, round_down

from vllm_ascend.utils import vllm_version_is

try:
    import vllm.v1.core.block_pool as block_pool_mod
    import vllm.v1.core.kv_cache_coordinator as kv_cache_coordinator_mod
    import vllm.v1.core.kv_cache_manager as kv_cache_manager_mod
    import vllm.v1.core.kv_cache_utils as kv_cache_utils_mod
    import vllm.v1.core.sched.scheduler as scheduler_mod
    import vllm.v1.core.single_type_kv_cache_manager as single_type_mod
    import vllm.v1.kv_cache_interface as kv_cache_interface_mod
except ImportError:
    block_pool_mod = None  # type: ignore[assignment]
    kv_cache_coordinator_mod = None  # type: ignore[assignment]
    kv_cache_manager_mod = None  # type: ignore[assignment]
    kv_cache_utils_mod = None  # type: ignore[assignment]
    scheduler_mod = None  # type: ignore[assignment]
    single_type_mod = None  # type: ignore[assignment]
    kv_cache_interface_mod = None  # type: ignore[assignment]

_PATCH_MARKER = "_vllm_ascend_compressed_apc"
_ORIG_ATTR = "_vllm_ascend_compressed_apc_orig"


def _get_attr(obj: Any, attr: str) -> Any:
    return None if obj is None else getattr(obj, attr, None)


def _capture_original(obj: Any, attr: str) -> Any:
    """Capture original callable/property safely even across importlib.reload()."""
    current = _get_attr(obj, attr)
    if current is None:
        return None
    orig = getattr(current, _ORIG_ATTR, None)
    if orig is None:
        orig = getattr(getattr(current, "__func__", None), _ORIG_ATTR, None)
    return orig if orig is not None else current


def _mark_patched(fn: Any, original: Any) -> Any:
    target = fn.__func__ if isinstance(fn, classmethod) else fn
    setattr(target, _PATCH_MARKER, True)
    setattr(target, _ORIG_ATTR, original)
    return fn


def _find_method_owner(cls: Any, method_name: str) -> Any:
    if cls is None:
        return None
    for base in cls.__mro__:
        if method_name in base.__dict__:
            return base
    return cls


# Probe all volatile upstream symbols defensively so future vLLM refactors
# (e.g., #75715 removing block-based APC / partial_hash_hits) degrade cleanly.
_BlockPool = _get_attr(block_pool_mod, "BlockPool")
_KVCacheCoordinator = _get_attr(kv_cache_coordinator_mod, "KVCacheCoordinator")
_HybridKVCacheCoordinator = _get_attr(kv_cache_coordinator_mod, "HybridKVCacheCoordinator")
_KVCacheManager = _get_attr(kv_cache_manager_mod, "KVCacheManager")
_Scheduler = _get_attr(scheduler_mod, "Scheduler")
_SingleTypeKVCacheManager = _get_attr(single_type_mod, "SingleTypeKVCacheManager")
_FullAttentionManager = _get_attr(single_type_mod, "FullAttentionManager")
_MambaManager = _get_attr(single_type_mod, "MambaManager")
_SlidingWindowManager = _get_attr(single_type_mod, "SlidingWindowManager")

_BlockHashListWithBlockSize = _get_attr(kv_cache_utils_mod, "BlockHashListWithBlockSize")
_is_mamba_group = _get_attr(kv_cache_utils_mod, "is_mamba_group")
_partial_hash_hits_enabled = _get_attr(kv_cache_utils_mod, "partial_hash_hits_enabled")
_resolve_block_hashes = _get_attr(kv_cache_utils_mod, "resolve_block_hashes")
_resolve_dcp_kv_block_size = _get_attr(kv_cache_utils_mod, "resolve_dcp_kv_block_size")
_get_reusable_prefix_length = _get_attr(kv_cache_interface_mod, "get_reusable_prefix_length")

_SCHEDULER_HIT_OWNER = _find_method_owner(_Scheduler, "_get_local_prefix_cache_hit")
_ORIG_RESOLVE_KV_CACHE_BLOCK_SIZES = _capture_original(kv_cache_utils_mod, "resolve_kv_cache_block_sizes")
_ORIG_RESOLVE_CACHE_HIT_ALIGNMENT_TOKENS = _capture_original(kv_cache_utils_mod, "resolve_cache_hit_alignment_tokens")
_ORIG_BLOCK_POOL_CACHE_FULL_BLOCKS = _capture_original(_BlockPool, "cache_full_blocks")
_ORIG_BLOCK_POOL_CACHE_PARTIAL_BLOCK = _capture_original(_BlockPool, "cache_partial_block")
_ORIG_SINGLE_TYPE_CACHE_BLOCKS = _capture_original(_SingleTypeKVCacheManager, "cache_blocks")
_ORIG_FULL_ATTENTION_FIND_LONGEST_CACHE_HIT = _capture_original(_FullAttentionManager, "find_longest_cache_hit")
_ORIG_FULL_ATTENTION_CACHE_BLOCKS = _capture_original(_FullAttentionManager, "cache_blocks")
_ORIG_FULL_ATTENTION_CACHE_PARTIAL_TAIL_BLOCK = _capture_original(_FullAttentionManager, "_cache_partial_tail_block")
_ORIG_HYBRID_COORDINATOR_INIT = _capture_original(_HybridKVCacheCoordinator, "__init__")
_ORIG_HYBRID_FIND_LONGEST_CACHE_HIT = _capture_original(_HybridKVCacheCoordinator, "find_longest_cache_hit")
_ORIG_KV_CACHE_MANAGER_GET_COMPUTED_BLOCKS = _capture_original(_KVCacheManager, "get_computed_blocks")
_ORIG_SCHEDULER_GET_LOCAL_PREFIX_CACHE_HIT = _capture_original(_SCHEDULER_HIT_OWNER, "_get_local_prefix_cache_hit")


def _supports_compressed_partial_lookup(manager_cls: type[Any]) -> bool:
    """Only append-only FullAttentionManager subclasses qualify for sub-block recovery."""
    return (
        _FullAttentionManager is not None
        and issubclass(manager_cls, _FullAttentionManager)
        and bool(getattr(manager_cls, "supports_fine_grained_hash_lookup", False))
    )


def _compressed_partial_hit_alignment(
    kv_cache_groups: Sequence[Any],
    hash_block_size: int,
    dcp_world_size: int = 1,
    manager_classes: Sequence[type[Any]] | None = None,
) -> int | None:
    """Resolve sub-block cache-hit alignment A for non-Mamba compressed hybrid KV."""
    if dcp_world_size != 1 or len(kv_cache_groups) <= 1:
        return None
    if any(_is_mamba_group(group) for group in kv_cache_groups):
        return None

    classes = manager_classes if manager_classes is not None else [group.manager_cls for group in kv_cache_groups]
    compression_alignments = [
        tokens_per_state
        for group in kv_cache_groups
        if group.prefix_cacheable
        for spec in group.kv_cache_specs.values()
        if isinstance((tokens_per_state := getattr(spec, "tokens_per_state", 1)), int) and tokens_per_state > 1
    ]
    if not compression_alignments:
        return None

    group_block_sizes = [_resolve_dcp_kv_block_size(group, dcp_world_size) for group in kv_cache_groups]
    scheduler_block_size = math.lcm(*group_block_sizes)
    non_fine_grained_sizes = [
        block_size
        for group, manager_cls, block_size in zip(kv_cache_groups, classes, group_block_sizes)
        if group.prefix_cacheable and not _supports_compressed_partial_lookup(manager_cls)
    ]
    alignment = math.lcm(hash_block_size, *compression_alignments, *non_fine_grained_sizes)
    if alignment >= scheduler_block_size or alignment % hash_block_size != 0:
        return None

    has_sub_block_group = False
    for group, manager_cls, block_size in zip(kv_cache_groups, classes, group_block_sizes):
        if not group.prefix_cacheable or alignment % block_size == 0:
            continue
        if _supports_compressed_partial_lookup(manager_cls) and block_size > alignment and block_size % alignment == 0:
            has_sub_block_group = True
            continue
        return None
    return alignment if has_sub_block_group else None


def resolve_partial_hash_hit_alignment(
    kv_cache_groups: Sequence[Any],
    hash_block_size: int,
    dcp_world_size: int = 1,
    manager_classes: Sequence[type[Any]] | None = None,
    *,
    allow_compressed_partial_hits: bool = True,
) -> int | None:
    """Return sub-block prefix-cache hit alignment if enabled, else None."""
    if _partial_hash_hits_enabled(kv_cache_groups, hash_block_size, dcp_world_size, manager_classes):
        return hash_block_size
    if allow_compressed_partial_hits:
        return _compressed_partial_hit_alignment(kv_cache_groups, hash_block_size, dcp_world_size, manager_classes)
    return None


setattr(resolve_partial_hash_hit_alignment, _PATCH_MARKER, True)


def _compressed_partial_hits_allowed(vllm_config: Any) -> bool:
    """Gate compressed partial hits to local, non-event, safe-scheduling configs."""
    if getattr(vllm_config, "kv_transfer_config", None) is not None:
        return False
    if getattr(vllm_config, "kv_events_config", None) is not None:
        return False
    # v0.36.0 lacks upstream #73405 same-step priority preemption cache invalidation.
    sched_cfg = getattr(vllm_config, "scheduler_config", None)
    return not (vllm_version_is("0.36.0") and getattr(sched_cfg, "policy", "fcfs") == "priority")


def _patched_resolve_kv_cache_block_sizes(kv_cache_config: Any, vllm_config: Any) -> tuple[int, int]:
    groups = kv_cache_config.kv_cache_groups
    cache_config = vllm_config.cache_config
    dcp = vllm_config.parallel_config.decode_context_parallel_size
    if (
        len(groups) <= 1
        or not cache_config.enable_prefix_caching
        or not _compressed_partial_hits_allowed(vllm_config)
        or any(_is_mamba_group(g) for g in groups)
    ):
        return _ORIG_RESOLVE_KV_CACHE_BLOCK_SIZES(kv_cache_config, vllm_config)

    group_block_sizes = [_resolve_dcp_kv_block_size(g, dcp) for g in groups]
    scheduler_block_size = math.lcm(*group_block_sizes)
    hashing_sizes = [bs for group, bs in zip(groups, group_block_sizes) if group.prefix_cacheable] or group_block_sizes
    requested = cache_config.prefix_match_unit
    hash_block_size = requested if requested is not None else math.gcd(*hashing_sizes)
    if any(bs % hash_block_size != 0 for bs in hashing_sizes):
        return _ORIG_RESOLVE_KV_CACHE_BLOCK_SIZES(kv_cache_config, vllm_config)

    compressed_alignment = _compressed_partial_hit_alignment(groups, hash_block_size, dcp)
    if compressed_alignment is None:
        return _ORIG_RESOLVE_KV_CACHE_BLOCK_SIZES(kv_cache_config, vllm_config)

    logger.info_once("kv cache group sizes %s", tuple(group_block_sizes))
    logger.info_once("kv lcm block sizes %s", scheduler_block_size)
    if requested is not None and compressed_alignment != requested:
        raise ValueError(
            f"Invalid prefix_match_unit={requested}; compressed hybrid "
            f"prefix-cache hits for this layout land on {compressed_alignment} "
            f"tokens (group block sizes={group_block_sizes}). Unset "
            "prefix_match_unit so vLLM derives the hash and recovery "
            "granularity automatically."
        )
    return scheduler_block_size, hash_block_size


_mark_patched(_patched_resolve_kv_cache_block_sizes, _ORIG_RESOLVE_KV_CACHE_BLOCK_SIZES)


def _patched_resolve_cache_hit_alignment_tokens(
    kv_cache_config: Any,
    vllm_config: Any,
    scheduler_block_size: int,
    hash_block_size: int,
) -> int:
    groups = kv_cache_config.kv_cache_groups
    if (
        not vllm_config.cache_config.enable_prefix_caching
        or len(groups) <= 1
        or not _compressed_partial_hits_allowed(vllm_config)
    ):
        return _ORIG_RESOLVE_CACHE_HIT_ALIGNMENT_TOKENS(
            kv_cache_config, vllm_config, scheduler_block_size, hash_block_size
        )
    manager_classes = [group.manager_cls for group in groups]
    partial_alignment = resolve_partial_hash_hit_alignment(
        groups,
        hash_block_size,
        vllm_config.parallel_config.decode_context_parallel_size,
        manager_classes,
        allow_compressed_partial_hits=True,
    )
    if partial_alignment is not None:
        if partial_alignment != hash_block_size:
            logger.info_once(
                "kv compressed prefix-cache alignment %d (hash_block_size=%d, scheduler_block_size=%d)",
                partial_alignment,
                hash_block_size,
                scheduler_block_size,
            )
        return partial_alignment
    return _ORIG_RESOLVE_CACHE_HIT_ALIGNMENT_TOKENS(kv_cache_config, vllm_config, scheduler_block_size, hash_block_size)


_mark_patched(_patched_resolve_cache_hit_alignment_tokens, _ORIG_RESOLVE_CACHE_HIT_ALIGNMENT_TOKENS)


def _snapshot_block_hashes(pool: Any, blocks: Sequence[Any]) -> list[tuple[Any, Any, tuple[Any, ...]]]:
    saved: list[tuple[Any, Any, tuple[Any, ...]]] = []
    for blk in blocks:
        if not blk.is_null and blk.block_hash is not None:
            saved.append((blk, blk.block_hash, tuple(pool.cached_block_hashes_by_block.get(blk.block_id, ()))))
    return saved


def _restore_preserved_aliases(pool: Any, saved: Sequence[tuple[Any, Any, tuple[Any, ...]]]) -> None:
    for blk, old_primary, old_secondaries in saved:
        if blk.block_hash is None or blk.block_hash == old_primary:
            continue
        secondary = pool.cached_block_hashes_by_block.setdefault(blk.block_id, set())
        for old_hash in (old_primary, *old_secondaries):
            if old_hash != blk.block_hash and not pool.cached_block_hash_to_block.contain(old_hash, blk.block_id):
                secondary.add(old_hash)
                pool.cached_block_hash_to_block.insert(old_hash, blk)


def _block_pool_cache_full_blocks(
    self: Any,
    request: Any,
    blocks: list[Any],
    num_cached_blocks: int,
    num_full_blocks: int,
    block_size: int,
    kv_cache_group_id: int,
    *args: Any,
    **kwargs: Any,
) -> Any:
    if not getattr(self, "_keep_partial_hashes", False) or num_cached_blocks >= num_full_blocks:
        return _ORIG_BLOCK_POOL_CACHE_FULL_BLOCKS(
            self, request, blocks, num_cached_blocks, num_full_blocks, block_size, kv_cache_group_id, *args, **kwargs
        )
    saved = _snapshot_block_hashes(self, blocks[num_cached_blocks:num_full_blocks])
    res = _ORIG_BLOCK_POOL_CACHE_FULL_BLOCKS(
        self, request, blocks, num_cached_blocks, num_full_blocks, block_size, kv_cache_group_id, *args, **kwargs
    )
    if saved:
        _restore_preserved_aliases(self, saved)
    return res


_mark_patched(_block_pool_cache_full_blocks, _ORIG_BLOCK_POOL_CACHE_FULL_BLOCKS)


def _block_pool_cache_partial_block(
    self: Any,
    request: Any,
    block: Any,
    num_tokens: int,
    kv_cache_group_id: int,
    block_size: int,
    *args: Any,
    keep_existing_hashes: bool = False,
    **kwargs: Any,
) -> Any:
    if not keep_existing_hashes or block.is_null:
        return _ORIG_BLOCK_POOL_CACHE_PARTIAL_BLOCK(
            self, request, block, num_tokens, kv_cache_group_id, block_size, *args, **kwargs
        )
    saved = _snapshot_block_hashes(self, (block,))
    res = _ORIG_BLOCK_POOL_CACHE_PARTIAL_BLOCK(
        self, request, block, num_tokens, kv_cache_group_id, block_size, *args, **kwargs
    )
    if saved:
        _restore_preserved_aliases(self, saved)
    return res


_mark_patched(_block_pool_cache_partial_block, _ORIG_BLOCK_POOL_CACHE_PARTIAL_BLOCK)


def _single_type_cache_blocks(
    self: Any,
    request: Any,
    num_tokens: int,
    retention_interval: int | None = None,
    *,
    replay_boundaries: Sequence[int],
) -> None:
    if not getattr(self, "compressed_partial_hits", False):
        return _ORIG_SINGLE_TYPE_CACHE_BLOCKS(
            self, request, num_tokens, retention_interval, replay_boundaries=replay_boundaries
        )
    if type(self) is _SlidingWindowManager:
        sched_bs = self.scheduler_block_size
        extra: list[int] = list(replay_boundaries)
        for raw_pos in (
            *replay_boundaries,
            *((request.shared_prefix_boundary,) if request.shared_prefix_boundary else ()),
        ):
            fallback = (raw_pos // sched_bs) * sched_bs
            if fallback > 0:
                extra.append(fallback)
        return _ORIG_SINGLE_TYPE_CACHE_BLOCKS(self, request, num_tokens, retention_interval, replay_boundaries=extra)
    if isinstance(self, _FullAttentionManager) and self.cache_hit_alignment_tokens < self.block_size:
        prev = getattr(self.block_pool, "_keep_partial_hashes", False)
        self.block_pool._keep_partial_hashes = True
        try:
            return _ORIG_SINGLE_TYPE_CACHE_BLOCKS(
                self, request, num_tokens, retention_interval, replay_boundaries=replay_boundaries
            )
        finally:
            self.block_pool._keep_partial_hashes = prev
    return _ORIG_SINGLE_TYPE_CACHE_BLOCKS(
        self, request, num_tokens, retention_interval, replay_boundaries=replay_boundaries
    )


_mark_patched(_single_type_cache_blocks, _ORIG_SINGLE_TYPE_CACHE_BLOCKS)


@classmethod  # type: ignore[misc]
def _full_attention_find_longest_cache_hit(
    cls: type[Any],
    block_hashes: Any,
    max_length: int,
    kv_cache_group_ids: list[int],
    block_pool: Any,
    block_size: int,
    manager_config: Any,
    alignment_tokens: int,
    dcp_world_size: int = 1,
    num_request_tokens: int | None = None,
) -> tuple[tuple[list[Any], ...], int]:
    hash_block_size = block_pool.hash_block_size
    strided_compressed = (
        dcp_world_size == 1
        and hash_block_size < alignment_tokens < block_size
        and block_size % alignment_tokens == 0
        and alignment_tokens % hash_block_size == 0
        and not isinstance(block_hashes, _BlockHashListWithBlockSize)
    )
    if not strided_compressed:
        return _ORIG_FULL_ATTENTION_FIND_LONGEST_CACHE_HIT.__func__(
            cls,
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

    assert isinstance(block_hashes, Sequence)
    full_block_hashes = _BlockHashListWithBlockSize(block_hashes, hash_block_size, block_size)
    computed_blocks: tuple[list[Any], ...] = tuple([] for _ in range(len(kv_cache_group_ids)))
    for block_hash in itertools.islice(full_block_hashes, max_length // block_size):
        cached_block = block_pool.get_cached_block(block_hash, kv_cache_group_ids)
        if not cached_block:
            break
        for computed, cached in zip(computed_blocks, cached_block):
            computed.append(cached)
    hit_length = len(computed_blocks[0]) * block_size

    max_probe_tokens = min(
        hit_length + block_size - alignment_tokens,
        max_length,
        len(block_hashes) * hash_block_size,
    )
    max_aligned_tokens = (max_probe_tokens // alignment_tokens) * alignment_tokens
    for boundary_tokens in range(max_aligned_tokens, hit_length, -alignment_tokens):
        raw_idx = boundary_tokens // hash_block_size - 1
        cached_tail = block_pool.get_cached_block(block_hashes[raw_idx], kv_cache_group_ids)
        if not cached_tail:
            continue
        for computed, cached in zip(computed_blocks, cached_tail):
            computed.append(cached)
        hit_length = boundary_tokens
        break

    hit_length -= hit_length % alignment_tokens
    num_blocks = cdiv(hit_length, block_size)
    for computed in computed_blocks:
        del computed[num_blocks:]
    return computed_blocks, hit_length


_mark_patched(_full_attention_find_longest_cache_hit, _ORIG_FULL_ATTENTION_FIND_LONGEST_CACHE_HIT)


def _full_attention_cache_blocks(
    self: Any,
    request: Any,
    num_tokens: int,
    retention_interval: int | None = None,
    *,
    replay_boundaries: Sequence[int],
) -> None:
    if not getattr(self, "compressed_partial_hits", False):
        return _ORIG_FULL_ATTENTION_CACHE_BLOCKS(
            self, request, num_tokens, retention_interval, replay_boundaries=replay_boundaries
        )
    _SingleTypeKVCacheManager.cache_blocks(
        self, request, num_tokens, retention_interval=retention_interval, replay_boundaries=replay_boundaries
    )
    alignment_tokens = self.cache_hit_alignment_tokens
    if (
        alignment_tokens < self.block_size
        and self.block_size % alignment_tokens == 0
        and alignment_tokens % self.block_pool.hash_block_size == 0
    ):
        self._cache_partial_tail_block(request, num_tokens, replay_boundaries=replay_boundaries)


_mark_patched(_full_attention_cache_blocks, _ORIG_FULL_ATTENTION_CACHE_BLOCKS)


def _full_attention_cache_partial_tail_block(
    self: Any,
    request: Any,
    num_tokens: int,
    *,
    replay_boundaries: Sequence[int] = (),
) -> None:
    if not getattr(self, "compressed_partial_hits", False):
        return _ORIG_FULL_ATTENTION_CACHE_PARTIAL_TAIL_BLOCK(self, request, num_tokens)

    hash_block_size = self.block_pool.hash_block_size
    alignment_tokens = self.cache_hit_alignment_tokens
    max_hashed_tokens = len(request.block_hashes) * hash_block_size
    raw_candidates: list[int] = list(replay_boundaries)
    if not raw_candidates:
        raw_candidates.append(
            _get_reusable_prefix_length(
                request.num_prompt_tokens,
                num_hash_lookahead_tokens=self.block_pool.num_hash_lookahead_tokens,
                alignment_tokens=alignment_tokens,
            )
        )
    if request.shared_prefix_boundary:
        raw_candidates.append(request.shared_prefix_boundary)

    boundaries = {
        boundary
        for raw_pos in raw_candidates
        if 0 < (boundary := (min(raw_pos, max_hashed_tokens) // alignment_tokens) * alignment_tokens) <= num_tokens
        and boundary % self.block_size != 0
    }
    blocks = self.req_to_blocks[request.request_id]
    for boundary_tokens in sorted(boundaries):
        block_idx = boundary_tokens // self.block_size
        if block_idx < len(blocks):
            self.block_pool.cache_partial_block(
                request,
                blocks[block_idx],
                boundary_tokens,
                self.kv_cache_group_id,
                self.block_size,
                keep_existing_hashes=True,
            )


_mark_patched(_full_attention_cache_partial_tail_block, _ORIG_FULL_ATTENTION_CACHE_PARTIAL_TAIL_BLOCK)


def _hybrid_coordinator_init(
    self: Any,
    kv_cache_config: Any,
    max_model_len: int,
    max_in_flight_tokens: int,
    enable_caching: bool,
    enable_kv_cache_events: bool,
    dcp_world_size: int,
    scheduler_block_size: int,
    hash_block_size: int,
    metrics_collector: Any = None,
    num_hash_lookahead_tokens: int = 0,
    allow_partial_hash_hits: bool = True,
) -> None:
    _ORIG_HYBRID_COORDINATOR_INIT(
        self,
        kv_cache_config,
        max_model_len,
        max_in_flight_tokens,
        enable_caching,
        enable_kv_cache_events,
        dcp_world_size,
        scheduler_block_size,
        hash_block_size,
        metrics_collector=metrics_collector,
        num_hash_lookahead_tokens=num_hash_lookahead_tokens,
        allow_partial_hash_hits=allow_partial_hash_hits,
    )
    allow_compressed = not enable_kv_cache_events and (
        kv_cache_config.cache_hit_alignment_tokens is None
        or kv_cache_config.cache_hit_alignment_tokens < scheduler_block_size
    )
    self._partial_hash_hit_alignment = (
        resolve_partial_hash_hit_alignment(
            kv_cache_config.kv_cache_groups,
            hash_block_size,
            dcp_world_size,
            [type(manager) for manager in self.single_type_managers],
            allow_compressed_partial_hits=allow_compressed,
        )
        if allow_partial_hash_hits
        else None
    )
    self.enable_partial_hash_hits = self._partial_hash_hit_alignment is not None
    cache_hit_alignment_tokens = self._cache_hit_alignment_tokens
    mamba_partial = self.enable_partial_hash_hits and any(
        isinstance(m, _MambaManager) for m in self.single_type_managers
    )
    # AscendHybridKVCacheCoordinator may raise alignment via non-cacheable tail
    # compression LCM; disable compressed partial hits if it reaches scheduler_block_size.
    if not mamba_partial and self.enable_partial_hash_hits and cache_hit_alignment_tokens >= scheduler_block_size:
        self._partial_hash_hit_alignment = None
        self.enable_partial_hash_hits = False
        cache_hit_alignment_tokens = self._cache_hit_alignment_tokens
    self._cache_commit_alignment = 1 if mamba_partial else cache_hit_alignment_tokens
    self.enable_compressed_partial_hits = self.enable_partial_hash_hits and not mamba_partial
    for manager in self.single_type_managers:
        manager.compressed_partial_hits = self.enable_compressed_partial_hits
        manager.cache_hit_alignment_tokens = cache_hit_alignment_tokens
        manager.scheduler_block_size = scheduler_block_size
    self._can_short_circuit_miss = self.enable_compressed_partial_hits and all(
        type(m) in (_FullAttentionManager, _SlidingWindowManager) for m in self.single_type_managers
    )


_mark_patched(_hybrid_coordinator_init, _ORIG_HYBRID_COORDINATOR_INIT)


def _hybrid_find_longest_cache_hit(
    self: Any,
    block_hashes: list[Any],
    max_cache_hit_length: int,
    num_request_tokens: int | None = None,
) -> tuple[tuple[list[Any], ...], int, int]:
    if getattr(self, "_can_short_circuit_miss", False) and self.attention_groups:
        first_group = self.attention_groups[0]
        alignment = self._cache_hit_alignment_tokens
        if first_group.manager_cls is _FullAttentionManager and first_group.block_size <= alignment:
            first_idx = first_group.block_size // self.hash_block_size - 1
            pool = self.single_type_managers[first_group.group_ids[0]].block_pool
            if (
                max_cache_hit_length < alignment
                or first_idx >= len(block_hashes)
                or not pool.get_cached_block(block_hashes[first_idx], first_group.group_ids)
            ):
                return tuple([] for _ in range(len(self.kv_cache_config.kv_cache_groups))), 0, 0
    return _ORIG_HYBRID_FIND_LONGEST_CACHE_HIT(self, block_hashes, max_cache_hit_length, num_request_tokens)


_mark_patched(_hybrid_find_longest_cache_hit, _ORIG_HYBRID_FIND_LONGEST_CACHE_HIT)


@property  # type: ignore[misc]
def _hybrid_cache_hit_alignment_tokens(self: Any) -> int:
    partial_alignment = getattr(self, "_partial_hash_hit_alignment", None)
    if partial_alignment is not None:
        return partial_alignment
    return self.hash_block_size if self.enable_partial_hash_hits else self.scheduler_block_size


def _hybrid_get_num_cacheable_tokens(self: Any, num_computed_tokens: int) -> int:
    commit_alignment = getattr(self, "_cache_commit_alignment", None)
    if commit_alignment is not None:
        return round_down(num_computed_tokens, commit_alignment)
    if self.enable_partial_hash_hits:
        return num_computed_tokens
    return round_down(num_computed_tokens, self.scheduler_block_size)


def _build_first_step_spec(scheduler: Any) -> tuple[Any, ...]:
    eff_threshold_fn = getattr(scheduler, "_effective_long_prefill_threshold", None)
    get_counts_fn = getattr(scheduler, "get_request_counts", None)
    reqs = getattr(scheduler, "requests", None)
    if callable(eff_threshold_fn) and isinstance(reqs, dict):
        long_prefill_threshold = eff_threshold_fn(len(reqs))
    elif callable(eff_threshold_fn) and callable(get_counts_fn):
        long_prefill_threshold = eff_threshold_fn(sum(get_counts_fn()))
    else:
        long_prefill_threshold = 0
    num_spec = getattr(scheduler, "num_spec_tokens", 0)
    num_sampled = getattr(scheduler, "num_sampled_tokens_per_step", 1)
    can_pad_spec = (
        not getattr(scheduler, "running", None)
        and num_spec > 0
        and getattr(scheduler, "dynamic_sd_lookup", None) is None
        and num_sampled > 0
    )
    clip_fn = getattr(scheduler, "_clip_prefill_chunk_end", None)
    return (
        getattr(scheduler, "max_num_scheduled_tokens", 0),
        long_prefill_threshold,
        getattr(scheduler, "num_lookahead_tokens", 0),
        1 + num_spec if can_pad_spec else 0,
        num_sampled,
        clip_fn if callable(clip_fn) else None,
    )


def _kv_cache_manager_partial_hit_exceeds_pool_capacity(
    self: Any,
    request: Any,
    computed_blocks: tuple[list[Any], ...],
    num_new_computed_tokens: int,
    num_extra_tokens: int = 0,
    first_step_spec: tuple[Any, ...] | None = None,
    shared_prefix_boundary: int = 0,
) -> bool:
    if num_new_computed_tokens <= 0:
        return False
    num_local = request.num_computed_tokens + num_new_computed_tokens
    if not any(
        manager.compressed_partial_hits and manager._has_partial_local_hit(blocks, num_local)
        for manager, blocks in zip(self.coordinator.single_type_managers, computed_blocks)
    ):
        return False
    total_usable = self.block_pool.num_gpu_blocks - 1
    full_num_tokens = min(request.num_tokens, self.max_model_len)
    prefill_end = max(request.num_prompt_tokens, request.num_tokens - 1)
    needed_with_cow = self.coordinator.get_num_blocks_to_allocate(
        request_id=request.request_id,
        num_tokens=min(full_num_tokens + num_extra_tokens, self.max_model_len),
        new_computed_blocks=computed_blocks,
        num_encoder_tokens=0,
        total_computed_tokens=num_local,
        num_local_computed_tokens=num_local,
        num_tokens_main_model=full_num_tokens,
        apply_admission_cap=True,
        prefill_end=prefill_end,
        num_prompt_tokens=request.num_prompt_tokens,
    )
    if needed_with_cow > total_usable or first_step_spec is None:
        return needed_with_cow > total_usable

    max_scheduled, long_prefill_threshold, num_lookahead, padded_decode_tokens, num_sampled, clip_fn = first_step_spec
    remaining = request.num_tokens - num_local
    if max_scheduled <= 0 or remaining <= 0:
        return False
    if (
        padded_decode_tokens > 0
        and remaining == 1
        and padded_decode_tokens <= max_scheduled
        and num_local + padded_decode_tokens + num_sampled <= self.max_model_len
    ):
        num_new_tokens = padded_decode_tokens
    else:
        num_new_tokens = min(
            long_prefill_threshold if 0 < long_prefill_threshold < remaining else remaining,
            max_scheduled,
        )
        if clip_fn is not None:
            num_new_tokens = clip_fn(request, num_local, num_new_tokens)
    if num_new_tokens <= 0:
        return False

    first_main = num_local + num_new_tokens
    first_step_kwargs: dict[str, Any] = {}
    if not vllm_version_is("0.36.0"):
        replay_fn = getattr(kv_cache_coordinator_mod, "replay_boundaries", None)
        first_step_kwargs["reachable_boundaries"] = (
            (*replay_fn(request.num_prompt_tokens, self.block_pool.num_hash_lookahead_tokens), shared_prefix_boundary)
            if callable(replay_fn)
            else (shared_prefix_boundary,)
        )
    needed_first_step = self.coordinator.get_num_blocks_to_allocate(
        request_id=request.request_id,
        num_tokens=min(first_main + num_lookahead, self.max_model_len),
        new_computed_blocks=computed_blocks,
        num_encoder_tokens=0,
        total_computed_tokens=num_local,
        num_local_computed_tokens=num_local,
        num_tokens_main_model=first_main,
        apply_admission_cap=False,
        prefill_end=prefill_end,
        num_prompt_tokens=request.num_prompt_tokens,
        **first_step_kwargs,
    )
    return needed_first_step > total_usable


def _kv_cache_manager_get_computed_blocks(
    self: Any,
    request: Any,
    max_cache_hit_length: int | None = None,
    num_extra_tokens: int = 0,
    *,
    _first_step_spec: tuple[Any, ...] | None = None,
) -> tuple[Any, int, int]:
    blocks, num_new_computed_tokens, shared_prefix_boundary = _ORIG_KV_CACHE_MANAGER_GET_COMPUTED_BLOCKS(
        self, request, max_cache_hit_length
    )
    if not getattr(self.coordinator, "enable_compressed_partial_hits", False):
        return blocks, num_new_computed_tokens, shared_prefix_boundary

    sched_bs = self.coordinator.scheduler_block_size
    while (
        num_new_computed_tokens > 0
        and (request.num_computed_tokens + num_new_computed_tokens) % sched_bs != 0
        and self._partial_hit_exceeds_pool_capacity(
            request,
            blocks.blocks,
            num_new_computed_tokens,
            num_extra_tokens,
            first_step_spec=_first_step_spec,
            shared_prefix_boundary=shared_prefix_boundary,
        )
    ):
        whole_block_cap = round_down(num_new_computed_tokens, sched_bs)
        if whole_block_cap >= num_new_computed_tokens:
            whole_block_cap -= sched_bs
        if whole_block_cap <= 0:
            return self.empty_kv_cache_blocks, 0, 0
        blocks, num_new_computed_tokens, shared_prefix_boundary = _ORIG_KV_CACHE_MANAGER_GET_COMPUTED_BLOCKS(
            self, request, whole_block_cap
        )
    return blocks, num_new_computed_tokens, shared_prefix_boundary


_mark_patched(_kv_cache_manager_get_computed_blocks, _ORIG_KV_CACHE_MANAGER_GET_COMPUTED_BLOCKS)


@property  # type: ignore[misc]
def _kv_cache_manager_enable_compressed_partial_hits(self: Any) -> bool:
    return bool(getattr(self.coordinator, "enable_compressed_partial_hits", False))


def _scheduler_get_local_prefix_cache_hit(
    self: Any,
    request: Any,
    max_cache_hit_length: int | None = None,
) -> tuple[Any, int, int, bool]:
    if self.connector is not None or not getattr(self.kv_cache_manager, "enable_compressed_partial_hits", False):
        return _ORIG_SCHEDULER_GET_LOCAL_PREFIX_CACHE_HIT(self, request, max_cache_hit_length)

    first_step_spec = _build_first_step_spec(self)
    max_scheduled = first_step_spec[0]
    num_spec = getattr(self, "num_spec_tokens", 0)
    eff_threshold = first_step_spec[1]
    # Upstream Scheduler.schedule() on v0.36.0/main pads a 1-token tail to
    # (1 + num_spec): a smaller long_prefill_token_threshold clips it and trips
    # the spec-decode assertion, while a smaller max_num_scheduled_tokens stalls
    # permanently. Avoid leaving a 1-token tail in either regime.
    if (
        num_spec > 0
        and getattr(self, "dynamic_sd_lookup", None) is None
        and getattr(self, "num_sampled_tokens_per_step", 1) > 0
        and request.num_tokens >= 2
        and ((0 < eff_threshold < 1 + num_spec) or (0 < max_scheduled < 1 + num_spec))
    ):
        safe_cap = request.num_tokens - 2
        max_cache_hit_length = safe_cap if max_cache_hit_length is None else min(max_cache_hit_length, safe_cap)

    extra_tokens = max(
        getattr(self, "num_lookahead_tokens", 0),
        getattr(self, "_decode_step_tokens", 0) if getattr(self, "scheduler_reserve_full_isl", False) else 0,
    )
    get_computed = self.kv_cache_manager.get_computed_blocks
    if getattr(get_computed, _PATCH_MARKER, False):
        blocks, num_local, shared_prefix_boundary = get_computed(
            request,
            max_cache_hit_length,
            num_extra_tokens=extra_tokens,
            _first_step_spec=first_step_spec,
        )
    else:
        blocks, num_local, shared_prefix_boundary = get_computed(request, max_cache_hit_length)
    return blocks, num_local, shared_prefix_boundary, False


_mark_patched(_scheduler_get_local_prefix_cache_hit, _ORIG_SCHEDULER_GET_LOCAL_PREFIX_CACHE_HIT)


def _rebind_imported_symbol(attr_name: str, original: Any, replacement: Any) -> None:
    if original is None:
        return
    for name, mod in list(sys.modules.items()):
        if mod is None or not name.startswith(("vllm.", "vllm_ascend.")):
            continue
        mod_dict = getattr(mod, "__dict__", None)
        if isinstance(mod_dict, dict) and attr_name in mod_dict and mod_dict[attr_name] is original:
            try:
                setattr(mod, attr_name, replacement)
            except (AttributeError, TypeError):
                continue


def _apply_patch() -> bool:
    """Install compressed hybrid partial APC wrappers if upstream is compatible."""
    required = (
        _BlockPool,
        _KVCacheCoordinator,
        _HybridKVCacheCoordinator,
        _KVCacheManager,
        _Scheduler,
        _SingleTypeKVCacheManager,
        _FullAttentionManager,
        _MambaManager,
        _SlidingWindowManager,
        _BlockHashListWithBlockSize,
        _is_mamba_group,
        _partial_hash_hits_enabled,
        _resolve_block_hashes,
        _resolve_dcp_kv_block_size,
        _get_reusable_prefix_length,
        _ORIG_RESOLVE_KV_CACHE_BLOCK_SIZES,
        _ORIG_RESOLVE_CACHE_HIT_ALIGNMENT_TOKENS,
        _ORIG_BLOCK_POOL_CACHE_FULL_BLOCKS,
        _ORIG_BLOCK_POOL_CACHE_PARTIAL_BLOCK,
        _ORIG_SINGLE_TYPE_CACHE_BLOCKS,
        _ORIG_FULL_ATTENTION_FIND_LONGEST_CACHE_HIT,
        _ORIG_FULL_ATTENTION_CACHE_BLOCKS,
        _ORIG_FULL_ATTENTION_CACHE_PARTIAL_TAIL_BLOCK,
        _ORIG_HYBRID_COORDINATOR_INIT,
        _ORIG_HYBRID_FIND_LONGEST_CACHE_HIT,
        _ORIG_KV_CACHE_MANAGER_GET_COMPUTED_BLOCKS,
        _ORIG_SCHEDULER_GET_LOCAL_PREFIX_CACHE_HIT,
    )
    if any(sym is None for sym in required):
        logger.warning_once(
            "Skipping Ascend compressed hybrid prefix-cache patch: required upstream vLLM core symbols are unavailable."
        )
        return False

    existing = getattr(kv_cache_utils_mod, "resolve_partial_hash_hit_alignment", None)
    if existing is not None:
        return bool(getattr(existing, _PATCH_MARKER, False))
    if not hasattr(_BlockPool, "is_block_unmaterialized"):
        logger.warning_once(
            "Skipping Ascend compressed hybrid prefix-cache patch: upstream BlockPool lacks is_block_unmaterialized."
        )
        return False

    kv_cache_utils_mod._supports_compressed_partial_lookup = _supports_compressed_partial_lookup  # type: ignore[attr-defined]
    kv_cache_utils_mod._compressed_partial_hit_alignment = _compressed_partial_hit_alignment  # type: ignore[attr-defined]
    kv_cache_utils_mod.resolve_partial_hash_hit_alignment = resolve_partial_hash_hit_alignment  # type: ignore[attr-defined]
    kv_cache_utils_mod.resolve_kv_cache_block_sizes = _patched_resolve_kv_cache_block_sizes
    kv_cache_utils_mod.resolve_cache_hit_alignment_tokens = _patched_resolve_cache_hit_alignment_tokens
    _rebind_imported_symbol(
        "resolve_kv_cache_block_sizes",
        _ORIG_RESOLVE_KV_CACHE_BLOCK_SIZES,
        _patched_resolve_kv_cache_block_sizes,
    )
    _rebind_imported_symbol(
        "resolve_cache_hit_alignment_tokens",
        _ORIG_RESOLVE_CACHE_HIT_ALIGNMENT_TOKENS,
        _patched_resolve_cache_hit_alignment_tokens,
    )

    _BlockPool.cache_full_blocks = _block_pool_cache_full_blocks
    _BlockPool.cache_partial_block = _block_pool_cache_partial_block

    _SingleTypeKVCacheManager.compressed_partial_hits = False
    _SingleTypeKVCacheManager.cache_blocks = _single_type_cache_blocks
    _FullAttentionManager.find_longest_cache_hit = _full_attention_find_longest_cache_hit
    _FullAttentionManager.cache_blocks = _full_attention_cache_blocks
    _FullAttentionManager._cache_partial_tail_block = _full_attention_cache_partial_tail_block

    _KVCacheCoordinator.enable_compressed_partial_hits = False
    _HybridKVCacheCoordinator._partial_hash_hit_alignment = None
    _HybridKVCacheCoordinator._cache_commit_alignment = None
    _HybridKVCacheCoordinator._can_short_circuit_miss = False
    _HybridKVCacheCoordinator.__init__ = _hybrid_coordinator_init
    _HybridKVCacheCoordinator.find_longest_cache_hit = _hybrid_find_longest_cache_hit
    _HybridKVCacheCoordinator._cache_hit_alignment_tokens = _hybrid_cache_hit_alignment_tokens
    _HybridKVCacheCoordinator.get_num_cacheable_tokens = _hybrid_get_num_cacheable_tokens

    _KVCacheManager.enable_compressed_partial_hits = _kv_cache_manager_enable_compressed_partial_hits
    _KVCacheManager._partial_hit_exceeds_pool_capacity = _kv_cache_manager_partial_hit_exceeds_pool_capacity
    _KVCacheManager.get_computed_blocks = _kv_cache_manager_get_computed_blocks

    hit_owner = _find_method_owner(_Scheduler, "_get_local_prefix_cache_hit")
    hit_owner._get_local_prefix_cache_hit = _scheduler_get_local_prefix_cache_hit
    if _Scheduler is not hit_owner and "_get_local_prefix_cache_hit" in _Scheduler.__dict__:
        _Scheduler._get_local_prefix_cache_hit = _scheduler_get_local_prefix_cache_hit
    return True


_PATCH_APPLIED = _apply_patch()
