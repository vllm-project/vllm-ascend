# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
from __future__ import annotations

import sys
from collections.abc import Sequence
from math import lcm
from typing import Any

import vllm.v1.core.kv_cache_coordinator as upstream
from vllm.utils.math_utils import cdiv
from vllm.v1.core.kv_cache_coordinator import get_kv_cache_coordinator as _native_factory

from vllm_ascend.core.kv_cache_interface import get_lossless_decoder_replay_bounds


class _LosslessDecoderReplayCacheGuard:
    """Prevent skipped and causal-warmup decoder/draft SWA blocks from caching.

    When lossless decoder SWA prefill replay is active, a request whose prefix
    hit does not reach ``win_start = num_prompt_tokens - window`` skips
    ``[0, win_start)`` in decoder SWA layers and runs a cold causal warmup ramp
    over ``[win_start, win_start + warmup_tokens)``. Advancing each guarded
    manager's ``num_cached_block`` past those blocks keeps the shared prefix
    cache strictly bit-exact while still caching the exact tail blocks.
    """

    def _get_lossless_decoder_groups(self) -> tuple[tuple[int, int, int], ...]:
        groups = getattr(self, "_lossless_decoder_groups", None)
        if groups is None:
            resolved: list[tuple[int, int, int]] = []
            for group_id, group in enumerate(self.kv_cache_config.kv_cache_groups):  # type: ignore[attr-defined]
                spec = getattr(group, "kv_cache_spec", None)
                if spec is None:
                    spec = getattr(group, "kv_cache_specs", None)
                if spec is not None:
                    window, warmup_tokens = get_lossless_decoder_replay_bounds(spec)
                    if window > 0:
                        resolved.append((group_id, window, warmup_tokens))
            groups = tuple(resolved)
            self._lossless_decoder_groups = groups
        return groups

    def allocate_new_computed_blocks(
        self,
        request_id: str,
        new_computed_blocks: tuple[Sequence[Any], ...],
        num_local_computed_tokens: int,
        num_external_computed_tokens: int,
        *args: Any,
        **kwargs: Any,
    ) -> None:
        super().allocate_new_computed_blocks(  # type: ignore[misc]
            request_id,
            new_computed_blocks,
            num_local_computed_tokens,
            num_external_computed_tokens,
            *args,
            **kwargs,
        )
        if not self._get_lossless_decoder_groups():
            return
        hits = getattr(self, "_lossless_replay_hit_tokens", None)
        if hits is None:
            hits = {}
            self._lossless_replay_hit_tokens = hits
        if request_id not in hits:
            hits[request_id] = num_local_computed_tokens + num_external_computed_tokens

    def cache_blocks(self, request: Any, num_computed_tokens: int) -> None:
        groups = self._get_lossless_decoder_groups()
        if groups:
            params = getattr(request, "sampling_params", None)
            keeps_rows = params is not None and (
                getattr(params, "prompt_logprobs", None) is not None
                or getattr(params, "prompt_logprob_token_ids", None) is not None
            )
            if not keeps_rows:
                hits = getattr(self, "_lossless_replay_hit_tokens", None)
                real_hit = hits.get(request.request_id, 0) if hits else 0
                prefill_ends = getattr(self, "_lossless_replay_prefill_ends", None)
                if prefill_ends is None:
                    prefill_ends = {}
                    self._lossless_replay_prefill_ends = prefill_ends
                eff_prefill_end = prefill_ends.get(request.request_id)
                if eff_prefill_end is None:
                    # On preemption resumption, DecoderReplayState warms the tail of
                    # P + O tokens (request.num_tokens), not the original prompt P.
                    # Snapshot once per admission so later decode blocks stay cacheable.
                    eff_prefill_end = (
                        getattr(request, "num_tokens", request.num_prompt_tokens)
                        if getattr(request, "num_preemptions", 0) > 0
                        else request.num_prompt_tokens
                    )
                    prefill_ends[request.request_id] = eff_prefill_end
                get_cacheable = getattr(self, "get_num_cacheable_tokens", None)
                cacheable_tokens = (
                    get_cacheable(num_computed_tokens) if get_cacheable is not None else num_computed_tokens
                )
                for group_id, window, warmup_tokens in groups:
                    if eff_prefill_end <= window:
                        continue
                    manager = self.single_type_managers[group_id]  # type: ignore[attr-defined]
                    if not manager.enable_caching:
                        continue
                    win_start = eff_prefill_end - window
                    if real_hit >= win_start:
                        continue
                    # Block b covers token indices [b * B, (b + 1) * B - 1].
                    # Warmup tokens occupy [win_start, win_start + warmup_tokens - 1],
                    # so the first exact token is at index `exact_start = win_start + warmup_tokens`.
                    # Block b is completely exact iff `b * B >= exact_start`, i.e.
                    # `b >= cdiv(exact_start, B)`. When `exact_start` is not
                    # block-aligned, block `exact_start // B` still contains warmup
                    # tokens and is skipped because `blocks[num_cached_block:num_full_blocks]`
                    # starts at index `num_cached_block`.
                    first_exact_block = cdiv(win_start + warmup_tokens, manager.block_size)
                    skip_to = min(cacheable_tokens // manager.block_size, first_exact_block)
                    if manager.num_cached_block.get(request.request_id, 0) < skip_to:
                        manager.num_cached_block[request.request_id] = skip_to
        super().cache_blocks(request, num_computed_tokens)  # type: ignore[misc]

    def _clear_lossless_replay_state(self, request: Any) -> None:
        request_id = request if isinstance(request, str) else request.request_id
        hits = getattr(self, "_lossless_replay_hit_tokens", None)
        if hits is not None:
            hits.pop(request_id, None)
        prefill_ends = getattr(self, "_lossless_replay_prefill_ends", None)
        if prefill_ends is not None:
            prefill_ends.pop(request_id, None)

    def pop_blocks_for_free(self, request: Any) -> Any:
        self._clear_lossless_replay_state(request)
        return super().pop_blocks_for_free(request)  # type: ignore[misc]

    def free(self, request: Any) -> None:
        self._clear_lossless_replay_state(request)
        super().free(request)  # type: ignore[misc]


class AscendHybridKVCacheCoordinator(_LosslessDecoderReplayCacheGuard, upstream.HybridKVCacheCoordinator):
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
