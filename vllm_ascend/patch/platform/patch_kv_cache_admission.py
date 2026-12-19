# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import functools
from collections.abc import Sequence

from vllm.v1.core.kv_cache_manager import KVCacheManager
from vllm.v1.core.kv_cache_utils import KVCacheBlock
from vllm.v1.core.single_type_kv_cache_manager import (
    ChunkedLocalAttentionManager,
    SingleTypeKVCacheManager,
    SlidingWindowManager,
)

from vllm_ascend.core.kv_cache.mamba_prefill_checkpoint_manager import prepare_prefill_checkpoint
from vllm_ascend.core.kv_cache_interface import is_prefix_cacheable

_ORIGINAL_CONNECTOR_LOOKUP = KVCacheManager.get_computed_blocks_for_connector


@functools.wraps(_ORIGINAL_CONNECTOR_LOOKUP)
def _get_computed_blocks_for_connector(self, request, max_cache_hit_length=None):
    result = _ORIGINAL_CONNECTOR_LOOKUP(self, request, max_cache_hit_length)
    blocks, local_tokens, _, diverged = result
    if not diverged:
        return result

    # A connector can supply a missing recurrent state at the resume point,
    # but a suffix transfer cannot supply window history before its start.
    # Use each manager's logical positions (including skipped NULL blocks):
    # a replicated draft need not share the full-attention DCP block size.
    for manager, table in zip(self.coordinator.single_type_managers, blocks.blocks, strict=True):
        if (
            isinstance(manager, SlidingWindowManager)
            and is_prefix_cacheable(manager.kv_cache_spec)
            and len(table) * manager.block_size < local_tokens
        ):
            return *self.get_computed_blocks(request, max_cache_hit_length), False
    return result


KVCacheManager.get_computed_blocks_for_connector = _get_computed_blocks_for_connector

_ORIGINAL_GET_NUM_BLOCKS_TO_ALLOCATE = SingleTypeKVCacheManager.get_num_blocks_to_allocate


def get_num_blocks_to_allocate(
    self: SingleTypeKVCacheManager,
    request_id: str,
    num_tokens: int,
    new_computed_blocks: Sequence[KVCacheBlock],
    total_computed_tokens: int,
    num_local_computed_tokens: int,
    num_tokens_main_model: int,
    apply_admission_cap: bool = False,
    prefill_end: int = 0,
) -> int:
    """Reserve capacity using only held blocks that this request can recycle."""
    cap = self.max_admission_blocks_per_request
    remaining_admission_blocks = None
    if apply_admission_cap and cap is not None:
        blocks = self.req_to_blocks.get(request_id, ())
        if blocks:
            # Requests can hold blocks without a num_cached_block entry when
            # prefix caching is disabled. Use the actual allocation state.
            # Releasing a shared block only drops this request's reference;
            # it does not return capacity to the pool. Scan the live suffix,
            # stopping before the potentially long NULL prefix.
            num_recyclable_blocks = 0
            for block in reversed(blocks):
                if block.is_null:
                    break
                num_recyclable_blocks += block.ref_cnt == 1
            remaining_admission_blocks = max(0, cap - num_recyclable_blocks)
        else:
            # First-time admission has no held table. Shift the cap past the
            # skipped prefix so long local/remote hits still reserve capacity.
            num_skipped_blocks = self.get_num_skipped_tokens(total_computed_tokens) // self.block_size
            num_tokens = min(num_tokens, (num_skipped_blocks + cap) * self.block_size)

        apply_admission_cap = False

    # Keep prefix-hit, eviction, CoW, and speculative-token accounting. For
    # existing requests the uncapped need also bounds the remaining tail.
    num_blocks = _ORIGINAL_GET_NUM_BLOCKS_TO_ALLOCATE(
        self,
        request_id,
        num_tokens,
        new_computed_blocks,
        total_computed_tokens,
        num_local_computed_tokens,
        num_tokens_main_model,
        apply_admission_cap=apply_admission_cap,
        prefill_end=prefill_end,
    )
    if remaining_admission_blocks is not None:
        return min(num_blocks, remaining_admission_blocks)
    return num_blocks


SlidingWindowManager.get_num_blocks_to_allocate = get_num_blocks_to_allocate
ChunkedLocalAttentionManager.get_num_blocks_to_allocate = get_num_blocks_to_allocate

_ORIGINAL_ALLOCATE_SLOTS = KVCacheManager.allocate_slots


@functools.wraps(_ORIGINAL_ALLOCATE_SLOTS)
def _allocate_slots_with_checkpoint_pages(
    self,
    request,
    num_new_tokens,
    num_new_computed_tokens=0,
    new_computed_blocks=None,
    num_lookahead_tokens=0,
    num_external_computed_tokens=0,
    delay_cache_blocks=False,
    num_encoder_tokens=0,
    full_sequence_must_fit=False,
    reserved_blocks=0,
    has_scheduled_reqs=True,
    skip_zeroing_group_ids=(),
):
    plans = getattr(self, "_mamba_prefill_checkpoint_plans", None)
    plan = plans.pop(request.request_id, None) if plans is not None else None
    if plan is not None:
        if num_new_computed_tokens != plan.query_start or num_new_tokens != plan.query_end - plan.query_start:
            raise RuntimeError("Prefill checkpoint admission geometry changed")
        reserved_blocks += plan.num_pages

    blocks = _ORIGINAL_ALLOCATE_SLOTS(
        self,
        request,
        num_new_tokens,
        num_new_computed_tokens=num_new_computed_tokens,
        new_computed_blocks=new_computed_blocks,
        num_lookahead_tokens=num_lookahead_tokens,
        num_external_computed_tokens=num_external_computed_tokens,
        delay_cache_blocks=delay_cache_blocks,
        num_encoder_tokens=num_encoder_tokens,
        full_sequence_must_fit=full_sequence_must_fit,
        reserved_blocks=reserved_blocks,
        has_scheduled_reqs=has_scheduled_reqs,
        skip_zeroing_group_ids=skip_zeroing_group_ids,
    )
    if blocks is not None and plan is not None:
        prepare_prefill_checkpoint(plan, request)
    return blocks


KVCacheManager.allocate_slots = _allocate_slots_with_checkpoint_pages
