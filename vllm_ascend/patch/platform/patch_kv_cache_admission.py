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

from vllm_ascend.core.gdn_prefill_checkpoint_blocks import (
    checkpoint_pages,
    gdn_checkpoint_step,
)
from vllm_ascend.core.kv_cache_compat import HAS_DETACHED_MAMBA_CHECKPOINTS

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
_ORIGINAL_FREE = KVCacheManager.free


@functools.wraps(_ORIGINAL_ALLOCATE_SLOTS)
def _allocate_slots_with_checkpoint_pages(self, request, num_new_tokens, *args, **kwargs):
    step = gdn_checkpoint_step.get()
    plan = None if step is None else step.plans.pop(request.request_id, None)
    if plan is None:
        return _ORIGINAL_ALLOCATE_SLOTS(self, request, num_new_tokens, *args, **kwargs)
    if kwargs.get("num_new_computed_tokens") != plan.query_start or num_new_tokens != plan.query_end - plan.query_start:
        raise RuntimeError("Prefill checkpoint admission geometry changed")
    # Keep the upstream estimator, allocation, and running-state CoW intact.
    kwargs["reserved_blocks"] = kwargs.get("reserved_blocks", 0) + plan.num_pages
    blocks = _ORIGINAL_ALLOCATE_SLOTS(self, request, num_new_tokens, *args, **kwargs)
    pages = checkpoint_pages(self)
    if blocks is None:
        pages.retry_native(plan.request_id)
        return None
    reservation = pages.reserve(plan)
    if reservation is None:
        raise RuntimeError("Admitted checkpoint pages unavailable")
    step.reservations.append(reservation)
    return blocks


@functools.wraps(_ORIGINAL_FREE)
def _free_with_checkpoint_pages(self, request):
    # An in-flight reservation remains held until its worker output drains.
    pages = getattr(self, "_ascend_gdn_prefill_checkpoint_blocks", None)
    if pages is not None:
        pages.cancel_request(request.request_id)
    return _ORIGINAL_FREE(self, request)


if not HAS_DETACHED_MAMBA_CHECKPOINTS:
    KVCacheManager.allocate_slots = _allocate_slots_with_checkpoint_pages
    KVCacheManager.free = _free_with_checkpoint_pages
