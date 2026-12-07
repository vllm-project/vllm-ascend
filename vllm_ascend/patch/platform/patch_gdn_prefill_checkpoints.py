# SPDX-License-Identifier: Apache-2.0
"""Detached checkpoint scheduling for vLLM cores before #70994."""

import functools

from vllm.v1.core.kv_cache_manager import KVCacheManager
from vllm.v1.core.sched import scheduler as upstream_scheduler
from vllm.v1.core.sched.scheduler import Scheduler
from vllm.v1.core.single_type_kv_cache_manager import MambaManager
from vllm.v1.kv_cache_interface import MambaSpec
from vllm.v1.request import Request

from vllm_ascend.core.kv_cache.mamba_prefill_checkpoint_manager import (
    MambaPrefillCheckpointPlan,
    discard_checkpoint,
    prepare_prefill_checkpoint,
    take_mamba_prefill_checkpoints,
)
from vllm_ascend.core.kv_cache_compat import get_group_layout
from vllm_ascend.patch.platform.patch_mamba_config import _get_sparse_index_kpool

_original_mamba_block_aligned_split = Scheduler._mamba_block_aligned_split
_ORIGINAL_ALLOCATE_SLOTS = KVCacheManager.allocate_slots
_original_schedule = Scheduler.schedule
_original_checkpoint_valid = upstream_scheduler.is_mamba_prefill_checkpoint_valid


def _select_mamba_prefill_checkpoint(
    scheduler: Scheduler, request: Request, start: int, end: int
) -> MambaPrefillCheckpointPlan | None:
    if (
        not scheduler.mamba_has_prefill_checkpoint_blocks
        or not scheduler.mamba_partial_cache_hit
        or scheduler.vllm_config.kv_transfer_config is not None
        or request.num_computed_tokens
        or request.has_encoder_inputs
        or request.shared_prefix_boundary
        or not 0 < start < end == request.num_prompt_tokens == request.num_tokens
    ):
        return None
    hash_size = scheduler.hash_block_size
    alignment = scheduler.mamba_prefill_checkpoint_alignment
    reusable_tokens = max(0, end - max(1, scheduler.num_hash_lookahead_tokens))
    position = reusable_tokens // hash_size * hash_size
    block_size = scheduler.cache_config.block_size
    if (
        not alignment
        or start % hash_size
        or not start + hash_size <= position < end
        or (position - start) % alignment
        or _original_checkpoint_valid(start, end, position, hash_size, block_size, alignment)
    ):
        return None
    groups = []
    for group_id, group in enumerate(scheduler.kv_cache_config.kv_cache_groups):
        spec = get_group_layout(group)
        if isinstance(spec, MambaSpec):
            if (
                spec.mamba_type.name != "GDN_ATTN"
                or not spec.num_prefill_checkpoint_blocks
                or spec.prefill_checkpoint_alignment != alignment
            ):
                return None
            groups.append(scheduler.kv_cache_manager.coordinator.single_type_managers[group_id])
    if not groups or scheduler.kv_cache_manager.block_pool.get_num_free_blocks() <= len(groups):
        return None
    return MambaPrefillCheckpointPlan(request.request_id, start, end, position, tuple(groups))


@functools.wraps(_original_schedule)
def _schedule_with_checkpoint_pages(self: Scheduler, *args, **kwargs):
    if not getattr(self, "mamba_partial_cache_hit", False) or not getattr(
        self, "mamba_has_prefill_checkpoint_blocks", False
    ):
        return _original_schedule(self, *args, **kwargs)
    manager = self.kv_cache_manager
    manager._mamba_prefill_checkpoint_plans = {}
    # Release advances sched_step_seq inside schedule() for deferred frees.
    fence_seq = self.sched_step_seq + 1
    try:
        output = _original_schedule(self, *args, **kwargs)
        checkpoints, retained = take_mamba_prefill_checkpoints(manager, output.num_scheduled_tokens)
        if retained:
            try:
                setattr(output, "mamba_prefill_checkpoints", checkpoints)  # noqa: B010
            except BaseException:
                for block in retained:
                    manager.block_pool._maybe_evict_cached_block(block)
                manager.block_pool.free_blocks(retained)
                raise
            self._free_cow_retained_blocks(retained, fence_seq)
        return output
    except BaseException:
        take_mamba_prefill_checkpoints(manager, {})
        raise
    finally:
        manager._mamba_prefill_checkpoint_plans = None


@functools.wraps(_original_mamba_block_aligned_split)
def _split_with_checkpoint_plan(
    self, request, num_new_tokens, num_new_local_computed_tokens=0, num_external_computed_tokens=0
):
    plans = getattr(self.kv_cache_manager, "_mamba_prefill_checkpoint_plans", None)
    if (
        plans is not None
        and not num_external_computed_tokens
        and _get_sparse_index_kpool(self.vllm_config.model_config) is None
    ):
        plan = _select_mamba_prefill_checkpoint(
            self, request, num_new_local_computed_tokens, num_new_local_computed_tokens + num_new_tokens
        )
        if plan is not None:
            plans[request.request_id] = plan
            return num_new_tokens
    return _original_mamba_block_aligned_split(
        self, request, num_new_tokens, num_new_local_computed_tokens, num_external_computed_tokens
    )


_original_pop_blocks_for_free = MambaManager.pop_blocks_for_free


def _pop_blocks_for_free(self, request_id):
    pending = getattr(self, "_pending_prefill_checkpoints", None)
    if pending and (checkpoint := pending.pop(request_id, None)) is not None:
        discard_checkpoint(self, checkpoint[1])
    return _original_pop_blocks_for_free(self, request_id)


# Release may have registered the base class before installing the Ascend subclass.
MambaManager.pop_blocks_for_free = _pop_blocks_for_free


@functools.wraps(_ORIGINAL_ALLOCATE_SLOTS)
def _allocate_slots_with_checkpoint_pages(self, request, num_new_tokens, *args, **kwargs):
    plans = getattr(self, "_mamba_prefill_checkpoint_plans", None)
    if plans is None or (plan := plans.pop(request.request_id, None)) is None:
        return _ORIGINAL_ALLOCATE_SLOTS(self, request, num_new_tokens, *args, **kwargs)
    if kwargs.get("num_new_computed_tokens") != plan.query_start or num_new_tokens != plan.query_end - plan.query_start:
        raise RuntimeError("Prefill checkpoint admission geometry changed")
    # Keep the upstream estimator, allocation, and running-state CoW intact.
    kwargs["reserved_blocks"] = kwargs.get("reserved_blocks", 0) + plan.num_pages
    blocks = _ORIGINAL_ALLOCATE_SLOTS(self, request, num_new_tokens, *args, **kwargs)
    if blocks is None:
        return None
    prepare_prefill_checkpoint(plan, request)
    return blocks


KVCacheManager.allocate_slots = _allocate_slots_with_checkpoint_pages
Scheduler.schedule = _schedule_with_checkpoint_pages
Scheduler._mamba_block_aligned_split = _split_with_checkpoint_plan
