# SPDX-License-Identifier: Apache-2.0
"""Detached checkpoint scheduling for vLLM cores before #70994."""

import functools

from vllm.v1.core.kv_cache_manager import KVCacheManager
from vllm.v1.core.sched import scheduler as upstream_scheduler
from vllm.v1.core.sched.scheduler import Scheduler
from vllm.v1.kv_cache_interface import MambaSpec
from vllm.v1.outputs import ModelRunnerOutput
from vllm.v1.request import Request

from vllm_ascend.core.gdn_prefill_checkpoint_blocks import (
    GDNPrefillCheckpointGroup,
    GDNPrefillCheckpointPlan,
    GDNPrefillCheckpointStep,
    checkpoint_pages,
    gdn_checkpoint_step,
)
from vllm_ascend.core.kv_cache_compat import get_group_layout

_original_mamba_block_aligned_split = Scheduler._mamba_block_aligned_split
_ORIGINAL_ALLOCATE_SLOTS = KVCacheManager.allocate_slots
_ORIGINAL_FREE = KVCacheManager.free
_original_schedule = Scheduler.schedule
_original_update = Scheduler.update_from_output
_original_checkpoint_valid = upstream_scheduler.is_mamba_prefill_checkpoint_valid


def _plan_gdn_checkpoint(
    scheduler: Scheduler, request: Request, start: int, end: int
) -> GDNPrefillCheckpointPlan | None:
    if (
        gdn_checkpoint_step.get() is None
        or not scheduler.mamba_has_prefill_checkpoint_blocks
        or not scheduler.mamba_partial_cache_hit
        or scheduler.vllm_config.kv_transfer_config is not None
        or request.num_computed_tokens
        or request.has_encoder_inputs
        or request.shared_prefix_boundary
        or not 0 < start < end == request.num_prompt_tokens == request.num_tokens
    ):
        return None
    pages = checkpoint_pages(scheduler.kv_cache_manager)
    if pages.take_native_retry(request.request_id):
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
            groups.append(GDNPrefillCheckpointGroup(group_id, spec.block_size))
    if not groups or pages.pool.get_num_free_blocks() <= len(groups):
        return None
    return GDNPrefillCheckpointPlan(request.request_id, start, end, position, tuple(groups))


@functools.wraps(_original_checkpoint_valid)
def _checkpoint_valid(
    query_start, query_end, checkpoint_position, hash_block_size, mamba_block_size, checkpoint_alignment
):
    step = gdn_checkpoint_step.get()
    plan = step.candidate if step is not None else None
    if plan is not None and (plan.query_start, plan.query_end, plan.position) == (
        query_start,
        query_end,
        checkpoint_position,
    ):
        return True
    return _original_checkpoint_valid(
        query_start, query_end, checkpoint_position, hash_block_size, mamba_block_size, checkpoint_alignment
    )


@functools.wraps(_original_schedule)
def _schedule_with_checkpoint_pages(self: Scheduler, *args, **kwargs):
    if not getattr(self, "mamba_partial_cache_hit", False) or not getattr(
        self, "mamba_has_prefill_checkpoint_blocks", False
    ):
        return _original_schedule(self, *args, **kwargs)
    step = GDNPrefillCheckpointStep()
    token = gdn_checkpoint_step.set(step)
    try:
        output = _original_schedule(self, *args, **kwargs)
        if step.reservations:
            pages = checkpoint_pages(self.kv_cache_manager)
            pages.attach_to_output(output, step.reservations)
        return output
    except BaseException:
        if step.reservations:
            pages = checkpoint_pages(self.kv_cache_manager)
            for reservation in step.reservations:
                pages.discard(reservation.reservation_id)
        raise
    finally:
        gdn_checkpoint_step.reset(token)


@functools.wraps(_original_update)
def _update_with_checkpoint_pages(self: Scheduler, scheduler_output, model_runner_output: ModelRunnerOutput):
    # As for upstream deferred block free, the output confirms all writes
    # in this step have completed.
    pages = getattr(self.kv_cache_manager, "_ascend_gdn_prefill_checkpoint_blocks", None)
    if pages is not None and (retained := pages.step_reservations.pop(id(scheduler_output), None)):
        completed = set(model_runner_output.req_ids)
        for reservation_id, request_id in retained.items():
            request = self.requests.get(request_id)
            # Upstream may defer KVCacheManager.free after preemption. Its
            # stale-token counter still identifies the preempted step here.
            if (
                request is None
                or request.is_finished()
                or request_id not in completed
                or getattr(request, "num_stale_output_tokens", 0) > 0
            ):
                request = None
            pages.finish(reservation_id, request)
    return _original_update(self, scheduler_output, model_runner_output)


@functools.wraps(_original_mamba_block_aligned_split)
def _split_with_checkpoint_plan(
    self, request, num_new_tokens, num_new_local_computed_tokens=0, num_external_computed_tokens=0
):
    plan = None
    if not num_external_computed_tokens:
        plan = _plan_gdn_checkpoint(
            self, request, num_new_local_computed_tokens, num_new_local_computed_tokens + num_new_tokens
        )
    step = gdn_checkpoint_step.get()
    previous = step.candidate if step is not None else None
    if step is not None:
        step.candidate = plan
    try:
        result = _original_mamba_block_aligned_split(
            self, request, num_new_tokens, num_new_local_computed_tokens, num_external_computed_tokens
        )
    finally:
        if step is not None:
            step.candidate = previous
    if plan is not None and result == num_new_tokens:
        assert step is not None
        step.plans[plan.request_id] = plan
    return result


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


KVCacheManager.allocate_slots = _allocate_slots_with_checkpoint_pages
KVCacheManager.free = _free_with_checkpoint_pages
Scheduler._mamba_block_aligned_split = _split_with_checkpoint_plan
upstream_scheduler.is_mamba_prefill_checkpoint_valid = _checkpoint_valid
Scheduler.schedule = _schedule_with_checkpoint_pages
Scheduler.update_from_output = _update_with_checkpoint_pages
