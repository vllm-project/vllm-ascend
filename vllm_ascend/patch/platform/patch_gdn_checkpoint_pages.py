# SPDX-License-Identifier: Apache-2.0
"""Experimental standalone MRV2 GDN checkpoint-page scheduler integration."""

import functools
import logging
import os
from contextvars import ContextVar

from vllm.v1.core.kv_cache_manager import KVCacheManager
from vllm.v1.core.sched.scheduler import Scheduler
from vllm.v1.kv_cache_interface import (
    MambaSpec,
    get_mamba_prefill_checkpoint_position,
    is_mamba_prefill_checkpoint_valid,
)

from vllm_ascend.core.gdn_checkpoint_pages import (
    GDNCheckpointPages,
    attach_checkpoint_targets,
    checkpoint_targets,
)

logger = logging.getLogger(__name__)
_step = ContextVar("ascend_gdn_checkpoint_step", default=None)


def plan_checkpoint(scheduler, request, start, end):
    """Keep the upstream fallback for unsupported or non-final prefills."""
    step = _step.get()
    if (
        step is None
        or not scheduler.mamba_has_prefill_checkpoint_blocks
        or not scheduler.mamba_partial_cache_hit
        or scheduler.vllm_config.kv_transfer_config is not None
        or request.num_computed_tokens
        or request.shared_prefix_boundary
        or not 0 < start < end == request.num_prompt_tokens == request.num_tokens
    ):
        return False
    hash_size = scheduler.hash_block_size
    alignment = scheduler.mamba_prefill_checkpoint_alignment
    position = get_mamba_prefill_checkpoint_position(
        end, hash_size, False,
        num_hash_lookahead_tokens=scheduler.num_hash_lookahead_tokens,
    )
    block_size = scheduler.cache_config.block_size
    if (
        not alignment
        or start % hash_size
        or position % hash_size
        or not start + hash_size <= position < end
        or (position - start) % alignment
        or is_mamba_prefill_checkpoint_valid(start, end, position, hash_size, block_size, alignment)
    ):
        return False
    groups = {}
    for i, group in enumerate(scheduler.kv_cache_config.kv_cache_groups):
        spec = group.kv_cache_spec
        if isinstance(spec, MambaSpec):
            if (
                spec.mamba_type.name != "GDN_ATTN"
                or not spec.num_prefill_checkpoint_blocks
                or spec.prefill_checkpoint_alignment != alignment
            ):
                return False
            groups[i] = spec.block_size
    if not groups or scheduler.kv_cache_manager.block_pool.get_num_free_blocks() <= len(groups):
        return False
    step["plans"][request.request_id] = (start, end, position, groups)
    return True


def _pages(manager):
    if not hasattr(manager, "_ascend_gdn_checkpoint_pages"):
        manager._ascend_gdn_checkpoint_pages = GDNCheckpointPages(manager.block_pool)
    return manager._ascend_gdn_checkpoint_pages


_original_schedule = Scheduler.schedule
_original_allocate_slots = KVCacheManager.allocate_slots
_original_update = Scheduler.update_from_output


@functools.wraps(_original_schedule)
def _schedule(self, *args, **kwargs):
    step = {"plans": {}, "targets": []}
    token = _step.set(step)
    try:
        output = _original_schedule(self, *args, **kwargs)
        if step["targets"]:
            attach_checkpoint_targets(output, tuple(step["targets"]))
            if os.getenv("ASCEND_GDN_SIDECAR_TRACE") == "1":
                logger.info(
                    "GDN sidecar scheduled targets=%s tokens=%s copies=%s",
                    step["targets"], output.num_scheduled_tokens, output.kv_cache_block_copies,
                )
        return output
    except BaseException:
        for target in step["targets"]:
            _pages(self.kv_cache_manager).complete(target, None)
        raise
    finally:
        _step.reset(token)


@functools.wraps(_original_allocate_slots)
def _allocate_slots(self, request, num_new_tokens, *args, **kwargs):
    step = _step.get()
    plan = None if step is None else step["plans"].pop(request.request_id, None)
    if plan is None:
        return _original_allocate_slots(self, request, num_new_tokens, *args, **kwargs)
    start, end, position, groups = plan
    if kwargs.get("num_new_computed_tokens") != start or num_new_tokens != end - start:
        raise RuntimeError("Sidecar checkpoint admission geometry changed")
    kwargs["reserved_blocks"] = kwargs.get("reserved_blocks", 0) + len(groups)
    result = _original_allocate_slots(self, request, num_new_tokens, *args, **kwargs)
    if result is not None:
        targets = _pages(self).reserve(request.request_id, groups, position)
        if len(targets) != len(groups):
            raise RuntimeError("Admitted checkpoint pages unavailable")
        step["targets"].extend(targets)
    return result


@functools.wraps(_original_update)
def _update(self, scheduler_output, model_runner_output):
    # This entry point runs after execute/sample output has completed. As in
    # upstream deferred block free, device writes from this step have drained.
    for target in checkpoint_targets(scheduler_output):
        request = self.requests.get(target.request_id)
        if (
            request is None
            or request.is_finished()
            or target.request_id not in model_runner_output.req_ids
        ):
            request = None
        _pages(self.kv_cache_manager).complete(target, request)
        if os.getenv("ASCEND_GDN_SIDECAR_TRACE") == "1":
            logger.info("GDN sidecar completed target=%s published=%s", target, request is not None)
    return _original_update(self, scheduler_output, model_runner_output)


if os.getenv("VLLM_ASCEND_GDN_SIDECAR") == "1":
    Scheduler.schedule = _schedule
    KVCacheManager.allocate_slots = _allocate_slots
    Scheduler.update_from_output = _update
