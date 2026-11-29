# SPDX-License-Identifier: Apache-2.0
"""Reuse a fresh GDN CoW page for an internal prefill checkpoint on Ascend."""

from contextlib import contextmanager, nullcontext
from contextvars import ContextVar
from functools import wraps

from vllm.v1.core import single_type_kv_cache_manager as cache_manager
from vllm.v1.core.sched import scheduler
from vllm.v1.kv_cache_interface import MambaSpec, get_mamba_prefill_checkpoint_position

from vllm_ascend.gdn_checkpoint_cow import can_reuse_cow_checkpoint, supports_gdn_checkpoint_cow

_allow_cow_checkpoint = ContextVar("ascend_allow_cow_checkpoint", default=False)
_planned_cow = ContextVar("ascend_planned_cow", default=None)
_original_schedule = scheduler.Scheduler.schedule


@wraps(_original_schedule)
def _schedule(self, *args, **kwargs):
    if not getattr(self, "mamba_partial_cache_hit", False):
        return _original_schedule(self, *args, **kwargs)
    token = _planned_cow.set({})
    try:
        return _original_schedule(self, *args, **kwargs)
    finally:
        _planned_cow.reset(token)


@contextmanager
def allow_gdn_cow_checkpoint():
    token = _allow_cow_checkpoint.set(True)
    try:
        yield
    finally:
        _allow_cow_checkpoint.reset(token)


_original_valid = scheduler.is_mamba_prefill_checkpoint_valid


@wraps(_original_valid)
def _is_checkpoint_valid(
    query_start, query_end, checkpoint_position, hash_block_size, mamba_block_size, checkpoint_alignment
):
    return _original_valid(
        query_start,
        query_end,
        checkpoint_position,
        hash_block_size,
        mamba_block_size,
        checkpoint_alignment,
    ) or (
        _allow_cow_checkpoint.get()
        and can_reuse_cow_checkpoint(
            query_start,
            query_end,
            checkpoint_position,
            hash_block_size,
            mamba_block_size,
            checkpoint_alignment,
        )
    )


def should_allow_scheduler_cow(sched, request, new_tokens, local_tokens, external_tokens):
    """Check the same fresh-local-prefill contract used during allocation."""
    if not (
        _planned_cow.get() is not None
        and getattr(sched, "mamba_has_prefill_checkpoint_blocks", False)
        and sched.vllm_config.use_v2_model_runner
        and sched.mamba_partial_cache_hit
        and sched.vllm_config.kv_transfer_config is None
        and request.num_computed_tokens == 0
        and local_tokens > 0
        and external_tokens == 0
        and local_tokens + new_tokens == request.num_prompt_tokens == request.num_tokens
        and all(
            not isinstance(group.kv_cache_spec, MambaSpec) or supports_gdn_checkpoint_cow(group.kv_cache_spec)
            for group in sched.kv_cache_config.kv_cache_groups
        )
    ):
        return False

    end = request.num_prompt_tokens
    position = get_mamba_prefill_checkpoint_position(
        end,
        sched.hash_block_size,
        False,
        num_hash_lookahead_tokens=sched.num_hash_lookahead_tokens,
    )
    geometry = (
        local_tokens,
        end,
        position,
        sched.hash_block_size,
        sched.cache_config.block_size,
        sched.mamba_prefill_checkpoint_alignment,
    )
    # Give native #66938 precedence on cores that already allow this checkpoint.
    return can_reuse_cow_checkpoint(*geometry) and not _original_valid(*geometry)


def record_scheduler_cow(request, start):
    _planned_cow.get()[request.request_id] = (start, request.num_prompt_tokens)


_manager = cache_manager.MambaManager
_original_get_num_blocks = _manager.get_num_blocks_to_allocate
_original_apply_cow = _manager._apply_cow
_original_add_local = _manager.add_local_computed_blocks


@wraps(_original_get_num_blocks)
def _get_num_blocks(
    self,
    request_id,
    num_tokens,
    new_computed_blocks,
    total_computed_tokens,
    num_local_computed_tokens,
    num_tokens_main_model,
    apply_admission_cap=False,
    prefill_end=0,
):
    planned = _planned_cow.get()
    supports_cow = (
        planned is not None
        and planned.get(request_id) == (total_computed_tokens, num_tokens_main_model)
        and supports_gdn_checkpoint_cow(self.kv_cache_spec)
        and request_id not in self._allocated_block_reqs
        and total_computed_tokens == num_local_computed_tokens > 0
        and (prefill_end == 0 or num_tokens_main_model == prefill_end)
        and bool(new_computed_blocks)
        and not new_computed_blocks[-1].is_null
    )
    with allow_gdn_cow_checkpoint() if supports_cow else nullcontext():
        required = _original_get_num_blocks(
            self,
            request_id,
            num_tokens,
            new_computed_blocks,
            total_computed_tokens,
            num_local_computed_tokens,
            num_tokens_main_model,
            apply_admission_cap,
            prefill_end,
        )
    # Native admission already accounts for a partial hit's private page.
    return required + int(supports_cow and num_local_computed_tokens % self.block_size == 0)


@wraps(_original_add_local)
def _add_local_computed_blocks(
    self,
    request_id,
    new_computed_blocks,
    num_local_computed_tokens,
    num_external_computed_tokens,
):
    _original_add_local(
        self,
        request_id,
        new_computed_blocks,
        num_local_computed_tokens,
        num_external_computed_tokens,
    )
    if num_local_computed_tokens == 0 or num_local_computed_tokens % self.block_size or num_external_computed_tokens:
        return
    checkpoint = getattr(self, "_checkpoints", {}).get(request_id)
    initial_col = (num_local_computed_tokens - 1) // self.block_size
    if checkpoint is not None and checkpoint[1] == initial_col:
        # An aligned hit normally shares its complete state page. Stage a CoW
        # here so the native allocator uses a private page for the export.
        source = self.req_to_blocks[request_id][initial_col]
        self._partial_hit_reqs[request_id] = (initial_col, source)


@wraps(_original_apply_cow)
def _apply_cow(self, request_id, block_idx, source_block, cow_block):
    _original_apply_cow(self, request_id, block_idx, source_block, cow_block)
    checkpoint = getattr(self, "_checkpoints", {}).get(request_id)
    if checkpoint is not None and checkpoint[1] == block_idx:
        # This column holds an exported partial state. Let the exact-boundary
        # publisher hash it, and skip the native full-block hash for this column.
        self.num_cached_block[request_id] = block_idx + 1


scheduler.Scheduler.schedule = _schedule
scheduler.is_mamba_prefill_checkpoint_valid = _is_checkpoint_valid
cache_manager.is_mamba_prefill_checkpoint_valid = _is_checkpoint_valid
_manager.get_num_blocks_to_allocate = _get_num_blocks
_manager._apply_cow = _apply_cow
_manager.add_local_computed_blocks = _add_local_computed_blocks
