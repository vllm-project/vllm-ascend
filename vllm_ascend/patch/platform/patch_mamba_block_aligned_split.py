# Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Apply Ascend-specific Mamba chunk-boundary handling.

A newly admitted KV-consumer request can have one prompt token left after the
external cache hit. The waiting scheduler pads that token to a ``1 + K``
speculative verifier window before Mamba alignment is applied. If the window
starts mid-block, the alignment split can shorten its physical width while the
request still advertises all ``K`` speculative placeholders.

Decode consumers preserve the complete verifier window. Sparse index-kpool
producers align against the resolved common cache-group boundary because their
physical indexer-state block is smaller than the Mamba checkpoint interval.
Other models retain the upstream behavior.

On a pure PD prefill producer or a standalone instance the EAGLE one-block
backoff of the last cacheable position is suppressed: matched content-hash
blocks are always verified prompt blocks there, while the backoff would leave
the final full mamba-align state page unmaterialized across the chunk boundary
(copy-on-write in MambaManager.allocate_new_blocks), pinning hybrid prefix
hits one full page (or entirely) short.

For a standalone MRV2 GDN request that would split at a same-column
checkpoint, the scheduler and allocator share a request-scoped CoW plan.
"""

import functools
import inspect
from contextlib import contextmanager, nullcontext
from contextvars import ContextVar

from vllm.v1.core import single_type_kv_cache_manager as cache_manager
from vllm.v1.core.sched import scheduler
from vllm.v1.core.sched.scheduler import Scheduler
from vllm.v1.kv_cache_interface import MambaSpec, get_mamba_prefill_checkpoint_position
from vllm.v1.request import Request

from vllm_ascend.core.kv_cache_interface import (
    can_reuse_cow_checkpoint,
    get_cow_checkpoint_column,
    supports_gdn_checkpoint_cow,
)
from vllm_ascend.patch.platform.patch_kv_cache_coordinator import (
    _skips_eagle_block_drop,
)
from vllm_ascend.patch.platform.patch_mamba_config import (
    _get_sparse_index_kpool,
    _using_kv_store,
)

_allow_cow_checkpoint = ContextVar("ascend_allow_cow_checkpoint", default=False)
_planned_cow = ContextVar("ascend_planned_cow", default=None)
_original_schedule = Scheduler.schedule


@functools.wraps(_original_schedule)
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


@functools.wraps(_original_valid)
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
        return None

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
    if can_reuse_cow_checkpoint(*geometry) and not _original_valid(*geometry):
        return local_tokens, end, position
    return None


_manager = cache_manager.MambaManager
_original_get_num_blocks = _manager.get_num_blocks_to_allocate
_original_apply_cow = _manager._apply_cow
_original_allocate_new_blocks = _manager.allocate_new_blocks
_original_add_local = _manager.add_local_computed_blocks


@functools.wraps(_original_get_num_blocks)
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
    plan = (_planned_cow.get() or {}).get(request_id)
    column = None
    if (
        plan is not None
        and plan[:2] == (total_computed_tokens, num_tokens_main_model)
        and supports_gdn_checkpoint_cow(self.kv_cache_spec)
        and request_id not in self._allocated_block_reqs
        and total_computed_tokens == num_local_computed_tokens > 0
        and (prefill_end == 0 or num_tokens_main_model == prefill_end)
        and new_computed_blocks
        and not new_computed_blocks[-1].is_null
    ):
        column = get_cow_checkpoint_column(*plan[:2], self.block_size)
    restored = (num_local_computed_tokens - 1) // self.block_size
    skipped = column is not None and column < restored
    # An earlier GDN page on a fine-grained hit is a null slot, not a hit.
    if skipped:
        assert column < len(new_computed_blocks) and new_computed_blocks[column].is_null
    with allow_gdn_cow_checkpoint() if column is not None else nullcontext():
        required = _original_get_num_blocks(
            self,
            request_id,
            num_tokens,
            new_computed_blocks,
            total_computed_tokens,
            num_local_computed_tokens,
            num_tokens_main_model,
            apply_admission_cap or column is not None,
            prefill_end,
        )
    # Estimation stays read-only for planned CoW. Commit in add_local only
    # after admission. Native estimation already accounts for partial-hit CoW.
    return required + int(skipped or (column is not None and num_local_computed_tokens % self.block_size == 0))


@functools.wraps(_original_add_local)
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
    plan = (_planned_cow.get() or {}).get(request_id)
    if (
        plan is None
        or num_local_computed_tokens != plan[0]
        or num_external_computed_tokens
        or not supports_gdn_checkpoint_cow(self.kv_cache_spec)
    ):
        return
    col = get_cow_checkpoint_column(*plan[:2], self.block_size)
    if col is None:
        return
    self._checkpoints[request_id] = (plan[2], col)
    if num_local_computed_tokens % self.block_size == 0:
        # The aligned hit still points at a shared page. Let native CoW copy it.
        self._partial_hit_reqs[request_id] = (col, self.req_to_blocks[request_id][col])


@functools.wraps(_original_allocate_new_blocks)
def _allocate_new_blocks(self, request_id, num_tokens, num_tokens_main_model):
    plan = (_planned_cow.get() or {}).get(request_id)
    checkpoint = getattr(self, "_checkpoints", {}).get(request_id)
    skipped_col = None
    if plan is not None and checkpoint is not None and request_id not in self._allocated_block_reqs:
        col = checkpoint[1]
        if col < (plan[0] - 1) // self.block_size:
            skipped_col = col
            assert self.req_to_blocks[request_id][col].is_null
    blocks = _original_allocate_new_blocks(self, request_id, num_tokens, num_tokens_main_model)
    if skipped_col is not None:
        # Admission held an extra page. The fresh request sends the full row.
        page = self.block_pool.get_new_blocks(1)[0]
        self.req_to_blocks[request_id][skipped_col] = page
        self.num_cached_block[request_id] = max(self.num_cached_block.get(request_id, 0), skipped_col + 1)
        return [page, *blocks]
    return blocks


@functools.wraps(_original_apply_cow)
def _apply_cow(self, request_id, block_idx, source_block, cow_block):
    _original_apply_cow(self, request_id, block_idx, source_block, cow_block)
    if request_id not in (_planned_cow.get() or ()):
        return
    checkpoint = getattr(self, "_checkpoints", {}).get(request_id)
    if checkpoint is not None and checkpoint[1] == block_idx:
        # This column holds an exported partial state. Let the exact-boundary
        # publisher hash it, and skip the native full-block hash for this column.
        self.num_cached_block[request_id] = max(self.num_cached_block.get(request_id, 0), block_idx + 1)


_EXPECTED_PARAMETERS = (
    "self",
    "request",
    "num_new_tokens",
    "num_new_local_computed_tokens",
    "num_external_computed_tokens",
)

_original_mamba_block_aligned_split = Scheduler._mamba_block_aligned_split


@functools.wraps(_original_mamba_block_aligned_split)
def _mamba_block_aligned_split(
    self: Scheduler,
    request: Request,
    num_new_tokens: int,
    num_new_local_computed_tokens: int = 0,
    num_external_computed_tokens: int = 0,
) -> int:
    """Preserve PD windows and align sparse index-kpool cache groups.

    On a pure PD prefill producer or a standalone instance the EAGLE
    one-block backoff of the last cacheable position is suppressed.
    ``Scheduler._mamba_block_aligned_split`` backs the last cacheable
    mamba-align page off by one block (and, on newer vLLM revisions, shifts
    the partial-tail checkpoint boundary) whenever the EAGLE block drop is
    active. Consequently a producer prefill can never end a chunk at its
    final full-page boundary. In mamba "align" mode the recurrent state of a
    page is only materialized across a chunk boundary (copy-on-write in
    ``MambaManager.allocate_new_blocks``), so the suppressed split leaves the
    final full state page unhashed. Hybrid coordinator hits reconcile to the
    per-group minimum: even with the full-attention group fixed by the
    coordinator exemption, the mamba groups report one full page less
    (1600-token prompts -> 0 hit, 3200-token prompts -> 1536 with 1536-token
    align pages) - the observed MTP prefix-cache kill band.

    Rather than copy the scheduler method (its body moves between vLLM
    revisions), invoke the original with the drop bit temporarily cleared:
    every read of the bit inside the method exists solely to compensate for
    the block drop, and on the producer matched blocks are always verified
    prompt blocks and the coordinator never drops. Scheduling is
    single-threaded per scheduler instance, so the temporary toggle is safe.
    vLLM 0.28.x names the bit ``use_eagle``; newer revisions expose the
    dedicated ``use_eagle_block_drop`` knob.

    The suppression self-gates at call time on
    ``self.vllm_config.kv_transfer_config`` via ``_skips_eagle_block_drop``
    (the same PD role source used by the coordinator and the neighboring
    mamba split logic), so consumers and ``kv_both`` instances pass straight
    through with upstream behavior. Standalone instances (no connector)
    suppress the backoff too: the coordinator never drops there, so backing
    the split off would only erase cacheable hit length.
    """
    kv_transfer_config = self.vllm_config.kv_transfer_config
    # Extra verifier or asynchronous output rows need an unsplit window.
    # Ordinary prefills must still stop at reusable checkpoints.
    num_computed_tokens = request.num_computed_tokens + num_new_local_computed_tokens + num_external_computed_tokens
    remaining_tokens = max(request.num_tokens - num_computed_tokens, 0)
    if (
        kv_transfer_config is not None
        and kv_transfer_config.is_kv_consumer
        and num_computed_tokens > 0
        and num_new_tokens > remaining_tokens
    ):
        return num_new_tokens

    # Pure PD prefill producer or standalone instance: suppress the EAGLE
    # one-block backoff (see the docstring). The sparse index-kpool
    # early-return path below must observe it too (it previously ran under
    # a temporary bit clear from the outer producer wrapper).
    if _get_sparse_index_kpool(self.vllm_config.model_config) is not None:
        if num_computed_tokens < max(
            request.num_prompt_tokens,
            request.num_tokens - 1,
        ):
            block_size = self.block_size
            last_cache_position = request.num_tokens - request.num_tokens % block_size
            if self.use_eagle and not _skips_eagle_block_drop(kv_transfer_config):
                last_cache_position = max(last_cache_position - block_size, 0)
            scheduled_end = num_computed_tokens + num_new_tokens
            if scheduled_end < last_cache_position:
                chunked_tokens = num_new_tokens // block_size * block_size
                if chunked_tokens > 0:
                    num_new_tokens = chunked_tokens
            elif num_computed_tokens < last_cache_position < scheduled_end:
                num_new_tokens = last_cache_position - num_computed_tokens

            # AscendStore looks up complete, verified prompt pages for a
            # sparse-index hybrid. The speculative scheduler can stop one
            # page earlier, then skip over the pool's replay boundary. End
            # an ordinary prefill chunk there to materialize the actual
            # recurrent checkpoint before its scratch slot is relocated.
            if getattr(kv_transfer_config, "kv_role", None) == "kv_both" and _using_kv_store(self.vllm_config):
                replay_boundary = max(request.num_prompt_tokens - 1, 0) // block_size * block_size
                if num_computed_tokens < replay_boundary < num_computed_tokens + num_new_tokens:
                    num_new_tokens = replay_boundary - num_computed_tokens
        return num_new_tokens

    if not _skips_eagle_block_drop(kv_transfer_config):
        return _original_mamba_block_aligned_split(
            self,
            request,
            num_new_tokens,
            num_new_local_computed_tokens,
            num_external_computed_tokens,
        )
    # vLLM 0.28.x and newer revisions use different names.  Some
    # transitional scheduler implementations expose both and different
    # wrapper layers consult different attributes, so clear every
    # attribute that exists and restore all of them after the call.
    drop_attrs = tuple(name for name in ("use_eagle", "use_eagle_block_drop") if hasattr(self, name))
    original_drop_values = {name: getattr(self, name) for name in drop_attrs}
    for name in drop_attrs:
        setattr(self, name, False)
    try:
        cow_plan = should_allow_scheduler_cow(
            self, request, num_new_tokens, num_new_local_computed_tokens, num_external_computed_tokens
        )
        with allow_gdn_cow_checkpoint() if cow_plan else nullcontext():
            result = _original_mamba_block_aligned_split(
                self,
                request,
                num_new_tokens,
                num_new_local_computed_tokens,
                num_external_computed_tokens,
            )
        if cow_plan and result == num_new_tokens:
            _planned_cow.get()[request.request_id] = cow_plan
        # A resend must recompute its last input token for logits. When the
        # prompt ends exactly on a state-page boundary, its reusable state is
        # therefore one page earlier. Materialize that checkpoint before the
        # final chunk; retaining only the terminal state makes the first hot
        # replay miss every Mamba group. PD crops one token before scheduling,
        # so this also covers API prompts of k * block_size + 1 tokens.
        block_size = self.cache_config.block_size
        if (
            getattr(self.cache_config, "enable_prefix_caching", True)
            and self.hash_block_size == block_size
            and not getattr(self, "mamba_has_prefill_checkpoint_blocks", False)
            and request.num_prompt_tokens % block_size == 0
        ):
            start = request.num_computed_tokens + num_new_local_computed_tokens + num_external_computed_tokens
            replay_boundary = max(request.num_prompt_tokens - block_size, 0)
            if start < replay_boundary < start + result:
                result = replay_boundary - start
        return result
    finally:
        for name, value in original_drop_values.items():
            setattr(self, name, value)


current_parameters = tuple(inspect.signature(_original_mamba_block_aligned_split).parameters)
if current_parameters != _EXPECTED_PARAMETERS:
    raise RuntimeError(
        "Cannot apply the PD consumer Mamba split patch: unexpected "
        "Scheduler._mamba_block_aligned_split signature "
        f"{current_parameters}"
    )

Scheduler._mamba_block_aligned_split = _mamba_block_aligned_split

Scheduler.schedule = _schedule
scheduler.is_mamba_prefill_checkpoint_valid = _is_checkpoint_valid
cache_manager.is_mamba_prefill_checkpoint_valid = _is_checkpoint_valid
_manager.get_num_blocks_to_allocate = _get_num_blocks
_manager._apply_cow = _apply_cow
_manager.add_local_computed_blocks = _add_local_computed_blocks
_manager.allocate_new_blocks = _allocate_new_blocks
