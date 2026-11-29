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

For a Qwen3.x full-attention hybrid, a GDN checkpoint that would land on the
restored page or an earlier shared page is exported inside the prefill chunk.
Token-budget splits and external KV stay on the upstream path. A checkpoint
that lands on a block boundary keeps the split export, which is the reusable
full-page state.
"""

import functools
import inspect
from contextlib import contextmanager, nullcontext
from contextvars import ContextVar

from vllm.utils.math_utils import cdiv
from vllm.v1.core import single_type_kv_cache_manager as cache_manager
from vllm.v1.core.sched import scheduler
from vllm.v1.core.sched.scheduler import Scheduler
from vllm.v1.kv_cache_interface import get_mamba_prefill_checkpoint_position
from vllm.v1.request import Request

from vllm_ascend.core.kv_cache_interface import (
    can_reuse_cow_checkpoint,
    is_qwen3_fa_mamba_hybrid,
    supports_gdn_checkpoint_cow,
)
from vllm_ascend.patch.platform.patch_kv_cache_coordinator import (
    _skips_eagle_block_drop,
)
from vllm_ascend.patch.platform.patch_mamba_config import (
    _get_sparse_index_kpool,
)

_allow_cow_checkpoint = ContextVar("ascend_allow_cow_checkpoint", default=False)
_planned_cow = ContextVar("ascend_planned_cow", default=None)
_original_schedule = Scheduler.schedule


def _schedules_qwen3_checkpoint(sched) -> bool:
    if not getattr(sched, "mamba_has_prefill_checkpoint_blocks", False):
        return False
    if not sched.vllm_config.use_v2_model_runner:
        return False
    return is_qwen3_fa_mamba_hybrid(sched.vllm_config.model_config, sched.kv_cache_config.kv_cache_groups)


@functools.wraps(_original_schedule)
def _schedule(self, *args, **kwargs):
    if not _schedules_qwen3_checkpoint(self):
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
    """Plan an in-prefill export, or return None to keep the upstream split.

    External KV and a chunk that the token budget cannot finish stay split.
    A block-aligned checkpoint is left to the split export. Native acceptance
    is also left alone.
    """
    if external_tokens or _planned_cow.get() is None or not _schedules_qwen3_checkpoint(sched):
        return None
    start = request.num_computed_tokens + local_tokens
    prefill_end = max(request.num_prompt_tokens, request.num_tokens - 1)
    end = start + new_tokens
    # Decode is already past the prefill. A short budget ends before it.
    if start >= prefill_end or end < prefill_end:
        return None
    block_size = sched.cache_config.block_size
    # Same grain ``_mamba_block_aligned_split`` passes to the checkpoint helper.
    grain = (
        sched.hash_block_size
        if getattr(sched, "mamba_partial_cache_hit", False)
        else getattr(sched, "block_size", block_size)
    )
    drop_eagle = bool(getattr(sched, "use_eagle_block_drop", False)) and not _skips_eagle_block_drop(
        getattr(sched.vllm_config, "kv_transfer_config", None)
    )
    position = get_mamba_prefill_checkpoint_position(
        prefill_end,
        grain,
        drop_eagle,
        num_hash_lookahead_tokens=sched.num_hash_lookahead_tokens,
    )
    geometry = (
        start,
        end,
        position,
        sched.hash_block_size,
        block_size,
        sched.mamba_prefill_checkpoint_alignment,
    )
    if not (can_reuse_cow_checkpoint(*geometry) and not _original_valid(*geometry)):
        return None
    return start, end, position


def _split_with_cow_plan(sched, request, num_new_tokens, local_tokens, external_tokens):
    """Run the upstream split, recording a plan when the chunk stays whole."""
    plan = should_allow_scheduler_cow(sched, request, num_new_tokens, local_tokens, external_tokens)
    with allow_gdn_cow_checkpoint() if plan else nullcontext():
        result = _original_mamba_block_aligned_split(
            sched,
            request,
            num_new_tokens,
            local_tokens,
            external_tokens,
        )
    planned = _planned_cow.get()
    if plan and result == num_new_tokens and planned is not None:
        planned[request.request_id] = plan
    return result


_manager = cache_manager.MambaManager
_original_get_num_blocks = _manager.get_num_blocks_to_allocate
_original_apply_cow = _manager._apply_cow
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
    planned = _planned_cow.get()
    entry = planned.get(request_id) if planned else None
    supports_cow = (
        entry is not None
        and (entry[0], entry[1]) == (total_computed_tokens, num_tokens_main_model)
        and supports_gdn_checkpoint_cow(self.kv_cache_spec)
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
    column = cdiv(num_tokens_main_model, self.block_size) - 2 if supports_cow else -1
    if supports_cow:
        # Record the position the scheduler used, including when eagle drop
        # was cleared only for the split.
        self._checkpoints[request_id] = (entry[2], column)
    # An aligned hit copies the restored page. An earlier checkpoint column
    # is another shared prefix page and needs its own copy. A continuation
    # already owns its pages, and a same-column mid-block hit is copied by
    # the native partial-hit path.
    fresh = supports_cow and request_id not in self._allocated_block_reqs
    restored = (total_computed_tokens - 1) // self.block_size if total_computed_tokens else -1
    aligned_hit = bool(
        fresh
        and num_local_computed_tokens
        and num_local_computed_tokens % self.block_size == 0
        and column == num_local_computed_tokens // self.block_size - 1
    )
    earlier_page = bool(fresh and 0 <= column < restored)
    return required + int(aligned_hit) + int(earlier_page)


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
    planned = _planned_cow.get()
    entry = planned.get(request_id) if planned else None
    if entry is None or num_external_computed_tokens or not num_local_computed_tokens:
        return
    checkpoint = self._checkpoints.get(request_id)
    blocks = self.req_to_blocks[request_id]
    if checkpoint is None or not (0 <= checkpoint[1] < len(blocks)) or blocks[checkpoint[1]].is_null:
        return
    column = checkpoint[1]
    restored = (num_local_computed_tokens - 1) // self.block_size
    if column > restored:
        return
    if column == restored:
        if num_local_computed_tokens % self.block_size == 0:
            # The aligned hit still points at a shared page. Let the native allocator copy it.
            self._partial_hit_reqs[request_id] = (column, blocks[column])
        return
    pending = self._partial_hit_reqs.get(request_id)
    if pending is not None and pending[0] == column:
        return
    # The checkpoint is an earlier full prefix page. Keep the native partial-hit
    # copy and copy this page as well.
    cows = getattr(self, "_ascend_checkpoint_cows", None)
    if cows is None:
        cows = {}
        self._ascend_checkpoint_cows = cows
    cows[request_id] = (column, blocks[column])


@functools.wraps(_original_apply_cow)
def _apply_cow(self, request_id, block_idx, source_block, cow_block):
    _original_apply_cow(self, request_id, block_idx, source_block, cow_block)
    planned = _planned_cow.get()
    if planned is None or request_id not in planned:
        return
    checkpoint = self._checkpoints.get(request_id)
    if checkpoint is not None and checkpoint[1] == block_idx:
        # This column holds an exported partial state. Let the exact-boundary
        # publisher hash it, and skip the native full-block hash for this column.
        cached = self.num_cached_block.get(request_id, 0)
        self.num_cached_block[request_id] = max(cached, block_idx + 1)


_original_allocate_new_blocks = _manager.allocate_new_blocks


@functools.wraps(_original_allocate_new_blocks)
def _allocate_new_blocks(self, request_id, num_tokens, num_tokens_main_model):
    allocated = _original_allocate_new_blocks(self, request_id, num_tokens, num_tokens_main_model)
    cows = getattr(self, "_ascend_checkpoint_cows", None)
    extra = cows.pop(request_id, None) if cows else None
    if extra is None:
        return allocated
    column, source = extra
    blocks = self.req_to_blocks[request_id]
    if column >= len(blocks) or blocks[column] is not source:
        return allocated
    cow_block = self.block_pool.get_new_blocks(1)[0]
    _apply_cow(self, request_id, column, source, cow_block)
    return [cow_block, *allocated]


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
        return num_new_tokens

    if not _skips_eagle_block_drop(kv_transfer_config):
        return _split_with_cow_plan(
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
        result = _split_with_cow_plan(
            self,
            request,
            num_new_tokens,
            num_new_local_computed_tokens,
            num_external_computed_tokens,
        )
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
