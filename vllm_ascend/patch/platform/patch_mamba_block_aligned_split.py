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
"""

import functools
import inspect

from vllm.v1.core.sched import scheduler as upstream_scheduler
from vllm.v1.core.sched.scheduler import Scheduler
from vllm.v1.kv_cache_interface import MambaSpec, get_mamba_prefill_checkpoint_position
from vllm.v1.outputs import ModelRunnerOutput
from vllm.v1.request import Request

from vllm_ascend.core.kv_cache.mamba_prefill_checkpoint_manager import (
    MambaPrefillCheckpointGroup,
    MambaPrefillCheckpointPlan,
    MambaPrefillCheckpointStep,
    checkpoint_pages,
    mamba_checkpoint_step,
)
from vllm_ascend.patch.platform.patch_kv_cache_coordinator import (
    _skips_eagle_block_drop,
)
from vllm_ascend.patch.platform.patch_mamba_config import (
    _get_sparse_index_kpool,
    _using_kv_store,
)

_EXPECTED_PARAMETERS = (
    "self",
    "request",
    "num_new_tokens",
    "num_new_local_computed_tokens",
    "num_external_computed_tokens",
)

_original_mamba_block_aligned_split = Scheduler._mamba_block_aligned_split
_original_schedule = Scheduler.schedule
_original_update_from_output = Scheduler.update_from_output
_original_is_mamba_prefill_checkpoint_valid = getattr(upstream_scheduler, "is_mamba_prefill_checkpoint_valid", None)


def _plan_gdn_checkpoint(
    scheduler: Scheduler, request: Request, start: int, end: int
) -> MambaPrefillCheckpointPlan | None:
    if (
        _original_is_mamba_prefill_checkpoint_valid is None
        or mamba_checkpoint_step.get() is None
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
    position = get_mamba_prefill_checkpoint_position(
        end, hash_size, drop_eagle_block=False, num_hash_lookahead_tokens=scheduler.num_hash_lookahead_tokens
    )
    block_size = scheduler.cache_config.block_size
    if (
        not alignment
        or start % hash_size
        or not start + hash_size <= position < end
        or (position - start) % alignment
        or _original_is_mamba_prefill_checkpoint_valid(start, end, position, hash_size, block_size, alignment)
    ):
        return None
    groups = []
    for group_id, group in enumerate(scheduler.kv_cache_config.kv_cache_groups):
        spec = group.kv_cache_spec
        if isinstance(spec, MambaSpec):
            if (
                spec.mamba_type.name != "GDN_ATTN"
                or not spec.num_prefill_checkpoint_blocks
                or spec.prefill_checkpoint_alignment != alignment
            ):
                return None
            groups.append(MambaPrefillCheckpointGroup(group_id, spec.block_size))
    if not groups or pages.pool.get_num_free_blocks() <= len(groups):
        return None
    return MambaPrefillCheckpointPlan(request.request_id, start, end, position, tuple(groups))


def _ascend_is_mamba_prefill_checkpoint_valid(
    query_start, query_end, checkpoint_position, hash_block_size, mamba_block_size, checkpoint_alignment
):
    # The hook is installed only when the upstream validator exists.
    assert _original_is_mamba_prefill_checkpoint_valid is not None
    step = mamba_checkpoint_step.get()
    plan = step.candidate if step is not None else None
    if plan is not None and (plan.query_start, plan.query_end, plan.position) == (
        query_start,
        query_end,
        checkpoint_position,
    ):
        return True
    return _original_is_mamba_prefill_checkpoint_valid(
        query_start, query_end, checkpoint_position, hash_block_size, mamba_block_size, checkpoint_alignment
    )


@functools.wraps(_original_schedule)
def _schedule_with_checkpoint_pages(self: Scheduler, *args, **kwargs):
    if not getattr(self, "mamba_partial_cache_hit", False) or not getattr(
        self, "mamba_has_prefill_checkpoint_blocks", False
    ):
        return _original_schedule(self, *args, **kwargs)
    step = MambaPrefillCheckpointStep()
    # Keep the original list for cleanup if handing off the drained targets fails.
    reservations = step.reservations
    token = mamba_checkpoint_step.set(step)
    try:
        output = _original_schedule(self, *args, **kwargs)
        if step.reservations:
            pages = checkpoint_pages(self.kv_cache_manager)
            checkpoints, retained = pages.take_mamba_prefill_checkpoints(step, output.num_scheduled_tokens)
            if retained:
                # This vLLM release carries Ascend checkpoint metadata as a dynamic attribute.
                setattr(output, "mamba_prefill_checkpoints", checkpoints)  # noqa: B010
                pages.step_reservations[id(output)] = retained
        return output
    except BaseException:
        if reservations:
            pages = checkpoint_pages(self.kv_cache_manager)
            for reservation in reservations:
                pages.discard(reservation.reservation_id)
        raise
    finally:
        mamba_checkpoint_step.reset(token)


@functools.wraps(_original_update_from_output)
def _update_with_checkpoint_pages(self: Scheduler, scheduler_output, model_runner_output: ModelRunnerOutput):
    # As for upstream deferred block free, the output confirms all writes
    # in this step have completed.
    pages = getattr(self.kv_cache_manager, "_ascend_mamba_prefill_checkpoint_manager", None)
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
    return _original_update_from_output(self, scheduler_output, model_runner_output)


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
        plan = None
        if not num_external_computed_tokens:
            plan = _plan_gdn_checkpoint(
                self, request, num_new_local_computed_tokens, num_new_local_computed_tokens + num_new_tokens
            )
        step = mamba_checkpoint_step.get()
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


if _original_is_mamba_prefill_checkpoint_valid is not None:
    upstream_scheduler.is_mamba_prefill_checkpoint_valid = functools.wraps(_original_is_mamba_prefill_checkpoint_valid)(
        _ascend_is_mamba_prefill_checkpoint_valid
    )
    Scheduler.schedule = _schedule_with_checkpoint_pages
    Scheduler.update_from_output = _update_with_checkpoint_pages
