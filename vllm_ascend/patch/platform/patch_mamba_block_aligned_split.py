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
"""

import functools
import inspect

from vllm.v1.core.sched import scheduler as upstream_scheduler
from vllm.v1.core.sched.scheduler import Scheduler
from vllm.v1.kv_cache_interface import MambaSpec, get_mamba_prefill_checkpoint_position
from vllm.v1.request import Request

from vllm_ascend.core.kv_cache.mamba_prefill_checkpoint_manager import (
    MambaPrefillCheckpointPlan,
    take_mamba_prefill_checkpoints,
)
from vllm_ascend.patch.platform.patch_kv_cache_coordinator import (
    _supports_detached_checkpoint,
)
from vllm_ascend.patch.platform.patch_mamba_config import (
    _get_sparse_index_kpool,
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
_original_is_mamba_prefill_checkpoint_valid = getattr(upstream_scheduler, "is_mamba_prefill_checkpoint_valid", None)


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
    ckpt_pos = get_mamba_prefill_checkpoint_position(
        end,
        hash_size,
        drop_eagle_block=scheduler.use_eagle_block_drop,
        num_hash_lookahead_tokens=scheduler.num_hash_lookahead_tokens,
    )
    block_size = scheduler.cache_config.block_size
    # Release caches the partial-hit CoW slot under the full-block hash once
    # this boundary is crossed. Stop there so the worker writes its state.
    if start % block_size and end > (start // block_size + 1) * block_size:
        return None
    if (
        _original_is_mamba_prefill_checkpoint_valid is None
        or not alignment
        or start % hash_size
        or not start + hash_size <= ckpt_pos < end
        or (ckpt_pos - start) % alignment
        or _original_is_mamba_prefill_checkpoint_valid(start, end, ckpt_pos, hash_size, block_size, alignment)
    ):
        return None
    groups = []
    for manager in scheduler.kv_cache_manager.coordinator.single_type_managers:
        if isinstance(manager.kv_cache_spec, MambaSpec):
            if (
                not _supports_detached_checkpoint(manager.kv_cache_spec)
                or manager.kv_cache_spec.prefill_checkpoint_alignment != alignment
            ):
                return None
            groups.append(manager)
    if not groups or scheduler.kv_cache_manager.block_pool.get_num_free_blocks() <= len(groups):
        return None
    return MambaPrefillCheckpointPlan(request.request_id, start, end, ckpt_pos, tuple(groups))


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
def _mamba_block_aligned_split(
    self: Scheduler,
    request: Request,
    num_new_tokens: int,
    num_new_local_computed_tokens: int = 0,
    num_external_computed_tokens: int = 0,
) -> int:
    """Preserve verifier windows and use Core's replay boundary on every role."""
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

    if _get_sparse_index_kpool(self.vllm_config.model_config) is not None:
        if num_computed_tokens < max(
            request.num_prompt_tokens,
            request.num_tokens - 1,
        ):
            block_size = self.block_size
            last_cache_position = get_mamba_prefill_checkpoint_position(
                request.num_tokens,
                block_size,
                self.use_eagle_block_drop,
                num_hash_lookahead_tokens=self.num_hash_lookahead_tokens,
            )
            scheduled_end = num_computed_tokens + num_new_tokens
            if scheduled_end < last_cache_position:
                chunked_tokens = num_new_tokens // block_size * block_size
                if chunked_tokens > 0:
                    num_new_tokens = chunked_tokens
            elif num_computed_tokens < last_cache_position < scheduled_end:
                num_new_tokens = last_cache_position - num_computed_tokens
        return num_new_tokens

    plans = getattr(self.kv_cache_manager, "_mamba_prefill_checkpoint_plans", None)
    if plans is not None and not num_external_computed_tokens:
        plan = _select_mamba_prefill_checkpoint(
            self, request, num_new_local_computed_tokens, num_new_local_computed_tokens + num_new_tokens
        )
        if plan is not None:
            # This final prompt chunk has no shared-prefix stop. Export its internal
            # boundary into a detached page instead of ending the chunk there.
            plans[request.request_id] = plan
            return num_new_tokens
    return _original_mamba_block_aligned_split(
        self, request, num_new_tokens, num_new_local_computed_tokens, num_external_computed_tokens
    )


current_parameters = tuple(inspect.signature(_original_mamba_block_aligned_split).parameters)
if current_parameters != _EXPECTED_PARAMETERS:
    raise RuntimeError(
        "Cannot apply the PD consumer Mamba split patch: unexpected "
        "Scheduler._mamba_block_aligned_split signature "
        f"{current_parameters}"
    )

Scheduler._mamba_block_aligned_split = _mamba_block_aligned_split


if _original_is_mamba_prefill_checkpoint_valid is not None:
    Scheduler.schedule = _schedule_with_checkpoint_pages
