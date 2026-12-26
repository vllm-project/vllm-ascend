# SPDX-License-Identifier: Apache-2.0
"""vLLM release/main output construction shared by copied schedulers."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from vllm.v1.core.sched.output import CachedRequestData, IterationDetails

from vllm_ascend.utils import vllm_version_is

if TYPE_CHECKING:
    from vllm.v1.core.sched.scheduler import Scheduler


def clamp_spec_tokens_to_schedule(
    num_spec_tokens_to_schedule: int,
    max_model_len: int,
    scheduled_reqs: list,
    num_scheduled_tokens: dict[str, int],
    num_sampled_tokens_per_step: int,
) -> int:
    """Keep drafted tokens inside ``max_model_len`` for every scheduled req.

    ``num_spec_tokens_to_schedule`` is a single per-step value, so it must
    fit the scheduled request closest to the limit: its computed tokens,
    the tokens scheduled this step and the sampled token all come before
    the drafted ones. Without this clamp a request at the boundary drafts
    past the end of its KV cache (see vllm-ascend issue #25958).
    """
    if num_spec_tokens_to_schedule <= 0:
        return 0
    for req in scheduled_reqs:
        remaining = (
            max_model_len
            - req.num_computed_tokens
            - num_scheduled_tokens.get(req.request_id, 0)
            - num_sampled_tokens_per_step
        )
        num_spec_tokens_to_schedule = min(num_spec_tokens_to_schedule, max(0, remaining))
        if num_spec_tokens_to_schedule == 0:
            break
    return num_spec_tokens_to_schedule


def make_cached_request_data(
    scheduler: Any,
    running_reqs: list,
    num_scheduled_tokens: dict[str, int],
    spec_decode_tokens: dict[str, list[int]],
    req_to_new_blocks: dict,
    iteration_details: IterationDetails | None = None,
) -> CachedRequestData:
    """Forward Ascend's iteration details to the upstream scheduler."""
    return scheduler._make_cached_request_data(
        running_reqs, num_scheduled_tokens, spec_decode_tokens, req_to_new_blocks, iteration_details=iteration_details
    )


def take_step_cache_operations(scheduler: Scheduler) -> dict[str, Any]:
    """Keep copy and checkpoint blocks alive until the same execution step completes."""
    copies, retained = scheduler.kv_cache_manager.take_kv_cache_block_copies()
    metadata: dict[str, Any] = {"kv_cache_block_copies": copies or None}
    if not vllm_version_is("0.35.0"):
        checkpoints, checkpoint_blocks = scheduler.kv_cache_manager.take_mamba_prefill_checkpoints()
        retained = retained + checkpoint_blocks
        metadata["mamba_prefill_checkpoints"] = checkpoints or None
    if retained:
        scheduler._free_cow_retained_blocks(retained, scheduler.sched_step_seq + 1)
    return metadata
