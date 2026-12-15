# SPDX-License-Identifier: Apache-2.0
"""vLLM release/main output construction shared by copied schedulers."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from vllm.v1.core.sched.output import CachedRequestData

from vllm_ascend.utils import vllm_version_is

if TYPE_CHECKING:
    from vllm.v1.core.sched.scheduler import Scheduler

if not vllm_version_is("0.34.0"):
    from vllm.v1.core.sched.output import IterationDetails


def make_cached_request_data(
    scheduler: Any,
    running_reqs: list,
    num_scheduled_tokens: dict[str, int],
    spec_decode_tokens: dict[str, list[int]],
    req_to_new_blocks: dict,
    iteration_details: IterationDetails | None = None,
) -> CachedRequestData:
    """Construct cached-request data using the upstream version's signature."""
    if vllm_version_is("0.34.0"):
        # v0.34.0 has no iteration-details argument yet: that landed on main
        # after the release branch was cut.
        return scheduler._make_cached_request_data(
            running_reqs, num_scheduled_tokens, spec_decode_tokens, req_to_new_blocks
        )

    return scheduler._make_cached_request_data(
        running_reqs, num_scheduled_tokens, spec_decode_tokens, req_to_new_blocks, iteration_details=iteration_details
    )


def take_step_cache_operations(scheduler: Scheduler) -> dict[str, Any]:
    """Keep copy and checkpoint blocks alive until the same execution step completes."""
    copies, retained = scheduler.kv_cache_manager.take_kv_cache_block_copies()
    metadata: dict[str, Any] = {"kv_cache_block_copies": copies or None}
    if not vllm_version_is("0.34.0"):
        checkpoints, checkpoint_blocks = scheduler.kv_cache_manager.take_mamba_prefill_checkpoints()
        retained = retained + checkpoint_blocks
        metadata["mamba_prefill_checkpoints"] = checkpoints or None
    if retained:
        scheduler._free_cow_retained_blocks(retained, scheduler.sched_step_seq + 1)
    return metadata
