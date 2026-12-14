# SPDX-License-Identifier: Apache-2.0
"""Prefix lookup and output construction shared by copied schedulers."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from vllm.v1.core.sched.output import CachedRequestData

from vllm_ascend.utils import vllm_version_is

if TYPE_CHECKING:
    from vllm.v1.core.kv_cache_manager import KVCacheBlocks
    from vllm.v1.core.sched.scheduler import Scheduler
    from vllm.v1.request import Request

if not vllm_version_is("0.34.0"):
    from vllm.v1.core.sched.output import IterationDetails


def get_prefix_cache_hit(scheduler: Scheduler, request: Request) -> tuple[KVCacheBlocks, int, int, bool] | None:
    """Return blocks, local tokens, external tokens and async load mode, or defer a pending lookup."""
    blocks, local, request.shared_prefix_boundary, hit_diverged = scheduler._get_local_prefix_cache_hit(request)
    connector = scheduler.connector
    if connector is None:
        return blocks, local, 0, False

    # The connector loads whole pages. Only a strictly longer remote hit
    # replaces the local tail, so the load and CoW never share a destination.
    tail = local % scheduler.block_size
    aligned = local - tail
    external, load_async = connector.get_num_new_matched_tokens(request, aligned)
    if external is None:
        return None
    if tail and external > tail:
        blocks = scheduler.kv_cache_manager.truncate_computed_blocks(blocks, aligned)
        local = aligned
    elif tail:
        external, load_async = 0, False

    if hit_diverged and not external:
        # Without a transfer the deeper attention prefix lacks its Mamba state.
        blocks, local, request.shared_prefix_boundary = scheduler.kv_cache_manager.get_computed_blocks(request)
    return blocks, local, external, load_async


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
