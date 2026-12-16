# SPDX-License-Identifier: Apache-2.0
"""KV cache handling and output construction shared by copied schedulers."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from vllm.v1.core.sched.output import CachedRequestData, IterationDetails

from vllm_ascend.utils import vllm_version_is

if TYPE_CHECKING:
    from vllm.v1.core.kv_cache_manager import KVCacheBlocks
    from vllm.v1.core.sched.scheduler import Scheduler
    from vllm.v1.request import Request


def get_prefix_cache_hit(scheduler: Scheduler, request: Request) -> tuple[KVCacheBlocks, int, int, bool] | None:
    """Return blocks, local tokens, external tokens and async load mode, or defer a pending lookup."""
    max_cache_hit_length = None
    if not vllm_version_is("0.35.0") and scheduler.prefill_chunk_alignment > 1:
        # A one-token tail would run on the decode kernel.
        max_cache_hit_length = max(0, request.get_max_cache_hit_length() - 1)
    blocks, local, request.shared_prefix_boundary, hit_diverged = scheduler._get_local_prefix_cache_hit(
        request, max_cache_hit_length
    )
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
        blocks, local, request.shared_prefix_boundary = scheduler.kv_cache_manager.get_computed_blocks(
            request, max_cache_hit_length
        )
    return blocks, local, external, load_async


def get_loaded_kv_group_ids(scheduler: Scheduler, request: Request, num_computed_tokens: int) -> tuple[int, ...]:
    """Return the groups an async KV load will populate so allocation skips zeroing them."""
    connector = scheduler.connector
    if connector is None:
        return ()
    if vllm_version_is("0.35.0"):
        return connector.get_loaded_kv_cache_group_ids(request)
    return connector.get_loaded_kv_cache_group_ids_for_prefix(request, num_computed_tokens)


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
