# SPDX-License-Identifier: Apache-2.0
"""Prefix lookup and output construction shared by copied schedulers."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from vllm.v1.core.sched.output import CachedRequestData
from vllm.v1.kv_cache_interface import MambaSpec

from vllm_ascend.utils import vllm_version_is

if TYPE_CHECKING:
    from vllm.v1.core.kv_cache_manager import KVCacheBlocks
    from vllm.v1.core.sched.scheduler import Scheduler
    from vllm.v1.request import Request

if not vllm_version_is("0.34.0"):
    from vllm.v1.core.sched.output import IterationDetails


def _can_trim_local_hit(scheduler: Scheduler, computed_blocks: KVCacheBlocks, boundary: int) -> bool:
    manager = scheduler.kv_cache_manager
    return all(
        not group.kv_cache_spec.prefix_cacheable
        # As in truncate_computed_blocks, the connector can supply the final Mamba state.
        or isinstance(group.kv_cache_spec, MambaSpec)
        or len(blocks) * mgr.block_size >= boundary
        for blocks, mgr, group in zip(
            computed_blocks.blocks,
            manager.coordinator.single_type_managers,
            manager.kv_cache_config.kv_cache_groups,
            strict=True,
        )
    )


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
    # A hybrid group can be too short to cover the aligned prefix.
    # Reset before lookup so the connector sees the actual local boundary.
    if tail and aligned and not _can_trim_local_hit(scheduler, blocks, aligned):
        blocks = scheduler.kv_cache_manager.empty_kv_cache_blocks
        local = aligned = tail = 0
        request.shared_prefix_boundary = 0
        hit_diverged = False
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
    """Keep CoW blocks alive until the step that executes the copies completes."""
    copies, retained = scheduler.kv_cache_manager.take_kv_cache_block_copies()
    if copies:
        # Only non-empty steps advance the sequence number.
        scheduler._free_cow_retained_blocks(retained, scheduler.sched_step_seq + 1)
    return {"kv_cache_block_copies": copies or None}
