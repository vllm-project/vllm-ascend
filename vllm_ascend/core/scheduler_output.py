# SPDX-License-Identifier: Apache-2.0
"""vLLM release/main output construction shared by copied schedulers."""

from __future__ import annotations

from inspect import signature
from typing import TYPE_CHECKING, Any

from vllm.v1.core.sched.output import CachedRequestData, IterationDetails, KVConnectorBlockState

from vllm_ascend.utils import vllm_version_is

if TYPE_CHECKING:
    from vllm.v1.core.sched.scheduler import Scheduler

_KV_CONNECTOR_BLOCK_STATE_HAS_INFLIGHT_SYNC = (
    "has_inflight_sync_kv_loads" in signature(KVConnectorBlockState).parameters
)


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


def make_kv_connector_block_state(
    *,
    req_ids: set[str],
    resolve_block_ids: Any,
    boundary_state_offloads: dict[str, list[tuple[int, int, int]]],
    has_inflight_sync_kv_loads: bool,
) -> KVConnectorBlockState:
    kwargs: dict[str, Any] = {
        "req_ids": req_ids,
        "resolve_block_ids": resolve_block_ids,
        "boundary_state_offloads": boundary_state_offloads,
    }
    if _KV_CONNECTOR_BLOCK_STATE_HAS_INFLIGHT_SYNC:
        kwargs["has_inflight_sync_kv_loads"] = has_inflight_sync_kv_loads
    return KVConnectorBlockState(**kwargs)


def connector_allows_preemption(scheduler: Any, request: Any) -> bool:
    """Honor the connector preemption veto on lanes that expose it."""
    if vllm_version_is("0.35.0"):
        return True
    upstream_check = getattr(scheduler, "_connector_allows_preemption", None)
    if upstream_check is not None:
        return bool(upstream_check(request))
    connector = getattr(scheduler, "connector", None)
    can_preempt = getattr(connector, "can_preempt", None)
    if can_preempt is None:
        return True
    return bool(can_preempt(request.request_id))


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
