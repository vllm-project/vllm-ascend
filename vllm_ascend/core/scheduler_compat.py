# SPDX-License-Identifier: Apache-2.0
"""vLLM v0.34.0 compatibility helpers shared by copied Ascend schedulers."""

from __future__ import annotations

from typing import Any

from vllm_ascend.utils import scheduler_collects_stats, vllm_version_is


def get_max_async_kv_loads_per_step(scheduler_config: Any) -> int | None:
    """Return max_async_kv_loads_per_step on main, or None on v0.34.0."""
    if vllm_version_is("0.34.0"):
        return None
    return scheduler_config.max_async_kv_loads_per_step


def scheduler_output_version_kwargs(
    scheduler: Any,
    iteration_details: Any,
    scheduled_encoder_inputs: dict[str, list[int]],
) -> dict[str, Any]:
    """Build version-specific SchedulerOutput keyword arguments."""
    if vllm_version_is("0.34.0"):
        scheduled_encoder_input_stats = None
        if scheduler_collects_stats(scheduler) and scheduler.observability_config.enable_logging_iteration_details:
            scheduled_encoder_input_stats = scheduler._make_scheduled_encoder_input_stats(scheduled_encoder_inputs)
        return {
            "scheduled_encoder_input_stats": scheduled_encoder_input_stats,
        }
    return {"iteration_details": iteration_details}


def should_defer_local_prefills(scheduler: Any, defer_prefills: bool) -> bool:
    """Apply vLLM v0.34.0 local prefill cadence throttling (moved to EngineCore on main)."""
    if (
        not defer_prefills
        and vllm_version_is("0.34.0")
        and scheduler.local_prefill_interval > 1
        and not scheduler.prefill_capacity_bound
        # Treat this call as executed step `num_executed_steps + 1`,
        # matching `update_local_prefill_cadence`.
        and (scheduler.num_executed_steps + 1) - scheduler.last_prefill_step < scheduler.local_prefill_interval
        and any(not r.is_prefill_chunk for r in scheduler.running)
    ):
        return True
    return defer_prefills


def update_local_prefill_cadence(
    scheduler: Any,
    total_num_scheduled_tokens: int,
    prefill_scheduled: bool,
    prefill_admitted: bool,
) -> None:
    """Update vLLM v0.34.0 local prefill cadence counters after scheduling."""
    if not vllm_version_is("0.34.0"):
        return
    # Increment before stamping so `last_prefill_step` includes this step.
    if total_num_scheduled_tokens > 0:
        scheduler.num_executed_steps += 1
    if scheduler.local_prefill_interval > 1 and (prefill_scheduled or prefill_admitted):
        scheduler.last_prefill_step = scheduler.num_executed_steps
