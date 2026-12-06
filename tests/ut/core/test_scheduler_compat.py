# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""Compatibility unit tests for Ascend synced schedulers."""

from __future__ import annotations

from types import SimpleNamespace

from vllm_ascend.core.scheduler_compat import (
    get_max_async_kv_loads_per_step,
    scheduler_output_version_kwargs,
    should_defer_local_prefills,
    update_local_prefill_cadence,
)
from vllm_ascend.utils import vllm_version_is


def test_get_max_async_kv_loads_per_step_version_compat() -> None:
    """Return None on v0.34.0 and read the configured field on main."""
    if vllm_version_is("0.34.0"):
        assert get_max_async_kv_loads_per_step(SimpleNamespace()) is None
    else:
        assert get_max_async_kv_loads_per_step(SimpleNamespace(max_async_kv_loads_per_step=3)) == 3


def test_scheduler_output_version_kwargs() -> None:
    """Return scheduled_encoder_input_stats on v0.34.0 and iteration_details on main."""
    sentinel_stats = object()
    sentinel_details = object()
    scheduler = SimpleNamespace(
        **{"log_stats" if vllm_version_is("0.34.0") else "collect_stats": True},
        observability_config=SimpleNamespace(enable_logging_iteration_details=True),
        _make_scheduled_encoder_input_stats=lambda inputs: sentinel_stats,
    )
    kwargs = scheduler_output_version_kwargs(scheduler, sentinel_details, {"req-1": [0]})
    if vllm_version_is("0.34.0"):
        assert kwargs == {"scheduled_encoder_input_stats": sentinel_stats}
    else:
        assert kwargs == {"iteration_details": sentinel_details}


def test_local_prefill_cadence_helpers_version_compat() -> None:
    """Apply local prefill cadence helpers on v0.34.0 and no-op on main."""
    scheduler = SimpleNamespace(
        local_prefill_interval=3,
        prefill_capacity_bound=False,
        num_executed_steps=1,
        last_prefill_step=1,
        running=[SimpleNamespace(is_prefill_chunk=False)],
    )
    deferred = should_defer_local_prefills(scheduler, defer_prefills=False)
    update_local_prefill_cadence(
        scheduler,
        total_num_scheduled_tokens=4,
        prefill_scheduled=False,
        prefill_admitted=True,
    )
    if vllm_version_is("0.34.0"):
        assert deferred is True
        assert scheduler.num_executed_steps == 2
        assert scheduler.last_prefill_step == 2
    else:
        assert deferred is False
        assert scheduler.num_executed_steps == 1
        assert scheduler.last_prefill_step == 1
