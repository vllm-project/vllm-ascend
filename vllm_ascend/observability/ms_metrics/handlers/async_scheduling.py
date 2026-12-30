# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Symbol-hook metrics for async scheduling.

``_update_seq_lens_cpu`` covers both async scheduling rows: the whole call is
the seq_lens update, and the blocking D2H wait it performs is split out into
``NPUModelRunner._sync_num_computed_tokens`` so both rows get plain symbol
hooks. Gating the hooks through the framework (instead of a helper called
from the runner) keeps ``async_scheduling:d2h_sync_ms`` dark when collection
is turned off. Output placeholders still have no per-step hook
(see async_scheduling_metrics.yaml).

``d2h_sync_ms`` only emits samples when that call really waits on the D2H copy:
a speculator is active, or speculative PP keeps the CPU token counts in sync
and the skip fast path does not apply. Plain async scheduling without
speculative decoding never blocks there, so only ``seq_lens_update_ms`` is
reported for that configuration.
"""

from typing import Any

from vllm_ascend.observability.ms_metrics.handlers.common import (
    METRIC_LEVEL_DETAIL,
    MetricSpec,
    MetricType,
    invoke_original,
    metric_enabled,
    record_observation,
)

_recorders: dict[str, Any] = {}
_KEY = "async_scheduling"

_SEQ_LENS_SPEC = MetricSpec(
    "async_scheduling:seq_lens_update_ms",
    MetricType.HISTOGRAM,
    (),
    level=METRIC_LEVEL_DETAIL,
)
_D2H_SYNC_SPEC = MetricSpec(
    "async_scheduling:d2h_sync_ms",
    MetricType.HISTOGRAM,
    (),
    level=METRIC_LEVEL_DETAIL,
)
_SPECS = (_SEQ_LENS_SPEC, _D2H_SYNC_SPEC)


def async_scheduling_seq_lens_update_handler(original_func, runner, *args, **kwargs):
    """Wall clock of ``_update_seq_lens_cpu``, including the D2H synchronize."""
    # Level gate first: skip the timing reads on the per-step path when
    # metrics are off or no provider is installed.
    if not metric_enabled(_SEQ_LENS_SPEC):
        return original_func(runner, *args, **kwargs)
    result, elapsed_ms = invoke_original(original_func, (runner, *args), kwargs)
    record_observation(
        _recorders,
        _KEY,
        _SPECS,
        _SEQ_LENS_SPEC,
        elapsed_ms,
        {},
        "async_scheduling",
    )
    return result


def async_scheduling_d2h_sync_handler(original_func, runner, *args, **kwargs):
    """Wall clock of the blocking D2H wait in ``_update_seq_lens_cpu``.

    The synchronization must happen even when the metric is off, so the
    original method is always called; only the clock sampling and the
    recording are gated on the active level. ``*args``/``**kwargs`` keep the
    hook mounted when the wrapped method gains parameters.
    """
    if not metric_enabled(_D2H_SYNC_SPEC):
        return original_func(runner, *args, **kwargs)
    result, elapsed_ms = invoke_original(original_func, (runner, *args), kwargs)
    record_observation(
        _recorders,
        _KEY,
        _SPECS,
        _D2H_SYNC_SPEC,
        elapsed_ms,
        {},
        "async_scheduling",
    )
    return result
