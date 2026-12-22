# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Symbol-hook metrics for MoE communication selection.

``set_additional_forward_context`` is the upstream platform hook that runs once
per forward context. It selects the MoE communication method, which is where
ModelRunner V2 exposes the per-step choice.
"""

from typing import Any

from vllm_ascend.observability.ms_metrics.handlers.common import (
    METRIC_LEVEL_DETAIL,
    MetricSpec,
    MetricType,
    metric_enabled,
    record_observation,
)

_recorders: dict[str, Any] = {}
_KEY = "parallel"

_MOE_COMM_SELECTION_SPEC = MetricSpec(
    "parallel:moe_comm_selection_total",
    MetricType.COUNTER,
    ("comm",),
    level=METRIC_LEVEL_DETAIL,
)
_SPECS = (_MOE_COMM_SELECTION_SPEC,)


def moe_comm_selection_handler(original_func, *args, **kwargs):
    """Count the MoE communication method chosen for each forward context.

    Non-MoE models return ``None`` and are skipped instead of being recorded as
    a ``comm=none`` series.
    """
    # Level gate first: skip the result inspection and the label resolution on
    # the per-forward path when the detail level is not enabled.
    if not metric_enabled(_MOE_COMM_SELECTION_SPEC):
        return original_func(*args, **kwargs)
    result = original_func(*args, **kwargs)
    comm_type = result.get("moe_comm_type") if isinstance(result, dict) else None
    if comm_type is not None:
        record_observation(
            _recorders,
            _KEY,
            _SPECS,
            _MOE_COMM_SELECTION_SPEC,
            1.0,
            {"comm": getattr(comm_type, "name", str(comm_type))},
            "parallel",
        )
    return result
