# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Capability and signature policies for optional ``fla_npu`` operators."""

from __future__ import annotations

import inspect
from collections.abc import Callable
from functools import partial
from typing import Any


def gdn_prefill_op(
    resolve_chunk_op: Callable[[], Any],
    supports_chunk32: bool,
) -> Callable | None:
    """Resolve the optional fused GDN prefill entry, or ``None`` when absent."""
    try:
        op = resolve_chunk_op()
    except (ImportError, OSError, RuntimeError):
        return None
    if supports_chunk32 and "output_beta_eff" in inspect.signature(op).parameters:
        return partial(op, output_beta_eff=False)
    return op


def supports_recurrent_gated_delta_rule(
    get_ascendc_module: Callable[[], Any],
    required_params: set[str],
    default_op: Any,
) -> bool:
    """Probe the installed recurrent GDN backend without touching tensor data."""
    try:
        ascendc = get_ascendc_module()
        resolver = getattr(ascendc, "_get_direct_op", None)
        op = resolver("npu_recurrent_gated_delta_rule") if resolver is not None else default_op
        return callable(op) and required_params.issubset(inspect.signature(op).parameters)
    except (ImportError, AttributeError, RuntimeError, TypeError, ValueError):
        # An unavailable or uninspectable optional API must not enable fusion.
        return False
