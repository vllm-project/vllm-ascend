# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Lazy access to fla_npu AscendC operators and capability probes."""

from __future__ import annotations

import inspect
from collections.abc import Callable
from functools import partial
from types import ModuleType
from typing import Any

from ._base import LazyLibrary, ThirdPartyOpsUnavailableError

PACKAGE = "fla_npu"
ASCENDC_MODULE = "fla_npu.ops.ascendc"

_library = LazyLibrary(PACKAGE, ops_module=ASCENDC_MODULE)


def is_available() -> bool:
    """Return whether the ``fla_npu`` package is installed."""
    return _library.is_available()


def get_op(name: str) -> Any:
    """Return an operator exported by ``fla_npu.ops.ascendc``."""
    return _library.get_op(name, ASCENDC_MODULE)


def find_op(name: str) -> Any | None:
    """Like :func:`get_op`, but return ``None`` when the operator is unavailable."""
    return _library.find_op(name, ASCENDC_MODULE)


def get_ascendc_module() -> ModuleType:
    """Import ``fla_npu.ops.ascendc`` lazily.

    Uses ``from fla_npu.ops import ascendc`` so a backend attached to the
    package at runtime (for example by tests) is honored.
    """
    from fla_npu.ops import ascendc

    return ascendc


def get_causal_conv1d_fn() -> Any:
    return get_op("causal_conv1d_fn")


def get_causal_conv1d_update() -> Any:
    return get_op("causal_conv1d_update")


def get_recurrent_gated_delta_rule() -> Any:
    return get_op("recurrent_gated_delta_rule")


def get_chunk_kda_fwd() -> Any:
    return get_op("chunk_kda_fwd")


def get_recurrent_kda() -> Any:
    return get_op("recurrent_kda")


def get_chunk_gated_delta_rule_fwd() -> Any:
    return get_op("chunk_gated_delta_rule_fwd")


def get_gdn_prefill_op(supports_chunk32: bool) -> Callable | None:
    """Resolve the optional fused GDN prefill entry, or ``None`` when absent."""
    try:
        op = get_chunk_gated_delta_rule_fwd()
    except (ImportError, OSError, RuntimeError):
        return None
    if supports_chunk32 and "output_beta_eff" in inspect.signature(op).parameters:
        return partial(op, output_beta_eff=False)
    return op


def supports_recurrent_gated_delta_rule(required_params: set[str], default_op: Any) -> bool:
    """Probe the installed recurrent GDN backend without touching tensor data."""
    try:
        ascendc = get_ascendc_module()
        resolver = getattr(ascendc, "_get_direct_op", None)
        op = resolver("npu_recurrent_gated_delta_rule") if resolver is not None else default_op
        return callable(op) and required_params.issubset(inspect.signature(op).parameters)
    except (ImportError, AttributeError, RuntimeError, TypeError, ValueError):
        # An unavailable or uninspectable optional API must not enable fusion.
        return False


__all__ = [
    "ASCENDC_MODULE",
    "PACKAGE",
    "ThirdPartyOpsUnavailableError",
    "find_op",
    "get_ascendc_module",
    "get_causal_conv1d_fn",
    "get_causal_conv1d_update",
    "get_chunk_gated_delta_rule_fwd",
    "get_chunk_kda_fwd",
    "get_gdn_prefill_op",
    "get_op",
    "get_recurrent_gated_delta_rule",
    "get_recurrent_kda",
    "is_available",
    "supports_recurrent_gated_delta_rule",
]
