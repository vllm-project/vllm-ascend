# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Lazy, registry-driven access to ``fla_npu`` AscendC operators.

Call sites resolve operators through this package; they never import
``fla_npu`` directly. The operator inventory lives in :mod:`registry`,
lazy resolution and runtime backend attachment in :mod:`loader`, and
signature-based capability probes in :mod:`policies`.
"""

from __future__ import annotations

from collections.abc import Callable
from types import ModuleType
from typing import Any

from ..common.base import ThirdPartyOpsUnavailableError
from ..common.managed import ManagedOps
from . import errors, loader, policies, registry
from .errors import FlaNpuUnavailableError
from .registry import ASCENDC_MODULE, OP_SPECS, PACKAGE, FlaNpuOpSpec, get_spec

__all__ = [
    "ASCENDC_MODULE",
    "OP_SPECS",
    "PACKAGE",
    "FlaNpuOpSpec",
    "FlaNpuUnavailableError",
    "ThirdPartyOpsUnavailableError",
    "describe",
    "errors",
    "get",
    "get_ascendc_module",
    "get_causal_conv1d_fn",
    "get_causal_conv1d_update",
    "get_chunk_gated_delta_rule_fwd",
    "get_chunk_kda_fwd",
    "get_gdn_prefill_op",
    "get_recurrent_gated_delta_rule",
    "get_recurrent_kda",
    "get_spec",
    "is_available",
    "loader",
    "operator_names",
    "policies",
    "preload",
    "registry",
    "require",
    "supports_recurrent_gated_delta_rule",
]

_ops = ManagedOps(
    registry._registry,
    loader,
    error_cls=FlaNpuUnavailableError,
    spec_kind="fla_npu operator",
)
is_available = _ops.is_available
get = _ops.get
require = _ops.require
preload = _ops.preload
describe = _ops.describe
operator_names = _ops.operator_names


def get_ascendc_module() -> ModuleType:
    """Import and return the ``fla_npu.ops.ascendc`` backend module."""
    return loader.get_ascendc_module()


# Compatibility helpers for callers written against the pre-registry wrapper.
def get_causal_conv1d_fn() -> Any:
    return require("causal_conv1d_fn")


def get_causal_conv1d_update() -> Any:
    return require("causal_conv1d_update")


def get_recurrent_gated_delta_rule() -> Any:
    return require("recurrent_gated_delta_rule")


def get_chunk_kda_fwd() -> Any:
    return require("chunk_kda_fwd")


def get_recurrent_kda() -> Any:
    return require("recurrent_kda")


def get_chunk_gated_delta_rule_fwd() -> Any:
    return require("chunk_gated_delta_rule_fwd")


def get_gdn_prefill_op(supports_chunk32: bool) -> Callable | None:
    """Resolve the optional fused GDN prefill entry, or ``None`` when absent."""
    return policies.gdn_prefill_op(
        lambda: require("chunk_gated_delta_rule_fwd"),
        supports_chunk32,
    )


def supports_recurrent_gated_delta_rule(required_params: set[str], default_op: Any) -> bool:
    """Probe the installed recurrent GDN backend without touching tensor data."""
    return policies.supports_recurrent_gated_delta_rule(
        get_ascendc_module,
        required_params,
        default_op,
    )


def __getattr__(name: str) -> Any:
    """Resolve a registered ``fla_npu`` operator lazily as a module attribute."""
    return _ops.resolve_attribute(__name__, name)
