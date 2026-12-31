# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Lazy, registry-driven access to the vendored flash-linear-attention ops.

Call sites and the Triton override machinery depend on these symbols remaining
lazy: importing the vendored FLA ``ops`` package can initialize the NPU before
the worker selects its device. The inventory lives in :mod:`registry` and
resolution in :mod:`loader`.
"""

from __future__ import annotations

from collections.abc import Callable
from types import ModuleType
from typing import Any

from ..common.base import ThirdPartyOpsUnavailableError
from ..common.managed import ManagedOps
from . import errors, loader, policies, registry
from .errors import FlashLinearAttentionUnavailableError
from .registry import OP_SPECS, OPS_MODULE, PACKAGE, FlashLinearAttentionEntry, get_spec

__all__ = [
    "OPS_MODULE",
    "OP_SPECS",
    "PACKAGE",
    "FlashLinearAttentionEntry",
    "FlashLinearAttentionUnavailableError",
    "ThirdPartyOpsUnavailableError",
    "describe",
    "errors",
    "get",
    "get_fused_recurrent_gated_delta_rule",
    "get_fused_rms_norm_gated",
    "get_index_module",
    "get_l2norm_fwd",
    "get_layernorm_fn",
    "get_prepare_lens",
    "get_spec",
    "get_suppress_level",
    "get_tensor_cache",
    "is_available",
    "lazy_tensor_cache",
    "loader",
    "operator_names",
    "policies",
    "preload",
    "registry",
    "require",
]

_ops = ManagedOps(
    registry._registry,
    loader,
    error_cls=FlashLinearAttentionUnavailableError,
    spec_kind="FLA entry",
)
is_available = _ops.is_available
get = _ops.get
require = _ops.require
preload = _ops.preload
describe = _ops.describe
operator_names = _ops.operator_names


# Compatibility helpers for callers written against the pre-registry wrapper.
def get_fused_recurrent_gated_delta_rule() -> Any:
    return require("fused_recurrent_gated_delta_rule")


def get_l2norm_fwd() -> Any:
    return require("l2norm_fwd")


def get_fused_rms_norm_gated() -> Any:
    return require("fused_rms_norm_gated")


def get_layernorm_fn() -> Any:
    return require("layernorm_fn")


def get_suppress_level() -> int:
    return require("suppress_level")


def get_prepare_lens() -> Any:
    return require("prepare_lens")


def get_tensor_cache() -> Any:
    return require("tensor_cache")


def lazy_tensor_cache(fn: Callable[..., Any]) -> Callable[..., Any]:
    """Decorate ``fn`` with FLA's ``tensor_cache``, resolved on first call."""
    return policies.lazy_tensor_cache(get_tensor_cache, fn)


def get_index_module() -> ModuleType:
    return require("index_module")


def __getattr__(name: str) -> Any:
    """Resolve a registered FLA entry lazily as a module attribute."""
    return _ops.resolve_attribute(__name__, name)
