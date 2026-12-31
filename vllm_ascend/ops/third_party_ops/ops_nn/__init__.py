# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Lazy, registry-driven access to CANN ops-nn operators.

Call sites resolve operators through this package; they never import
``cann_ops_nn`` directly. The inventory lives in :mod:`registry`, resolution
in :mod:`loader`, and vLLM-specific validation in :mod:`policies`.

The compatibility helpers at the bottom delegate to the same registry so
existing call sites keep working while new code can use :func:`require`,
:func:`get`, and :func:`preload`.
"""

from __future__ import annotations

from typing import Any

from ..common.base import ThirdPartyOpsUnavailableError
from ..common.managed import ManagedOps
from . import errors, loader, policies, registry
from .errors import CannOpsNNUnavailableError
from .registry import OP_SPECS, PACKAGE, CannOpsNNEntry, get_spec

__all__ = [
    "OP_SPECS",
    "PACKAGE",
    "CannOpsNNEntry",
    "CannOpsNNUnavailableError",
    "ThirdPartyOpsUnavailableError",
    "describe",
    "errors",
    "get",
    "get_situ_mx_quant",
    "get_spec",
    "get_turbo_quant",
    "get_union_sparse_gen",
    "get_union_sparse_gen_builder",
    "get_union_sparse_gen_launch",
    "has_union_sparse_gen_launch",
    "is_available",
    "loader",
    "operator_names",
    "policies",
    "preload",
    "registry",
    "require",
    "union_sparse_gen_ready",
]

_ops = ManagedOps(
    registry._registry,
    loader,
    error_cls=CannOpsNNUnavailableError,
    spec_kind="cann_ops_nn entry",
)
is_available = _ops.is_available
get = _ops.get
require = _ops.require
preload = _ops.preload
describe = _ops.describe
operator_names = _ops.operator_names


# Compatibility helpers for callers written against the pre-registry wrapper.
def get_union_sparse_gen() -> Any:
    return require("union_sparse_gen")


def get_union_sparse_gen_launch() -> Any:
    return require("union_sparse_gen_launch")


def has_union_sparse_gen_launch() -> bool:
    """Return whether the installed package exports ``union_sparse_gen_launch``."""
    try:
        return callable(require("union_sparse_gen_launch"))
    except (ImportError, OSError, RuntimeError, AttributeError):
        return False


def get_union_sparse_gen_builder() -> Any:
    """Return the builder used to validate the union sparse attention path."""
    return require("union_sparse_gen_builder")


def union_sparse_gen_ready() -> bool:
    """Return whether the union sparse generator builder can be loaded."""
    try:
        builder = require("union_sparse_gen_builder")
    except (ImportError, OSError, RuntimeError, AttributeError):
        return False
    return policies.builder_ready(builder)


def get_situ_mx_quant() -> Any:
    return require("situ_mx_quant")


def get_turbo_quant() -> Any:
    """Return ``torch.ops.cann_ops_nn.turbo_quant``."""
    return require("turbo_quant")


def __getattr__(name: str) -> Any:
    """Resolve a registered ops-nn entry point lazily as a module attribute."""
    return _ops.resolve_attribute(__name__, name)
