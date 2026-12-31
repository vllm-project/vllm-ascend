# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Lazy, registry-driven access to CANN ops-transformer operators.

Call sites resolve operators through this package; they never import
``cann_ops_transformer`` directly. The operator inventory lives in
:mod:`registry`, resolution in :mod:`loader`, and signature-based feature
probes in :mod:`capabilities`.

* ``cann_ops_transformer`` is imported only when an operator is requested;
* registered operators can be used as module attributes (for example
  ``ops_transformer.mla_prolog``) or through :func:`require` / :func:`get`;
* compute and metadata operators are resolved together with :func:`pair`;
* missing packages, symbols, and capabilities raise
  :class:`CannOpsUnavailableError`.
"""

from __future__ import annotations

from typing import Any

from ..common.base import ThirdPartyOpsUnavailableError
from ..common.managed import ManagedOps
from . import capabilities, compat, errors, loader, registry
from .errors import CannOpsUnavailableError
from .loader import CANN_OPS_MODULE, CANN_OPS_PACKAGE
from .registry import OP_SPECS, OpSpec, get_spec

__all__ = [
    "CANN_OPS_MODULE",
    "CANN_OPS_PACKAGE",
    "OP_SPECS",
    "CannOpsUnavailableError",
    "OpSpec",
    "ThirdPartyOpsUnavailableError",
    "capabilities",
    "describe",
    "errors",
    "get",
    "get_spec",
    "is_available",
    "loader",
    "operator_names",
    "pair",
    "preload",
    "registry",
    "require",
    "supports",
    "supports_operator",
]


class OpsTransformerManagedOps(ManagedOps[OpSpec]):
    """Managed facade with feature-gated operator resolution."""

    def require(self, name: str, feature: str | None = None) -> Any:
        """Resolve ``name`` and optionally require a capability probe to pass."""
        op = self.loader.resolve(name)
        if feature is not None and not capabilities.supports(op, feature):
            raise CannOpsUnavailableError(
                f"operator '{name}' does not support feature '{feature}'.",
                op=name,
                reason="missing_feature",
            )
        return op


_ops = OpsTransformerManagedOps(
    registry._registry,
    loader,
    error_cls=CannOpsUnavailableError,
    spec_kind="ops-transformer operator",
)
is_available = _ops.is_available
get = _ops.get
require = _ops.require
pair = _ops.pair
preload = _ops.preload
describe = _ops.describe
operator_names = _ops.operator_names


def supports(op: Any, feature: str) -> bool:
    """Return whether a resolved operator binding supports ``feature``."""
    return capabilities.supports(op, feature)


def supports_operator(name: str, feature: str) -> bool:
    """Resolve ``name`` and report whether it supports ``feature``."""
    return capabilities.supports_operator(name, feature)


def __getattr__(name: str) -> Any:
    """Resolve a registered CANN entry point lazily as a module attribute."""
    return _ops.resolve_attribute(__name__, name)


compat.install()
