# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Lazy, registry-driven access to CATLASS modules used by vllm-ascend.

CATLASS is an optional DSL/runtime dependency of FlashInfer's ``catlass_dsl``
backend. Keeping its availability check here prevents vLLM call sites and
policies from hard-coding optional-package imports.
"""

from __future__ import annotations

from types import ModuleType
from typing import Any

from ..common.base import ThirdPartyOpsUnavailableError
from ..common.managed import ManagedOps
from . import errors, loader, registry
from .errors import CatlassUnavailableError
from .registry import OP_SPECS, PACKAGE, TLA_MODULE, CatlassEntry, get_spec

__all__ = [
    "OP_SPECS",
    "PACKAGE",
    "TLA_MODULE",
    "CatlassEntry",
    "CatlassUnavailableError",
    "ThirdPartyOpsUnavailableError",
    "describe",
    "errors",
    "get",
    "get_spec",
    "get_tla_module",
    "is_available",
    "loader",
    "operator_names",
    "preload",
    "registry",
    "require",
    "require_tla",
]

_ops = ManagedOps(
    registry._registry,
    loader,
    error_cls=CatlassUnavailableError,
    spec_kind="CATLASS entry",
)
is_available = _ops.is_available
get = _ops.get
require = _ops.require
preload = _ops.preload
describe = _ops.describe
operator_names = _ops.operator_names


def get_tla_module() -> ModuleType:
    """Return the optional ``catlass.tla`` module."""
    return require("tla")


def require_tla() -> ModuleType:
    """Return ``catlass.tla`` or raise :class:`CatlassUnavailableError`."""
    return require("tla")


def __getattr__(name: str) -> Any:
    """Resolve a registered CATLASS entry lazily as a module attribute."""
    return _ops.resolve_attribute(__name__, name)
