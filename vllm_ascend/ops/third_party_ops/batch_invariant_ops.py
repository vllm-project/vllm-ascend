# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Lazy access to AscendC ``batch_invariant_ops`` operators."""

from __future__ import annotations

from types import ModuleType
from typing import Any

from ._base import LazyLibrary, ThirdPartyOpsUnavailableError

PACKAGE = "batch_invariant_ops"

_library = LazyLibrary(PACKAGE)


def is_available() -> bool:
    """Return whether the ``batch_invariant_ops`` package is installed."""
    return _library.is_available()


def get_module() -> ModuleType:
    """Import the ``batch_invariant_ops`` package."""
    return _library.import_module()


def get_op(name: str) -> Any:
    """Return an operator exported by ``batch_invariant_ops``."""
    return _library.get_op(name)


def find_op(name: str) -> Any | None:
    """Like :func:`get_op`, but return ``None`` when the operator is unavailable."""
    return _library.find_op(name)


def get_reduce_sum() -> Any:
    return get_op("npu_reduce_sum_batch_invariant")


FIA_WORKSPACE_QUERY = "_npu_fused_infer_attention_score_batch_invariant_get_max_workspace"


def get_fia_workspace_query(module: ModuleType | None = None) -> Any:
    """Return the FIA workspace-size query exported by ``batch_invariant_ops``."""
    module = module if module is not None else get_module()
    return getattr(module, FIA_WORKSPACE_QUERY, None)


__all__ = [
    "PACKAGE",
    "ThirdPartyOpsUnavailableError",
    "find_op",
    "get_fia_workspace_query",
    "get_module",
    "get_op",
    "get_reduce_sum",
    "is_available",
]
