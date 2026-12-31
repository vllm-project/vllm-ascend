# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Lazy access to AscendC ``batch_invariant_ops`` operators."""

from __future__ import annotations

from types import ModuleType
from typing import Any

from .common.base import LazyLibrary, ThirdPartyOpsUnavailableError

PACKAGE = "batch_invariant_ops"

_library = LazyLibrary(PACKAGE)


def is_available() -> bool:
    """Return whether the ``batch_invariant_ops`` package is installed."""
    return _library.is_available()


def get_module() -> ModuleType:
    """Import the ``batch_invariant_ops`` package."""
    return _library.import_module()


def get_reduce_sum() -> Any:
    return _library.import_module().npu_reduce_sum_batch_invariant


FIA_WORKSPACE_QUERY = "_npu_fused_infer_attention_score_batch_invariant_get_max_workspace"


def get_fia_workspace_query(module: ModuleType | None = None) -> Any:
    """Return the FIA workspace-size query exported by ``batch_invariant_ops``."""
    module = module if module is not None else get_module()
    return getattr(module, FIA_WORKSPACE_QUERY, None)


__all__ = [
    "PACKAGE",
    "ThirdPartyOpsUnavailableError",
    "get_fia_workspace_query",
    "get_module",
    "get_reduce_sum",
    "is_available",
]
