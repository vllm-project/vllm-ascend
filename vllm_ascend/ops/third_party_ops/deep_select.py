# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Lazy access to DeepSeek's ``deep_select`` top-k operators."""

from __future__ import annotations

from typing import Any

from .common.base import LazyLibrary, ThirdPartyOpsUnavailableError

PACKAGE = "deep_select"

_library = LazyLibrary(PACKAGE)


def is_available() -> bool:
    """Return whether the ``deep_select`` package is installed."""
    return _library.is_available()


def get_topk() -> Any:
    return _library.import_module().topk


def get_stride_requirement() -> Any:
    return _library.import_module().get_stride_requirement


__all__ = [
    "PACKAGE",
    "ThirdPartyOpsUnavailableError",
    "get_stride_requirement",
    "get_topk",
    "is_available",
]
