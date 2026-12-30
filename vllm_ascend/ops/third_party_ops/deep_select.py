# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Lazy access to DeepSeek's ``deep_select`` top-k operators."""

from __future__ import annotations

from typing import Any

from ._base import LazyLibrary, ThirdPartyOpsUnavailableError

PACKAGE = "deep_select"

_library = LazyLibrary(PACKAGE)


def is_available() -> bool:
    """Return whether the ``deep_select`` package is installed."""
    return _library.is_available()


def get_op(name: str) -> Any:
    """Return an operator exported by ``deep_select``."""
    return _library.get_op(name)


def find_op(name: str) -> Any | None:
    """Like :func:`get_op`, but return ``None`` when the operator is unavailable."""
    return _library.find_op(name)


def get_topk() -> Any:
    return get_op("topk")


def get_stride_requirement() -> Any:
    return get_op("get_stride_requirement")


__all__ = [
    "PACKAGE",
    "ThirdPartyOpsUnavailableError",
    "find_op",
    "get_op",
    "get_stride_requirement",
    "get_topk",
    "is_available",
]
