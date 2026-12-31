# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Compatibility re-exports for third-party operator lazy-import helpers."""

from .common.base import (
    LazyCallable,
    LazyLibrary,
    ThirdPartyOpsUnavailableError,
    is_module_available,
)

__all__ = [
    "LazyCallable",
    "LazyLibrary",
    "ThirdPartyOpsUnavailableError",
    "is_module_available",
]
