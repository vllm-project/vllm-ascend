# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Errors raised when a fla_npu operator entry point is unavailable."""

from __future__ import annotations

from ..common.base import ThirdPartyOpsUnavailableError


class FlaNpuUnavailableError(ThirdPartyOpsUnavailableError):
    """The ``fla_npu`` package or one of its AscendC operators is unavailable."""
