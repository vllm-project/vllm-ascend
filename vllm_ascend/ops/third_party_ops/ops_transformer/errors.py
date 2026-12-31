# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Errors raised when a CANN ops-transformer entry point is unavailable."""

from __future__ import annotations

from ..common.base import ThirdPartyOpsUnavailableError


class CannOpsUnavailableError(ThirdPartyOpsUnavailableError):
    """The CANN ops-transformer package or a requested entry point is unavailable."""
