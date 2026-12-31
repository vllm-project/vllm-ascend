# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Errors raised when a CANN ops-nn entry point is unavailable."""

from __future__ import annotations

from ..common.base import ThirdPartyOpsUnavailableError


class CannOpsNNUnavailableError(ThirdPartyOpsUnavailableError):
    """The CANN ops-nn package or one of its managed entry points is unavailable."""
