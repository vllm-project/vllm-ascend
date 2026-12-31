# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Errors raised when a FlashInfer entry point is unavailable."""

from __future__ import annotations

from ..common.base import ThirdPartyOpsUnavailableError


class FlashInferUnavailableError(ThirdPartyOpsUnavailableError):
    """The ``flashinfer`` package or one of its managed entry points is unavailable."""
