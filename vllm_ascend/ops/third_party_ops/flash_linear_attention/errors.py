# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Errors raised when a vendored flash-linear-attention entry is unavailable."""

from __future__ import annotations

from ..common.base import ThirdPartyOpsUnavailableError


class FlashLinearAttentionUnavailableError(ThirdPartyOpsUnavailableError):
    """The vendored FLA package or one of its managed entries is unavailable."""
