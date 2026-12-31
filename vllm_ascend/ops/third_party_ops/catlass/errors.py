# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Errors raised when a CATLASS dependency is unavailable."""

from __future__ import annotations

from ..common.base import ThirdPartyOpsUnavailableError


class CatlassUnavailableError(ThirdPartyOpsUnavailableError):
    """The ``ascend-catlass`` package or a managed CATLASS module is unavailable."""
