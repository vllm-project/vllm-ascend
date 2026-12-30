# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Helpers for CANN text-gated residual operator registration."""

from __future__ import annotations

from typing import Any

from . import CANN_OPS_MODULE, _library, get_torch_op


def load_text_gated_residual() -> Any:
    """Register and return the text-gated residual torch operator."""
    _library.import_module(f"{CANN_OPS_MODULE}.mhc.text_gated_residual.text_gated_residual")
    return get_torch_op("text_gated_residual")
