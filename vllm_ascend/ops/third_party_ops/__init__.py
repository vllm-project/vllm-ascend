# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Lazy access to external third-party operator libraries.

Each library has its own module in this package. Library modules must not
import their external package at module import time; they resolve it only when
an operator is requested, and they own availability checks and validation so
call sites never probe external packages directly.
"""

from __future__ import annotations

__all__ = [
    "batch_invariant_ops",
    "catlass",
    "deep_ep",
    "deep_gemm",
    "deep_select",
    "flash_attn_npu",
    "flash_linear_attention",
    "flash_mla",
    "flashinfer",
    "fla_npu",
    "ops",
    "ops_nn",
    "ops_transformer",
    "tile_kernels",
]
