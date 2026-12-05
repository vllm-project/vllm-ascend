# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Ascend A3 FP32 forward Commit dispatch."""

from functools import lru_cache

import torch

from ._commit_fp32 import build
from ._launch import launch_prebuilt


@lru_cache(maxsize=128)
def _fp32_commit_kernel(layers: int, rows: int, heads: int, stride: int, align: bool, platform: str):
    return build(
        layers, rows, heads, 1, tile=128, align=align, index_stride=stride, packed=True, wide=True, platform=platform
    )


def commit_fp32(
    state, replay, table, indices, lens, final, boundary, recovery, *, spec_query_len, align_mode, platform="A3"
):
    """Strict FP32 forward Commit entry."""
    layers, rows = table.shape[2], indices.numel()
    if state.dtype != torch.float32 or spec_query_len != 4 or not 1 <= state.shape[1] <= 32:
        raise ValueError("Unexpected FP32 Commit ABI")
    launch_prebuilt(
        _fp32_commit_kernel(layers, rows, state.shape[1], indices.stride(0), align_mode, platform),
        state,
        replay,
        table,
        indices,
        lens,
        final,
        boundary,
        recovery,
    )
