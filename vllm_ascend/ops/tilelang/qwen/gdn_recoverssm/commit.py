# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""FP32 forward and BF16 backward Commit dispatch."""

from functools import lru_cache, wraps

import torch

from ._commit_bf16 import build as build_bf16
from ._commit_fp32 import build
from ._launch import is_npu_device, launch_prebuilt


@lru_cache(maxsize=128)
def _fp32_commit_kernel(layers: int, rows: int, heads: int, stride: int, align: bool, platform: str):
    return build(
        layers, rows, heads, 1, tile=128, align=align, index_stride=stride, packed=True, wide=True, platform=platform
    )


@lru_cache(maxsize=4)
def _bf16_commit_kernel(align: bool, platform: str):
    return build_bf16(align, platform=platform)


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


def wrap_bf16_commit(original, *, backward: bool = True, platform: str = "A3"):
    """Bind the dynamic multilayer BF16 backward Commit kernel with fallback."""

    @wraps(original)
    def commit(
        state,
        replay,
        state_commit_cache_address_stride_table,
        state_indices,
        commit_lens,
        final_state_indices,
        boundary_state_indices,
        boundary_recovery_lens,
        *,
        spec_query_len,
        align_mode,
    ):
        table = state_commit_cache_address_stride_table
        plan = (commit_lens, final_state_indices, boundary_state_indices, boundary_recovery_lens)
        args = (state, replay, table, state_indices, *plan)
        rows = state_indices.numel()
        layers = table.shape[2] if table.ndim == 3 else 0
        if (
            not backward
            or not is_npu_device(state.device)
            or state.dtype != torch.bfloat16
            or spec_query_len != 4
            or state.ndim != 4
            or state.shape[0] < 1
            or state.stride(0) < 24 * 128 * 128
            or state.shape[1:] != (24, 128, 128)
            or state.stride()[1:] != (16384, 128, 1)
            or replay.dtype != torch.float32
            or replay.shape != (state.shape[0], 24, 4, 257)
            or replay.stride(0) < 24 * 4 * 257
            or replay.stride()[1:] != (1028, 257, 1)
            or table.ndim != 3
            or table.shape[:2] != (2, 2)
            or rows == 0
            or layers == 0
            or table.dtype != torch.int64
            or not table.is_contiguous()
            or state_indices.shape != (rows,)
            or state_indices.dtype != torch.int32
            or state_indices.stride(0) < 1
            or any(t.device != state.device for t in args[1:])
            or any(t.ndim != 1 or t.numel() < rows or t.dtype != torch.int32 or not t.is_contiguous() for t in plan)
        ):
            return original(*args, spec_query_len=spec_query_len, align_mode=align_mode)
        launch_prebuilt(_bf16_commit_kernel(align_mode, platform), *args, rows, layers, state_indices.stride(0))

    return commit


__all__ = ["commit_fp32", "wrap_bf16_commit"]
