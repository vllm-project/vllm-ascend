# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Ascend A3 dynamic multilayer BF16 backward Commit dispatch."""

from functools import lru_cache, wraps

import torch

from . import is_a3, launch_a3


@lru_cache(maxsize=2)
def _bf16_commit_kernel(align: bool):
    from ._commit_bf16 import build

    return build(align)


def wrap_bf16_commit(original, *, backward: bool = True):
    """Bind the dynamic multilayer A3 BF16 backward Commit kernel with fallback."""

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
            or not is_a3(state.device)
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
        launch_a3(_bf16_commit_kernel(align_mode), *args, rows, layers, state_indices.stride(0))

    return commit
