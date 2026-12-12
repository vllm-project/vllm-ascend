# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Recurrent-state gather that preserves padded cache storage on Ascend."""

import math

import torch
from vllm.triton_utils import triton

from vllm_ascend.ops.triton._indexed_row_map import _indexed_row_map_kernel

STATE_COPY_BLOCK_BYTES = 16384


def gather_initial_states(state: torch.Tensor, indices: torch.Tensor, has_initial_state: torch.Tensor) -> torch.Tensor:
    """Read selected rows, zeroing fresh sequences without reading their cache."""
    if state.device.type != "npu":
        idx = indices.to(torch.int64) * has_initial_state.to(torch.int64)
        out = state.index_select(0, idx)
        keep = has_initial_state.view([-1] + [1] * (state.dim() - 1)).to(torch.bool)
        return torch.where(keep, out, 0)
    output = torch.empty((indices.numel(), *state.shape[1:]), dtype=state.dtype, device=state.device)
    row_elements = math.prod(state.shape[1:])
    if indices.numel() == 0 or row_elements == 0:
        return output
    assert state.ndim >= 2 and state[0].is_contiguous()
    assert indices.ndim == has_initial_state.ndim == 1
    assert indices.shape == has_initial_state.shape
    assert indices.device == has_initial_state.device == state.device
    block_size = min(triton.next_power_of_2(row_elements), STATE_COPY_BLOCK_BYTES // state.element_size())
    _indexed_row_map_kernel[(triton.cdiv(row_elements, block_size), indices.numel())](
        state,
        output,
        indices,
        state.stride(0),
        indices.stride(0),
        0,
        has_initial_state,
        has_initial_state.stride(0),
        ROW_SIZE=row_elements,
        BLOCK_SIZE=block_size,
        TO_CACHE=False,
    )
    return output
