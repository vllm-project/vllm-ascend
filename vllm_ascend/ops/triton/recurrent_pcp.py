# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Fused token permutation and padding for recurrent PCP paths."""

import torch
from vllm.triton_utils import tl, triton


@triton.jit
def _pcp_index_mask_kernel(
    input_ptr,
    index_ptr,
    valid_ptr,
    output_ptr,
    input_row_stride: tl.constexpr,
    output_row_stride: tl.constexpr,
    width: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
):
    row = tl.program_id(0)
    cols = tl.program_id(1) * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    valid = tl.load(valid_ptr + row).to(tl.int1)
    source_row = tl.load(index_ptr + row)
    values = tl.load(
        input_ptr + source_row * input_row_stride + cols,
        mask=valid & (cols < width),
        other=0.0,
    )
    tl.store(
        output_ptr + row * output_row_stride + cols,
        values,
        mask=cols < width,
    )


def pcp_index_mask(input_: torch.Tensor, indices: torch.Tensor, valid: torch.Tensor) -> torch.Tensor:
    """Gather rows and zero invalid destinations in one Triton launch."""
    if input_.ndim != 2 or indices.ndim != 1 or valid.ndim != 1:
        raise ValueError("PCP row permutation expects a 2-D input and 1-D metadata")
    if indices.shape != valid.shape:
        raise ValueError("PCP row indices and validity mask must have equal lengths")
    if input_.stride(1) != 1:
        input_ = input_.contiguous()
    output = torch.empty(
        (indices.numel(), input_.shape[1]),
        dtype=input_.dtype,
        device=input_.device,
    )
    if output.numel() == 0:
        return output
    # Keep each row in a small number of contiguous programs.  The recurrent
    # PCP widths are large enough that a 256-element tile otherwise launches
    # thousands of tiny programs and reloads the same row metadata per tile.
    block_size = 8192
    grid = (indices.numel(), triton.cdiv(input_.shape[1], block_size))
    _pcp_index_mask_kernel[grid](
        input_,
        indices,
        valid,
        output,
        input_.stride(0),
        output.stride(0),
        input_.shape[1],
        BLOCK_SIZE=block_size,
    )
    return output
