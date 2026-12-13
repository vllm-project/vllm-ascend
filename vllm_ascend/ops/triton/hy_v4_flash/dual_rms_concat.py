# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project
"""HY4 DFly dual rms concat."""

import torch
from vllm.triton_utils import tl, triton


@triton.jit
def _dual_rms_concat_kernel(
    a_ptr,
    b_ptr,
    a_weight_ptr,
    b_weight_ptr,
    output_ptr,
    A_ROW_STRIDE: tl.constexpr,
    B_ROW_STRIDE: tl.constexpr,
    A_COL_STRIDE: tl.constexpr,
    B_COL_STRIDE: tl.constexpr,
    HIDDEN_SIZE: tl.constexpr,
    EPS_A: tl.constexpr,
    EPS_B: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
):
    row = tl.program_id(0)
    side = tl.program_id(1)
    col = tl.arange(0, BLOCK_SIZE)
    if side == 0:
        x = tl.load(a_ptr + row * A_ROW_STRIDE + col * A_COL_STRIDE, col < HIDDEN_SIZE, 0).to(tl.float32)
        weight = tl.load(a_weight_ptr + col, col < HIDDEN_SIZE, 0).to(tl.float32)
        inverse = tl.rsqrt(tl.sum(x * x, 0) / HIDDEN_SIZE + EPS_A)
    else:
        x = tl.load(b_ptr + row * B_ROW_STRIDE + col * B_COL_STRIDE, col < HIDDEN_SIZE, 0).to(tl.float32)
        weight = tl.load(b_weight_ptr + col, col < HIDDEN_SIZE, 0).to(tl.float32)
        inverse = tl.rsqrt(tl.sum(x * x, 0) / HIDDEN_SIZE + EPS_B)
    value = (x * inverse) * weight
    tl.store(output_ptr + row * (2 * HIDDEN_SIZE) + side * HIDDEN_SIZE + col, value, col < HIDDEN_SIZE)


def dual_rms_concat(a: torch.Tensor, b: torch.Tensor, norm_a, norm_b) -> torch.Tensor:
    """Normalize strided [T, H] inputs and return a fresh [T, 2H] tensor.

    Each norm supplies a contiguous weight [H] and variance_epsilon. Both
    halves are stored in a.dtype, without mutating inputs or norm weights.
    """
    if a.shape != b.shape:
        raise ValueError("DFly fusion inputs must have matching shapes")
    rows, width = a.shape
    output = torch.empty((rows, 2 * width), device=a.device, dtype=a.dtype)
    _dual_rms_concat_kernel[(rows, 2)](
        a,
        b,
        norm_a.weight,
        norm_b.weight,
        output,
        a.stride(0),
        b.stride(0),
        a.stride(1),
        b.stride(1),
        width,
        norm_a.variance_epsilon,
        norm_b.variance_epsilon,
        triton.next_power_of_2(width),
        enable_fp_fusion=False,
    )
    return output
