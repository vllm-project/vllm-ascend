# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import torch
from vllm.triton_utils import tl, triton


@triton.jit
def _load_huginn_norm_input(x_ptr, residual_ptr, offsets, valid, ADD_RESIDUAL: tl.constexpr):
    x = tl.load(x_ptr + offsets, valid, other=0).to(tl.float32)
    if ADD_RESIDUAL:
        residual = tl.load(residual_ptr + offsets, valid, other=0).to(tl.float32)
        x = (residual + x).to(tl.bfloat16).to(tl.float32)
    return x


@triton.jit(do_not_specialize=["num_elements"])
def _huginn_norm_square_kernel(
    x_ptr,
    residual_ptr,
    square_ptr,
    num_elements,
    TILE_SIZE: tl.constexpr,
    ADD_RESIDUAL: tl.constexpr,
):
    columns = tl.arange(0, TILE_SIZE)
    for tile in range(tl.program_id(0), tl.cdiv(num_elements, TILE_SIZE), tl.num_programs(0)):
        offsets = tile * TILE_SIZE + columns
        valid = offsets < num_elements
        x = _load_huginn_norm_input(x_ptr, residual_ptr, offsets, valid, ADD_RESIDUAL)
        tl.store(square_ptr + offsets, x * x, valid)


@triton.jit(do_not_specialize=["num_rows"])
def _huginn_norm_scale_kernel(
    x_ptr,
    residual_ptr,
    weight_ptr,
    mean_square_ptr,
    output_ptr,
    num_rows,
    eps,
    HIDDEN_SIZE: tl.constexpr,
    TILE_SIZE: tl.constexpr,
    ADD_RESIDUAL: tl.constexpr,
    MEAN_GROUP_SIZE: tl.constexpr,
):
    columns = tl.arange(0, TILE_SIZE)
    valid = columns < HIDDEN_SIZE
    weight = tl.load(weight_ptr + columns, valid, other=0).to(tl.float32)
    for row in range(tl.program_id(0), num_rows, tl.num_programs(0)):
        offsets = row * HIDDEN_SIZE + columns
        # CANN rsqrt uses vector arithmetic. Compute one aligned group of
        # row statistics so Triton emits the same vector rounding.
        mean_rows = (row // MEAN_GROUP_SIZE) * MEAN_GROUP_SIZE + tl.arange(0, MEAN_GROUP_SIZE)
        mean_squares = tl.load(mean_square_ptr + mean_rows, mean_rows < num_rows, other=0)
        inverses = tl.rsqrt(mean_squares + eps)
        inv_rms = tl.sum(tl.where(mean_rows == row, inverses, 0.0), 0)
        x = _load_huginn_norm_input(x_ptr, residual_ptr, offsets, valid, ADD_RESIDUAL)
        # Huginn rounds the normalized value before applying the weight.
        normalized = (x * inv_rms).to(tl.bfloat16).to(tl.float32)
        tl.store(output_ptr + offsets, (normalized * weight).to(tl.bfloat16), valid)


def fused_huginn_rms_norm(
    x: torch.Tensor, weight: torch.Tensor, residual: torch.Tensor | None, eps: float
) -> torch.Tensor:
    """Fuse Huginn's BF16 pointwise operations around the reference FP32 reduction."""
    num_rows, hidden_size = x.shape
    squared = torch.empty_like(x, dtype=torch.float32)
    output = torch.empty_like(x)
    # Ascend 910B3 has 40 Vector cores. The square pass can span row boundaries.
    max_programs = 40
    tile_size = triton.next_power_of_2(hidden_size)
    add_residual = residual is not None
    residual_input = x if residual is None else residual

    num_elements = num_rows * hidden_size
    square_grid = (min(triton.cdiv(num_elements, tile_size), max_programs),)
    _huginn_norm_square_kernel[square_grid](
        x, residual_input, squared, num_elements, tile_size, add_residual, enable_fp_fusion=False
    )
    # Retain the reference FP32 reduction and its accumulation order.
    mean_square = squared.mean(dim=-1, keepdim=True)
    scale_grid = (min(num_rows, max_programs),)
    mean_group_size = 8  # One 32-byte block of FP32 means.
    _huginn_norm_scale_kernel[scale_grid](
        x,
        residual_input,
        weight,
        mean_square,
        output,
        num_rows,
        eps,
        hidden_size,
        tile_size,
        add_residual,
        mean_group_size,
        enable_fp_fusion=False,
    )
    return output
