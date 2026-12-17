# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import torch
from vllm.triton_utils import tl, triton

INTERMEDIATE_SIZE = 17920


@triton.jit(do_not_specialize=["num_rows"])
def _huginn_swiglu_kernel(
    gate_up_ptr,
    output_ptr,
    num_rows,
    WIDTH: tl.constexpr,
    TILE: tl.constexpr,
):
    tiles_per_row: tl.constexpr = triton.cdiv(WIDTH, TILE)
    for tile in range(tl.program_id(0), num_rows * tiles_per_row, tl.num_programs(0)):
        row = tile // tiles_per_row
        cols = (tile % tiles_per_row) * TILE + tl.arange(0, TILE)
        valid = cols < WIDTH
        offset = row * (2 * WIDTH) + cols
        gate = tl.load(gate_up_ptr + offset, valid, other=0).to(tl.float32)
        up = tl.load(gate_up_ptr + offset + WIDTH, valid, other=0).to(tl.float32)
        silu = tl.div_rn(gate, 1.0 + tl.exp(-gate))
        # The reference stores SiLU in BF16 before multiplying by the up tensor.
        rounded_silu = silu.to(tl.bfloat16).to(tl.float32)
        result = (rounded_silu * up).to(tl.bfloat16)
        tl.store(output_ptr + row * WIDTH + cols, result, valid)


def fused_huginn_swiglu(gate_up: torch.Tensor) -> torch.Tensor:
    """Apply Huginn-0125 SwiGLU to contiguous ND BF16 gate/up rows on Ascend 910B3."""
    rows = gate_up.size(0)
    output = gate_up.new_empty((rows, INTERMEDIATE_SIZE))
    # Tile across rows and columns to distribute the long gate/up rows across the vector cores.
    tile_size, max_programs = 2048, 40
    grid = (min(max_programs, rows * triton.cdiv(INTERMEDIATE_SIZE, tile_size)),)
    _huginn_swiglu_kernel[grid](gate_up, output, rows, INTERMEDIATE_SIZE, tile_size, enable_fp_fusion=False)
    return output
