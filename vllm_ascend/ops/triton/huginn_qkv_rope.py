# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import torch
from vllm.triton_utils import tl, triton


@triton.jit(do_not_specialize=["num_rows"])
def _huginn_qkv_rope_kernel(
    qkv_ptr,
    bias_ptr,
    cos_ptr,
    sin_ptr,
    query_ptr,
    key_ptr,
    value_ptr,
    num_rows,
    NUM_HEADS: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    HEAD_TILE: tl.constexpr,
    DIM_TILE: tl.constexpr,
):
    TILES_PER_ROW: tl.constexpr = triton.cdiv(NUM_HEADS, HEAD_TILE)
    HIDDEN_SIZE: tl.constexpr = NUM_HEADS * HEAD_DIM
    dims = tl.arange(0, DIM_TILE)
    pairs = tl.arange(0, DIM_TILE // 2)
    for tile in range(tl.program_id(0), num_rows * TILES_PER_ROW, tl.num_programs(0)):
        row = tile // TILES_PER_ROW
        heads = (tile % TILES_PER_ROW) * HEAD_TILE + tl.arange(0, HEAD_TILE)
        valid = (heads[:, None] < NUM_HEADS) & (dims[None, :] < HEAD_DIM)
        columns = heads[:, None] * HEAD_DIM + dims[None, :]
        rotary_offsets = row * (HEAD_DIM // 2) + pairs
        cos = tl.load(cos_ptr + rotary_offsets, pairs < HEAD_DIM // 2, other=0)
        sin = tl.load(sin_ptr + rotary_offsets, pairs < HEAD_DIM // 2, other=0)
        qkv_offsets = row * (3 * HIDDEN_SIZE) + columns
        output_offsets = row * HIDDEN_SIZE + columns

        for part in tl.static_range(2):
            x = tl.load(qkv_ptr + qkv_offsets + part * HIDDEN_SIZE, valid, other=0)
            bias = tl.load(bias_ptr + part * HIDDEN_SIZE + columns, valid, other=0)
            # The reference rounds the bias addition to BF16 before RoPE.
            rounded = (x.to(tl.float32) + bias.to(tl.float32)).to(tl.bfloat16).to(tl.float32)
            real, imag = tl.split(tl.reshape(rounded, (HEAD_TILE, DIM_TILE // 2, 2)))
            rotated_real = real * cos[None, :] - imag * sin[None, :]
            rotated_imag = real * sin[None, :] + imag * cos[None, :]
            rotated = tl.reshape(tl.join(rotated_real, rotated_imag), (HEAD_TILE, DIM_TILE)).to(tl.bfloat16)
            output_ptr = query_ptr if part == 0 else key_ptr
            tl.store(output_ptr + output_offsets, rotated, valid)

        value = tl.load(qkv_ptr + qkv_offsets + 2 * HIDDEN_SIZE, valid, other=0)
        tl.store(value_ptr + output_offsets, value, valid)


def fused_huginn_qkv_rope(
    qkv: torch.Tensor, qk_bias: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Split contiguous BF16 Huginn-0125 QKV and apply bias and FP32 RoPE to Q and K."""
    num_heads, head_dim = 55, 96
    num_rows = qkv.size(0)
    shape = (num_rows, num_heads * head_dim)
    query = qkv.new_empty(shape)
    key = qkv.new_empty(shape)
    value = qkv.new_empty(shape)
    # Use all 40 vector cores for large prefills. Keep the existing grid for
    # the smaller proposal, verifier, and prefill shapes.
    head_tile = 32
    max_programs = 40 if num_rows >= 512 else 32
    grid = (min(max_programs, num_rows * triton.cdiv(num_heads, head_tile)),)
    _huginn_qkv_rope_kernel[grid](
        qkv,
        qk_bias,
        cos,
        sin,
        query,
        key,
        value,
        num_rows,
        num_heads,
        head_dim,
        head_tile,
        triton.next_power_of_2(head_dim),
        enable_fp_fusion=False,
    )
    return query, key, value
