# SPDX-License-Identifier: Apache-2.0
"""Fused MiniMax Index Q RoPE and INT8 quantization for the CANN V2 ABI."""

import torch
from vllm.triton_utils import tl, triton

from vllm_ascend.ops.triton.triton_utils import (
    extract_slice,
    get_vectorcore_num,
    init_device_properties_triton,
    insert_slice,
)

_HEAD_DIM = 128
_TILE_ROWS = 16


@triton.jit
def _rotate_neox(x_ptr, offsets, row_mask, cos, sin, TILE_ROWS: tl.constexpr, ROTARY_DIM: tl.constexpr):
    half: tl.constexpr = ROTARY_DIM // 2
    values = tl.load(x_ptr + offsets, row_mask, other=0)
    first = extract_slice(values, (0, 0), (TILE_ROWS, half), (1, 1)).to(tl.float32)
    second = extract_slice(values, (0, half), (TILE_ROWS, half), (1, 1)).to(tl.float32)
    # Native RoPE writes BF16 before the separate DynamicQuant reads it.
    rotated_first = (first * cos - second * sin).to(tl.bfloat16)
    rotated_second = (second * cos + first * sin).to(tl.bfloat16)
    values = insert_slice(values, rotated_first, (0, 0), (TILE_ROWS, half), (1, 1))
    return insert_slice(values, rotated_second, (0, half), (TILE_ROWS, half), (1, 1))


@triton.jit(do_not_specialize=["num_rows", "blocks_per_core"])
def _minimax_indexq_rope_quant_kernel(
    q_ptr,
    k_ptr,
    positions_ptr,
    cache_ptr,
    quantized_ptr,
    scale_ptr,
    rotated_k_ptr,
    num_rows,
    blocks_per_core,
    HEAD_DIM: tl.constexpr,
    TILE_ROWS: tl.constexpr,
    ROTARY_DIM: tl.constexpr,
):
    columns = tl.arange(0, HEAD_DIM)
    first_block = tl.program_id(0) * blocks_per_core
    for block in range(blocks_per_core):
        rows = (first_block + block) * TILE_ROWS + tl.arange(0, TILE_ROWS)
        offsets = rows[:, None] * HEAD_DIM + columns[None, :]
        row_mask = rows[:, None] < num_rows
        positions = tl.load(positions_ptr + rows, rows < num_rows, other=0).to(tl.int32)
        half_columns = tl.arange(0, ROTARY_DIM // 2)
        cache_offsets = positions[:, None] * ROTARY_DIM + half_columns[None, :]
        cos = tl.load(cache_ptr + cache_offsets, row_mask, other=0).to(tl.float32)
        sin = tl.load(cache_ptr + cache_offsets + ROTARY_DIM // 2, row_mask, other=0).to(tl.float32)
        rotated_k = _rotate_neox(k_ptr, offsets, row_mask, cos, sin, TILE_ROWS, ROTARY_DIM)
        tl.store(rotated_k_ptr + offsets, rotated_k, row_mask)
        query = _rotate_neox(q_ptr, offsets, row_mask, cos, sin, TILE_ROWS, ROTARY_DIM).to(tl.float32)
        abs_max = tl.max(tl.abs(query), axis=1)
        scale = abs_max * (1.0 / 127.0)
        safe_scale = tl.where(scale > 0, scale, 1.0)
        safe_max = tl.where(abs_max > 0, abs_max, 1.0)
        normalized = query * tl.div_rn(127.0, safe_max)[:, None]
        rounded = tl.extra.cann.libdevice.nearbyint(normalized)
        quantized = tl.minimum(tl.maximum(rounded, -127.0), 127.0).to(tl.int8)
        tl.store(quantized_ptr + offsets, quantized, row_mask)
        tl.store(scale_ptr + rows, safe_scale, rows < num_rows)


def minimax_indexq_rope_quant(
    query: torch.Tensor,
    key: torch.Tensor,
    positions: torch.Tensor,
    cos_sin_cache: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Rotate one BF16 Index Q/K head and quantize Q with per-row scales."""
    assert query.ndim == 3 and query.shape[1:] == (1, _HEAD_DIM)
    assert query.dtype == torch.bfloat16 and query.is_contiguous()
    assert key.shape == query.shape and key.dtype == query.dtype and key.is_contiguous()
    assert positions.shape == query.shape[:1] and positions.is_contiguous()
    assert cos_sin_cache.ndim == 2 and cos_sin_cache.is_contiguous()
    rotary_dim = cos_sin_cache.shape[-1]
    assert rotary_dim == 64
    rotated_key = torch.empty_like(key)
    quantized = torch.empty_like(query, dtype=torch.int8)
    scale = torch.empty(query.shape[:-1], dtype=torch.float32, device=query.device)
    num_rows = query.shape[0]
    if num_rows:
        init_device_properties_triton()
        num_blocks = triton.cdiv(num_rows, _TILE_ROWS)
        grid = min(num_blocks, get_vectorcore_num())
        _minimax_indexq_rope_quant_kernel[(grid,)](
            query,
            key,
            positions,
            cos_sin_cache,
            quantized,
            scale,
            rotated_key,
            num_rows,
            triton.cdiv(num_blocks, grid),
            HEAD_DIM=_HEAD_DIM,
            TILE_ROWS=_TILE_ROWS,
            ROTARY_DIM=rotary_dim,
        )
    return quantized, scale, rotated_key
