# SPDX-License-Identifier: Apache-2.0
"""INT8 C8 query quantization and head padding for Qwen4Exp LightningIndexerV2."""

import math

import torch
from vllm.triton_utils import tl, triton

from vllm_ascend.models.qwen4_exp.c8_formats import (
    INT8_C8_QUANT_MAX,
    INT8_C8_SCALE_MIN,
)
from vllm_ascend.ops.triton.qwen4_exp.c8_utils import round_c8_symmetric
from vllm_ascend.ops.triton.triton_utils import get_vectorcore_num

QLI_V2_HEAD_TILES = (4, 8, 16, 32, 64)
QLI_V2_MAX_QUERY_HEADS = 64
_MAX_HEAD_BLOCK = 16


@triton.jit(do_not_specialize=("num_tokens", "rows_per_core"))
def _quantize_and_pad_qli_query(
    query,
    padded_codes,
    padded_scales,
    weights,
    num_tokens,
    rows_per_core,
    active_tiles,
    HEADS: tl.constexpr,
    DIM: tl.constexpr,
    PADDED_HEADS: tl.constexpr,
    HEAD_BLOCK: tl.constexpr,
    HEAD_WEIGHT: tl.constexpr,
    QUANT_MAX: tl.constexpr,
    SCALE_MIN: tl.constexpr,
):
    channels = tl.arange(0, DIM)
    all_heads = tl.arange(0, PADDED_HEADS)
    init_weights = tl.where(all_heads < HEADS, HEAD_WEIGHT, 0.0).to(tl.float16)
    for offset in range(rows_per_core):
        token = tl.program_id(0) + offset * tl.num_programs(0)
        if token < num_tokens:
            dest_base = token * PADDED_HEADS
            if HEADS < PADDED_HEADS:
                tl.store(
                    padded_codes + (dest_base + all_heads)[:, None] * DIM + channels[None, :],
                    tl.zeros((PADDED_HEADS, DIM), dtype=tl.int8),
                )
                tl.store(
                    padded_scales + dest_base + all_heads,
                    tl.full((PADDED_HEADS,), 1.0, dtype=tl.float16),
                )
            tl.store(weights + dest_base + all_heads, init_weights)
            for tile in range(active_tiles):
                heads = tile * HEAD_BLOCK + tl.arange(0, HEAD_BLOCK)
                active = heads < HEADS
                src_rows = token * HEADS + heads
                values = tl.load(
                    query + src_rows[:, None] * DIM + channels[None, :],
                    active[:, None],
                    other=0.0,
                ).to(tl.float32)
                # Round against the FP32 scale before packing it as FP16.
                scale = tl.maximum(tl.div_rn(tl.max(tl.abs(values), axis=1), QUANT_MAX), SCALE_MIN)
                rounded = round_c8_symmetric(values, scale[:, None])
                codes_i8 = tl.minimum(tl.maximum(rounded, -QUANT_MAX), QUANT_MAX).to(tl.int8)
                dest_rows = dest_base + heads
                tl.store(
                    padded_codes + dest_rows[:, None] * DIM + channels[None, :],
                    codes_i8,
                    active[:, None],
                )
                tl.store(padded_scales + dest_rows, scale.to(tl.float16), active)


@triton.jit(do_not_specialize=("total_rows",))
def _quantize_qli_query_blocked(
    query,
    padded_codes,
    padded_scales,
    weights,
    total_rows,
    DIM: tl.constexpr,
    BLOCK_ROWS: tl.constexpr,
    HEAD_WEIGHT: tl.constexpr,
    QUANT_MAX: tl.constexpr,
    SCALE_MIN: tl.constexpr,
):
    channels = tl.arange(0, DIM)
    row_offsets = tl.arange(0, BLOCK_ROWS)
    init_weights = tl.full((BLOCK_ROWS,), HEAD_WEIGHT, dtype=tl.float16)
    num_tiles = tl.cdiv(total_rows, BLOCK_ROWS)
    for tile_id in range(tl.program_id(0), num_tiles, tl.num_programs(0)):
        rows = tile_id * BLOCK_ROWS + row_offsets
        active = rows < total_rows
        values = tl.load(
            query + rows[:, None] * DIM + channels[None, :],
            mask=active[:, None],
            other=0.0,
        ).to(tl.float32)
        scale = tl.maximum(tl.div_rn(tl.max(tl.abs(values), axis=1), QUANT_MAX), SCALE_MIN)
        rounded = round_c8_symmetric(values, scale[:, None])
        codes_i8 = tl.minimum(tl.maximum(rounded, -QUANT_MAX), QUANT_MAX).to(tl.int8)
        tl.store(
            padded_codes + rows[:, None] * DIM + channels[None, :],
            codes_i8,
            mask=active[:, None],
        )
        tl.store(padded_scales + rows, scale.to(tl.float16), mask=active)
        tl.store(weights + rows, init_weights, mask=active)


def qli_padded_query_heads(heads: int) -> int:
    """Return the smallest QLI v2 head tile (4/8/16/32/64) covering ``heads``."""
    for tile in QLI_V2_HEAD_TILES:
        if heads <= tile:
            return tile
    return QLI_V2_MAX_QUERY_HEADS


def prepare_qli_query(query: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Quantize Q and prepare the 4/8/16/32/64-head layout consumed by QLI v2."""
    tokens, heads, dim = query.shape
    padded_heads = qli_padded_query_heads(heads)
    shape = (tokens, padded_heads)
    padded_codes = torch.empty((*shape, dim), dtype=torch.int8, device=query.device)
    padded_scales = torch.empty(shape, dtype=torch.float16, device=query.device)
    weights = torch.empty_like(padded_scales)
    if tokens == 0:
        return padded_codes, padded_scales, weights
    weight = 1.0 / math.sqrt(dim)
    if heads == padded_heads:
        total_rows = tokens * heads
        block_rows = 32
        num_tiles = triton.cdiv(total_rows, block_rows)
        cores = min(num_tiles, get_vectorcore_num())
        _quantize_qli_query_blocked[(cores,)](
            query.contiguous(),
            padded_codes,
            padded_scales,
            weights,
            total_rows,
            DIM=dim,
            BLOCK_ROWS=block_rows,
            HEAD_WEIGHT=weight,
            QUANT_MAX=float(INT8_C8_QUANT_MAX),
            SCALE_MIN=INT8_C8_SCALE_MIN,
        )
        return padded_codes, padded_scales, weights
    cores = min(tokens, get_vectorcore_num())
    head_block = min(triton.next_power_of_2(max(heads, 2)), _MAX_HEAD_BLOCK)
    # Inactive heads receive zero weight so padding cannot change scores.
    _quantize_and_pad_qli_query[(cores,)](
        query.contiguous(),
        padded_codes,
        padded_scales,
        weights,
        tokens,
        triton.cdiv(tokens, cores),
        triton.cdiv(heads, head_block),
        HEADS=heads,
        DIM=dim,
        PADDED_HEADS=padded_heads,
        HEAD_BLOCK=head_block,
        HEAD_WEIGHT=weight,
        QUANT_MAX=float(INT8_C8_QUANT_MAX),
        SCALE_MIN=INT8_C8_SCALE_MIN,
    )
    return padded_codes, padded_scales, weights
