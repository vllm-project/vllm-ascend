# SPDX-License-Identifier: Apache-2.0
"""INT8 C8 query quantization and head padding for Qwen4Exp LightningIndexerV2."""

import math

import torch
from vllm.triton_utils import tl, triton

from vllm_ascend.models.qwen4_exp.c8_formats import (
    INT8_C8_QUANT_MAX,
    INT8_C8_SCALE_MIN,
)
from vllm_ascend.ops.triton.qwen4_exp.c8_utils import get_qsa_vectorcore_num, round_c8_symmetric

QLI_V2_HEAD_TILES = (4, 8, 16, 32, 64)
QLI_V2_MAX_QUERY_HEADS = 64
_QLI_QUERY_BLOCK_ROWS = 32


@triton.jit(do_not_specialize=("total_rows",))
def _quantize_qli_query_blocked(
    query_ptr,
    padded_codes_ptr,
    padded_scales_ptr,
    weights_ptr,
    total_rows,
    HEADS: tl.constexpr,
    PADDED_HEADS: tl.constexpr,
    DIM: tl.constexpr,
    BLOCK_ROWS: tl.constexpr,
    HEAD_WEIGHT: tl.constexpr,
    QUANT_MAX: tl.constexpr,
    SCALE_MIN: tl.constexpr,
):
    channels = tl.arange(0, DIM)
    row_offsets = tl.arange(0, BLOCK_ROWS)
    zero64 = tl.full((), 0, tl.int64)
    total_rows64 = total_rows.to(tl.int64)
    num_tiles = tl.cdiv(total_rows, BLOCK_ROWS)
    for tile_id in range(tl.program_id(0), num_tiles, tl.num_programs(0)):
        dst_rows = (tile_id + zero64) * BLOCK_ROWS + row_offsets
        active = dst_rows < total_rows64
        if HEADS == PADDED_HEADS:
            src_rows = dst_rows
            valid_head = active
            row_weights = tl.full((BLOCK_ROWS,), HEAD_WEIGHT, dtype=tl.float16)
        else:
            token = dst_rows // PADDED_HEADS
            head = dst_rows % PADDED_HEADS
            valid_head = active & (head < HEADS)
            src_rows = token * HEADS + tl.minimum(head, HEADS - 1)
            row_weights = tl.where(head < HEADS, HEAD_WEIGHT, 0.0).to(tl.float16)
        values = tl.load(
            query_ptr + src_rows[:, None] * DIM + channels[None, :],
            mask=valid_head[:, None],
            other=0.0,
        ).to(tl.float32)
        # Round against the FP32 scale before packing it as FP16.
        scale = tl.maximum(tl.div_rn(tl.max(tl.abs(values), axis=1), QUANT_MAX), SCALE_MIN)
        if HEADS < PADDED_HEADS:
            scale = tl.where(valid_head, scale, 1.0)
        rounded = round_c8_symmetric(values, scale[:, None])
        codes_i8 = tl.minimum(tl.maximum(rounded, -QUANT_MAX), QUANT_MAX).to(tl.int8)
        tl.store(
            padded_codes_ptr + dst_rows[:, None] * DIM + channels[None, :],
            codes_i8,
            mask=active[:, None],
        )
        tl.store(padded_scales_ptr + dst_rows, scale.to(tl.float16), mask=active)
        tl.store(weights_ptr + dst_rows, row_weights, mask=active)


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
    total_rows = tokens * padded_heads
    num_tiles = triton.cdiv(total_rows, _QLI_QUERY_BLOCK_ROWS)
    cores = min(num_tiles, get_qsa_vectorcore_num())
    # Inactive padded heads receive zero weight so padding cannot change scores.
    _quantize_qli_query_blocked[(cores,)](
        query.contiguous(),
        padded_codes,
        padded_scales,
        weights,
        total_rows,
        HEADS=heads,
        PADDED_HEADS=padded_heads,
        DIM=dim,
        BLOCK_ROWS=_QLI_QUERY_BLOCK_ROWS,
        HEAD_WEIGHT=1.0 / math.sqrt(dim),
        QUANT_MAX=float(INT8_C8_QUANT_MAX),
        SCALE_MIN=INT8_C8_SCALE_MIN,
    )
    return padded_codes, padded_scales, weights
