# SPDX-License-Identifier: Apache-2.0
"""Strided INT8 C8 compressed-key paged cache writes for Qwen4Exp LightningIndexerV2."""

import torch
from vllm.triton_utils import tl, triton

from vllm_ascend.models.qwen4_exp.c8_formats import (
    INT8_C8_QUANT_MAX,
    INT8_C8_SCALE_MIN,
    qsa_int8_c8_indexer_cache_views,
)
from vllm_ascend.ops.triton.qwen4_exp.c8_rounding import round_c8_symmetric
from vllm_ascend.ops.triton.triton_utils import get_vectorcore_num


@triton.jit(
    do_not_specialize=(
        "slot_stride",
        "row_stride",
        "code_page_stride",
        "code_token_stride",
        "scale_page_stride",
        "scale_token_stride",
        "num_rows",
        "capacity",
    )
)
def _store_c8_rows(
    rows,
    slots,
    codes,
    scales,
    slot_stride,
    row_stride,
    dim_stride,
    code_page_stride,
    code_token_stride,
    scale_page_stride,
    scale_token_stride,
    num_rows,
    capacity,
    PAGE: tl.constexpr,
    DIM: tl.constexpr,
    BLOCK: tl.constexpr,
    EVEN_DIM: tl.constexpr,
    QUANT_MAX: tl.constexpr,
    SCALE_MIN: tl.constexpr,
):
    dim = tl.arange(0, BLOCK)
    for row in range(tl.program_id(0), num_rows, tl.num_programs(0)):
        slot = tl.load(slots + tl.cast(row, tl.int64) * slot_stride).to(tl.int64)
        if (slot >= 0) & (slot < capacity):
            page = slot // PAGE
            token = slot % PAGE
            src_base = tl.cast(row, tl.int64) * row_stride
            dst_base = page * code_page_stride + token * code_token_stride
            if EVEN_DIM:
                values = tl.load(rows + src_base + dim * dim_stride).to(tl.float32)
                scale = tl.maximum(tl.div_rn(tl.max(tl.abs(values), 0), QUANT_MAX), SCALE_MIN)
                quantized = round_c8_symmetric(values, scale)
                quantized = tl.minimum(tl.maximum(quantized, -QUANT_MAX), QUANT_MAX).to(tl.int8)
                tl.store(codes + dst_base + dim, quantized)
            else:
                dmask = dim < DIM
                values = tl.load(rows + src_base + dim * dim_stride, dmask, other=0).to(tl.float32)
                scale = tl.maximum(tl.div_rn(tl.max(tl.abs(values), 0), QUANT_MAX), SCALE_MIN)
                quantized = round_c8_symmetric(values, scale)
                quantized = tl.minimum(tl.maximum(quantized, -QUANT_MAX), QUANT_MAX).to(tl.int8)
                tl.store(codes + dst_base + dim, quantized, dmask)
            tl.store(
                scales + page * scale_page_stride + token * scale_token_stride,
                scale.to(tl.float16),
            )


def store_qsa_c8_rows(
    compressed_cache: torch.Tensor,
    slots: torch.Tensor,
    rows: torch.Tensor,
) -> None:
    """Quantize normalized/rotated indexer rows directly into a `[P, states, 1, 132]` INT8 page."""
    codes, scales = qsa_int8_c8_indexer_cache_views(compressed_cache)
    slots = slots.reshape(-1)
    updates = min(slots.shape[0], rows.shape[0])
    if not updates:
        return
    dim = codes.shape[-1]
    block = triton.next_power_of_2(dim)
    cores = min(updates, get_vectorcore_num())
    _store_c8_rows[(cores,)](
        rows,
        slots,
        codes,
        scales,
        slots.stride(0),
        rows.stride(0),
        rows.stride(2),
        codes.stride(0),
        codes.stride(1),
        scales.stride(0),
        scales.stride(1),
        updates,
        codes.shape[0] * codes.shape[1],
        PAGE=codes.shape[1],
        DIM=dim,
        BLOCK=block,
        EVEN_DIM=dim == block,
        QUANT_MAX=float(INT8_C8_QUANT_MAX),
        SCALE_MIN=INT8_C8_SCALE_MIN,
        num_warps=4,
    )
