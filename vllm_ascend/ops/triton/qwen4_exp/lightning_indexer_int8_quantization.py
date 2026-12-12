# SPDX-License-Identifier: Apache-2.0
"""INT8 C8 query preparation and strided cache writes for LightningIndexerV2."""

import math

import torch
from vllm.triton_utils import HAS_TRITON, tl, triton

from vllm_ascend.models.qwen4_exp.c8_formats import (
    INT8_C8_QUANT_MAX,
    INT8_C8_SCALE_MIN,
    qsa_int8_c8_indexer_cache_views,
    quantize_qsa_rows,
)
from vllm_ascend.ops.triton.triton_utils import get_vectorcore_num

QLI_V2_QUERY_HEADS = 32
QLI_V2_MAX_QUERY_HEADS = 64


@triton.jit(
    do_not_specialize=(
        "rows",
        "num_requests",
        "table_width",
        "table_row_stride",
    )
)
def _prepare_qli_metadata_inputs_kernel(
    block_table,
    token_to_req,
    query_positions,
    sequence_lengths,
    cu_query,
    visible_groups,
    row_table,
    rows,
    num_requests,
    table_width,
    table_row_stride,
    table_column_stride,
    request_stride,
    position_stride,
    length_stride,
    TABLE_BLOCK: tl.constexpr,
    COMPRESS_RATIO: tl.constexpr,
):
    row = tl.program_id(0)
    request = tl.load(token_to_req + row * request_stride).to(tl.int64)
    # Torch indexing wraps negative in-range request IDs.
    request = tl.where(request < 0, request + num_requests, request)
    position = tl.load(query_positions + row * position_stride)
    length = tl.load(sequence_lengths + request * length_stride)
    # Triton signed division truncates toward zero. Match torch floor division.
    compressed_length = tl.where(length >= 0, length // COMPRESS_RATIO, (length + 1) // COMPRESS_RATIO - 1)
    visible = tl.minimum(tl.maximum(position + 1, 0) // COMPRESS_RATIO, compressed_length)
    tl.store(visible_groups + row, visible.to(tl.int32))
    tl.store(cu_query + row, row)
    if row == 0:
        tl.store(cu_query + rows, rows)
    columns = tl.arange(0, TABLE_BLOCK)
    pages = tl.load(
        block_table + request * table_row_stride + columns * table_column_stride, columns < table_width, other=0
    )
    tl.store(row_table + row * table_width + columns, pages, columns < table_width)


def prepare_qli_metadata_inputs(
    block_table: torch.Tensor,
    token_to_req: torch.Tensor,
    query_positions: torch.Tensor,
    sequence_lengths: torch.Tensor,
    compress_ratio: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Build the independent query rows consumed by the INT8 QLI v2 TND ABI."""
    rows = query_positions.shape[0]
    if query_positions.device.type != "npu" or not HAS_TRITON or not rows:
        requests = token_to_req.long()
        visible = torch.minimum(
            (query_positions + 1).clamp_min(0).floor_divide(compress_ratio),
            sequence_lengths[requests].floor_divide(compress_ratio),
        ).to(torch.int32)
        cu_query = torch.arange(rows + 1, dtype=torch.int32, device=query_positions.device)
        return cu_query, visible, block_table[requests].contiguous()
    table_width = block_table.shape[1]
    cu_query = torch.empty((rows + 1,), dtype=torch.int32, device=query_positions.device)
    visible = torch.empty((rows,), dtype=torch.int32, device=query_positions.device)
    row_table = torch.empty((rows, table_width), dtype=block_table.dtype, device=block_table.device)
    _prepare_qli_metadata_inputs_kernel[(rows,)](
        block_table,
        token_to_req,
        query_positions,
        sequence_lengths,
        cu_query,
        visible,
        row_table,
        rows,
        block_table.shape[0],
        table_width,
        *block_table.stride(),
        token_to_req.stride(0),
        query_positions.stride(0),
        sequence_lengths.stride(0),
        TABLE_BLOCK=triton.next_power_of_2(table_width),
        COMPRESS_RATIO=compress_ratio,
        num_warps=1,
    )
    return cu_query, visible, row_table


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
                # Keep a 2-D tile so Vector-unit FP32 div_rn matches PyTorch
                # round-to-nearest-even semantics on halfway values.
                scale = tl.maximum(tl.div_rn(tl.max(tl.abs(values), axis=1), QUANT_MAX), SCALE_MIN)
                rounded = tl.extra.cann.libdevice.nearbyint(tl.div_rn(values, scale[:, None]))
                codes_i8 = tl.minimum(tl.maximum(rounded, -QUANT_MAX), QUANT_MAX).to(tl.int8)
                dest_rows = dest_base + heads
                tl.store(
                    padded_codes + dest_rows[:, None] * DIM + channels[None, :],
                    codes_i8,
                    active[:, None],
                )
                tl.store(padded_scales + dest_rows, scale.to(tl.float16), active)


def qli_padded_query_heads(heads: int) -> int:
    """Return the smallest QLI v2 head tile (4/8/16/32/64) covering ``heads``."""
    for tile in (4, 8, 16, 32, 64):
        if heads <= tile:
            return tile
    return QLI_V2_MAX_QUERY_HEADS


def prepare_qli_query(query: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Quantize Q and prepare the 4/8/16/32/64-head layout consumed by QLI v2."""
    tokens, heads, dim = query.shape
    padded_heads = qli_padded_query_heads(heads)
    shape = (tokens, padded_heads)
    weight = 1.0 / math.sqrt(dim)
    # Inactive heads receive zero weight so padding cannot change scores.
    if (
        query.device.type == "npu"
        and HAS_TRITON
        and query.dtype == torch.bfloat16
        and dim == 128
        and tokens > 0
        and 0 < heads <= QLI_V2_MAX_QUERY_HEADS
    ):
        padded_codes = torch.empty((*shape, dim), dtype=torch.int8, device=query.device)
        padded_scales = torch.empty(shape, dtype=torch.float16, device=query.device)
        weights = torch.empty_like(padded_scales)
        cores = min(tokens, get_vectorcore_num())
        head_block = min(triton.next_power_of_2(max(heads, 2)), 16)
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
    codes, scales = quantize_qsa_rows(query)
    padded_codes = torch.zeros((*shape, dim), dtype=torch.int8, device=query.device)
    padded_codes[:, :heads].copy_(codes)
    padded_scales = torch.ones(shape, dtype=torch.float16, device=query.device)
    padded_scales[:, :heads].copy_(scales)
    weights = torch.zeros_like(padded_scales)
    weights[:, :heads] = weight
    return padded_codes, padded_scales, weights


@triton.jit(
    do_not_specialize=(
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
        slot = tl.load(slots + row).to(tl.int64)
        if (slot >= 0) & (slot < capacity):
            page = slot // PAGE
            token = slot % PAGE
            src_base = tl.cast(row, tl.int64) * row_stride
            dst_base = page * code_page_stride + token * code_token_stride
            if EVEN_DIM:
                values = tl.load(rows + src_base + dim * dim_stride).to(tl.float32)
                scale = tl.maximum(tl.div_rn(tl.max(tl.abs(values), 0), QUANT_MAX), SCALE_MIN)
                quantized = tl.extra.cann.libdevice.nearbyint(tl.div_rn(values, scale))
                quantized = tl.minimum(tl.maximum(quantized, -QUANT_MAX), QUANT_MAX).to(tl.int8)
                tl.store(codes + dst_base + dim, quantized)
            else:
                dmask = dim < DIM
                values = tl.load(rows + src_base + dim * dim_stride, dmask, other=0).to(tl.float32)
                scale = tl.maximum(tl.div_rn(tl.max(tl.abs(values), 0), QUANT_MAX), SCALE_MIN)
                quantized = tl.extra.cann.libdevice.nearbyint(tl.div_rn(values, scale))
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
    if rows.ndim != 3 or rows.shape[1] != 1 or rows.shape[2] != codes.shape[-1]:
        raise ValueError("QSA INT8 C8 indexer store requires [tokens, 1, dim] rows matching cache width")
    slots = slots.reshape(-1)
    updates = min(slots.shape[0], rows.shape[0])
    if not updates:
        return
    if compressed_cache.device.type != "npu" or not HAS_TRITON:
        raise RuntimeError("QSA INT8 C8 indexer cache store requires NPU and Triton")
    dim = codes.shape[-1]
    block = triton.next_power_of_2(dim)
    cores = min(updates, get_vectorcore_num())
    _store_c8_rows[(cores,)](
        rows,
        slots,
        codes,
        scales,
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
