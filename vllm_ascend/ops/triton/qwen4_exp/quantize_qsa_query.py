# SPDX-License-Identifier: Apache-2.0
"""Dynamic per-token/head INT8 C8 query quantization for Qwen4Exp GBSA."""

import torch
from vllm.triton_utils import tl, triton

from vllm_ascend.models.qwen4_exp.c8_formats import (
    INT8_C8_QUANT_MAX,
    INT8_C8_SCALE_MIN,
)
from vllm_ascend.ops.triton.qwen4_exp.c8_utils import round_c8_symmetric
from vllm_ascend.ops.triton.qwen4_exp.qsa_layout import GBSA_COMPRESS_RATIO, GBSA_RESIDUAL_TOKENS
from vllm_ascend.ops.triton.triton_utils import get_vectorcore_num

_QUERY_BLOCK_ROWS = 16


@triton.jit(do_not_specialize=("num_rows", "num_blocks"))
def _quantize_c8_query(
    query,
    codes,
    scales,
    num_rows,
    num_blocks,
    DIM: tl.constexpr,
    BLOCK_ROWS: tl.constexpr,
    QUANT_MAX: tl.constexpr,
    SCALE_MIN: tl.constexpr,
):
    pid = tl.program_id(0)
    num_progs = tl.num_programs(0)
    base_blocks = num_blocks // num_progs
    extra_blocks = num_blocks % num_progs
    start_block = pid * base_blocks + tl.where(pid < extra_blocks, pid, extra_blocks)
    count = base_blocks + tl.where(pid < extra_blocks, 1, 0)
    channels = tl.arange(0, DIM)
    for block in range(start_block, start_block + count):
        rows = block * BLOCK_ROWS + tl.arange(0, BLOCK_ROWS)
        valid = rows < num_rows
        offsets = rows[:, None] * DIM + channels[None, :]
        values = tl.load(query + offsets, valid[:, None], other=0).to(tl.float32)
        # Correct half-step errors using the FP32 scale returned below.
        scale = tl.maximum(tl.div_rn(tl.max(tl.abs(values), axis=1), QUANT_MAX), SCALE_MIN)
        rounded = round_c8_symmetric(values, scale[:, None])
        codes_i8 = tl.minimum(tl.maximum(rounded, -QUANT_MAX), QUANT_MAX).to(tl.int8)
        tl.store(codes + offsets, codes_i8, valid[:, None])
        tl.store(scales + rows, scale, valid)


def quantize_qsa_query(query: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Fuse INT8 C8 query quantization with the reference FP32 division and rounding."""
    tokens, heads, dim = query.shape
    codes = torch.empty(query.shape, dtype=torch.int8, device=query.device)
    scales = torch.empty((tokens, heads), dtype=torch.float32, device=query.device)
    rows = tokens * heads
    if rows == 0:
        return codes, scales
    blocks = triton.cdiv(rows, _QUERY_BLOCK_ROWS)
    cores = min(blocks, get_vectorcore_num())
    _quantize_c8_query[(cores,)](
        query.contiguous(),
        codes,
        scales,
        rows,
        blocks,
        DIM=dim,
        BLOCK_ROWS=_QUERY_BLOCK_ROWS,
        QUANT_MAX=float(INT8_C8_QUANT_MAX),
        SCALE_MIN=INT8_C8_SCALE_MIN,
    )
    return codes, scales


@triton.jit
def _prepare_gbsa_and_quantize_c8_query_kernel(
    indices,
    positions,
    lengths,
    requests,
    table,
    packed_indices,
    counts,
    visible_lengths,
    cu_query,
    row_table,
    used_q,
    query_ptr,
    q_codes_ptr,
    q_scales_ptr,
    indices_row_stride,
    indices_column_stride,
    table_row_stride,
    table_column_stride,
    position_stride,
    length_stride,
    request_stride,
    requests_count,
    rows,
    table_columns,
    COMPRESS_RATIO: tl.constexpr,
    GROUPS: tl.constexpr,
    GROUP_BLOCK: tl.constexpr,
    KV_HEADS: tl.constexpr,
    TABLE_BLOCK: tl.constexpr,
    REQUEST_LAYOUT: tl.constexpr,
    SAVED_ROW_LENGTHS: tl.constexpr,
    FUSE_USED_Q: tl.constexpr,
    Q_HEADS: tl.constexpr,
    Q_HEAD_BLOCK: tl.constexpr,
    Q_DIM: tl.constexpr,
    Q_DIM_BLOCK: tl.constexpr,
    QUANT_MAX: tl.constexpr,
    SCALE_MIN: tl.constexpr,
):
    row = tl.program_id(0)
    columns = tl.arange(0, GROUP_BLOCK)
    request = tl.load(requests + row * request_stride).to(tl.int64)
    request = tl.where(request < 0, request + requests_count, request)
    position = tl.load(positions + row * position_stride).to(tl.int32)
    length = tl.load(lengths + request * length_stride).to(tl.int32)
    current_visible = tl.minimum(tl.maximum(position + 1, 0), length)
    RESIDUAL_TOKENS: tl.constexpr = COMPRESS_RATIO - 1
    tail_offsets = tl.arange(0, COMPRESS_RATIO)
    tail_tokens = tl.load(
        indices + row * indices_row_stride + (GROUPS + tail_offsets) * indices_column_stride,
        tail_offsets < RESIDUAL_TOKENS,
        other=-1,
    ).to(tl.int32)
    valid_tail = (tail_offsets < RESIDUAL_TOKENS) & (tail_tokens >= 0) & (tail_tokens < length)
    tail_end = tl.max(tl.where(valid_tail, tail_tokens + 1, 0), 0)
    visible = tl.where(
        tl.sum(valid_tail.to(tl.int32), 0) > 0, tail_end, current_visible // COMPRESS_RATIO * COMPRESS_RATIO
    )
    group = tl.load(
        indices + row * indices_row_stride + columns * indices_column_stride, columns < GROUPS, other=-1
    ).to(tl.int32)
    valid = (columns < GROUPS) & (group >= 0) & (group < visible // COMPRESS_RATIO)
    count = tl.sum(valid.to(tl.int32), 0)
    SORT_NORMAL_BIAS = 0x00800000
    SORT_INVALID_BITS = 0x7F000000
    key_bits = tl.where(valid, group + SORT_NORMAL_BIAS, SORT_INVALID_BITS)
    keys = key_bits.to(tl.float32, bitcast=True)
    ordered = tl.extra.cann.extension.sort(keys[None, :], dim=1, descending=False)
    ordered = ordered.reshape((GROUP_BLOCK,)).to(tl.int32, bitcast=True) - SORT_NORMAL_BIAS
    packed = tl.where(columns < count, ordered, -1)
    for head in tl.static_range(KV_HEADS):
        tl.store(packed_indices + (head * rows + row) * GROUPS + columns, packed, columns < GROUPS)
        tl.store(counts + head * rows + row, count)
    if FUSE_USED_Q:
        if row < requests_count:
            span = (tl.load(cu_query + row + 1) - tl.load(cu_query + row)).to(tl.int32)
            limit = tl.load(lengths + row * length_stride).to(tl.int32)
            tl.store(used_q + row, tl.minimum(span, limit))
    if not REQUEST_LAYOUT or SAVED_ROW_LENGTHS:
        tl.store(visible_lengths + row, visible)
    if not REQUEST_LAYOUT:
        tl.store(cu_query + row, row.to(tl.int64))
        if row == 0:
            tl.store(cu_query + rows, rows)
        page_columns = tl.arange(0, TABLE_BLOCK)
        stored_page = tl.load(
            table + request * table_row_stride + page_columns * table_column_stride,
            page_columns < table_columns,
            other=-1,
        )
        tl.store(row_table + row * table_columns + page_columns, stored_page, page_columns < table_columns)

    q_h = tl.arange(0, Q_HEAD_BLOCK)[:, None]
    q_d = tl.arange(0, Q_DIM_BLOCK)[None, :]
    q_mask = (q_h < Q_HEADS) & (q_d < Q_DIM)
    q_off = row.to(tl.int64) * (Q_HEADS * Q_DIM) + q_h * Q_DIM + q_d
    q_vals = tl.load(query_ptr + q_off, mask=q_mask, other=0.0).to(tl.float32)
    q_sc = tl.maximum(tl.div_rn(tl.max(tl.abs(q_vals), axis=1), QUANT_MAX), SCALE_MIN)
    q_rnd = round_c8_symmetric(q_vals, q_sc[:, None])
    q_i8 = tl.minimum(tl.maximum(q_rnd, -QUANT_MAX), QUANT_MAX).to(tl.int8)
    tl.store(q_codes_ptr + q_off, q_i8, mask=q_mask)
    h_lanes = tl.arange(0, Q_HEAD_BLOCK)
    tl.store(q_scales_ptr + row.to(tl.int64) * Q_HEADS + h_lanes, q_sc, mask=h_lanes < Q_HEADS)


def prepare_gbsa_and_quantize_qsa_query(
    compact_indices: torch.Tensor,
    logical_positions: torch.Tensor,
    seq_lens: torch.Tensor,
    token_to_req: torch.Tensor,
    block_table: torch.Tensor,
    num_kv_heads: int,
    query: torch.Tensor,
    query_start_loc: torch.Tensor | None = None,
    *,
    saved_row_lengths: bool = False,
    used_q_out: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Fuse GBSA sparse-row preparation and INT8 C8 query quantization for small-batch decode."""
    rows, q_heads, q_dim = query.shape
    groups = compact_indices.shape[1] - GBSA_RESIDUAL_TOKENS
    columns = block_table.shape[1]
    sparse_idx = torch.empty((num_kv_heads, rows, groups), dtype=torch.int32, device=compact_indices.device)
    sparse_count = torch.empty((num_kv_heads, rows), dtype=torch.int32, device=compact_indices.device)
    if query_start_loc is None:
        visible = torch.empty((rows,), dtype=torch.int32, device=compact_indices.device)
        cu_query = torch.empty((rows + 1,), dtype=torch.int64, device=compact_indices.device)
        row_table = torch.empty((rows, columns), dtype=block_table.dtype, device=block_table.device)
    else:
        visible = torch.empty_like(seq_lens) if saved_row_lengths else seq_lens
        cu_query = query_start_loc
        row_table = block_table
    q_codes = torch.empty(query.shape, dtype=torch.int8, device=query.device)
    q_scales = torch.empty((rows, q_heads), dtype=torch.float32, device=query.device)
    fuse_used_q = used_q_out is not None
    query_contig = query.contiguous()
    _prepare_gbsa_and_quantize_c8_query_kernel[(rows,)](
        compact_indices,
        logical_positions,
        seq_lens,
        token_to_req,
        block_table,
        sparse_idx,
        sparse_count,
        visible,
        cu_query,
        row_table,
        used_q_out if fuse_used_q else visible,
        query_contig,
        q_codes,
        q_scales,
        compact_indices.stride(0),
        compact_indices.stride(1),
        block_table.stride(0),
        block_table.stride(1),
        logical_positions.stride(0),
        seq_lens.stride(0),
        token_to_req.stride(0),
        block_table.shape[0],
        rows,
        columns,
        COMPRESS_RATIO=GBSA_COMPRESS_RATIO,
        GROUPS=groups,
        GROUP_BLOCK=triton.next_power_of_2(groups),
        KV_HEADS=num_kv_heads,
        TABLE_BLOCK=triton.next_power_of_2(columns),
        REQUEST_LAYOUT=query_start_loc is not None,
        SAVED_ROW_LENGTHS=saved_row_lengths,
        FUSE_USED_Q=fuse_used_q,
        Q_HEADS=q_heads,
        Q_HEAD_BLOCK=triton.next_power_of_2(q_heads),
        Q_DIM=q_dim,
        Q_DIM_BLOCK=triton.next_power_of_2(q_dim),
        QUANT_MAX=float(INT8_C8_QUANT_MAX),
        SCALE_MIN=INT8_C8_SCALE_MIN,
        num_warps=1,
    )
    return sparse_idx, sparse_count, visible, cu_query, row_table, q_codes, q_scales
