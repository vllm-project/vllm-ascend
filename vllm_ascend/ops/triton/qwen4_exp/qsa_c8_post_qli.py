# SPDX-License-Identifier: Apache-2.0
"""Fused QLIv2 group packing and GBSA row/index preparation for Qwen4Exp INT8 C8 decode."""

from __future__ import annotations

import torch
from vllm.triton_utils import tl, triton

from vllm_ascend.ops.triton.qwen4_exp.c8_utils import round_c8_symmetric
from vllm_ascend.ops.triton.qwen4_exp.qsa_layout import GBSA_COMPRESS_RATIO, GBSA_RESIDUAL_TOKENS

_C8_QUANT_MAX = 127.0
_C8_SCALE_MIN = torch.finfo(torch.float32).eps


@triton.jit
def _pack_and_prepare_qsa_gbsa_rows_kernel(
    raw_indices,
    compact_out,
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
    raw_row_stride,
    raw_column_stride,
    compact_row_stride,
    compact_column_stride,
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
    SORT_COMPLETE_GROUPS: tl.constexpr,
    SAVED_ROW_LENGTHS: tl.constexpr,
    FUSE_USED_Q: tl.constexpr = False,
    FUSE_C8_QUERY: tl.constexpr = False,
    Q_HEADS: tl.constexpr = 1,
    Q_HEAD_BLOCK: tl.constexpr = 1,
    Q_DIM: tl.constexpr = 1,
    Q_DIM_BLOCK: tl.constexpr = 1,
    QUANT_MAX: tl.constexpr = 127.0,
    SCALE_MIN: tl.constexpr = 1e-7,
) -> None:
    row = tl.program_id(0)
    row64 = row.to(tl.int64)
    columns = tl.arange(0, GROUP_BLOCK)

    raw_request = tl.load(requests + row64 * request_stride).to(tl.int64)
    position64 = tl.load(positions + row64 * position_stride).to(tl.int64)

    # 1. Pack QLIv2 group IDs + causal residual tail into compact_out (preserving MTP skip-topk contract).
    safe_pack_req = tl.minimum(tl.maximum(raw_request, 0), requests_count - 1)
    pack_length = tl.load(
        lengths + safe_pack_req * length_stride,
        mask=(raw_request >= 0) & (raw_request < requests_count),
        other=0,
    ).to(tl.int64)
    complete_groups = tl.maximum(
        tl.minimum(
            tl.minimum((position64 + 1) // COMPRESS_RATIO, pack_length // COMPRESS_RATIO),
            GROUPS,
        ),
        0,
    ).to(tl.int32)
    group = tl.load(
        raw_indices + row64 * raw_row_stride + columns * raw_column_stride,
        mask=(columns < GROUPS) & (columns < complete_groups),
        other=-1,
    ).to(tl.int32)
    tl.store(
        compact_out + row64 * compact_row_stride + columns * compact_column_stride,
        group,
        mask=columns < GROUPS,
    )

    RESIDUAL_TOKENS: tl.constexpr = COMPRESS_RATIO - 1
    tail_offsets = tl.arange(0, COMPRESS_RATIO)
    tail_start64 = ((position64 + 1) // COMPRESS_RATIO) * COMPRESS_RATIO
    tail_count = tl.minimum((position64 + 1) - tail_start64, RESIDUAL_TOKENS)
    valid_tail_count = tl.maximum(tl.minimum(tail_count, pack_length - tail_start64), 0).to(tl.int32)
    tail_tokens = tl.where(
        (tail_offsets < RESIDUAL_TOKENS) & (tail_offsets < valid_tail_count),
        tail_start64.to(tl.int32) + tail_offsets,
        -1,
    )
    tl.store(
        compact_out + row64 * compact_row_stride + (GROUPS + tail_offsets) * compact_column_stride,
        tail_tokens,
        mask=tail_offsets < RESIDUAL_TOKENS,
    )

    # 2. Immediately prepare sorted GBSA sparse_idx, counts, visibility, and optional C8 Q in registers.
    gbsa_req = tl.where(raw_request < 0, raw_request + requests_count, raw_request)
    position = position64.to(tl.int32)
    length = tl.load(lengths + gbsa_req * length_stride).to(tl.int32)
    current_visible = tl.minimum(tl.maximum(position + 1, 0), length)
    valid_tail = (tail_offsets < RESIDUAL_TOKENS) & (tail_tokens >= 0) & (tail_tokens < length)
    tail_end = tl.max(tl.where(valid_tail, tail_tokens + 1, 0), 0)
    visible = tl.where(
        tl.sum(valid_tail.to(tl.int32), 0) > 0,
        tail_end,
        current_visible // COMPRESS_RATIO * COMPRESS_RATIO,
    )
    valid = (columns < GROUPS) & (group >= 0) & (group < visible // COMPRESS_RATIO)
    count = tl.sum(valid.to(tl.int32), 0)
    if SORT_COMPLETE_GROUPS:
        SORT_NORMAL_BIAS = 0x00800000
        SORT_INVALID_BITS = 0x7F000000
        key_bits = tl.where(valid, group + SORT_NORMAL_BIAS, SORT_INVALID_BITS)
        keys = key_bits.to(tl.float32, bitcast=True)
        ordered = tl.extra.cann.extension.sort(keys[None, :], dim=1, descending=False)
        ordered = ordered.reshape((GROUP_BLOCK,)).to(tl.int32, bitcast=True) - SORT_NORMAL_BIAS
        packed = tl.where(columns < count, ordered, -1)
        for head in tl.static_range(KV_HEADS):
            tl.store(packed_indices + (head * rows + row) * GROUPS + columns, packed, columns < GROUPS)
    elif tl.sum(((columns < count) & (~valid)).to(tl.int32), 0) == 0:
        for head in tl.static_range(KV_HEADS):
            tl.store(packed_indices + (head * rows + row) * GROUPS + columns, group, columns < GROUPS)
    else:
        prefix = tl.cumsum(valid.to(tl.int32), 0)
        destination = tl.where(valid, prefix - 1, count + columns - prefix)
        for head in tl.static_range(KV_HEADS):
            tl.store(packed_indices + (head * rows + row) * GROUPS + destination, group, columns < GROUPS)

    for head in tl.static_range(KV_HEADS):
        tl.store(counts + head * rows + row, count)
    if FUSE_USED_Q:
        if row < requests_count:
            span = tl.load(cu_query + row + 1).to(tl.int32) - tl.load(cu_query + row).to(tl.int32)
            limit = tl.load(lengths + row * length_stride).to(tl.int32)
            tl.store(used_q + row, tl.minimum(span, limit))
    if not REQUEST_LAYOUT or SAVED_ROW_LENGTHS:
        tl.store(visible_lengths + row, visible)
    if not REQUEST_LAYOUT:
        tl.store(cu_query + row, row64)
        if row == 0:
            tl.store(cu_query + rows, rows)
        page_columns = tl.arange(0, TABLE_BLOCK)
        stored_page = tl.load(
            table + gbsa_req * table_row_stride + page_columns * table_column_stride,
            page_columns < table_columns,
            other=-1,
        )
        tl.store(row_table + row * table_columns + page_columns, stored_page, page_columns < table_columns)
    if FUSE_C8_QUERY:
        q_h = tl.arange(0, Q_HEAD_BLOCK)[:, None]
        q_d = tl.arange(0, Q_DIM_BLOCK)[None, :]
        q_mask = (q_h < Q_HEADS) & (q_d < Q_DIM)
        q_off = row64 * (Q_HEADS * Q_DIM) + q_h * Q_DIM + q_d
        q_vals = tl.load(query_ptr + q_off, mask=q_mask, other=0.0).to(tl.float32)
        q_sc = tl.maximum(tl.div_rn(tl.max(tl.abs(q_vals), axis=1), QUANT_MAX), SCALE_MIN)
        q_rnd = round_c8_symmetric(q_vals, q_sc[:, None])
        q_i8 = tl.minimum(tl.maximum(q_rnd, -QUANT_MAX), QUANT_MAX).to(tl.int8)
        tl.store(q_codes_ptr + q_off, q_i8, mask=q_mask)
        h_lanes = tl.arange(0, Q_HEAD_BLOCK)
        tl.store(q_scales_ptr + row64 * Q_HEADS + h_lanes, q_sc, mask=h_lanes < Q_HEADS)


def pack_and_prepare_qsa_gbsa_inputs(
    raw_block_indices: torch.Tensor,
    compact_indices_out: torch.Tensor,
    logical_positions: torch.Tensor,
    seq_lens: torch.Tensor,
    token_to_req: torch.Tensor,
    block_table: torch.Tensor,
    num_kv_heads: int,
    query_start_loc: torch.Tensor | None = None,
    *,
    sort_complete_groups: bool = True,
    saved_row_lengths: bool = False,
    used_q_out: torch.Tensor | None = None,
    c8_query: torch.Tensor | None = None,
    q_codes_out: torch.Tensor | None = None,
    q_scales_out: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Pack raw QLIv2 group IDs + causal tail into ``compact_indices_out`` and prepare sorted GBSA inputs in one kernel."""
    rows = raw_block_indices.shape[0]
    groups = raw_block_indices.shape[1]
    if compact_indices_out.shape != (rows, groups + GBSA_RESIDUAL_TOKENS):
        raise ValueError("compact_indices_out shape does not match raw QLIv2 groups + residual tail")
    if saved_row_lengths and (query_start_loc is None or rows != seq_lens.shape[0]):
        raise ValueError("saved GBSA row lengths require one packed query per request")
    fuse_used_q = used_q_out is not None
    if fuse_used_q and (
        query_start_loc is None
        or not query_start_loc.is_contiguous()
        or saved_row_lengths
        or rows < block_table.shape[0]
        or used_q_out.shape != seq_lens.shape
        or used_q_out.dtype != torch.int32
        or not used_q_out.is_contiguous()
        or used_q_out.device != raw_block_indices.device
    ):
        raise ValueError("Invalid packed query length output")
    fuse_c8_q = c8_query is not None
    if fuse_c8_q and (
        q_codes_out is None
        or q_scales_out is None
        or c8_query.ndim != 3
        or c8_query.shape[0] != rows
        or q_codes_out.shape != c8_query.shape
        or q_scales_out.shape != c8_query.shape[:2]
    ):
        raise ValueError("Invalid fused INT8 C8 query quantization outputs")
    columns = block_table.shape[1]
    sparse_idx = torch.empty((num_kv_heads, rows, groups), dtype=torch.int32, device=raw_block_indices.device)
    sparse_count = torch.empty((num_kv_heads, rows), dtype=torch.int32, device=raw_block_indices.device)
    if query_start_loc is None:
        visible = torch.empty((rows,), dtype=torch.int32, device=raw_block_indices.device)
        cu_query = torch.empty((rows + 1,), dtype=torch.int64, device=raw_block_indices.device)
        row_table = torch.empty((rows, columns), dtype=block_table.dtype, device=block_table.device)
    else:
        visible = torch.empty_like(seq_lens) if saved_row_lengths else seq_lens
        cu_query = query_start_loc
        row_table = block_table
    if rows == 0:
        if query_start_loc is None:
            cu_query.zero_()
        return sparse_idx, sparse_count, visible, cu_query, row_table

    group_block = triton.next_power_of_2(groups)
    sort_complete_groups = sort_complete_groups and group_block >= 32
    q_heads = c8_query.shape[1] if c8_query is not None else 1
    q_dim = c8_query.shape[2] if c8_query is not None else 1
    query_arg = c8_query.contiguous() if c8_query is not None else visible
    _pack_and_prepare_qsa_gbsa_rows_kernel[(rows,)](
        raw_block_indices,
        compact_indices_out,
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
        query_arg,
        q_codes_out if q_codes_out is not None else visible,
        q_scales_out if q_scales_out is not None else visible,
        raw_block_indices.stride(0),
        raw_block_indices.stride(1),
        compact_indices_out.stride(0),
        compact_indices_out.stride(1),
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
        GROUP_BLOCK=group_block,
        KV_HEADS=num_kv_heads,
        TABLE_BLOCK=triton.next_power_of_2(columns),
        REQUEST_LAYOUT=query_start_loc is not None,
        SORT_COMPLETE_GROUPS=sort_complete_groups,
        SAVED_ROW_LENGTHS=saved_row_lengths,
        FUSE_USED_Q=fuse_used_q,
        FUSE_C8_QUERY=fuse_c8_q,
        Q_HEADS=q_heads,
        Q_HEAD_BLOCK=triton.next_power_of_2(q_heads),
        Q_DIM=q_dim,
        Q_DIM_BLOCK=triton.next_power_of_2(q_dim),
        QUANT_MAX=_C8_QUANT_MAX,
        SCALE_MIN=_C8_SCALE_MIN,
        num_warps=1,
    )
    return sparse_idx, sparse_count, visible, cu_query, row_table


__all__ = [
    "pack_and_prepare_qsa_gbsa_inputs",
]
