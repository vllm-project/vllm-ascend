# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Fused QSA support kernels used around the CANN LI-v2 and GBSA path."""

from __future__ import annotations

import torch
from vllm.triton_utils import HAS_TRITON, tl, triton

from vllm_ascend.models.qwen4_exp.c8_formats import (
    INT8_C8_QUANT_MAX,
    INT8_C8_SCALE_BYTES,
    INT8_C8_SCALE_MIN,
    qsa_int8_c8_indexer_cache_views,
)
from vllm_ascend.ops.triton.qwen4_exp.c8_utils import round_c8_symmetric
from vllm_ascend.ops.triton.qwen4_exp.qsa_layout import (
    GBSA_PAGE_SIZE,
    MX_GROUP_SIZE,
    MXFP8_HEAD_DIM,
    resolve_qsa_kv_layout,
)

_FUSED_INDEX_HEAD_DIM = 128
_PACKED_KEY_WORDS = _FUSED_INDEX_HEAD_DIM // 2  # Two BF16 key values per INT32 word.
_PACKED_POSITION_WORDS = 3  # Temporal, height and width positions.
_PACKED_PAYLOAD_WORDS = _PACKED_KEY_WORDS + _PACKED_POSITION_WORDS
_FUSED_ROPE_DIM = 64
_FUSED_COMPRESS_RATIO = 4
_COMPRESS_BLOCK_M = 16
_FUSED_MROPE_SECTIONS = (11, 11, 10)
_E4M3_MAX = 448.0
_MXFP8_K_SCALES_PER_HEAD = MXFP8_HEAD_DIM // MX_GROUP_SIZE

# Each index head contributes one independent row. Small tiles limit padding
# on short decode batches, while larger tiles reduce program count on prefill.
_INDEXER_SMALL_TILE_ROWS = 8
_INDEXER_LARGE_TILE_ROWS = 32
_INDEXER_LARGE_TILE_THRESHOLD = 1024
_QSA_PACK_2D_ROWS_PER_BLOCK = 16
_QSA_COMPRESS_PERSISTENT_MIN_ROWS = 64


def _get_max_aiv_blocks(default: int = 48) -> int:
    try:
        from vllm_ascend.ops.triton.triton_utils import get_vectorcore_num

        cores = int(get_vectorcore_num())
        return cores if cores > 0 else default
    except Exception:
        return default


@triton.jit(do_not_specialize=("rows", "num_requests"))
def _pack_qsa_group_indices_2d_kernel(
    block_indices_ptr,
    query_positions_ptr,
    sequence_lengths_ptr,
    token_to_req_ptr,
    output_ptr,
    stride_blocks_row,
    stride_blocks_column,
    stride_sequence_lengths,
    stride_output_row,
    stride_output_column,
    rows,
    num_requests,
    BLOCK_TOPK: tl.constexpr,
    COMPRESS_RATIO: tl.constexpr,
    ROWS_PER_BLOCK: tl.constexpr,
) -> None:
    """2D-tiled persistent group index packing (power-of-2 BLOCK_TOPK & COMPRESS_RATIO)."""
    pid = tl.program_id(0).to(tl.int64)
    stride = tl.num_programs(0).to(tl.int64)
    cols = tl.arange(0, BLOCK_TOPK)
    tail_cols = tl.arange(0, COMPRESS_RATIO)
    tail_valid_col = tail_cols < (COMPRESS_RATIO - 1)
    num_row_blocks = tl.cdiv(rows, ROWS_PER_BLOCK)

    rb = pid
    while rb < num_row_blocks:
        r_offs = rb * ROWS_PER_BLOCK + tl.arange(0, ROWS_PER_BLOCK)
        r_mask = r_offs < rows
        q_pos = tl.load(query_positions_ptr + r_offs, mask=r_mask, other=0)
        req = tl.load(token_to_req_ptr + r_offs, mask=r_mask, other=0)
        safe_req = tl.minimum(tl.maximum(req, 0), num_requests - 1)
        seq_len = tl.load(
            sequence_lengths_ptr + safe_req * stride_sequence_lengths,
            mask=r_mask & (req >= 0) & (req < num_requests),
            other=0,
        )
        comp_groups = tl.minimum(
            tl.minimum((q_pos + 1) // COMPRESS_RATIO, seq_len // COMPRESS_RATIO),
            BLOCK_TOPK,
        )
        comp_groups = tl.maximum(comp_groups, 0).to(tl.int32)

        in_ptrs = block_indices_ptr + r_offs[:, None] * stride_blocks_row + cols[None, :] * stride_blocks_column
        g_mask = r_mask[:, None] & (cols[None, :] < comp_groups[:, None])
        groups = tl.load(in_ptrs, mask=g_mask, other=-1)
        out_ptrs = output_ptr + r_offs[:, None] * stride_output_row + cols[None, :] * stride_output_column
        tl.store(out_ptrs, groups, mask=r_mask[:, None])

        tail_start = ((q_pos + 1) // COMPRESS_RATIO) * COMPRESS_RATIO
        tail_count = tl.minimum((q_pos + 1) - tail_start, COMPRESS_RATIO - 1)
        valid_tail_count = tl.maximum(tl.minimum(tail_count, seq_len - tail_start), 0).to(tl.int32)
        tails = tail_start.to(tl.int32)[:, None] + tail_cols[None, :]
        t_valid = tail_valid_col[None, :] & (tail_cols[None, :] < valid_tail_count[:, None])
        packed_tail = tl.where(t_valid, tails, -1)
        tail_out_ptrs = (
            output_ptr
            + r_offs[:, None] * stride_output_row
            + (BLOCK_TOPK + tail_cols[None, :]) * stride_output_column
        )
        tl.store(tail_out_ptrs, packed_tail, mask=r_mask[:, None] & tail_valid_col[None, :])
        rb += stride


@triton.jit(do_not_specialize=("num_rows", "num_compressor_state_blocks", "num_requests"))
def _compress_qsa_groups_fused_persistent_kernel(
    raw_keys_ptr,
    raw_positions_ptr,
    compressor_state_cache_ptr,
    rope_cache_ptr,
    compressor_state_table_ptr,
    token_to_req_ptr,
    query_start_loc_ptr,
    logical_positions_ptr,
    compressed_slots_ptr,
    stride_raw_row,
    stride_raw_dim,
    stride_raw_positions_row,
    stride_raw_positions_dim,
    stride_compressor_state_block,
    stride_compressor_state_token,
    stride_compressor_state_dim,
    stride_rope_block,
    stride_rope_token,
    stride_rope_dim,
    stride_compressor_state_table_req,
    stride_compressed_slots,
    num_rows,
    num_compressor_state_blocks,
    num_requests,
    COMPRESSOR_STATE_SIZE: tl.constexpr,
    COMPRESS_RATIO: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    LOAD_ROPE_POSITIONS: tl.constexpr,
    norm_weight_ptr,
    rotary_cache_ptr,
    compressed_cache_ptr,
    ROTARY_CACHE_ROWS: tl.constexpr,
    ROTARY_CACHE_STRIDE: tl.constexpr,
    COMPRESSED_STRIDE_BLOCK: tl.constexpr,
    COMPRESSED_STRIDE_TOKEN: tl.constexpr,
    COMPRESSED_STRIDE_DIM: tl.constexpr,
    COMPRESSED_PAGE_SIZE: tl.constexpr,
    COMPRESSED_NUM_SLOTS: tl.constexpr,
    NORM_EPS: tl.constexpr = 1e-6,
    ROTARY_DIM: tl.constexpr = _FUSED_ROPE_DIM,
    MROPE_SECTION_H: tl.constexpr = _FUSED_MROPE_SECTIONS[1],
    MROPE_SECTION_W: tl.constexpr = _FUSED_MROPE_SECTIONS[2],
) -> None:
    """Persistent fused compress+norm+MRoPE+store avoiding tl.gather and skipping non-group rows."""
    pid = tl.program_id(0).to(tl.int64)
    stride = tl.num_programs(0).to(tl.int64)
    HALF_ROPE: tl.constexpr = ROTARY_DIM // 2
    TAIL_DIM: tl.constexpr = HEAD_DIM - ROTARY_DIM
    d32 = tl.arange(0, HALF_ROPE)
    d32_hi = d32 + HALF_ROPE
    d64_tail = tl.arange(0, TAIL_DIM) + ROTARY_DIM
    g_offs = tl.arange(0, COMPRESS_RATIO)

    w0 = tl.load(norm_weight_ptr + d32).to(tl.float32) + 1.0
    w1 = tl.load(norm_weight_ptr + d32_hi).to(tl.float32) + 1.0
    wt = tl.load(norm_weight_ptr + d64_tail).to(tl.float32) + 1.0
    axis32 = tl.where(
        (d32 % 3 == 1) & (d32 < 3 * MROPE_SECTION_H),
        1,
        tl.where((d32 % 3 == 2) & (d32 < 3 * MROPE_SECTION_W), 2, 0),
    )

    row = pid
    while row < num_rows:
        compressed_slot = tl.load(compressed_slots_ptr + row * stride_compressed_slots)
        if (compressed_slot >= 0) & (compressed_slot < COMPRESSED_NUM_SLOTS):
            request = tl.load(token_to_req_ptr + row)
            end_position = tl.load(logical_positions_ptr + row)
            valid_request = (request >= 0) & (request < num_requests)
            safe_request = tl.minimum(tl.maximum(request, 0), num_requests - 1)
            query_row_start = tl.load(query_start_loc_ptr + safe_request, mask=valid_request, other=0)
            query_row_end = tl.load(query_start_loc_ptr + safe_request + 1, mask=valid_request, other=0)
            chunk_start_position = end_position - (row - query_row_start)
            valid_row = (
                valid_request
                & (row >= query_row_start)
                & (row < query_row_end)
                & (end_position >= COMPRESS_RATIO - 1)
            )
            first_position = end_position - COMPRESS_RATIO + 1
            if valid_row & (first_position >= chunk_start_position) & (row >= COMPRESS_RATIO - 1):
                raw_first = row - (COMPRESS_RATIO - 1)
                r_rows = raw_first + g_offs[:, None]
                a0 = tl.sum(
                    tl.load(raw_keys_ptr + r_rows * stride_raw_row + d32[None, :] * stride_raw_dim).to(tl.float32),
                    axis=0,
                )
                a1 = tl.sum(
                    tl.load(raw_keys_ptr + r_rows * stride_raw_row + d32_hi[None, :] * stride_raw_dim).to(tl.float32),
                    axis=0,
                )
                at = tl.sum(
                    tl.load(raw_keys_ptr + r_rows * stride_raw_row + d64_tail[None, :] * stride_raw_dim).to(tl.float32),
                    axis=0,
                )
                if LOAD_ROPE_POSITIONS:
                    pt = tl.load(raw_positions_ptr + raw_first * stride_raw_positions_row + 0 * stride_raw_positions_dim)
                    ph = tl.load(raw_positions_ptr + raw_first * stride_raw_positions_row + 1 * stride_raw_positions_dim)
                    pw = tl.load(raw_positions_ptr + raw_first * stride_raw_positions_row + 2 * stride_raw_positions_dim)
                else:
                    pt = first_position
                    ph = first_position
                    pw = first_position
            else:
                cs_blk = tl.load(
                    compressor_state_table_ptr + safe_request * stride_compressor_state_table_req,
                    mask=valid_request,
                    other=-1,
                )
                valid_cs = (cs_blk >= 0) & (cs_blk < num_compressor_state_blocks)
                safe_cs = tl.maximum(cs_blk, 0).to(tl.int64)
                a0 = tl.zeros((HALF_ROPE,), dtype=tl.float32)
                a1 = tl.zeros((HALF_ROPE,), dtype=tl.float32)
                at = tl.zeros((TAIL_DIM,), dtype=tl.float32)
                for g in tl.static_range(0, COMPRESS_RATIO):
                    pos = end_position - (COMPRESS_RATIO - 1 - g)
                    use_raw = pos >= chunk_start_position
                    raw_r = query_row_start + pos - chunk_start_position
                    m_raw = valid_row & use_raw & (raw_r >= query_row_start) & (raw_r < query_row_end) & (raw_r < num_rows)
                    safe_raw_r = tl.minimum(tl.maximum(raw_r, 0), num_rows - 1).to(tl.int64)
                    m_cs = valid_row & (~use_raw) & valid_cs
                    cs_tok = (tl.maximum(pos, 0) % COMPRESSOR_STATE_SIZE).to(tl.int64)
                    cs_base = safe_cs * stride_compressor_state_block + cs_tok * stride_compressor_state_token
                    a0 += tl.where(
                        use_raw,
                        tl.load(raw_keys_ptr + safe_raw_r * stride_raw_row + d32 * stride_raw_dim, mask=m_raw, other=0.0).to(tl.float32),
                        tl.load(compressor_state_cache_ptr + cs_base + d32 * stride_compressor_state_dim, mask=m_cs, other=0.0).to(tl.float32),
                    )
                    a1 += tl.where(
                        use_raw,
                        tl.load(raw_keys_ptr + safe_raw_r * stride_raw_row + d32_hi * stride_raw_dim, mask=m_raw, other=0.0).to(tl.float32),
                        tl.load(compressor_state_cache_ptr + cs_base + d32_hi * stride_compressor_state_dim, mask=m_cs, other=0.0).to(tl.float32),
                    )
                    at += tl.where(
                        use_raw,
                        tl.load(raw_keys_ptr + safe_raw_r * stride_raw_row + d64_tail * stride_raw_dim, mask=m_raw, other=0.0).to(tl.float32),
                        tl.load(compressor_state_cache_ptr + cs_base + d64_tail * stride_compressor_state_dim, mask=m_cs, other=0.0).to(tl.float32),
                    )
                if LOAD_ROPE_POSITIONS:
                    f_raw = first_position >= chunk_start_position
                    rf = query_row_start + first_position - chunk_start_position
                    m_fr = valid_row & f_raw & (rf >= query_row_start) & (rf < query_row_end) & (rf < num_rows)
                    safe_rf = tl.minimum(tl.maximum(rf, 0), num_rows - 1).to(tl.int64)
                    m_fc = valid_row & (~f_raw) & valid_cs
                    fc_tok = (tl.maximum(first_position, 0) % COMPRESSOR_STATE_SIZE).to(tl.int64)
                    fc_base = safe_cs * stride_rope_block + fc_tok * stride_rope_token
                    pt = tl.where(
                        f_raw,
                        tl.load(raw_positions_ptr + safe_rf * stride_raw_positions_row + 0 * stride_raw_positions_dim, mask=m_fr, other=0),
                        tl.load(rope_cache_ptr + fc_base + 0 * stride_rope_dim, mask=m_fc, other=0),
                    )
                    ph = tl.where(
                        f_raw,
                        tl.load(raw_positions_ptr + safe_rf * stride_raw_positions_row + 1 * stride_raw_positions_dim, mask=m_fr, other=0),
                        tl.load(rope_cache_ptr + fc_base + 1 * stride_rope_dim, mask=m_fc, other=0),
                    )
                    pw = tl.where(
                        f_raw,
                        tl.load(raw_positions_ptr + safe_rf * stride_raw_positions_row + 2 * stride_raw_positions_dim, mask=m_fr, other=0),
                        tl.load(rope_cache_ptr + fc_base + 2 * stride_rope_dim, mask=m_fc, other=0),
                    )
                else:
                    pt = first_position
                    ph = first_position
                    pw = first_position
                pt = tl.where(valid_row, pt, 0)
                ph = tl.where(valid_row, ph, 0)
                pw = tl.where(valid_row, pw, 0)

            p0 = (a0 / COMPRESS_RATIO).to(tl.bfloat16).to(tl.float32)
            p1 = (a1 / COMPRESS_RATIO).to(tl.bfloat16).to(tl.float32)
            pt_v = (at / COMPRESS_RATIO).to(tl.bfloat16).to(tl.float32)
            var = (tl.sum(p0 * p0, axis=0) + tl.sum(p1 * p1, axis=0) + tl.sum(pt_v * pt_v, axis=0)) / HEAD_DIM
            inv_rms = tl.rsqrt(var + NORM_EPS)
            n0 = (p0 * inv_rms * w0).to(tl.bfloat16)
            n1 = (p1 * inv_rms * w1).to(tl.bfloat16)
            nt = (pt_v * inv_rms * wt).to(tl.bfloat16)

            pt = tl.minimum(tl.maximum(pt, 0), ROTARY_CACHE_ROWS - 1).to(tl.int64)
            ph = tl.minimum(tl.maximum(ph, 0), ROTARY_CACHE_ROWS - 1).to(tl.int64)
            pw = tl.minimum(tl.maximum(pw, 0), ROTARY_CACHE_ROWS - 1).to(tl.int64)

            cos_t = tl.load(rotary_cache_ptr + pt * ROTARY_CACHE_STRIDE + d32).to(tl.float32)
            sin_t = tl.load(rotary_cache_ptr + pt * ROTARY_CACHE_STRIDE + d32_hi).to(tl.float32)
            if (pt == ph) & (pt == pw):
                cos32 = cos_t
                sin32 = sin_t
            else:
                cos_h = tl.load(rotary_cache_ptr + ph * ROTARY_CACHE_STRIDE + d32).to(tl.float32)
                sin_h = tl.load(rotary_cache_ptr + ph * ROTARY_CACHE_STRIDE + d32_hi).to(tl.float32)
                cos_w = tl.load(rotary_cache_ptr + pw * ROTARY_CACHE_STRIDE + d32).to(tl.float32)
                sin_w = tl.load(rotary_cache_ptr + pw * ROTARY_CACHE_STRIDE + d32_hi).to(tl.float32)
                cos32 = tl.where(axis32 == 1, cos_h, tl.where(axis32 == 2, cos_w, cos_t))
                sin32 = tl.where(axis32 == 1, sin_h, tl.where(axis32 == 2, sin_w, sin_t))

            r0 = ((n0 * cos32).to(tl.bfloat16) + (-(n1 * sin32).to(tl.bfloat16))).to(tl.bfloat16)
            r1 = ((n1 * cos32).to(tl.bfloat16) + (n0 * sin32).to(tl.bfloat16)).to(tl.bfloat16)

            slot = compressed_slot.to(tl.int64)
            dst = (
                compressed_cache_ptr
                + (slot // COMPRESSED_PAGE_SIZE) * COMPRESSED_STRIDE_BLOCK
                + (slot % COMPRESSED_PAGE_SIZE) * COMPRESSED_STRIDE_TOKEN
            )
            tl.store(dst + d32 * COMPRESSED_STRIDE_DIM, r0)
            tl.store(dst + d32_hi * COMPRESSED_STRIDE_DIM, r1)
            tl.store(dst + d64_tail * COMPRESSED_STRIDE_DIM, nt)
        row += stride


@triton.jit
def _pack_qsa_group_indices_kernel(
    block_indices_ptr,
    query_positions_ptr,
    sequence_lengths_ptr,
    token_to_req_ptr,
    output_ptr,
    stride_blocks_row,
    stride_blocks_column,
    stride_sequence_lengths,
    stride_output_row,
    stride_output_column,
    rows,
    num_requests,
    BLOCK_TOPK: tl.constexpr,
    COMPRESS_RATIO: tl.constexpr,
    OUTPUT_WIDTH: tl.constexpr,
) -> None:
    row = tl.program_id(0)
    columns = tl.arange(0, OUTPUT_WIDTH)
    query_position = tl.load(query_positions_ptr + row)
    request = tl.load(token_to_req_ptr + row)
    safe_request = tl.minimum(tl.maximum(request, 0), num_requests - 1)
    sequence_length = tl.load(
        sequence_lengths_ptr + safe_request * stride_sequence_lengths,
        mask=(request >= 0) & (request < num_requests),
        other=0,
    )
    complete_groups = tl.minimum(
        tl.minimum(
            (query_position + 1) // COMPRESS_RATIO,
            sequence_length // COMPRESS_RATIO,
        ),
        BLOCK_TOPK,
    )
    complete_groups = tl.maximum(complete_groups, 0).to(tl.int32)
    is_group = columns < BLOCK_TOPK
    safe_group_column = tl.minimum(columns, BLOCK_TOPK - 1)
    group = tl.load(
        block_indices_ptr + row * stride_blocks_row + safe_group_column * stride_blocks_column,
        mask=is_group & (columns < complete_groups),
        other=-1,
    )
    tail_offset = columns - BLOCK_TOPK
    tail_start = ((query_position + 1) // COMPRESS_RATIO) * COMPRESS_RATIO
    tail_count = tl.minimum((query_position + 1) - tail_start, COMPRESS_RATIO - 1)
    # Keep wide scalar position arithmetic, but use bounded int32 vectors.
    valid_tail_count = tl.maximum(tl.minimum(tail_count, sequence_length - tail_start), 0).to(tl.int32)
    tail = tail_start.to(tl.int32) + tail_offset
    valid_tail = (~is_group) & (tail_offset >= 0) & (tail_offset < valid_tail_count)
    packed = tl.where(is_group, group, tl.where(valid_tail, tail, -1))
    tl.store(
        output_ptr + row * stride_output_row + columns * stride_output_column,
        packed,
        mask=(row < rows) & (columns < OUTPUT_WIDTH),
    )


@triton.jit(do_not_specialize=("num_rows", "num_blocks"))
def _store_qsa_rows_kernel(
    cache_ptr,
    slots_ptr,
    rows_ptr,
    source_row_map_ptr,
    stride_cache_block,
    stride_cache_head,
    stride_cache_token,
    stride_cache_dim,
    stride_rows_row,
    stride_rows_head,
    stride_rows_dim,
    num_rows,
    num_source_rows,
    num_blocks,
    PAGE_SIZE: tl.constexpr,
    NUM_HEADS: tl.constexpr,
    WIDTH: tl.constexpr,
    BLOCK_D: tl.constexpr,
    USE_SOURCE_ROW_MAP: tl.constexpr,
) -> None:
    row = tl.program_id(0)
    dims = tl.arange(0, BLOCK_D)
    slot = tl.load(slots_ptr + row)
    source_row = row
    if USE_SOURCE_ROW_MAP:
        source_row = tl.load(source_row_map_ptr + row, mask=row < num_rows, other=0)
    source_valid = (source_row >= 0) & (source_row < num_source_rows)
    safe_source_row = tl.minimum(tl.maximum(source_row, 0), num_source_rows - 1).to(tl.int64)
    cache_capacity = num_blocks * PAGE_SIZE
    valid = (row < num_rows) & source_valid & (slot >= 0) & (slot < cache_capacity)
    mask = valid & (dims < WIDTH)
    # Triton-Ascend can validate addresses before applying the store mask.
    # Keep every lane in bounds even when graph padding supplies an invalid
    # positive slot. Cast before multiplying by a potentially large stride so
    # the physical cache offset cannot overflow int32 either.
    safe_slot = tl.minimum(tl.maximum(slot, 0), cache_capacity - 1).to(tl.int64)
    block = safe_slot // PAGE_SIZE
    token = safe_slot % PAGE_SIZE
    base_cache = block * stride_cache_block + token * stride_cache_token + dims * stride_cache_dim
    base_row = safe_source_row * stride_rows_row + dims * stride_rows_dim
    for h in tl.static_range(NUM_HEADS):
        values = tl.load(rows_ptr + base_row + h * stride_rows_head, mask=mask, other=0)
        tl.store(cache_ptr + base_cache + h * stride_cache_head, values, mask=mask)


@triton.jit(do_not_specialize=("stride_compressed_slots",))
def _compress_qsa_groups_kernel(
    raw_keys_ptr,
    raw_positions_ptr,
    compressor_state_cache_ptr,
    rope_cache_ptr,
    compressor_state_table_ptr,
    token_to_req_ptr,
    query_start_loc_ptr,
    logical_positions_ptr,
    compressed_slots_ptr,
    source_row_map_ptr,
    pooled_ptr,
    first_positions_ptr,
    stride_raw_row,
    stride_raw_dim,
    stride_raw_positions_row,
    stride_raw_positions_dim,
    stride_compressor_state_block,
    stride_compressor_state_token,
    stride_compressor_state_dim,
    stride_rope_block,
    stride_rope_token,
    stride_rope_dim,
    stride_compressor_state_table_req,
    stride_compressed_slots,
    stride_pooled_row,
    stride_pooled_dim,
    stride_positions_row,
    stride_positions_dim,
    num_rows,
    num_source_rows,
    num_compressor_state_blocks,
    num_requests,
    COMPRESSOR_STATE_SIZE: tl.constexpr,
    COMPRESS_RATIO: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    BLOCK_D: tl.constexpr,
    LOAD_ROPE_POSITIONS: tl.constexpr,
    USE_SOURCE_ROW_MAP: tl.constexpr,
    norm_weight_ptr=None,
    rotary_cache_ptr=None,
    compressed_cache_ptr=None,
    compressed_scales_ptr=None,
    ROTARY_CACHE_ROWS: tl.constexpr = 0,
    ROTARY_CACHE_STRIDE: tl.constexpr = 0,
    COMPRESSED_STRIDE_BLOCK: tl.constexpr = 0,
    COMPRESSED_STRIDE_TOKEN: tl.constexpr = 0,
    COMPRESSED_STRIDE_DIM: tl.constexpr = 0,
    COMPRESSED_SCALE_STRIDE_BLOCK: tl.constexpr = 0,
    COMPRESSED_SCALE_STRIDE_TOKEN: tl.constexpr = 0,
    COMPRESSED_PAGE_SIZE: tl.constexpr = 1,
    COMPRESSED_NUM_SLOTS: tl.constexpr = 0,
    NORM_EPS: tl.constexpr = 1e-6,
    FUSE_NORM_STORE: tl.constexpr = False,
    FUSE_C8_STORE: tl.constexpr = False,
    C8_QMAX: tl.constexpr = 127.0,
    C8_SMIN: tl.constexpr = 1e-12,
    ROTARY_DIM: tl.constexpr = _FUSED_ROPE_DIM,
    MROPE_SECTION_H: tl.constexpr = _FUSED_MROPE_SECTIONS[1],
    MROPE_SECTION_W: tl.constexpr = _FUSED_MROPE_SECTIONS[2],
) -> None:
    row = tl.program_id(0)
    dims = tl.arange(0, BLOCK_D)
    request = tl.load(token_to_req_ptr + row)
    end_position = tl.load(logical_positions_ptr + row)
    compressed_slot = tl.load(compressed_slots_ptr + row.to(tl.int64) * stride_compressed_slots)
    valid_request = (request >= 0) & (request < num_requests)
    safe_request = tl.minimum(tl.maximum(request, 0), num_requests - 1)
    query_row_start = tl.load(query_start_loc_ptr + safe_request, mask=valid_request, other=0)
    query_row_end = tl.load(query_start_loc_ptr + safe_request + 1, mask=valid_request, other=0)
    chunk_start_position = end_position - (row - query_row_start)
    compressor_state_block = tl.load(
        compressor_state_table_ptr + safe_request * stride_compressor_state_table_req,
        mask=valid_request,
        other=-1,
    )
    valid_compressor_state_block = (compressor_state_block >= 0) & (
        compressor_state_block < num_compressor_state_blocks
    )
    valid_row = (
        (row < num_rows)
        & valid_request
        & (row >= query_row_start)
        & (row < query_row_end)
        & (end_position >= COMPRESS_RATIO - 1)
        & (compressed_slot >= 0)
    )
    accumulator = tl.zeros((BLOCK_D,), dtype=tl.float32)

    for group_offset in tl.range(0, COMPRESS_RATIO):
        position = end_position - (COMPRESS_RATIO - 1 - group_offset)
        use_raw = position >= chunk_start_position
        raw_row = query_row_start + position - chunk_start_position
        raw_row_valid = (raw_row >= query_row_start) & (raw_row < query_row_end) & (raw_row < num_rows)
        source_row = raw_row
        if USE_SOURCE_ROW_MAP:
            safe_map_row = tl.minimum(
                tl.maximum(raw_row, 0),
                num_rows - 1,
            ).to(tl.int64)
            source_row = tl.load(
                source_row_map_ptr + safe_map_row,
                mask=valid_row & use_raw & raw_row_valid,
                other=0,
            )
        source_valid = (source_row >= 0) & (source_row < num_source_rows)
        safe_source_row = tl.minimum(
            tl.maximum(source_row, 0),
            num_source_rows - 1,
        ).to(tl.int64)
        raw_values = tl.load(
            raw_keys_ptr + safe_source_row * stride_raw_row + dims * stride_raw_dim,
            mask=valid_row & use_raw & raw_row_valid & source_valid & (dims < HEAD_DIM),
            other=0.0,
        ).to(tl.float32)
        compressor_state_values = tl.load(
            compressor_state_cache_ptr
            + tl.maximum(compressor_state_block, 0).to(tl.int64) * stride_compressor_state_block
            + (position % COMPRESSOR_STATE_SIZE) * stride_compressor_state_token
            + dims * stride_compressor_state_dim,
            mask=valid_row & ~use_raw & valid_compressor_state_block & (dims < HEAD_DIM),
            other=0.0,
        ).to(tl.float32)
        accumulator += tl.where(use_raw, raw_values, compressor_state_values)

    if not FUSE_NORM_STORE:
        tl.store(
            pooled_ptr + row * stride_pooled_row + dims * stride_pooled_dim,
            accumulator / COMPRESS_RATIO,
            mask=(row < num_rows) & (dims < HEAD_DIM),
        )

    position_dims = tl.arange(0, 4)
    first_position = end_position - COMPRESS_RATIO + 1
    if LOAD_ROPE_POSITIONS:
        first_from_raw = first_position >= chunk_start_position
        raw_first_row = query_row_start + first_position - chunk_start_position
        raw_first_row_valid = (
            (raw_first_row >= query_row_start) & (raw_first_row < query_row_end) & (raw_first_row < num_rows)
        )
        first_source_row = raw_first_row
        if USE_SOURCE_ROW_MAP:
            safe_first_map_row = tl.minimum(
                tl.maximum(raw_first_row, 0),
                num_rows - 1,
            ).to(tl.int64)
            first_source_row = tl.load(
                source_row_map_ptr + safe_first_map_row,
                mask=valid_row & first_from_raw & raw_first_row_valid,
                other=0,
            )
        first_source_valid = (first_source_row >= 0) & (first_source_row < num_source_rows)
        safe_first_source_row = tl.minimum(
            tl.maximum(first_source_row, 0),
            num_source_rows - 1,
        ).to(tl.int64)
        raw_position_values = tl.load(
            raw_positions_ptr
            + safe_first_source_row * stride_raw_positions_row
            + position_dims * stride_raw_positions_dim,
            mask=valid_row & first_from_raw & raw_first_row_valid & first_source_valid & (position_dims < 3),
            other=0,
        )
        compressor_state_position_values = tl.load(
            rope_cache_ptr
            + tl.maximum(compressor_state_block, 0).to(tl.int64) * stride_rope_block
            + (first_position % COMPRESSOR_STATE_SIZE) * stride_rope_token
            + position_dims * stride_rope_dim,
            mask=valid_row & ~first_from_raw & valid_compressor_state_block & (position_dims < 3),
            other=0,
        )
        position_values = tl.where(
            first_from_raw,
            raw_position_values,
            compressor_state_position_values,
        )
    else:
        position_values = tl.where(valid_row, first_position, 0)
    position_values = tl.where(valid_row, position_values, 0)
    if FUSE_NORM_STORE:
        # Keep the original materialization boundaries: pooling, normalization,
        # both rotary products and the final add/sub all round to BF16.
        pooled = (accumulator / COMPRESS_RATIO).to(tl.bfloat16).to(tl.float32)
        weight = tl.load(norm_weight_ptr + dims, mask=dims < HEAD_DIM, other=0).to(tl.float32) + 1.0
        variance = tl.sum(pooled * pooled, axis=0) / HEAD_DIM
        normalized = (pooled * tl.rsqrt(variance + NORM_EPS) * weight).to(tl.bfloat16)
        HALF_ROPE: tl.constexpr = ROTARY_DIM // 2
        offsets = dims % HALF_ROPE
        # MRoPE assigns rotary pairs to interleaved t/h/w axes (0/1/2).
        # Multiplying section counts by 3 converts them to interleaved cutoffs.
        axis = tl.where(
            (offsets % 3 == 1) & (offsets < 3 * MROPE_SECTION_H),
            1,
            tl.where((offsets % 3 == 2) & (offsets < 3 * MROPE_SECTION_W), 2, 0),
        )
        if LOAD_ROPE_POSITIONS:
            # Ascend gather cannot take INT64 data. Each reduction keeps one
            # exact position from the four lanes and ignores the padding lane.
            pos_t = tl.sum(tl.where(position_dims == 0, position_values, 0), axis=0)
            pos_h = tl.sum(tl.where(position_dims == 1, position_values, 0), axis=0)
            pos_w = tl.sum(tl.where(position_dims == 2, position_values, 0), axis=0)
            rotary_position = tl.where(axis == 0, pos_t, tl.where(axis == 1, pos_h, pos_w))
        else:
            rotary_position = position_values
        rotary_position = tl.minimum(tl.maximum(rotary_position, 0), ROTARY_CACHE_ROWS - 1)
        cache_row = rotary_cache_ptr + rotary_position.to(tl.int64) * ROTARY_CACHE_STRIDE
        cos = tl.load(cache_row + offsets, mask=dims < ROTARY_DIM, other=1).to(tl.float32)
        sin = tl.load(cache_row + offsets + HALF_ROPE, mask=dims < ROTARY_DIM, other=0).to(tl.float32)
        partner_dims = tl.where(dims < HALF_ROPE, dims + HALF_ROPE, tl.where(dims < ROTARY_DIM, dims - HALF_ROPE, dims))
        partner = tl.gather(normalized, partner_dims, axis=0)
        product_cos = (normalized * cos).to(tl.bfloat16)
        product_sin = (partner * sin).to(tl.bfloat16)
        rotated = (product_cos + tl.where(dims < HALF_ROPE, -product_sin, product_sin)).to(tl.bfloat16)
        values = tl.where(dims < ROTARY_DIM, rotated, normalized)
        # Match the old store mask, including zero results for invalid owners.
        valid_slot = (compressed_slot >= 0) & (compressed_slot < COMPRESSED_NUM_SLOTS)
        # Keep masked addresses in bounds, as in _store_qsa_rows_kernel.
        slot = tl.minimum(tl.maximum(compressed_slot, 0), COMPRESSED_NUM_SLOTS - 1).to(tl.int64)
        page = slot // COMPRESSED_PAGE_SIZE
        token = slot % COMPRESSED_PAGE_SIZE
        destination = (
            compressed_cache_ptr
            + page * COMPRESSED_STRIDE_BLOCK
            + token * COMPRESSED_STRIDE_TOKEN
            + dims * COMPRESSED_STRIDE_DIM
        )
        if FUSE_C8_STORE:
            values_f32 = values.to(tl.float32)
            scale = tl.maximum(tl.div_rn(tl.max(tl.abs(values_f32), 0), C8_QMAX), C8_SMIN)
            quantized = round_c8_symmetric(values_f32, scale)
            quantized = tl.minimum(tl.maximum(quantized, -C8_QMAX), C8_QMAX).to(tl.int8)
            tl.store(destination, quantized, mask=valid_slot & (dims < HEAD_DIM))
            tl.store(
                compressed_scales_ptr + page * COMPRESSED_SCALE_STRIDE_BLOCK + token * COMPRESSED_SCALE_STRIDE_TOKEN,
                scale.to(tl.float16),
                mask=valid_slot,
            )
        else:
            tl.store(destination, values, mask=valid_slot & (dims < HEAD_DIM))
    else:
        tl.store(
            first_positions_ptr + row * stride_positions_row + position_dims * stride_positions_dim,
            position_values,
            mask=(row < num_rows) & (position_dims < 3),
        )


def pack_qsa_group_indices_npu(
    block_indices: torch.Tensor,
    query_positions: torch.Tensor,
    sequence_lengths: torch.Tensor,
    token_to_req: torch.Tensor,
    compress_ratio: int,
    token_topk: int,
    out: torch.Tensor | None = None,
    *,
    key: torch.Tensor | None = None,
    value: torch.Tensor | None = None,
    key_cache: torch.Tensor | None = None,
    value_cache: torch.Tensor | None = None,
    slot_mapping: torch.Tensor | None = None,
    source_row_map: torch.Tensor | None = None,
) -> torch.Tensor:
    """Pack LI-v2 groups and the open-group tail into one fixed buffer.

    This index-only operation is independent of attention head/rotary width.
    The compact output width is token_topk // compress_ratio + compress_ratio - 1;
    the caller supplies group IDs selected by the indexer, not Q/K vectors.
    """
    if block_indices.device.type != "npu" or not HAS_TRITON:
        raise RuntimeError("QSA NPU compact packing requires Triton")
    if sequence_lengths.ndim != 1:
        raise ValueError("QSA group packing requires one-dimensional sequence lengths")
    if token_topk % compress_ratio:
        raise ValueError("QSA token top-k must be divisible by compression ratio")
    block_topk = token_topk // compress_ratio
    output_width = block_topk + compress_ratio - 1
    if block_indices.shape != (query_positions.numel(), block_topk):
        raise ValueError("QSA compressed top-k has an invalid shape")
    if token_to_req.shape != query_positions.shape:
        raise ValueError("QSA request mapping must match query positions")
    if out is None:
        out = torch.empty(
            (block_indices.shape[0], output_width),
            dtype=torch.int32,
            device=block_indices.device,
        )
    elif out.shape != (block_indices.shape[0], output_width):
        raise ValueError("QSA compact selection output has an invalid shape")
    kv_store_args = (key, value, key_cache, value_cache, slot_mapping)
    fused_kv = all(t is not None for t in kv_store_args)
    if any(t is not None for t in kv_store_args) and not fused_kv:
        raise ValueError("QSA fused K/V stores require key, value, both caches and slot_mapping together")
    if not block_indices.shape[0] and not fused_kv:
        return out
    query_positions = query_positions.contiguous()
    token_to_req = token_to_req.contiguous()
    if fused_kv:
        assert key is not None and value is not None
        assert key_cache is not None and value_cache is not None and slot_mapping is not None
        if key.ndim == 3:
            if key.shape[1] != 1 or value.shape[1] != 1:
                raise ValueError("QSA fused K/V rows require one local KV head")
            key = key[:, 0]
            value = value[:, 0]
        if key.ndim != 2 or value.shape != key.shape:
            raise ValueError("QSA fused K/V rows must have matching two-dimensional shapes")
        if key_cache.ndim != 4 or value_cache.shape != key_cache.shape or key_cache.shape[2] != 1:
            raise ValueError("QSA fused K/V caches must have matching singleton-head layouts")
        if key.shape[1] != key_cache.shape[3] or key.dtype != key_cache.dtype or value.dtype != value_cache.dtype:
            raise ValueError("QSA fused K/V rows do not match their cache layout")
        slots = slot_mapping.reshape(-1)
        if slots.stride(0) != 1:
            raise ValueError("QSA cache stores require contiguous flattened slot mappings")
        source_row_map, num_updates = _prepare_qsa_store_source_row_map(
            source_row_map,
            logical_rows=slots.shape[0],
            source_rows=min(key.shape[0], value.shape[0]),
            device=key.device,
        )
        if slots.shape[0] < num_updates:
            raise ValueError("QSA fused K/V row map does not cover all cache rows")
        source_row_map_arg = slots if source_row_map is None else source_row_map
        block_size = triton.next_power_of_2(max(output_width, key.shape[1]))
        launch_rows = max(block_indices.shape[0], num_updates)
        kv_width = key.shape[1]
        if (
            launch_rows >= 32
            and block_topk <= 512
            and block_topk == triton.next_power_of_2(block_topk)
            and compress_ratio <= 16
            and compress_ratio == triton.next_power_of_2(compress_ratio)
            and kv_width <= 512
            and kv_width == triton.next_power_of_2(kv_width)
        ):
            grid = (min(triton.cdiv(launch_rows, _QSA_PACK_2D_ROWS_PER_BLOCK), _get_max_aiv_blocks()),)
            _pack_qsa_group_indices_and_store_kv_2d_kernel[grid](
                block_indices,
                query_positions,
                sequence_lengths,
                token_to_req,
                out,
                key,
                value,
                key_cache,
                value_cache,
                slots,
                source_row_map_arg,
                block_indices.stride(0),
                block_indices.stride(1),
                sequence_lengths.stride(0),
                out.stride(0),
                out.stride(1),
                key.stride(0),
                key.stride(1),
                value.stride(0),
                value.stride(1),
                key_cache.stride(0),
                key_cache.stride(1),
                key_cache.stride(3),
                value_cache.stride(0),
                value_cache.stride(1),
                value_cache.stride(3),
                block_indices.shape[0],
                num_updates,
                sequence_lengths.shape[0],
                key_cache.shape[0],
                min(key.shape[0], value.shape[0]),
                PAGE_SIZE=key_cache.shape[1],
                BLOCK_TOPK=block_topk,
                COMPRESS_RATIO=compress_ratio,
                KV_WIDTH=kv_width,
                ROWS_PER_BLOCK=_QSA_PACK_2D_ROWS_PER_BLOCK,
                USE_SOURCE_ROW_MAP=source_row_map is not None,
            )
            return out
        grid = (min(launch_rows, _get_max_aiv_blocks()),) if launch_rows >= 32 else (launch_rows,)
        _pack_qsa_group_indices_and_store_kv_kernel[grid](
            block_indices,
            query_positions,
            sequence_lengths,
            token_to_req,
            out,
            key,
            value,
            key_cache,
            value_cache,
            slots,
            source_row_map_arg,
            block_indices.stride(0),
            block_indices.stride(1),
            sequence_lengths.stride(0),
            out.stride(0),
            out.stride(1),
            key.stride(0),
            key.stride(1),
            value.stride(0),
            value.stride(1),
            key_cache.stride(0),
            key_cache.stride(1),
            key_cache.stride(3),
            value_cache.stride(0),
            value_cache.stride(1),
            value_cache.stride(3),
            block_indices.shape[0],
            num_updates,
            sequence_lengths.shape[0],
            key_cache.shape[0],
            min(key.shape[0], value.shape[0]),
            PAGE_SIZE=key_cache.shape[1],
            BLOCK_TOPK=block_topk,
            COMPRESS_RATIO=compress_ratio,
            OUTPUT_WIDTH=output_width,
            KV_WIDTH=key.shape[1],
            BLOCK_SIZE=block_size,
            USE_SOURCE_ROW_MAP=source_row_map is not None,
            num_warps=4,
        )
        return out
    rows = block_indices.shape[0]
    if (
        rows >= 32
        and block_topk <= 512
        and block_topk == triton.next_power_of_2(block_topk)
        and compress_ratio <= 16
        and compress_ratio == triton.next_power_of_2(compress_ratio)
    ):
        grid = (min(triton.cdiv(rows, _QSA_PACK_2D_ROWS_PER_BLOCK), _get_max_aiv_blocks()),)
        _pack_qsa_group_indices_2d_kernel[grid](
            block_indices,
            query_positions,
            sequence_lengths,
            token_to_req,
            out,
            block_indices.stride(0),
            block_indices.stride(1),
            sequence_lengths.stride(0),
            out.stride(0),
            out.stride(1),
            rows,
            sequence_lengths.shape[0],
            BLOCK_TOPK=block_topk,
            COMPRESS_RATIO=compress_ratio,
            ROWS_PER_BLOCK=_QSA_PACK_2D_ROWS_PER_BLOCK,
        )
        return out
    _pack_qsa_group_indices_kernel[(rows,)](
        block_indices,
        query_positions,
        sequence_lengths,
        token_to_req,
        out,
        block_indices.stride(0),
        block_indices.stride(1),
        sequence_lengths.stride(0),
        out.stride(0),
        out.stride(1),
        rows,
        sequence_lengths.shape[0],
        BLOCK_TOPK=block_topk,
        COMPRESS_RATIO=compress_ratio,
        OUTPUT_WIDTH=output_width,
        num_warps=1,
    )
    return out


def _prepare_qsa_store_source_row_map(
    source_row_map: torch.Tensor | None,
    *,
    logical_rows: int,
    source_rows: int,
    device: torch.device,
) -> tuple[torch.Tensor | None, int]:
    """Validate an optional logical-row to source-row cache-store map."""
    if source_row_map is None:
        return None, min(logical_rows, source_rows)
    if source_row_map.ndim != 1 or source_row_map.shape[0] != logical_rows:
        raise ValueError("QSA source row map must be one-dimensional and match the logical row count")
    if source_row_map.dtype != torch.int64:
        raise ValueError("QSA source row map must use int64 indices")
    if source_row_map.device != device:
        raise ValueError("QSA source row map must be on the same device as the source rows")
    if not source_row_map.is_contiguous():
        raise ValueError("QSA source row map must be contiguous")
    if logical_rows and not source_rows:
        raise ValueError("QSA source rows must be nonempty when a source row map is provided")
    return source_row_map, logical_rows


def qsa_store_cache_rows(
    cache: torch.Tensor,
    slot_mapping: torch.Tensor,
    rows: torch.Tensor,
    source_row_map: torch.Tensor | None = None,
    *,
    is_hnd: bool = False,
) -> None:
    """Store NHD/HND cache rows, optionally remapping logical to source rows."""
    if cache.device.type != "npu" or not HAS_TRITON:
        raise RuntimeError("QSA NPU cache stores require Triton")
    if cache.ndim != 4:
        raise ValueError("QSA cache must be 4-D [pages, page_size, heads, width] or [pages, heads, page_size, width]")
    if not all(cache.shape):
        raise ValueError("QSA cache dimensions must be nonzero")
    if is_hnd:
        num_blocks, num_heads, page_size, width = cache.shape
        stride_cache_head = cache.stride(1)
        stride_cache_token = cache.stride(2)
    else:
        num_blocks, page_size, num_heads, width = cache.shape
        stride_cache_token = cache.stride(1)
        stride_cache_head = cache.stride(2)
    if rows.ndim == 2:
        rows = rows.unsqueeze(1)
    if rows.ndim != 3 or rows.shape[1:] != (num_heads, width):
        raise ValueError("QSA cache rows have an incompatible shape")

    slot_mapping = slot_mapping.reshape(-1)
    if slot_mapping.stride(0) != 1:
        raise ValueError("QSA cache stores require contiguous flattened slot mappings")
    source_row_map, num_updates = _prepare_qsa_store_source_row_map(
        source_row_map,
        logical_rows=slot_mapping.shape[0],
        source_rows=rows.shape[0],
        device=rows.device,
    )
    slot_mapping = slot_mapping[:num_updates]
    if not num_updates:
        return
    source_row_map_arg = slot_mapping if source_row_map is None else source_row_map
    _store_qsa_rows_kernel[(num_updates,)](
        cache,
        slot_mapping,
        rows,
        source_row_map_arg,
        cache.stride(0),
        stride_cache_head,
        stride_cache_token,
        cache.stride(3),
        rows.stride(0),
        rows.stride(1),
        rows.stride(2),
        num_updates,
        rows.shape[0],
        num_blocks,
        PAGE_SIZE=page_size,
        NUM_HEADS=num_heads,
        WIDTH=width,
        BLOCK_D=triton.next_power_of_2(width),
        USE_SOURCE_ROW_MAP=source_row_map is not None,
        num_warps=4,
    )


def can_fuse_qsa_compress_norm_store(
    raw_keys: torch.Tensor,
    norm_weight: torch.Tensor,
    compressed_cache: torch.Tensor,
) -> bool:
    """Check the tensor contract shared by fusion dispatch and the wrapper.

    The caller selects compatible RoPE semantics; the wrapper checks its rotary
    table and compression metadata. Any positive ratio fitting the state ring
    uses the same parameterized pooling loop in both kernel modes.
    """
    if raw_keys.dtype != torch.bfloat16:
        return False
    is_bf16_cache = compressed_cache.dtype == raw_keys.dtype and compressed_cache.shape[2:] == (
        1,
        _FUSED_INDEX_HEAD_DIM,
    )
    is_c8_cache = compressed_cache.dtype == torch.int8 and compressed_cache.shape[2:] == (
        1,
        _FUSED_INDEX_HEAD_DIM + INT8_C8_SCALE_BYTES,
    )
    return (
        raw_keys.ndim == 3
        and raw_keys.shape[1:] == (1, _FUSED_INDEX_HEAD_DIM)
        and norm_weight.shape == (_FUSED_INDEX_HEAD_DIM,)
        and norm_weight.is_contiguous()
        and norm_weight.dtype == raw_keys.dtype
        and norm_weight.device == raw_keys.device
        and compressed_cache.ndim == 4
        and all(compressed_cache.shape)
        and (is_bf16_cache or is_c8_cache)
        and compressed_cache.device == raw_keys.device
    )


def _prepare_qsa_compression_source_row_map(
    source_row_map: torch.Tensor | None,
    *,
    logical_rows: int,
    source_rows: int,
    device: torch.device,
) -> torch.Tensor | None:
    """Validate an optional logical-row to raw-input-row compression map."""
    if source_row_map is None:
        if source_rows != logical_rows:
            raise ValueError("QSA raw inputs must match logical rows without a source row map")
        return None
    if source_row_map.ndim != 1 or source_row_map.shape[0] != logical_rows:
        raise ValueError("QSA source row map must be one-dimensional and match the logical row count")
    if source_row_map.dtype != torch.int64:
        raise ValueError("QSA source row map must use int64 indices")
    if source_row_map.device != device:
        raise ValueError("QSA source row map must be on the same device as the raw inputs")
    if not source_row_map.is_contiguous():
        raise ValueError("QSA source row map must be contiguous")
    if logical_rows and not source_rows:
        raise ValueError("QSA raw inputs must be nonempty when a source row map is provided")
    return source_row_map


def qsa_compress_groups_with_ratio(
    raw_keys: torch.Tensor,
    raw_positions: torch.Tensor,
    compressor_state_cache: torch.Tensor,
    compressor_state_block_table: torch.Tensor,
    token_to_req: torch.Tensor,
    query_start_loc: torch.Tensor,
    logical_positions: torch.Tensor,
    compressed_slots: torch.Tensor,
    compress_ratio: int,
    rope_cache: torch.Tensor | None = None,
    *,
    source_row_map: torch.Tensor | None = None,
    norm_weight: torch.Tensor | None = None,
    rotary_cache: torch.Tensor | None = None,
    compressed_cache: torch.Tensor | None = None,
    norm_eps: float = 1e-6,
) -> tuple[torch.Tensor, torch.Tensor] | None:
    """Pool groups, optionally normalizing and storing directly into the cache.

    The fused ABI is BF16, head_dim=128, rotary_dim=64 and
    interleaved MRoPE sections [11, 11, 10]. Raw rings remain read-only in
    this launch: their updates must follow completion of all group readers.
    Both modes support positive compression ratios up to the state-ring size.
    """
    if raw_keys.device.type != "npu" or not HAS_TRITON:
        raise RuntimeError("QSA NPU compression requires Triton")
    rows = token_to_req.numel()
    if compress_ratio <= 0:
        raise ValueError("QSA compression ratio must be positive")
    if raw_keys.ndim != 3 or raw_keys.shape[1] != 1:
        raise ValueError("QSA raw keys must be [rows, 1, head_size]")
    source_rows = raw_keys.shape[0]
    source_row_map = _prepare_qsa_compression_source_row_map(
        source_row_map,
        logical_rows=rows,
        source_rows=source_rows,
        device=raw_keys.device,
    )
    position_rows = source_rows if source_row_map is not None and rope_cache is not None else rows
    if raw_positions.shape != (position_rows, 1, 3) or raw_positions.dtype not in (torch.int32, torch.int64):
        raise ValueError("QSA raw positions must be [rows, 1, 3] int32/int64")
    if logical_positions.shape != (rows,) or compressed_slots.shape != (rows,):
        raise ValueError("QSA compression metadata must match token rows")
    if compressor_state_cache.ndim != 4 or compressor_state_cache.shape[2] != 1:
        raise ValueError("QSA compressor-state cache has an invalid shape")
    if (
        compressor_state_cache.shape[1] < compress_ratio
        or compressor_state_cache.shape[3] != raw_keys.shape[2]
        or compressor_state_cache.dtype != raw_keys.dtype
    ):
        raise ValueError("QSA compressor-state cache does not match the compression layout")
    if compressor_state_block_table.ndim != 2 or compressor_state_block_table.shape[1] < 1:
        raise ValueError("QSA compressor-state block table must contain one block per request")
    if query_start_loc.ndim != 1 or query_start_loc.shape[0] < 2:
        raise ValueError("QSA query starts must contain a terminal offset")
    num_requests = query_start_loc.shape[0] - 1
    if compressor_state_block_table.shape[0] < num_requests:
        raise ValueError("QSA compressor-state block table has too few request rows")
    if rope_cache is not None and (
        rope_cache.ndim != 4
        or rope_cache.shape[:3] != compressor_state_cache.shape[:3]
        or rope_cache.shape[3] != 3
        or rope_cache.dtype != torch.int64
    ):
        raise ValueError("QSA packed position view has an invalid shape or dtype")
    if rows and (not all(compressor_state_cache.shape) or not all(compressor_state_block_table.shape)):
        raise ValueError("QSA compressor-state cache and block table must be nonempty")
    fuse_norm_store = compressed_cache is not None
    if compressed_cache is not None:
        if norm_weight is None or rotary_cache is None:
            raise ValueError("QSA fused compression requires norm weight and rotary cache")
        if not can_fuse_qsa_compress_norm_store(raw_keys, norm_weight, compressed_cache):
            raise ValueError(
                "QSA fused compression requires BF16 width 128, a contiguous matching norm weight "
                "and a nonempty matching compressed-key cache"
            )
        if (
            rotary_cache.ndim != 2
            or rotary_cache.shape[0] == 0
            or rotary_cache.shape[1] != _FUSED_ROPE_DIM
            or rotary_cache.stride(1) != 1
        ):
            raise ValueError("QSA fused compression requires a rotary cache with width 64")
        if rotary_cache.dtype != raw_keys.dtype or rotary_cache.device != raw_keys.device:
            raise ValueError("QSA fused compression rotary cache must share the raw-key BF16 dtype and device")
        # Unused pointers/strides in the fused specialization; allocate no intermediates.
        pooled, first_positions = raw_keys, raw_positions[:, 0]
    else:
        if norm_weight is not None or rotary_cache is not None:
            raise ValueError("QSA norm inputs require a compressed-key output cache")
        pooled = torch.empty((rows, 1, raw_keys.shape[2]), dtype=raw_keys.dtype, device=raw_keys.device)
        first_positions = torch.empty((rows, 3), dtype=torch.int64, device=raw_keys.device)
    if not rows:
        return None if fuse_norm_store else (pooled, first_positions)
    if rope_cache is None:
        rope_cache = compressor_state_cache
        load_rope_positions = False
    else:
        load_rope_positions = True
    fuse_c8_store = compressed_cache is not None and compressed_cache.dtype == torch.int8
    if fuse_c8_store:
        compressed_codes, compressed_scales = qsa_int8_c8_indexer_cache_views(compressed_cache)
    else:
        compressed_codes, compressed_scales = compressed_cache, None
    source_row_map_arg = token_to_req if source_row_map is None else source_row_map
    if (
        fuse_norm_store
        and not fuse_c8_store
        and source_row_map is None
        and rows >= _QSA_COMPRESS_PERSISTENT_MIN_ROWS
        and raw_keys.shape[2] == _FUSED_INDEX_HEAD_DIM
        and compress_ratio <= 16
        and compress_ratio == triton.next_power_of_2(compress_ratio)
    ):
        assert norm_weight is not None and rotary_cache is not None and compressed_codes is not None
        _compress_qsa_groups_fused_persistent_kernel[(min(rows, _get_max_aiv_blocks()),)](
            raw_keys,
            raw_positions,
            compressor_state_cache,
            rope_cache,
            compressor_state_block_table,
            token_to_req.contiguous(),
            query_start_loc.contiguous(),
            logical_positions.contiguous(),
            compressed_slots,
            raw_keys.stride(0),
            raw_keys.stride(2),
            raw_positions.stride(0),
            raw_positions.stride(2),
            compressor_state_cache.stride(0),
            compressor_state_cache.stride(1),
            compressor_state_cache.stride(3),
            rope_cache.stride(0),
            rope_cache.stride(1),
            rope_cache.stride(3),
            compressor_state_block_table.stride(0),
            compressed_slots.stride(0),
            rows,
            compressor_state_cache.shape[0],
            num_requests,
            COMPRESSOR_STATE_SIZE=compressor_state_cache.shape[1],
            COMPRESS_RATIO=compress_ratio,
            HEAD_DIM=_FUSED_INDEX_HEAD_DIM,
            LOAD_ROPE_POSITIONS=load_rope_positions,
            norm_weight_ptr=norm_weight,
            rotary_cache_ptr=rotary_cache,
            compressed_cache_ptr=compressed_codes,
            ROTARY_CACHE_ROWS=rotary_cache.shape[0],
            ROTARY_CACHE_STRIDE=rotary_cache.stride(0),
            COMPRESSED_STRIDE_BLOCK=compressed_codes.stride(0),
            COMPRESSED_STRIDE_TOKEN=compressed_codes.stride(1),
            COMPRESSED_STRIDE_DIM=compressed_codes.stride(3),
            COMPRESSED_PAGE_SIZE=compressed_codes.shape[1],
            COMPRESSED_NUM_SLOTS=compressed_codes.shape[0] * compressed_codes.shape[1],
            NORM_EPS=norm_eps,
            ROTARY_DIM=_FUSED_ROPE_DIM,
            MROPE_SECTION_H=_FUSED_MROPE_SECTIONS[1],
            MROPE_SECTION_W=_FUSED_MROPE_SECTIONS[2],
        )
        return None
    # Reuse the pooling path's fixed 4-warp launch for the fused row program;
    # this change does not introduce or claim a new hardware-tuned setting.
    _compress_qsa_groups_kernel[(rows,)](
        raw_keys,
        raw_positions,
        compressor_state_cache,
        rope_cache,
        compressor_state_block_table,
        token_to_req.contiguous(),
        query_start_loc.contiguous(),
        logical_positions.contiguous(),
        compressed_slots,
        source_row_map_arg,
        pooled,
        first_positions,
        raw_keys.stride(0),
        raw_keys.stride(2),
        raw_positions.stride(0),
        raw_positions.stride(2),
        compressor_state_cache.stride(0),
        compressor_state_cache.stride(1),
        compressor_state_cache.stride(3),
        rope_cache.stride(0),
        rope_cache.stride(1),
        rope_cache.stride(3),
        compressor_state_block_table.stride(0),
        compressed_slots.stride(0),
        pooled.stride(0),
        pooled.stride(2),
        first_positions.stride(0),
        first_positions.stride(1),
        rows,
        source_rows,
        compressor_state_cache.shape[0],
        num_requests,
        COMPRESSOR_STATE_SIZE=compressor_state_cache.shape[1],
        COMPRESS_RATIO=compress_ratio,
        HEAD_DIM=raw_keys.shape[2],
        LOAD_ROPE_POSITIONS=load_rope_positions,
        USE_SOURCE_ROW_MAP=source_row_map is not None,
        BLOCK_D=triton.next_power_of_2(raw_keys.shape[2]),
        norm_weight_ptr=norm_weight,
        rotary_cache_ptr=rotary_cache,
        compressed_cache_ptr=compressed_codes,
        compressed_scales_ptr=compressed_scales,
        ROTARY_CACHE_ROWS=rotary_cache.shape[0] if rotary_cache is not None else 0,
        ROTARY_CACHE_STRIDE=rotary_cache.stride(0) if rotary_cache is not None else 0,
        COMPRESSED_STRIDE_BLOCK=compressed_codes.stride(0) if compressed_codes is not None else 0,
        COMPRESSED_STRIDE_TOKEN=compressed_codes.stride(1) if compressed_codes is not None else 0,
        COMPRESSED_STRIDE_DIM=compressed_codes.stride(3) if compressed_codes is not None else 0,
        COMPRESSED_SCALE_STRIDE_BLOCK=compressed_scales.stride(0) if compressed_scales is not None else 0,
        COMPRESSED_SCALE_STRIDE_TOKEN=compressed_scales.stride(1) if compressed_scales is not None else 0,
        COMPRESSED_PAGE_SIZE=compressed_codes.shape[1] if compressed_codes is not None else 1,
        COMPRESSED_NUM_SLOTS=compressed_codes.shape[0] * compressed_codes.shape[1]
        if compressed_codes is not None
        else 0,
        NORM_EPS=norm_eps,
        FUSE_NORM_STORE=fuse_norm_store,
        FUSE_C8_STORE=fuse_c8_store,
        C8_QMAX=float(INT8_C8_QUANT_MAX),
        C8_SMIN=INT8_C8_SCALE_MIN,
        ROTARY_DIM=_FUSED_ROPE_DIM,
        MROPE_SECTION_H=_FUSED_MROPE_SECTIONS[1],
        MROPE_SECTION_W=_FUSED_MROPE_SECTIONS[2],
        num_warps=4,
    )
    return None if fuse_norm_store else (pooled, first_positions)


@triton.jit(do_not_specialize=("rows", "num_store_rows", "num_requests", "num_blocks", "source_rows"))
def _pack_qsa_group_indices_and_store_kv_2d_kernel(
    block_indices_ptr,
    query_positions_ptr,
    sequence_lengths_ptr,
    token_to_req_ptr,
    output_ptr,
    key_ptr,
    value_ptr,
    key_cache_ptr,
    value_cache_ptr,
    slots_ptr,
    source_row_map_ptr,
    stride_blocks_row,
    stride_blocks_column,
    stride_sequence_lengths,
    stride_output_row,
    stride_output_column,
    stride_key_row,
    stride_key_dim,
    stride_value_row,
    stride_value_dim,
    stride_key_cache_block,
    stride_key_cache_token,
    stride_key_cache_dim,
    stride_value_cache_block,
    stride_value_cache_token,
    stride_value_cache_dim,
    rows,
    num_store_rows,
    num_requests,
    num_blocks,
    source_rows,
    PAGE_SIZE: tl.constexpr,
    BLOCK_TOPK: tl.constexpr,
    COMPRESS_RATIO: tl.constexpr,
    KV_WIDTH: tl.constexpr,
    ROWS_PER_BLOCK: tl.constexpr,
    USE_SOURCE_ROW_MAP: tl.constexpr,
) -> None:
    """2D-tiled persistent group index packing fused with KV cache scatter-store."""
    pid = tl.program_id(0).to(tl.int64)
    stride = tl.num_programs(0).to(tl.int64)
    total_rows = tl.maximum(rows, num_store_rows)
    num_row_blocks = tl.cdiv(total_rows, ROWS_PER_BLOCK)
    cols = tl.arange(0, BLOCK_TOPK)
    tail_cols = tl.arange(0, COMPRESS_RATIO)
    tail_valid_col = tail_cols < (COMPRESS_RATIO - 1)
    kv_cols = tl.arange(0, KV_WIDTH)
    cache_capacity = num_blocks * PAGE_SIZE

    rb = pid
    while rb < num_row_blocks:
        base_row = rb * ROWS_PER_BLOCK
        r_offs = base_row + tl.arange(0, ROWS_PER_BLOCK)

        if base_row < rows:
            r_mask = r_offs < rows
            q_pos = tl.load(query_positions_ptr + r_offs, mask=r_mask, other=0)
            req = tl.load(token_to_req_ptr + r_offs, mask=r_mask, other=-1)
            safe_req = tl.minimum(tl.maximum(req, 0), num_requests - 1)
            seq_len = tl.load(
                sequence_lengths_ptr + safe_req * stride_sequence_lengths,
                mask=r_mask & (req >= 0) & (req < num_requests),
                other=0,
            )
            comp_groups = tl.minimum(
                tl.minimum((q_pos + 1) // COMPRESS_RATIO, seq_len // COMPRESS_RATIO),
                BLOCK_TOPK,
            )
            comp_groups = tl.maximum(comp_groups, 0).to(tl.int32)

            in_ptrs = block_indices_ptr + r_offs[:, None] * stride_blocks_row + cols[None, :] * stride_blocks_column
            g_mask = r_mask[:, None] & (cols[None, :] < comp_groups[:, None])
            groups = tl.load(in_ptrs, mask=g_mask, other=-1)
            out_ptrs = output_ptr + r_offs[:, None] * stride_output_row + cols[None, :] * stride_output_column
            tl.store(out_ptrs, groups, mask=r_mask[:, None])

            tail_start = ((q_pos + 1) // COMPRESS_RATIO) * COMPRESS_RATIO
            tail_count = tl.minimum((q_pos + 1) - tail_start, COMPRESS_RATIO - 1)
            valid_tail_count = tl.maximum(tl.minimum(tail_count, seq_len - tail_start), 0).to(tl.int32)
            tails = tail_start.to(tl.int32)[:, None] + tail_cols[None, :]
            t_valid = tail_valid_col[None, :] & (tail_cols[None, :] < valid_tail_count[:, None])
            packed_tail = tl.where(t_valid, tails, -1)
            tail_out_ptrs = (
                output_ptr
                + r_offs[:, None] * stride_output_row
                + (BLOCK_TOPK + tail_cols[None, :]) * stride_output_column
            )
            tl.store(tail_out_ptrs, packed_tail, mask=r_mask[:, None] & tail_valid_col[None, :])

        if base_row < num_store_rows:
            # Use 1D contiguous row DMA for scattered cache slots so Triton-Ascend
            # lowers each row to a vector copy instead of element-wise scalar scatter.
            for r_i in tl.static_range(ROWS_PER_BLOCK):
                cur_row = base_row + r_i
                if cur_row < num_store_rows:
                    slot = tl.load(slots_ptr + cur_row)
                    src_row = cur_row
                    if USE_SOURCE_ROW_MAP:
                        src_row = tl.load(source_row_map_ptr + cur_row)
                    if (slot >= 0) & (slot < cache_capacity) & (src_row >= 0) & (src_row < source_rows):
                        safe_src = src_row.to(tl.int64)
                        safe_slot = slot.to(tl.int64)
                        blk = safe_slot // PAGE_SIZE
                        tok = safe_slot % PAGE_SIZE
                        key_vals = tl.load(key_ptr + safe_src * stride_key_row + kv_cols * stride_key_dim)
                        val_vals = tl.load(value_ptr + safe_src * stride_value_row + kv_cols * stride_value_dim)
                        tl.store(
                            key_cache_ptr
                            + blk * stride_key_cache_block
                            + tok * stride_key_cache_token
                            + kv_cols * stride_key_cache_dim,
                            key_vals,
                        )
                        tl.store(
                            value_cache_ptr
                            + blk * stride_value_cache_block
                            + tok * stride_value_cache_token
                            + kv_cols * stride_value_cache_dim,
                            val_vals,
                        )
        rb += stride


@triton.jit(do_not_specialize=("rows", "num_store_rows", "num_requests", "num_blocks", "source_rows"))
def _pack_qsa_group_indices_and_store_kv_kernel(
    block_indices_ptr,
    query_positions_ptr,
    sequence_lengths_ptr,
    token_to_req_ptr,
    output_ptr,
    key_ptr,
    value_ptr,
    key_cache_ptr,
    value_cache_ptr,
    slots_ptr,
    source_row_map_ptr,
    stride_blocks_row,
    stride_blocks_column,
    stride_sequence_lengths,
    stride_output_row,
    stride_output_column,
    stride_key_row,
    stride_key_dim,
    stride_value_row,
    stride_value_dim,
    stride_key_cache_block,
    stride_key_cache_token,
    stride_key_cache_dim,
    stride_value_cache_block,
    stride_value_cache_token,
    stride_value_cache_dim,
    rows,
    num_store_rows,
    num_requests,
    num_blocks,
    source_rows,
    PAGE_SIZE: tl.constexpr,
    BLOCK_TOPK: tl.constexpr,
    COMPRESS_RATIO: tl.constexpr,
    OUTPUT_WIDTH: tl.constexpr,
    KV_WIDTH: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
    USE_SOURCE_ROW_MAP: tl.constexpr,
) -> None:
    pid = tl.program_id(0).to(tl.int64)
    stride = tl.num_programs(0).to(tl.int64)
    total_rows = tl.maximum(rows, num_store_rows).to(tl.int64)
    columns = tl.arange(0, BLOCK_SIZE)
    is_group = columns < BLOCK_TOPK
    safe_group_column = tl.minimum(columns, BLOCK_TOPK - 1)
    tail_offset = columns - BLOCK_TOPK
    out_col_mask = columns < OUTPUT_WIDTH
    kv_col_mask = columns < KV_WIDTH
    cache_capacity = num_blocks * PAGE_SIZE

    row = pid
    while row < total_rows:
        # A fused launch spans both worklists. Mask selection rows independently of cache writes.
        selection_row = row < rows
        if selection_row:
            query_position = tl.load(query_positions_ptr + row)
            request = tl.load(token_to_req_ptr + row)
            safe_request = tl.minimum(tl.maximum(request, 0), num_requests - 1)
            sequence_length = tl.load(
                sequence_lengths_ptr + safe_request * stride_sequence_lengths,
                mask=(request >= 0) & (request < num_requests),
                other=0,
            )
            complete_groups = tl.minimum(
                tl.minimum(
                    (query_position + 1) // COMPRESS_RATIO,
                    sequence_length // COMPRESS_RATIO,
                ),
                BLOCK_TOPK,
            )
            complete_groups = tl.maximum(complete_groups, 0).to(tl.int32)
            group = tl.load(
                block_indices_ptr + row * stride_blocks_row + safe_group_column * stride_blocks_column,
                mask=out_col_mask & is_group & (columns < complete_groups),
                other=-1,
            )
            tail_start = ((query_position + 1) // COMPRESS_RATIO) * COMPRESS_RATIO
            tail_count = tl.minimum((query_position + 1) - tail_start, COMPRESS_RATIO - 1)
            valid_tail_count = tl.maximum(tl.minimum(tail_count, sequence_length - tail_start), 0).to(tl.int32)
            tail = tail_start.to(tl.int32) + tail_offset
            valid_tail = (~is_group) & (tail_offset >= 0) & (tail_offset < valid_tail_count)
            packed = tl.where(is_group, group, tl.where(valid_tail, tail, -1))
            tl.store(
                output_ptr + row * stride_output_row + columns * stride_output_column,
                packed,
                mask=out_col_mask,
            )

        store_row = row < num_store_rows
        if store_row:
            slot = tl.load(slots_ptr + row)
            source_row = row
            if USE_SOURCE_ROW_MAP:
                source_row = tl.load(source_row_map_ptr + row)
            source_valid = (source_row >= 0) & (source_row < source_rows)
            valid_slot = (slot >= 0) & (slot < cache_capacity)
            if valid_slot & source_valid:
                safe_source_row = source_row.to(tl.int64)
                safe_slot = slot.to(tl.int64)
                block = safe_slot // PAGE_SIZE
                token = safe_slot % PAGE_SIZE
                key_values = tl.load(
                    key_ptr + safe_source_row * stride_key_row + columns * stride_key_dim,
                    mask=kv_col_mask,
                    other=0,
                )
                value_values = tl.load(
                    value_ptr + safe_source_row * stride_value_row + columns * stride_value_dim,
                    mask=kv_col_mask,
                    other=0,
                )
                tl.store(
                    key_cache_ptr
                    + block * stride_key_cache_block
                    + token * stride_key_cache_token
                    + columns * stride_key_cache_dim,
                    key_values,
                    mask=kv_col_mask,
                )
                tl.store(
                    value_cache_ptr
                    + block * stride_value_cache_block
                    + token * stride_value_cache_token
                    + columns * stride_value_cache_dim,
                    value_values,
                    mask=kv_col_mask,
                )
        row += stride


@triton.jit
def _compress_qsa_groups_norm_mrope_store_kernel(
    raw_keys_ptr,
    raw_positions_ptr,
    compressor_state_cache_ptr,
    rope_cache_ptr,
    compressor_state_table_ptr,
    token_to_req_ptr,
    query_start_loc_ptr,
    logical_positions_ptr,
    compressed_slots_ptr,
    source_row_map_ptr,
    stride_raw_row,
    stride_raw_dim,
    stride_raw_positions_row,
    stride_raw_positions_dim,
    stride_compressor_state_block,
    stride_compressor_state_token,
    stride_compressor_state_dim,
    stride_rope_block,
    stride_rope_token,
    stride_rope_dim,
    stride_compressor_state_table_req,
    num_rows,
    num_source_rows,
    num_compressor_state_blocks,
    num_requests,
    COMPRESSOR_STATE_SIZE: tl.constexpr,
    COMPRESS_RATIO: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_D: tl.constexpr,
    LOAD_ROPE_POSITIONS: tl.constexpr,
    USE_SOURCE_ROW_MAP: tl.constexpr,
    norm_weight_ptr,
    rotary_cache_ptr,
    compressed_cache_ptr,
    rotary_cache_rows: tl.constexpr,
    rotary_cache_stride: tl.constexpr,
    compressed_stride_block: tl.constexpr,
    compressed_stride_token: tl.constexpr,
    compressed_stride_dim: tl.constexpr,
    compressed_page_size: tl.constexpr,
    compressed_num_slots: tl.constexpr,
    norm_eps: tl.constexpr,
    rotary_dim: tl.constexpr,
    mrope_section_h: tl.constexpr,
    mrope_section_w: tl.constexpr,
) -> None:
    rows = tl.program_id(0) * BLOCK_M + tl.arange(0, BLOCK_M)
    dims = tl.arange(0, BLOCK_D)
    row_mask = rows < num_rows
    request = tl.load(token_to_req_ptr + rows, mask=row_mask, other=-1)
    end_position = tl.load(logical_positions_ptr + rows, mask=row_mask, other=-1)
    compressed_slot = tl.load(compressed_slots_ptr + rows, mask=row_mask, other=-1)
    valid_request = (request >= 0) & (request < num_requests)
    safe_request = tl.minimum(tl.maximum(request, 0), num_requests - 1)
    query_row_start = tl.load(
        query_start_loc_ptr + safe_request,
        mask=row_mask & valid_request,
        other=0,
    )
    query_row_end = tl.load(
        query_start_loc_ptr + safe_request + 1,
        mask=row_mask & valid_request,
        other=0,
    )
    chunk_start_position = end_position - (rows - query_row_start)
    compressor_state_block = tl.load(
        compressor_state_table_ptr + safe_request * stride_compressor_state_table_req,
        mask=row_mask & valid_request,
        other=-1,
    )
    valid_compressor_state_block = (compressor_state_block >= 0) & (
        compressor_state_block < num_compressor_state_blocks
    )
    safe_compressor_state_block = tl.minimum(
        tl.maximum(compressor_state_block, 0),
        num_compressor_state_blocks - 1,
    )
    valid_row = (
        row_mask
        & valid_request
        & (rows >= query_row_start)
        & (rows < query_row_end)
        & (end_position >= COMPRESS_RATIO - 1)
        & (compressed_slot >= 0)
        & (compressed_slot < compressed_num_slots)
    )
    half_rope: tl.constexpr = rotary_dim // 2
    partner_dims = tl.where(
        dims < half_rope,
        dims + half_rope,
        tl.where(dims < rotary_dim, dims - half_rope, dims),
    )
    accumulator = tl.zeros((BLOCK_M, BLOCK_D), dtype=tl.float32)
    partner_accumulator = tl.zeros((BLOCK_M, BLOCK_D), dtype=tl.float32)

    for group_offset in tl.range(0, COMPRESS_RATIO):
        position = end_position - (COMPRESS_RATIO - 1 - group_offset)
        safe_position = tl.maximum(position, 0)
        use_raw = position >= chunk_start_position
        raw_row = query_row_start + position - chunk_start_position
        raw_row_valid = (raw_row >= query_row_start) & (raw_row < query_row_end) & (raw_row < num_rows)
        source_row = raw_row
        if USE_SOURCE_ROW_MAP:
            safe_map_row = tl.minimum(
                tl.maximum(raw_row, 0),
                num_rows - 1,
            ).to(tl.int64)
            source_row = tl.load(
                source_row_map_ptr + safe_map_row,
                mask=valid_row & use_raw & raw_row_valid,
                other=0,
            )
        source_valid = (source_row >= 0) & (source_row < num_source_rows)
        safe_source_row = tl.minimum(
            tl.maximum(source_row, 0),
            num_source_rows - 1,
        ).to(tl.int64)
        raw_values = tl.load(
            raw_keys_ptr + safe_source_row[:, None] * stride_raw_row + dims[None, :] * stride_raw_dim,
            mask=(valid_row & use_raw & raw_row_valid & source_valid)[:, None] & (dims < HEAD_DIM)[None, :],
            other=0.0,
        ).to(tl.float32)
        compressor_state_values = tl.load(
            compressor_state_cache_ptr
            + safe_compressor_state_block.to(tl.int64)[:, None] * stride_compressor_state_block
            + (safe_position % COMPRESSOR_STATE_SIZE)[:, None] * stride_compressor_state_token
            + dims[None, :] * stride_compressor_state_dim,
            mask=(valid_row & ~use_raw & valid_compressor_state_block)[:, None] & (dims < HEAD_DIM)[None, :],
            other=0.0,
        ).to(tl.float32)
        accumulator += tl.where(use_raw[:, None], raw_values, compressor_state_values)
        partner_raw_values = tl.load(
            raw_keys_ptr + safe_source_row[:, None] * stride_raw_row + partner_dims[None, :] * stride_raw_dim,
            mask=(valid_row & use_raw & raw_row_valid & source_valid)[:, None] & (partner_dims < HEAD_DIM)[None, :],
            other=0.0,
        ).to(tl.float32)
        partner_state_values = tl.load(
            compressor_state_cache_ptr
            + safe_compressor_state_block.to(tl.int64)[:, None] * stride_compressor_state_block
            + (safe_position % COMPRESSOR_STATE_SIZE)[:, None] * stride_compressor_state_token
            + partner_dims[None, :] * stride_compressor_state_dim,
            mask=(valid_row & ~use_raw & valid_compressor_state_block)[:, None] & (partner_dims < HEAD_DIM)[None, :],
            other=0.0,
        ).to(tl.float32)
        partner_accumulator += tl.where(
            use_raw[:, None],
            partner_raw_values,
            partner_state_values,
        )

    first_position = end_position - COMPRESS_RATIO + 1
    safe_first_position = tl.maximum(first_position, 0)
    if LOAD_ROPE_POSITIONS:
        first_from_raw = first_position >= chunk_start_position
        raw_first_row = query_row_start + first_position - chunk_start_position
        raw_first_row_valid = (
            (raw_first_row >= query_row_start) & (raw_first_row < query_row_end) & (raw_first_row < num_rows)
        )
        first_source_row = raw_first_row
        if USE_SOURCE_ROW_MAP:
            safe_first_map_row = tl.minimum(
                tl.maximum(raw_first_row, 0),
                num_rows - 1,
            ).to(tl.int64)
            first_source_row = tl.load(
                source_row_map_ptr + safe_first_map_row,
                mask=valid_row & first_from_raw & raw_first_row_valid,
                other=0,
            )
        first_source_valid = (first_source_row >= 0) & (first_source_row < num_source_rows)
        safe_first_source_row = tl.minimum(
            tl.maximum(first_source_row, 0),
            num_source_rows - 1,
        ).to(tl.int64)

    # Keep the original materialization boundaries: pooling, normalization,
    # both rotary products and the final add/sub all round to BF16.
    pooled = (accumulator / COMPRESS_RATIO).to(tl.bfloat16).to(tl.float32)
    weight = (
        tl.load(
            norm_weight_ptr + dims,
            mask=dims < HEAD_DIM,
            other=0,
        ).to(tl.float32)
        + 1.0
    )
    variance = tl.sum(pooled * pooled, axis=1) / HEAD_DIM
    normalized = (pooled * tl.rsqrt(variance[:, None] + norm_eps) * weight[None, :]).to(tl.bfloat16)
    partner_pooled = (partner_accumulator / COMPRESS_RATIO).to(tl.bfloat16).to(tl.float32)
    partner_weight = (
        tl.load(
            norm_weight_ptr + partner_dims,
            mask=partner_dims < HEAD_DIM,
            other=0,
        ).to(tl.float32)
        + 1.0
    )
    partner = (partner_pooled * tl.rsqrt(variance[:, None] + norm_eps) * partner_weight[None, :]).to(tl.bfloat16)
    offsets = dims % half_rope
    axis = tl.where(
        (offsets % 3 == 1) & (offsets < 3 * mrope_section_h),
        1,
        tl.where((offsets % 3 == 2) & (offsets < 3 * mrope_section_w), 2, 0),
    )
    if LOAD_ROPE_POSITIONS:
        valid_raw_position = valid_row & first_from_raw & raw_first_row_valid & first_source_valid
        raw_position_base = raw_positions_ptr + safe_first_source_row * stride_raw_positions_row
        valid_state_position = valid_row & ~first_from_raw & valid_compressor_state_block
        state_position_base = (
            rope_cache_ptr
            + safe_compressor_state_block.to(tl.int64) * stride_rope_block
            + (safe_first_position % COMPRESSOR_STATE_SIZE) * stride_rope_token
        )
        position_0 = tl.where(
            first_from_raw,
            tl.load(raw_position_base, mask=valid_raw_position, other=0),
            tl.load(state_position_base, mask=valid_state_position, other=0),
        )
        position_1 = tl.where(
            first_from_raw,
            tl.load(
                raw_position_base + stride_raw_positions_dim,
                mask=valid_raw_position,
                other=0,
            ),
            tl.load(
                state_position_base + stride_rope_dim,
                mask=valid_state_position,
                other=0,
            ),
        )
        position_2 = tl.where(
            first_from_raw,
            tl.load(
                raw_position_base + 2 * stride_raw_positions_dim,
                mask=valid_raw_position,
                other=0,
            ),
            tl.load(
                state_position_base + 2 * stride_rope_dim,
                mask=valid_state_position,
                other=0,
            ),
        )
        rotary_position = tl.where(
            axis[None, :] == 1,
            position_1[:, None],
            tl.where(axis[None, :] == 2, position_2[:, None], position_0[:, None]),
        )
    else:
        rotary_position = tl.where(valid_row, first_position, 0)[:, None]
    rotary_position = tl.minimum(tl.maximum(rotary_position, 0), rotary_cache_rows - 1)
    cache_row = rotary_cache_ptr + rotary_position.to(tl.int64) * rotary_cache_stride
    cos = tl.load(
        cache_row + offsets[None, :],
        mask=valid_row[:, None] & (dims < rotary_dim)[None, :],
        other=1,
    ).to(tl.float32)
    sin = tl.load(
        cache_row + offsets[None, :] + half_rope,
        mask=valid_row[:, None] & (dims < rotary_dim)[None, :],
        other=0,
    ).to(tl.float32)
    product_cos = (normalized * cos).to(tl.bfloat16)
    product_sin = (partner * sin).to(tl.bfloat16)
    rotated = (
        product_cos
        + tl.where(
            (dims < half_rope)[None, :],
            -product_sin,
            product_sin,
        )
    ).to(tl.bfloat16)
    values = tl.where((dims < rotary_dim)[None, :], rotated, normalized)
    # Match the old store mask, including zero results for invalid owners.
    valid_slot = (compressed_slot >= 0) & (compressed_slot < compressed_num_slots)
    slot = tl.minimum(
        tl.maximum(compressed_slot, 0),
        compressed_num_slots - 1,
    ).to(tl.int64)
    destination = (
        compressed_cache_ptr
        + slot[:, None] // compressed_page_size * compressed_stride_block
        + slot[:, None] % compressed_page_size * compressed_stride_token
        + dims[None, :] * compressed_stride_dim
    )
    tl.store(
        destination,
        values,
        mask=valid_slot[:, None] & (dims < HEAD_DIM)[None, :],
    )


@triton.jit
def _store_qsa_key_position_rows_kernel(
    key_cache_ptr,
    position_cache_ptr,
    slots_ptr,
    key_rows_ptr,
    position_rows_ptr,
    source_row_map_ptr,
    stride_key_cache_block,
    stride_key_cache_token,
    stride_key_cache_dim,
    stride_position_cache_block,
    stride_position_cache_token,
    stride_position_cache_dim,
    stride_key_rows_row,
    stride_key_rows_dim,
    stride_position_rows_row,
    stride_position_rows_dim,
    num_rows,
    num_source_rows,
    num_blocks,
    PAGE_SIZE: tl.constexpr,
    KEY_WIDTH: tl.constexpr,
    POSITION_WIDTH: tl.constexpr,
    BLOCK_D: tl.constexpr,
    USE_SOURCE_ROW_MAP: tl.constexpr,
    POSITION_OFFSET: tl.constexpr,
) -> None:
    row = tl.program_id(0)
    dims = tl.arange(0, BLOCK_D)
    slot = tl.load(slots_ptr + row)
    source_row = row
    if USE_SOURCE_ROW_MAP:
        source_row = tl.load(source_row_map_ptr + row, mask=row < num_rows, other=0)
    source_valid = (source_row >= 0) & (source_row < num_source_rows)
    safe_source_row = tl.minimum(tl.maximum(source_row, 0), num_source_rows - 1).to(tl.int64)
    cache_capacity = num_blocks * PAGE_SIZE
    valid = (row < num_rows) & source_valid & (slot >= 0) & (slot < cache_capacity)
    safe_slot = tl.minimum(tl.maximum(slot, 0), cache_capacity - 1).to(tl.int64)
    block = safe_slot // PAGE_SIZE
    token = safe_slot % PAGE_SIZE
    key_values = tl.load(
        key_rows_ptr + safe_source_row * stride_key_rows_row + dims * stride_key_rows_dim,
        mask=valid & (dims < KEY_WIDTH),
        other=0,
    )
    position_values = tl.load(
        position_rows_ptr
        + safe_source_row * stride_position_rows_row
        + (POSITION_OFFSET + dims) * stride_position_rows_dim,
        mask=valid & (dims < POSITION_WIDTH),
        other=0,
    )
    tl.store(
        key_cache_ptr + block * stride_key_cache_block + token * stride_key_cache_token + dims * stride_key_cache_dim,
        key_values,
        mask=valid & (dims < KEY_WIDTH),
    )
    tl.store(
        position_cache_ptr
        + block * stride_position_cache_block
        + token * stride_position_cache_token
        + dims * stride_position_cache_dim,
        position_values,
        mask=valid & (dims < POSITION_WIDTH),
    )


def qsa_store_key_position_rows(
    key_cache: torch.Tensor,
    position_cache: torch.Tensor,
    slot_mapping: torch.Tensor,
    key_rows: torch.Tensor,
    position_rows: torch.Tensor,
    source_row_map: torch.Tensor | None = None,
) -> None:
    """Store raw QSA keys and positions, optionally remapping source rows."""
    if key_cache.device.type != "npu" or not HAS_TRITON:
        raise RuntimeError("QSA NPU cache stores require Triton")
    if key_cache.ndim != 4 or key_cache.shape[2] != 1:
        raise ValueError("QSA key cache must be [pages, page_size, 1, width]")
    if position_cache.ndim != 4 or position_cache.shape[:3] != key_cache.shape[:3]:
        raise ValueError("QSA position cache must match the key cache layout")
    if position_cache.shape[3] != 3:
        raise ValueError("QSA position cache width must be three")
    if not all(key_cache.shape) or not all(position_cache.shape):
        raise ValueError("QSA cache dimensions must be nonzero")
    if key_rows.ndim == 3:
        if key_rows.shape[1] != 1:
            raise ValueError("QSA key rows must have one head")
        key_rows = key_rows[:, 0]
    if position_rows.ndim == 3:
        if position_rows.shape[1] != 1:
            raise ValueError("QSA position rows must have one head")
        position_rows = position_rows[:, 0]
    if key_rows.ndim != 2 or key_rows.shape[1] != key_cache.shape[3]:
        raise ValueError("QSA key rows have an incompatible width")
    if position_rows.ndim != 2 or position_rows.shape[1] != position_cache.shape[3]:
        raise ValueError("QSA position rows have an incompatible width")
    if key_rows.dtype != key_cache.dtype:
        raise ValueError("QSA key rows must match the key cache dtype")
    if position_cache.dtype != torch.int64 or position_rows.dtype not in (torch.int32, torch.int64):
        raise ValueError("QSA position rows must be int32/int64 for the int64 cache")

    slot_mapping = slot_mapping.reshape(-1)
    if slot_mapping.stride(0) != 1:
        raise ValueError("QSA cache stores require contiguous flattened slot mappings")
    if source_row_map is not None and key_rows.shape[0] != position_rows.shape[0]:
        raise ValueError("Mapped QSA key and position rows must have the same source row count")
    source_rows = min(key_rows.shape[0], position_rows.shape[0])
    source_row_map, num_updates = _prepare_qsa_store_source_row_map(
        source_row_map,
        logical_rows=slot_mapping.shape[0],
        source_rows=source_rows,
        device=key_rows.device,
    )
    if not num_updates:
        return
    source_row_map_arg = slot_mapping if source_row_map is None else source_row_map
    _store_qsa_key_position_rows_kernel[(num_updates,)](
        key_cache,
        position_cache,
        slot_mapping[:num_updates],
        key_rows,
        position_rows,
        source_row_map_arg,
        key_cache.stride(0),
        key_cache.stride(1),
        key_cache.stride(3),
        position_cache.stride(0),
        position_cache.stride(1),
        position_cache.stride(3),
        key_rows.stride(0),
        key_rows.stride(1),
        position_rows.stride(0),
        position_rows.stride(1),
        num_updates,
        source_rows,
        key_cache.shape[0],
        PAGE_SIZE=key_cache.shape[1],
        KEY_WIDTH=key_cache.shape[3],
        POSITION_WIDTH=position_cache.shape[3],
        BLOCK_D=triton.next_power_of_2(max(key_cache.shape[3], position_cache.shape[3])),
        USE_SOURCE_ROW_MAP=source_row_map is not None,
        POSITION_OFFSET=0,
        num_warps=4,
    )


def qsa_store_packed_key_position_rows(
    key_cache: torch.Tensor,
    position_cache: torch.Tensor,
    slot_mapping: torch.Tensor,
    payload: torch.Tensor,
    source_row_map: torch.Tensor | None = None,
) -> None:
    """Store rank-major packed indexer K/positions without materializing views."""
    if payload.device.type != "npu" or not HAS_TRITON:
        raise RuntimeError("QSA packed cache stores require Triton")
    if (
        payload.ndim != 2
        or payload.shape[1] != _PACKED_PAYLOAD_WORDS
        or payload.dtype != torch.int32
        or payload.stride(1) != 1
    ):
        raise ValueError(f"QSA packed rows must be contiguous [rows, {_PACKED_PAYLOAD_WORDS}] int32")
    if key_cache.ndim != 4 or key_cache.shape[2:] != (1, _FUSED_INDEX_HEAD_DIM):
        raise ValueError(f"QSA packed key cache must use [pages, page_size, 1, {_FUSED_INDEX_HEAD_DIM}]")
    if position_cache.ndim != 4 or position_cache.shape[2:] != (1, _PACKED_POSITION_WORDS):
        raise ValueError(f"QSA packed position cache must use [pages, page_size, 1, {_PACKED_POSITION_WORDS}]")
    if position_cache.shape[:2] != key_cache.shape[:2]:
        raise ValueError("QSA packed key and position caches must share page count and page size")
    if key_cache.dtype != torch.bfloat16 or position_cache.dtype != torch.int64:
        raise ValueError("QSA packed cache dtypes must be BF16 and int64")
    if not (payload.device == key_cache.device == position_cache.device == slot_mapping.device):
        raise ValueError("QSA packed cache-store tensors must share one device")

    key_rows = payload.view(torch.bfloat16)
    slots = slot_mapping.reshape(-1)
    if slots.stride(0) != 1:
        raise ValueError("QSA cache stores require contiguous flattened slot mappings")
    source_row_map, num_updates = _prepare_qsa_store_source_row_map(
        source_row_map,
        logical_rows=slots.shape[0],
        source_rows=payload.shape[0],
        device=payload.device,
    )
    if not num_updates:
        return
    source_row_map_arg = slots if source_row_map is None else source_row_map
    _store_qsa_key_position_rows_kernel[(num_updates,)](
        key_cache,
        position_cache,
        slots[:num_updates],
        key_rows,
        payload,
        source_row_map_arg,
        key_cache.stride(0),
        key_cache.stride(1),
        key_cache.stride(3),
        position_cache.stride(0),
        position_cache.stride(1),
        position_cache.stride(3),
        key_rows.stride(0),
        key_rows.stride(1),
        payload.stride(0),
        payload.stride(1),
        num_updates,
        payload.shape[0],
        key_cache.shape[0],
        PAGE_SIZE=key_cache.shape[1],
        KEY_WIDTH=key_cache.shape[3],
        POSITION_WIDTH=position_cache.shape[3],
        BLOCK_D=triton.next_power_of_2(key_cache.shape[3]),
        USE_SOURCE_ROW_MAP=source_row_map is not None,
        POSITION_OFFSET=_PACKED_KEY_WORDS,
        num_warps=4,
    )


def qsa_store_kv_rows(
    key_cache: torch.Tensor,
    value_cache: torch.Tensor,
    slot_mapping: torch.Tensor,
    key_rows: torch.Tensor,
    value_rows: torch.Tensor,
) -> None:
    """Store main QSA key and value rows in one launch."""
    if key_rows.ndim == 3:
        if key_rows.shape[1] != 1 or value_rows.shape[1] != 1:
            raise ValueError("QSA combined K/V store requires one local KV head")
        key_rows = key_rows[:, 0]
        value_rows = value_rows[:, 0]
    if key_cache.ndim != 4 or key_cache.shape[2] != 1:
        raise ValueError("QSA combined K/V cache requires a singleton-head layout")
    if value_cache.shape != key_cache.shape or value_rows.shape != key_rows.shape:
        raise ValueError("QSA combined K/V key and value shapes must match")
    if key_rows.ndim != 2 or key_rows.shape[1] != key_cache.shape[3]:
        raise ValueError("QSA combined K/V rows have an incompatible width")
    if key_rows.dtype != key_cache.dtype or value_rows.dtype != value_cache.dtype:
        raise ValueError("QSA combined K/V rows must match their cache dtypes")
    slots = slot_mapping.reshape(-1)
    if slots.stride(0) != 1:
        raise ValueError("QSA cache stores require contiguous flattened slot mappings")
    num_updates = min(slots.shape[0], key_rows.shape[0], value_rows.shape[0])
    if num_updates == 0:
        return
    _store_qsa_key_position_rows_kernel[(num_updates,)](
        key_cache,
        value_cache,
        slots[:num_updates],
        key_rows[:num_updates],
        value_rows[:num_updates],
        slots[:num_updates],
        key_cache.stride(0),
        key_cache.stride(1),
        key_cache.stride(3),
        value_cache.stride(0),
        value_cache.stride(1),
        value_cache.stride(3),
        key_rows.stride(0),
        key_rows.stride(1),
        value_rows.stride(0),
        value_rows.stride(1),
        num_updates,
        num_updates,
        key_cache.shape[0],
        PAGE_SIZE=key_cache.shape[1],
        KEY_WIDTH=key_cache.shape[3],
        POSITION_WIDTH=value_cache.shape[3],
        BLOCK_D=triton.next_power_of_2(key_cache.shape[3]),
        USE_SOURCE_ROW_MAP=False,
        POSITION_OFFSET=0,
        num_warps=4,
    )


def _validate_qsa_compression_inputs(
    raw_keys: torch.Tensor,
    raw_positions: torch.Tensor,
    compressor_state_cache: torch.Tensor,
    compressor_state_block_table: torch.Tensor,
    token_to_req: torch.Tensor,
    query_start_loc: torch.Tensor,
    logical_positions: torch.Tensor,
    compressed_slots: torch.Tensor,
    compress_ratio: int,
    rope_cache: torch.Tensor | None,
    source_row_map: torch.Tensor | None = None,
) -> tuple[int, int, int, torch.Tensor | None]:
    """Validate the layout shared by legacy and fused compression."""
    if raw_keys.device.type != "npu" or not HAS_TRITON:
        raise RuntimeError("QSA NPU compression requires Triton")
    rows = token_to_req.numel()
    if compress_ratio <= 0:
        raise ValueError("QSA compression ratio must be positive")
    if raw_keys.ndim != 3 or raw_keys.shape[1] != 1:
        raise ValueError("QSA raw keys must be [rows, 1, head_size]")
    source_rows = raw_keys.shape[0]
    source_row_map = _prepare_qsa_compression_source_row_map(
        source_row_map,
        logical_rows=rows,
        source_rows=source_rows,
        device=raw_keys.device,
    )
    position_rows = source_rows if source_row_map is not None and rope_cache is not None else rows
    if raw_positions.shape != (position_rows, 1, 3) or raw_positions.dtype not in (torch.int32, torch.int64):
        raise ValueError("QSA raw positions must be [rows, 1, 3] int32/int64")
    if logical_positions.shape != (rows,) or compressed_slots.shape != (rows,):
        raise ValueError("QSA compression metadata must match token rows")
    if compressor_state_cache.ndim != 4 or compressor_state_cache.shape[2] != 1:
        raise ValueError("QSA compressor-state cache has an invalid shape")
    if (
        compressor_state_cache.shape[1] < compress_ratio
        or compressor_state_cache.shape[3] != raw_keys.shape[2]
        or compressor_state_cache.dtype != raw_keys.dtype
    ):
        raise ValueError("QSA compressor-state cache does not match the compression layout")
    if compressor_state_block_table.ndim != 2 or compressor_state_block_table.shape[1] < 1:
        raise ValueError("QSA compressor-state block table must contain one block per request")
    if query_start_loc.ndim != 1 or query_start_loc.shape[0] < 2:
        raise ValueError("QSA query starts must contain a terminal offset")
    num_requests = query_start_loc.shape[0] - 1
    if compressor_state_block_table.shape[0] < num_requests:
        raise ValueError("QSA compressor-state block table has too few request rows")
    if rope_cache is not None and (
        rope_cache.ndim != 4
        or rope_cache.shape[:3] != compressor_state_cache.shape[:3]
        or rope_cache.shape[3] != 3
        or rope_cache.dtype != torch.int64
    ):
        raise ValueError("QSA packed position view has an invalid shape or dtype")
    if rows and (not all(compressor_state_cache.shape) or not all(compressor_state_block_table.shape)):
        raise ValueError("QSA compressor-state cache and block table must be nonempty")
    return rows, num_requests, source_rows, source_row_map


def qsa_compress_norm_mrope_store(
    raw_keys: torch.Tensor,
    raw_positions: torch.Tensor,
    compressor_state_cache: torch.Tensor,
    compressor_state_block_table: torch.Tensor,
    token_to_req: torch.Tensor,
    query_start_loc: torch.Tensor,
    logical_positions: torch.Tensor,
    compressed_slots: torch.Tensor,
    compress_ratio: int,
    rope_cache: torch.Tensor | None,
    *,
    source_row_map: torch.Tensor | None = None,
    norm_weight: torch.Tensor,
    rotary_cache: torch.Tensor,
    compressed_cache: torch.Tensor,
    norm_eps: float = 1e-6,
) -> None:
    """Compress, normalize and rotate QSA keys directly into their cache.

    This fixed Qwen3.8 Next ABI uses BF16, head_dim=128, ratio=4,
    rotary_dim=64 and interleaved MRoPE sections [11, 11, 10]. Raw rings
    remain read-only until the fused launch completes.
    """
    rows, num_requests, source_rows, source_row_map = _validate_qsa_compression_inputs(
        raw_keys,
        raw_positions,
        compressor_state_cache,
        compressor_state_block_table,
        token_to_req,
        query_start_loc,
        logical_positions,
        compressed_slots,
        compress_ratio,
        rope_cache,
        source_row_map,
    )
    if (
        raw_keys.dtype != torch.bfloat16
        or raw_keys.shape[2] != _FUSED_INDEX_HEAD_DIM
        or compress_ratio != _FUSED_COMPRESS_RATIO
    ):
        raise ValueError("QSA fused compression requires BF16 width 128 and ratio 4")
    if norm_weight.shape != (_FUSED_INDEX_HEAD_DIM,) or not norm_weight.is_contiguous():
        raise ValueError("QSA fused compression requires a contiguous 128-element norm weight")
    if (
        rotary_cache.ndim != 2
        or rotary_cache.shape[0] == 0
        or rotary_cache.shape[1] != _FUSED_ROPE_DIM
        or rotary_cache.stride(1) != 1
    ):
        raise ValueError("QSA fused compression requires a rotary cache with width 64")
    if (
        compressed_cache.ndim != 4
        or compressed_cache.shape[2:] != (1, _FUSED_INDEX_HEAD_DIM)
        or not all(compressed_cache.shape)
    ):
        raise ValueError("QSA fused compression requires a nonempty compressed-key cache")
    if any(
        tensor.dtype != raw_keys.dtype or tensor.device != raw_keys.device
        for tensor in (norm_weight, rotary_cache, compressed_cache)
    ):
        raise ValueError("QSA fused compression tensors must share BF16 dtype and device")
    if not rows:
        return
    if rope_cache is None:
        rope_cache = compressor_state_cache
        load_rope_positions = False
    else:
        load_rope_positions = True
    source_row_map_arg = token_to_req if source_row_map is None else source_row_map
    # BLOCK_M=1 produces tensor<1x...> IR unsupported by Ascend lowering.
    # A3 replay measurements favor 16 over 32 through 8192 rows; keep one
    # tile rather than an unsupported crossover. row_mask guards the tails.
    block_m = _COMPRESS_BLOCK_M
    _compress_qsa_groups_norm_mrope_store_kernel[(triton.cdiv(rows, block_m),)](
        raw_keys,
        raw_positions,
        compressor_state_cache,
        rope_cache,
        compressor_state_block_table,
        token_to_req,
        query_start_loc,
        logical_positions,
        compressed_slots,
        source_row_map_arg,
        raw_keys.stride(0),
        raw_keys.stride(2),
        raw_positions.stride(0),
        raw_positions.stride(2),
        compressor_state_cache.stride(0),
        compressor_state_cache.stride(1),
        compressor_state_cache.stride(3),
        rope_cache.stride(0),
        rope_cache.stride(1),
        rope_cache.stride(3),
        compressor_state_block_table.stride(0),
        rows,
        source_rows,
        compressor_state_cache.shape[0],
        num_requests,
        COMPRESSOR_STATE_SIZE=compressor_state_cache.shape[1],
        COMPRESS_RATIO=compress_ratio,
        HEAD_DIM=raw_keys.shape[2],
        BLOCK_M=block_m,
        LOAD_ROPE_POSITIONS=load_rope_positions,
        USE_SOURCE_ROW_MAP=source_row_map is not None,
        BLOCK_D=triton.next_power_of_2(raw_keys.shape[2]),
        norm_weight_ptr=norm_weight,
        rotary_cache_ptr=rotary_cache,
        compressed_cache_ptr=compressed_cache,
        rotary_cache_rows=rotary_cache.shape[0],
        rotary_cache_stride=rotary_cache.stride(0),
        compressed_stride_block=compressed_cache.stride(0),
        compressed_stride_token=compressed_cache.stride(1),
        compressed_stride_dim=compressed_cache.stride(3),
        compressed_page_size=compressed_cache.shape[1],
        compressed_num_slots=compressed_cache.shape[0] * compressed_cache.shape[1],
        norm_eps=norm_eps,
        rotary_dim=_FUSED_ROPE_DIM,
        mrope_section_h=_FUSED_MROPE_SECTIONS[1],
        mrope_section_w=_FUSED_MROPE_SECTIONS[2],
        num_warps=4,
    )


@triton.jit
def _qsa_indexer_div(x, divisor):
    # A5 vector division can miss an FP32 rounding boundary even with div_rn.
    # Recover the remainder with one rounding before the final FP8 cast.
    quotient = tl.div_rn(x, divisor)
    remainder = tl.fma(-quotient, divisor, x)
    return quotient + tl.div_rn(remainder, divisor)


@triton.jit
def _quantize_qsa_indexer_kernel(
    x,
    y,
    scales,
    rows,
    heads: tl.constexpr,
    token_stride: tl.constexpr,
    head_stride: tl.constexpr,
    col_stride: tl.constexpr,
    ROWS: tl.constexpr,
    HEAD_DIM: tl.constexpr = _FUSED_INDEX_HEAD_DIM,
    FP8_MAX: tl.constexpr = _E4M3_MAX,
):
    row = tl.program_id(0) * ROWS + tl.arange(0, ROWS)
    col = tl.arange(0, HEAD_DIM)
    offset = row // heads * token_stride + row % heads * head_stride
    valid = row < rows
    values = tl.load(x + offset[:, None] + col[None, :] * col_stride, valid[:, None], other=0).to(tl.float32)
    scale = _qsa_indexer_div(tl.max(tl.abs(values), 1), FP8_MAX)
    scale = tl.where(scale == 0.0, 1.0, scale)
    codes = _qsa_indexer_div(values, scale[:, None]).to(tl.float8e4nv)
    tl.store(y + row[:, None] * HEAD_DIM + col[None, :], codes.to(tl.uint8, bitcast=True), valid[:, None])
    tl.store(scales + row, scale, valid)


def quantize_qsa_indexer_rows(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Quantize each LIv2 token/head to E4M3 with a separate FP32 scale."""
    n, heads, _ = x.shape
    codes = torch.empty(x.shape, dtype=torch.uint8, device=x.device)
    scale = torch.empty((n, heads, 1), dtype=torch.float32, device=x.device)
    rows = n * heads
    if rows:
        tile_rows = _INDEXER_SMALL_TILE_ROWS if rows < _INDEXER_LARGE_TILE_THRESHOLD else _INDEXER_LARGE_TILE_ROWS
        _quantize_qsa_indexer_kernel[(triton.cdiv(rows, tile_rows),)](
            x, codes, scale, rows, heads, *x.stride(), ROWS=tile_rows, num_warps=1
        )
    return codes.view(torch.float8_e4m3fn), scale


@triton.jit
def _store_qsa_mxfp8_kv_kernel(
    key,
    value,
    scale,
    key_cache,
    value_cache,
    scale_cache,
    slots,
    capacity: tl.constexpr,
    K_PAGE: tl.constexpr,
    V_PAGE: tl.constexpr,
    HEADS: tl.constexpr,
    HND: tl.constexpr,
    PAGE_SIZE: tl.constexpr = GBSA_PAGE_SIZE,
    HEAD_DIM: tl.constexpr = MXFP8_HEAD_DIM,
    K_SCALES_PER_HEAD: tl.constexpr = _MXFP8_K_SCALES_PER_HEAD,
):
    row = tl.program_id(0)
    head = row % HEADS
    slot = tl.load(slots + row // HEADS)
    valid = (slot >= 0) & (slot < capacity)
    slot = tl.minimum(tl.maximum(slot, 0), capacity - 1).to(tl.int64)
    dims = tl.arange(0, HEAD_DIM)
    scale_dims = tl.arange(0, K_SCALES_PER_HEAD)
    page = slot // PAGE_SIZE
    token = slot % PAGE_SIZE
    index = head * PAGE_SIZE + token if HND else token * HEADS + head
    offset = index * HEAD_DIM
    src = row * HEAD_DIM + dims
    tl.store(key_cache + page * K_PAGE + offset + dims, tl.load(key + src, valid, 0), valid)
    tl.store(value_cache + page * V_PAGE + offset + dims, tl.load(value + src, valid, 0), valid)
    scales = tl.load(scale + row * K_SCALES_PER_HEAD + scale_dims, valid, 0)
    tl.store(scale_cache + (page * PAGE_SIZE * HEADS + index) * K_SCALES_PER_HEAD + scale_dims, scales, valid)


def store_qsa_mxfp8_kv(
    key: torch.Tensor,
    value: torch.Tensor,
    scale: torch.Tensor,
    key_cache: torch.Tensor,
    value_cache: torch.Tensor,
    scale_cache: torch.Tensor,
    slots: torch.Tensor,
) -> None:
    """Store quantized K, V and K scales in one launch for page-internally contiguous NHD or HND caches."""
    if key.device.type != "npu" or not HAS_TRITON:
        raise RuntimeError("QSA MXFP8 cache writes require NPU and Triton")
    heads, layout = resolve_qsa_kv_layout(key_cache)
    if (
        key.ndim != 3
        or key.shape[1:] != (heads, MXFP8_HEAD_DIM)
        or value.shape != key.shape
        or scale.shape != (key.shape[0], heads, _MXFP8_K_SCALES_PER_HEAD)
        or key_cache.ndim != 4
        or key_cache.shape[-1] != MXFP8_HEAD_DIM
        or any(not t[:1].is_contiguous() for t in (key_cache, value_cache))
        or value_cache.shape != key_cache.shape
        or scale_cache.shape != (*key_cache.shape[:3], _MXFP8_K_SCALES_PER_HEAD)
        or not all(t.is_contiguous() for t in (key, value, scale, scale_cache))
    ):
        raise ValueError(
            f"QSA MXFP8 requires D{MXFP8_HEAD_DIM} KV heads, "
            f"packed {GBSA_PAGE_SIZE}-token pages and contiguous K scales"
        )
    slots = slots.reshape(-1).contiguous()
    updates = min(slots.numel(), key.shape[0])
    if updates:
        _store_qsa_mxfp8_kv_kernel[(updates * heads,)](
            key.view(torch.uint8),
            value.view(torch.uint8),
            scale,
            key_cache.view(torch.uint8),
            value_cache.view(torch.uint8),
            scale_cache,
            slots,
            key_cache.shape[0] * GBSA_PAGE_SIZE,
            key_cache.stride(0),
            value_cache.stride(0),
            heads,
            layout == "PA_BNBD",
            num_warps=1,
        )


__all__ = [
    "can_fuse_qsa_compress_norm_store",
    "pack_qsa_group_indices_npu",
    "qsa_compress_groups_with_ratio",
    "qsa_compress_norm_mrope_store",
    "qsa_store_cache_rows",
    "qsa_store_key_position_rows",
    "qsa_store_packed_key_position_rows",
    "qsa_store_kv_rows",
    "quantize_qsa_indexer_rows",
    "store_qsa_mxfp8_kv",
]
