# SPDX-License-Identifier: Apache-2.0
"""Fused Qwen4Exp INT8 C8 QSA pre-indexer and main QKV/cache preparation kernel."""

from __future__ import annotations

import math

import torch
from vllm.triton_utils import HAS_TRITON, tl, triton

from vllm_ascend.models.qwen4_exp.c8_formats import (
    INT8_C8_QUANT_MAX,
    INT8_C8_SCALE_BYTES,
    INT8_C8_SCALE_MIN,
    qsa_int8_c8_indexer_cache_views,
)
from vllm_ascend.ops.triton.qwen4_exp.c8_utils import get_qsa_vectorcore_num, round_c8_symmetric
from vllm_ascend.ops.triton.qwen4_exp.prepare_qli_query import QLI_V2_MAX_QUERY_HEADS, qli_padded_query_heads
from vllm_ascend.ops.triton.qwen4_exp.qsa_compressed_cache import (
    _load_segments,
    _norm_mrope_store_compressed_k,
)
from vllm_ascend.ops.triton.qwen4_exp.qsa_layout import (
    GBSA_COMPRESS_RATIO,
    GBSA_PAGE_SIZE,
    INDEXER_HEAD_DIM,
    MXFP8_HEAD_DIM,
    resolve_qsa_kv_layout,
)
from vllm_ascend.ops.triton.triton_utils import extract_slice, insert_slice

_COMPRESS_RATIO = GBSA_COMPRESS_RATIO
_MAIN_HEAD_DIM = MXFP8_HEAD_DIM
_INDEX_HEAD_DIM = INDEXER_HEAD_DIM
_ROPE_DIM = 64
_MROPE_SECTIONS = (11, 11, 10)
_QLI_HEAD_WEIGHT = 1.0 / math.sqrt(_INDEX_HEAD_DIM)
_QUANT_MAX = float(INT8_C8_QUANT_MAX)
_VALUE_MIN = -128.0


@triton.jit
def _rmsnorm_neox_partial_mrope(
    x,
    weight,
    cos_tensor,
    sin_tensor,
    NUM_HEADS: tl.constexpr,
    HEAD_SIZE: tl.constexpr,
    ROPE_DIM: tl.constexpr,
    HALF_ROPE_DIM: tl.constexpr,
    EPS: tl.constexpr,
):
    """Apply zero-centered RMSNorm and NeoX partial MRoPE to main Q or K heads."""
    var = tl.sum(x * x, axis=1) / HEAD_SIZE
    rstd = (1 / tl.sqrt(var + EPS)).reshape(NUM_HEADS, 1)
    normed = x * rstd * weight
    x1 = extract_slice(normed, offsets=(0, 0), sizes=(NUM_HEADS, HALF_ROPE_DIM), strides=(1, 1))
    x2 = extract_slice(normed, offsets=(0, HALF_ROPE_DIM), sizes=(NUM_HEADS, HALF_ROPE_DIM), strides=(1, 1))
    cat_x = tl.zeros((NUM_HEADS, ROPE_DIM), dtype=tl.float32)
    cat_x = insert_slice(cat_x, -x2, offsets=(0, 0), sizes=(NUM_HEADS, HALF_ROPE_DIM), strides=(1, 1))
    cat_x = insert_slice(cat_x, x1, offsets=(0, HALF_ROPE_DIM), sizes=(NUM_HEADS, HALF_ROPE_DIM), strides=(1, 1))
    orig = extract_slice(normed, offsets=(0, 0), sizes=(NUM_HEADS, ROPE_DIM), strides=(1, 1))
    roped = cat_x * sin_tensor + orig * cos_tensor
    return insert_slice(normed, roped, offsets=(0, 0), sizes=(NUM_HEADS, ROPE_DIM), strides=(1, 1))


@triton.jit(
    do_not_specialize=(
        "total_rows",
        "num_live_tokens",
        "num_store_rows",
        "num_k_work",
        "num_requests",
        "num_compressor_state_blocks",
        "compressed_num_slots",
        "main_capacity",
        "position_stride_axis",
        "stride_compressor_state_table_req",
    )
)
def _qsa_c8_prepare_kernel(
    in_qkv_ptr,
    index_projection_ptr,
    raw_keys_ptr,
    q_weight_ptr,
    k_weight_ptr,
    index_q_weight_ptr,
    index_k_weight_ptr,
    cos_sin_ptr,
    positions_ptr,
    out_q_ptr,
    out_k_ptr,
    out_v_ptr,
    out_gate_ptr,
    main_q_codes_ptr,
    main_q_scales_ptr,
    main_key_cache_ptr,
    main_value_cache_ptr,
    main_key_scales_ptr,
    main_v_scale_ptr,
    main_slots_ptr,
    qli_q_codes_ptr,
    qli_q_scales_ptr,
    qli_weights_ptr,
    compressor_state_cache_ptr,
    rope_cache_ptr,
    compressor_state_table_ptr,
    raw_slots_ptr,
    query_start_loc_ptr,
    logical_positions_ptr,
    compressed_slots_ptr,
    k_work_metadata_ptr,
    compressed_cache_ptr,
    compressed_scale_cache_ptr,
    total_rows,
    num_live_tokens,
    num_store_rows,
    num_k_work,
    num_requests,
    num_compressor_state_blocks,
    compressed_num_slots,
    main_capacity,
    position_stride_axis,
    stride_raw_row,
    stride_compressor_state_block,
    stride_compressor_state_token,
    stride_rope_block,
    stride_rope_token,
    stride_compressor_state_table_req,
    stride_kc_page,
    stride_kc_token,
    stride_kc_head,
    stride_vc_page,
    stride_vc_token,
    stride_vc_head,
    stride_ks_page,
    stride_ks_token,
    stride_ks_head,
    NUM_Q_HEADS: tl.constexpr,
    NUM_KV_HEADS: tl.constexpr,
    NUM_INDEX_Q_HEADS: tl.constexpr,
    PADDED_INDEX_Q_HEADS: tl.constexpr,
    INPUT_ROW_SIZE: tl.constexpr,
    INDEX_INPUT_ROW_SIZE: tl.constexpr,
    MAIN_EPS: tl.constexpr,
    INDEX_EPS: tl.constexpr,
    INDEX_K_EPS: tl.constexpr,
    ROTARY_CACHE_ROWS: tl.constexpr,
    ROTARY_CACHE_STRIDE: tl.constexpr,
    COMPRESSOR_STATE_SIZE: tl.constexpr,
    LOAD_ROPE_POSITIONS: tl.constexpr,
    COMPRESSED_STRIDE_BLOCK: tl.constexpr,
    COMPRESSED_STRIDE_TOKEN: tl.constexpr,
    COMPRESSED_SCALE_STRIDE_BLOCK: tl.constexpr,
    COMPRESSED_SCALE_STRIDE_TOKEN: tl.constexpr,
    COMPRESSED_PAGE_SIZE: tl.constexpr,
    MAIN_PAGE_SIZE: tl.constexpr,
    SEPARATE_INDEXER_INPUT: tl.constexpr,
    WRITE_BF16_QKV: tl.constexpr,
    FUSE_MAIN_C8_QUERY: tl.constexpr,
    FUSE_MAIN_C8_KV_STORE: tl.constexpr,
    FUSE_QLI_QUERY: tl.constexpr,
    SCALE_MIN: tl.constexpr,
    HEAD_SIZE: tl.constexpr = _MAIN_HEAD_DIM,
    INDEX_HEAD_SIZE: tl.constexpr = _INDEX_HEAD_DIM,
    ROPE_DIM: tl.constexpr = _ROPE_DIM,
    COMPRESS_RATIO: tl.constexpr = _COMPRESS_RATIO,
    MROPE_SECTION_H: tl.constexpr = _MROPE_SECTIONS[1],
    MROPE_SECTION_W: tl.constexpr = _MROPE_SECTIONS[2],
    QLI_HEAD_WEIGHT: tl.constexpr = _QLI_HEAD_WEIGHT,
    QUANT_MAX: tl.constexpr = _QUANT_MAX,
    VALUE_MIN: tl.constexpr = _VALUE_MIN,
) -> None:
    """Persistent AIV kernel fusing main QKV/C8 prep, QLI query quant, and Indexer K compression + ring commit."""
    HALF_ROPE_DIM: tl.constexpr = ROPE_DIM // 2
    Q_SIZE: tl.constexpr = NUM_Q_HEADS * HEAD_SIZE
    KV_SIZE: tl.constexpr = NUM_KV_HEADS * HEAD_SIZE
    INDEX_Q_SIZE: tl.constexpr = NUM_INDEX_Q_HEADS * INDEX_HEAD_SIZE
    INDEX_TAIL_DIM: tl.constexpr = INDEX_HEAD_SIZE - ROPE_DIM

    block_idx = tl.program_id(0)
    num_programs = tl.num_programs(0)
    zero64 = tl.full((), 0, tl.int64)

    if block_idx < total_rows:
        q_w = tl.load(q_weight_ptr + tl.arange(0, HEAD_SIZE))
        k_w = tl.load(k_weight_ptr + tl.arange(0, HEAD_SIZE))
        q_w = (q_w.to(tl.float32) + 1.0).to(q_w.dtype)
        k_w = (k_w.to(tl.float32) + 1.0).to(k_w.dtype)
        if FUSE_QLI_QUERY:
            idx_q_w = tl.load(index_q_weight_ptr + tl.arange(0, INDEX_HEAD_SIZE)).to(tl.float32) + 1.0
        if FUSE_MAIN_C8_KV_STORE:
            vs_1d = tl.load(main_v_scale_ptr + tl.arange(0, KV_SIZE)).to(tl.float32)
            kv_h_offs = tl.arange(0, NUM_KV_HEADS)[:, None]
            kv_d_offs = tl.arange(0, HEAD_SIZE)[None, :]

        cos_offs = tl.arange(0, HALF_ROPE_DIM)
        h_mask = ((cos_offs % 3) == 1) & (cos_offs <= 3 * MROPE_SECTION_H)
        w_mask = ((cos_offs % 3) == 2) & (cos_offs <= 3 * MROPE_SECTION_W)
        t_mask = ~(h_mask | w_mask)

        for tok in range(block_idx, total_rows, num_programs):
            token_id = tok + zero64
            in_q_offset = in_qkv_ptr + token_id * INPUT_ROW_SIZE
            q_gate = tl.load(in_q_offset + tl.arange(0, 2 * Q_SIZE)).to(tl.float32).reshape(NUM_Q_HEADS, HEAD_SIZE * 2)
            in_q = extract_slice(q_gate, offsets=(0, 0), sizes=(NUM_Q_HEADS, HEAD_SIZE), strides=(1, 1))
            in_gate = extract_slice(q_gate, offsets=(0, HEAD_SIZE), sizes=(NUM_Q_HEADS, HEAD_SIZE), strides=(1, 1))
            tl.store(out_gate_ptr + token_id * Q_SIZE + tl.arange(0, Q_SIZE), in_gate.reshape(Q_SIZE))

            in_k_offset = in_q_offset + 2 * Q_SIZE
            in_k = tl.load(in_k_offset + tl.arange(0, KV_SIZE)).to(tl.float32).reshape(NUM_KV_HEADS, HEAD_SIZE)
            in_v = tl.load(in_k_offset + KV_SIZE + tl.arange(0, KV_SIZE))

            pos_row = positions_ptr + token_id
            t_pos = tl.minimum(tl.maximum(tl.load(pos_row), 0), ROTARY_CACHE_ROWS - 1).to(tl.int64)
            h_pos = tl.minimum(tl.maximum(tl.load(pos_row + position_stride_axis), 0), ROTARY_CACHE_ROWS - 1).to(
                tl.int64
            )
            w_pos = tl.minimum(tl.maximum(tl.load(pos_row + 2 * position_stride_axis), 0), ROTARY_CACHE_ROWS - 1).to(
                tl.int64
            )
            t_base = cos_sin_ptr + t_pos * ROTARY_CACHE_STRIDE
            h_base = cos_sin_ptr + h_pos * ROTARY_CACHE_STRIDE
            w_base = cos_sin_ptr + w_pos * ROTARY_CACHE_STRIDE
            cos_half = (
                (
                    tl.load(t_base + cos_offs, mask=t_mask, other=0)
                    + tl.load(h_base + cos_offs, mask=h_mask, other=0)
                    + tl.load(w_base + cos_offs, mask=w_mask, other=0)
                )
                .to(tl.float32)
                .reshape(1, HALF_ROPE_DIM)
            )
            sin_half = (
                (
                    tl.load(t_base + HALF_ROPE_DIM + cos_offs, mask=t_mask, other=0)
                    + tl.load(h_base + HALF_ROPE_DIM + cos_offs, mask=h_mask, other=0)
                    + tl.load(w_base + HALF_ROPE_DIM + cos_offs, mask=w_mask, other=0)
                )
                .to(tl.float32)
                .reshape(1, HALF_ROPE_DIM)
            )
            cos_t = tl.broadcast_to(cos_half, (2, HALF_ROPE_DIM)).reshape(1, ROPE_DIM)
            sin_t = tl.broadcast_to(sin_half, (2, HALF_ROPE_DIM)).reshape(1, ROPE_DIM)

            q_norm = _rmsnorm_neox_partial_mrope(
                in_q, q_w, cos_t, sin_t, NUM_Q_HEADS, HEAD_SIZE, ROPE_DIM, HALF_ROPE_DIM, MAIN_EPS
            )
            k_norm = _rmsnorm_neox_partial_mrope(
                in_k, k_w, cos_t, sin_t, NUM_KV_HEADS, HEAD_SIZE, ROPE_DIM, HALF_ROPE_DIM, MAIN_EPS
            )

            if WRITE_BF16_QKV:
                tl.store(out_q_ptr + token_id * Q_SIZE + tl.arange(0, Q_SIZE), q_norm.reshape(Q_SIZE))
                tl.store(out_k_ptr + token_id * KV_SIZE + tl.arange(0, KV_SIZE), k_norm.reshape(KV_SIZE))
                tl.store(out_v_ptr + token_id * KV_SIZE + tl.arange(0, KV_SIZE), in_v)

            if FUSE_MAIN_C8_QUERY:
                if token_id < num_live_tokens:
                    q_vals = q_norm.to(tl.bfloat16).to(tl.float32)
                    q_sc = tl.maximum(tl.div_rn(tl.max(tl.abs(q_vals), axis=1), QUANT_MAX), SCALE_MIN)
                    q_i8 = tl.minimum(tl.maximum(round_c8_symmetric(q_vals, q_sc[:, None]), -QUANT_MAX), QUANT_MAX).to(
                        tl.int8
                    )
                    tl.store(main_q_codes_ptr + token_id * Q_SIZE + tl.arange(0, Q_SIZE), q_i8.reshape(Q_SIZE))
                    tl.store(main_q_scales_ptr + token_id * NUM_Q_HEADS + tl.arange(0, NUM_Q_HEADS), q_sc)

            if FUSE_MAIN_C8_KV_STORE:
                if token_id < num_store_rows:
                    main_slot = tl.load(main_slots_ptr + token_id).to(tl.int64)
                    if (main_slot >= 0) & (main_slot < main_capacity):
                        page, page_tok = main_slot // MAIN_PAGE_SIZE, main_slot % MAIN_PAGE_SIZE
                        k_vals = k_norm.to(tl.bfloat16).to(tl.float32)
                        k_sc = tl.maximum(tl.div_rn(tl.max(tl.abs(k_vals), axis=1), QUANT_MAX), SCALE_MIN)
                        k_q = tl.minimum(
                            tl.maximum(round_c8_symmetric(k_vals, k_sc[:, None]), -QUANT_MAX), QUANT_MAX
                        ).to(tl.int8)
                        v_q = (
                            tl.minimum(
                                tl.maximum(
                                    tl.extra.cann.libdevice.nearbyint(tl.div_rn(in_v.to(tl.float32), vs_1d)),
                                    VALUE_MIN,
                                ),
                                QUANT_MAX,
                            )
                            .to(tl.int8)
                            .reshape(NUM_KV_HEADS, HEAD_SIZE)
                        )
                        tl.store(
                            main_key_cache_ptr
                            + page * stride_kc_page
                            + page_tok * stride_kc_token
                            + kv_h_offs * stride_kc_head
                            + kv_d_offs,
                            k_q,
                        )
                        tl.store(
                            main_value_cache_ptr
                            + page * stride_vc_page
                            + page_tok * stride_vc_token
                            + kv_h_offs * stride_vc_head
                            + kv_d_offs,
                            v_q,
                        )
                        tl.store(
                            main_key_scales_ptr
                            + page * stride_ks_page
                            + page_tok * stride_ks_token
                            + tl.arange(0, NUM_KV_HEADS) * stride_ks_head,
                            k_sc,
                        )

            if FUSE_QLI_QUERY:
                if token_id < num_live_tokens:
                    iq_off = (
                        index_projection_ptr + token_id * INDEX_INPUT_ROW_SIZE
                        if SEPARATE_INDEXER_INPUT
                        else in_q_offset + 2 * Q_SIZE + 2 * KV_SIZE
                    )
                    iq = (
                        tl.load(iq_off + tl.arange(0, INDEX_Q_SIZE))
                        .to(tl.float32)
                        .reshape(NUM_INDEX_Q_HEADS, INDEX_HEAD_SIZE)
                    )
                    iq_rstd = tl.rsqrt(tl.sum(iq * iq, axis=1) / INDEX_HEAD_SIZE + INDEX_EPS).reshape(
                        NUM_INDEX_Q_HEADS, 1
                    )
                    iq_n = (iq * iq_rstd * idx_q_w).to(tl.bfloat16)
                    iq_a = extract_slice(iq_n, offsets=(0, 0), sizes=(NUM_INDEX_Q_HEADS, HALF_ROPE_DIM), strides=(1, 1))
                    iq_b = extract_slice(
                        iq_n, offsets=(0, HALF_ROPE_DIM), sizes=(NUM_INDEX_Q_HEADS, HALF_ROPE_DIM), strides=(1, 1)
                    )
                    iq_rot = tl.zeros((NUM_INDEX_Q_HEADS, ROPE_DIM), dtype=tl.bfloat16)
                    iq_rot = insert_slice(
                        iq_rot,
                        ((iq_a * cos_half).to(tl.bfloat16) - (iq_b * sin_half).to(tl.bfloat16)).to(tl.bfloat16),
                        offsets=(0, 0),
                        sizes=(NUM_INDEX_Q_HEADS, HALF_ROPE_DIM),
                        strides=(1, 1),
                    )
                    iq_rot = insert_slice(
                        iq_rot,
                        ((iq_b * cos_half).to(tl.bfloat16) + (iq_a * sin_half).to(tl.bfloat16)).to(tl.bfloat16),
                        offsets=(0, HALF_ROPE_DIM),
                        sizes=(NUM_INDEX_Q_HEADS, HALF_ROPE_DIM),
                        strides=(1, 1),
                    )
                    iq_vals = insert_slice(
                        iq_n, iq_rot, offsets=(0, 0), sizes=(NUM_INDEX_Q_HEADS, ROPE_DIM), strides=(1, 1)
                    ).to(tl.float32)
                    iq_sc = tl.maximum(tl.div_rn(tl.max(tl.abs(iq_vals), axis=1), QUANT_MAX), SCALE_MIN)
                    iq_i8 = tl.minimum(
                        tl.maximum(round_c8_symmetric(iq_vals, iq_sc[:, None]), -QUANT_MAX), QUANT_MAX
                    ).to(tl.int8)
                    qli_code_base = qli_q_codes_ptr + token_id * (PADDED_INDEX_Q_HEADS * INDEX_HEAD_SIZE)
                    qli_meta_base = token_id * PADDED_INDEX_Q_HEADS
                    padded_heads = tl.arange(0, PADDED_INDEX_Q_HEADS)
                    if NUM_INDEX_Q_HEADS < PADDED_INDEX_Q_HEADS:
                        tl.store(
                            qli_code_base + tl.arange(0, PADDED_INDEX_Q_HEADS * INDEX_HEAD_SIZE),
                            tl.zeros((PADDED_INDEX_Q_HEADS * INDEX_HEAD_SIZE,), dtype=tl.int8),
                        )
                        tl.store(
                            qli_q_scales_ptr + qli_meta_base + padded_heads,
                            tl.full((PADDED_INDEX_Q_HEADS,), 1.0, dtype=tl.float16),
                        )
                    tl.store(qli_code_base + tl.arange(0, INDEX_Q_SIZE), iq_i8.reshape(INDEX_Q_SIZE))
                    tl.store(qli_q_scales_ptr + qli_meta_base + tl.arange(0, NUM_INDEX_Q_HEADS), iq_sc.to(tl.float16))
                    padded_w = tl.where(padded_heads < NUM_INDEX_Q_HEADS, QLI_HEAD_WEIGHT, 0.0).to(tl.float16)
                    tl.store(qli_weights_ptr + qli_meta_base + padded_heads, padded_w)

    if block_idx < num_k_work:
        w_lo, w_hi, w_tail = _load_segments(index_k_weight_ptr, 1, HALF_ROPE_DIM, INDEX_TAIL_DIM)
        dims_k = tl.arange(0, INDEX_HEAD_SIZE)
        raw_num_slots = num_compressor_state_blocks.to(tl.int64) * COMPRESSOR_STATE_SIZE
        for work_id in range(block_idx, num_k_work, num_programs):
            work_base = k_work_metadata_ptr + (work_id + zero64) * 2
            request = tl.load(work_base).to(tl.int64)
            work_in_request = tl.load(work_base + 1).to(tl.int64)
            if (request >= 0) & (request < num_requests) & (work_in_request >= 0):
                q_start = tl.load(query_start_loc_ptr + request).to(tl.int64)
                q_end = tl.load(query_start_loc_ptr + request + 1).to(tl.int64)
                q_len = q_end - q_start
                if (q_len > 0) & (q_start >= 0) & (q_end <= num_live_tokens):
                    chunk_end = tl.load(logical_positions_ptr + q_end - 1).to(tl.int64)
                    if chunk_end >= 0:
                        chunk_start = chunk_end - q_len + 1
                        num_groups = (chunk_end + 1) // COMPRESS_RATIO - chunk_start // COMPRESS_RATIO
                        if work_in_request < num_groups:
                            first_bnd = ((chunk_start + COMPRESS_RATIO) // COMPRESS_RATIO) * COMPRESS_RATIO - 1
                            row = q_start + (first_bnd + work_in_request * COMPRESS_RATIO) - chunk_start
                            if (row >= q_start) & (row < q_end) & (row < num_live_tokens):
                                slot = tl.load(compressed_slots_ptr + row).to(tl.int64)
                                if (slot >= 0) & (slot < compressed_num_slots):
                                    end_pos = tl.load(logical_positions_ptr + row).to(tl.int64)
                                    valid = end_pos >= COMPRESS_RATIO - 1
                                    acc_lo = tl.zeros((HALF_ROPE_DIM,), tl.float32)
                                    acc_hi = tl.zeros((HALF_ROPE_DIM,), tl.float32)
                                    acc_tail = tl.zeros((INDEX_TAIL_DIM,), tl.float32)
                                    first = end_pos - COMPRESS_RATIO + 1
                                    pos_0 = tl.full((), 0, tl.int64)
                                    pos_1 = tl.full((), 0, tl.int64)
                                    pos_2 = tl.full((), 0, tl.int64)
                                    if valid:
                                        row_chunk_start = end_pos - (row - q_start)
                                        state_blk = tl.load(
                                            compressor_state_table_ptr + request * stride_compressor_state_table_req,
                                            mask=(work_in_request == 0) & (first < row_chunk_start),
                                            other=-1,
                                        ).to(tl.int64)
                                        state_ok = (
                                            (work_in_request == 0)
                                            & (state_blk >= 0)
                                            & (state_blk < num_compressor_state_blocks)
                                        )
                                        for tap in tl.static_range(COMPRESS_RATIO):
                                            pos = first + tap
                                            raw_row = q_start + pos - row_chunk_start
                                            if pos >= row_chunk_start:
                                                if (
                                                    (raw_row >= q_start)
                                                    & (raw_row < q_end)
                                                    & (raw_row < num_live_tokens)
                                                ):
                                                    a, b, c = _load_segments(
                                                        raw_keys_ptr + raw_row * stride_raw_row,
                                                        1,
                                                        HALF_ROPE_DIM,
                                                        INDEX_TAIL_DIM,
                                                    )
                                                    acc_lo += a
                                                    acc_hi += b
                                                    acc_tail += c
                                            elif state_ok:
                                                state_row = (
                                                    compressor_state_cache_ptr
                                                    + state_blk * stride_compressor_state_block
                                                    + (pos % COMPRESSOR_STATE_SIZE) * stride_compressor_state_token
                                                )
                                                a, b, c = _load_segments(state_row, 1, HALF_ROPE_DIM, INDEX_TAIL_DIM)
                                                acc_lo += a
                                                acc_hi += b
                                                acc_tail += c

                                        if LOAD_ROPE_POSITIONS:
                                            if first >= row_chunk_start:
                                                raw_row = q_start + first - row_chunk_start
                                                if (
                                                    (raw_row >= q_start)
                                                    & (raw_row < q_end)
                                                    & (raw_row < num_live_tokens)
                                                ):
                                                    pbase = positions_ptr + raw_row
                                                    pos_0 = tl.load(pbase).to(tl.int64)
                                                    pos_1 = tl.load(pbase + position_stride_axis).to(tl.int64)
                                                    pos_2 = tl.load(pbase + 2 * position_stride_axis).to(tl.int64)
                                            elif state_ok:
                                                pbase = (
                                                    rope_cache_ptr
                                                    + state_blk * stride_rope_block
                                                    + (first % COMPRESSOR_STATE_SIZE) * stride_rope_token
                                                )
                                                pos_0 = tl.load(pbase).to(tl.int64)
                                                pos_1 = tl.load(pbase + 1).to(tl.int64)
                                                pos_2 = tl.load(pbase + 2).to(tl.int64)

                                    _norm_mrope_store_compressed_k(
                                        acc_lo,
                                        acc_hi,
                                        acc_tail,
                                        valid,
                                        first,
                                        pos_0,
                                        pos_1,
                                        pos_2,
                                        w_lo,
                                        w_hi,
                                        w_tail,
                                        cos_sin_ptr,
                                        slot,
                                        compressed_cache_ptr,
                                        compressed_scale_cache_ptr,
                                        ROTARY_CACHE_ROWS=ROTARY_CACHE_ROWS,
                                        ROTARY_CACHE_STRIDE=ROTARY_CACHE_STRIDE,
                                        COMPRESSED_STRIDE_BLOCK=COMPRESSED_STRIDE_BLOCK,
                                        COMPRESSED_STRIDE_TOKEN=COMPRESSED_STRIDE_TOKEN,
                                        COMPRESSED_STRIDE_DIM=1,
                                        COMPRESSED_SCALE_STRIDE_BLOCK=COMPRESSED_SCALE_STRIDE_BLOCK,
                                        COMPRESSED_SCALE_STRIDE_TOKEN=COMPRESSED_SCALE_STRIDE_TOKEN,
                                        COMPRESSED_PAGE_SIZE=COMPRESSED_PAGE_SIZE,
                                        COMPRESS_RATIO=COMPRESS_RATIO,
                                        HEAD_DIM=INDEX_HEAD_SIZE,
                                        ROPE_DIM=ROPE_DIM,
                                        NORM_EPS=INDEX_K_EPS,
                                        LOAD_ROPE_POSITIONS=LOAD_ROPE_POSITIONS,
                                        QUANTIZE_C8=True,
                                        QUANT_MAX=QUANT_MAX,
                                        SCALE_MIN=SCALE_MIN,
                                    )

                    # Only work_in_request == 0 reads across chunk_start from the state ring, so
                    # retiring its reads locally before committing the retained suffix avoids WAR races.
                    if work_in_request == 0:
                        tl.debug_barrier()
                        n_state = tl.minimum(q_len, COMPRESSOR_STATE_SIZE)
                        for s_off in range(n_state):
                            raw_tok = q_end - n_state + s_off
                            if (raw_tok >= q_start) & (raw_tok < q_end) & (raw_tok < num_live_tokens):
                                raw_slot = tl.load(raw_slots_ptr + raw_tok).to(tl.int64)
                                if (raw_slot >= 0) & (raw_slot < raw_num_slots):
                                    r_blk, r_tok = raw_slot // COMPRESSOR_STATE_SIZE, raw_slot % COMPRESSOR_STATE_SIZE
                                    tl.store(
                                        compressor_state_cache_ptr
                                        + r_blk * stride_compressor_state_block
                                        + r_tok * stride_compressor_state_token
                                        + dims_k,
                                        tl.load(raw_keys_ptr + raw_tok * stride_raw_row + dims_k),
                                    )
                                    if LOAD_ROPE_POSITIONS:
                                        psrc = positions_ptr + raw_tok
                                        rdst = rope_cache_ptr + r_blk * stride_rope_block + r_tok * stride_rope_token
                                        tl.store(rdst, tl.load(psrc).to(tl.int64))
                                        tl.store(rdst + 1, tl.load(psrc + position_stride_axis).to(tl.int64))
                                        tl.store(rdst + 2, tl.load(psrc + 2 * position_stride_axis).to(tl.int64))


def _is_qsa_c8_prepare_eligible(
    projection: torch.Tensor,
    index_projection: torch.Tensor | None,
    positions: torch.Tensor,
    cos_sin: torch.Tensor,
    q_weight: torch.Tensor,
    k_weight: torch.Tensor,
    index_q_weight: torch.Tensor,
    index_k_weight: torch.Tensor,
    compressor_state_cache: torch.Tensor,
    rope_position_cache: torch.Tensor | None,
    compressor_state_table: torch.Tensor,
    raw_slots: torch.Tensor,
    query_start_loc: torch.Tensor,
    logical_positions: torch.Tensor,
    compressed_slots: torch.Tensor,
    k_work_metadata: torch.Tensor | None,
    compressed_cache: torch.Tensor,
    *,
    num_live_tokens: int,
    num_q_heads: int,
    num_kv_heads: int,
    head_size: int,
    index_num_q_heads: int,
    index_head_size: int,
    rope_dim: int,
    compress_ratio: int,
    expected_w: int,
) -> bool:
    """Validate device, shape, dtype, and stride invariants before launching `_qsa_c8_prepare_kernel`."""
    dev = projection.device
    total_rows = projection.shape[0]
    index_q_size = index_num_q_heads * index_head_size
    num_requests = query_start_loc.numel() - 1
    if (
        not HAS_TRITON
        or dev.type != "npu"
        or not (0 < num_live_tokens <= total_rows)
        or head_size != _MAIN_HEAD_DIM
        or index_head_size != _INDEX_HEAD_DIM
        or rope_dim != _ROPE_DIM
        or compress_ratio != _COMPRESS_RATIO
        or num_q_heads <= 0
        or num_kv_heads <= 0
        or not (0 < index_num_q_heads <= QLI_V2_MAX_QUERY_HEADS)
        or num_requests < 1
    ):
        return False
    if (
        projection.dtype != torch.bfloat16
        or projection.ndim != 2
        or not projection.is_contiguous()
        or projection.shape[1] != expected_w
    ):
        return False
    if index_projection is not None and (
        index_projection.shape != (total_rows, index_q_size + index_head_size)
        or index_projection.dtype != torch.bfloat16
        or index_projection.device != dev
        or not index_projection.is_contiguous()
    ):
        return False
    if (
        positions.device != dev
        or positions.dtype not in (torch.int32, torch.int64)
        or positions.ndim not in (1, 2)
        or (positions.ndim == 2 and positions.shape[0] not in (1, 3))
        or positions.shape[-1] < total_rows
        or positions.stride(-1) != 1
        or cos_sin.device != dev
        or cos_sin.dtype != torch.bfloat16
        or cos_sin.ndim != 2
        or not cos_sin.shape[0]
        or cos_sin.shape[1] != rope_dim
        or cos_sin.stride(-1) != 1
    ):
        return False
    if any(
        w.shape != (d,) or w.dtype != torch.bfloat16 or w.device != dev or not w.is_contiguous()
        for w, d in (
            (q_weight, head_size),
            (k_weight, head_size),
            (index_q_weight, index_head_size),
            (index_k_weight, index_head_size),
        )
    ):
        return False
    if (
        k_work_metadata is None
        or k_work_metadata.ndim != 2
        or k_work_metadata.shape[1] != 2
        or not k_work_metadata.shape[0]
        or k_work_metadata.device != dev
        or k_work_metadata.dtype not in (torch.int32, torch.int64)
        or compressed_cache.dtype != torch.int8
        or compressed_cache.ndim != 4
        or compressed_cache.shape[2:] != (1, index_head_size + INT8_C8_SCALE_BYTES)
        or not all(compressed_cache.shape[:2])
        or compressed_cache.device != dev
        or compressed_cache.stride(-1) != 1
        or compressor_state_cache.dtype != torch.bfloat16
        or compressor_state_cache.ndim != 4
        or compressor_state_cache.shape[2:] != (1, index_head_size)
        or compressor_state_cache.shape[1] < compress_ratio - 1
        or not compressor_state_cache.shape[0]
        or compressor_state_cache.device != dev
        or compressor_state_cache.stride(-1) != 1
    ):
        return False
    if rope_position_cache is not None and (
        rope_position_cache.shape != (*compressor_state_cache.shape[:3], 3)
        or rope_position_cache.dtype != torch.int64
        or rope_position_cache.device != dev
        or rope_position_cache.stride(-1) != 1
    ):
        return False
    if (
        compressor_state_table.ndim != 2
        or compressor_state_table.shape[0] < num_requests
        or not compressor_state_table.shape[1]
        or compressor_state_table.device != dev
        or compressor_state_table.dtype not in (torch.int32, torch.int64)
    ):
        return False
    return not any(
        v.ndim != 1
        or v.shape[0] < n
        or v.stride(0) != 1
        or v.device != dev
        or v.dtype not in (torch.int32, torch.int64)
        for v, n in (
            (query_start_loc, num_requests + 1),
            (logical_positions, num_live_tokens),
            (compressed_slots, num_live_tokens),
            (raw_slots, num_live_tokens),
        )
    )


def try_qsa_c8_prepare(
    projection: torch.Tensor,
    *,
    index_projection: torch.Tensor | None,
    positions: torch.Tensor,
    cos_sin: torch.Tensor,
    q_weight: torch.Tensor,
    k_weight: torch.Tensor,
    index_q_weight: torch.Tensor,
    index_k_weight: torch.Tensor,
    gate_output: torch.Tensor,
    compressor_state_cache: torch.Tensor,
    rope_position_cache: torch.Tensor | None,
    compressor_state_table: torch.Tensor,
    raw_slots: torch.Tensor,
    query_start_loc: torch.Tensor,
    logical_positions: torch.Tensor,
    compressed_slots: torch.Tensor,
    k_work_metadata: torch.Tensor | None,
    compressed_cache: torch.Tensor,
    num_live_tokens: int,
    num_q_heads: int,
    num_kv_heads: int,
    head_size: int,
    index_num_q_heads: int,
    index_head_size: int,
    main_eps: float,
    index_q_eps: float,
    index_k_eps: float,
    rope_dim: int,
    compress_ratio: int = 4,
    write_bf16_qkv: bool = True,
    fuse_qli_query: bool = True,
    fuse_main_c8_query: bool = False,
    main_key_cache: torch.Tensor | None = None,
    main_value_cache: torch.Tensor | None = None,
    main_key_scale_cache: torch.Tensor | None = None,
    main_v_scale: torch.Tensor | None = None,
    main_slot_mapping: torch.Tensor | None = None,
) -> (
    tuple[
        torch.Tensor | None,
        torch.Tensor | None,
        tuple[torch.Tensor, torch.Tensor] | None,
        tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None,
    ]
    | None
):
    """Validate and launch single-kernel INT8 C8 pre-indexer + main QKV/cache preparation, or return None."""
    dev = projection.device
    total_rows = projection.shape[0]
    q_size, kv_size = num_q_heads * head_size, num_kv_heads * head_size
    index_q_size = index_num_q_heads * index_head_size
    main_width = 2 * q_size + 2 * kv_size
    expected_w = main_width if index_projection is not None else main_width + index_q_size + index_head_size
    num_requests = query_start_loc.numel() - 1
    if not _is_qsa_c8_prepare_eligible(
        projection,
        index_projection,
        positions,
        cos_sin,
        q_weight,
        k_weight,
        index_q_weight,
        index_k_weight,
        compressor_state_cache,
        rope_position_cache,
        compressor_state_table,
        raw_slots,
        query_start_loc,
        logical_positions,
        compressed_slots,
        k_work_metadata,
        compressed_cache,
        num_live_tokens=num_live_tokens,
        num_q_heads=num_q_heads,
        num_kv_heads=num_kv_heads,
        head_size=head_size,
        index_num_q_heads=index_num_q_heads,
        index_head_size=index_head_size,
        rope_dim=rope_dim,
        compress_ratio=compress_ratio,
        expected_w=expected_w,
    ):
        return None
    assert k_work_metadata is not None

    flat_gate = gate_output.view(total_rows, q_size)
    if not flat_gate.is_contiguous():
        return None

    fuse_main_c8_kv = main_key_cache is not None
    if main_key_cache is not None:
        if any(x is None for x in (main_value_cache, main_key_scale_cache, main_v_scale, main_slot_mapping)):
            return None
        assert (
            main_value_cache is not None
            and main_key_scale_cache is not None
            and main_v_scale is not None
            and main_slot_mapping is not None
        )
        kc_view, vc_view = main_key_cache, main_value_cache
        kv_heads, kv_layout = resolve_qsa_kv_layout(kc_view)
        if kv_layout == "PA_BNBD":
            kc_view, vc_view = kc_view.transpose(1, 2), vc_view.transpose(1, 2)
        slots_flat = main_slot_mapping.reshape(-1)
        if (
            kv_heads != num_kv_heads
            or kc_view.shape[-1] != head_size
            or kc_view.dtype != torch.int8
            or vc_view.dtype != torch.int8
            or vc_view.shape != kc_view.shape
            or kc_view.stride(-1) != 1
            or vc_view.stride(-1) != 1
            or slots_flat.stride(0) != 1
        ):
            return None
        ks_raw = (
            main_key_scale_cache.squeeze(-1)
            if main_key_scale_cache.ndim == 4 and main_key_scale_cache.shape[-1] == 1
            else main_key_scale_cache
        )
        ks_view = ks_raw.transpose(1, 2)
        v_scale_flat = main_v_scale.contiguous().reshape(-1)
        num_store_rows = min(num_live_tokens, slots_flat.shape[0])
        main_page_size = kc_view.shape[1]
        main_capacity = kc_view.shape[0] * main_page_size
        kc_strides, vc_strides, ks_strides = kc_view.stride()[:3], vc_view.stride()[:3], ks_view.stride()
    else:
        kc_view = vc_view = ks_view = v_scale_flat = slots_flat = flat_gate
        num_store_rows, main_page_size, main_capacity = 0, GBSA_PAGE_SIZE, 0
        kc_strides = vc_strides = ks_strides = (0, 0, 0)

    if write_bf16_qkv:
        q_output = torch.empty((total_rows, q_size), dtype=projection.dtype, device=dev)
        kv_output = torch.empty((2, total_rows, kv_size), dtype=projection.dtype, device=dev).transpose(0, 1)
        k_output, v_output = kv_output[:, 0], kv_output[:, 1]
    else:
        q_output = kv_output = None
        k_output = v_output = flat_gate

    if fuse_main_c8_query:
        main_q_codes = torch.empty((num_live_tokens, num_q_heads, head_size), dtype=torch.int8, device=dev)
        main_q_scales = torch.empty((num_live_tokens, num_q_heads), dtype=torch.float32, device=dev)
        c8_query_out: tuple[torch.Tensor, torch.Tensor] | None = (main_q_codes, main_q_scales)
    else:
        main_q_codes = main_q_scales = flat_gate
        c8_query_out = None

    padded_index_heads = qli_padded_query_heads(index_num_q_heads)
    if fuse_qli_query:
        qli_codes = torch.empty((num_live_tokens, padded_index_heads, index_head_size), dtype=torch.int8, device=dev)
        qli_scales = torch.empty((num_live_tokens, padded_index_heads), dtype=torch.float16, device=dev)
        qli_weights = torch.empty_like(qli_scales)
        qli_out: tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None = (qli_codes, qli_scales, qli_weights)
    else:
        qli_codes = qli_scales = qli_weights = flat_gate
        qli_out = None

    raw_keys_view = (
        index_projection[:, index_q_size : index_q_size + index_head_size]
        if index_projection is not None
        else projection[:, main_width + index_q_size : main_width + index_q_size + index_head_size]
    )
    k_work_contig = k_work_metadata.contiguous()
    compressed_key_cache, compressed_scale_cache = qsa_int8_c8_indexer_cache_views(compressed_cache)
    rope_cache_arg = rope_position_cache if rope_position_cache is not None else compressor_state_cache
    pos_stride_axis = 0 if (positions.ndim == 1 or positions.shape[0] == 1) else positions.stride(0)
    core_num = get_qsa_vectorcore_num()
    block_dim = min(core_num, max(total_rows, k_work_contig.shape[0], 1))

    _qsa_c8_prepare_kernel[(block_dim,)](
        projection,
        index_projection if index_projection is not None else projection,
        raw_keys_view,
        q_weight,
        k_weight,
        index_q_weight,
        index_k_weight,
        cos_sin,
        positions,
        q_output if q_output is not None else flat_gate,
        k_output,
        v_output,
        flat_gate,
        main_q_codes,
        main_q_scales,
        kc_view,
        vc_view,
        ks_view,
        v_scale_flat,
        slots_flat,
        qli_codes,
        qli_scales,
        qli_weights,
        compressor_state_cache,
        rope_cache_arg,
        compressor_state_table,
        raw_slots,
        query_start_loc,
        logical_positions,
        compressed_slots,
        k_work_contig,
        compressed_key_cache,
        compressed_scale_cache,
        total_rows,
        num_live_tokens,
        num_store_rows,
        k_work_contig.shape[0],
        num_requests,
        compressor_state_cache.shape[0],
        compressed_key_cache.shape[0] * compressed_key_cache.shape[1],
        main_capacity,
        pos_stride_axis,
        raw_keys_view.stride(0),
        compressor_state_cache.stride(0),
        compressor_state_cache.stride(1),
        rope_cache_arg.stride(0),
        rope_cache_arg.stride(1),
        compressor_state_table.stride(0),
        *kc_strides,
        *vc_strides,
        *ks_strides,
        NUM_Q_HEADS=num_q_heads,
        NUM_KV_HEADS=num_kv_heads,
        NUM_INDEX_Q_HEADS=index_num_q_heads,
        PADDED_INDEX_Q_HEADS=padded_index_heads,
        INPUT_ROW_SIZE=projection.shape[1],
        INDEX_INPUT_ROW_SIZE=index_projection.shape[1] if index_projection is not None else 0,
        MAIN_EPS=main_eps,
        INDEX_EPS=index_q_eps,
        INDEX_K_EPS=index_k_eps,
        ROTARY_CACHE_ROWS=cos_sin.shape[0],
        ROTARY_CACHE_STRIDE=cos_sin.stride(0),
        COMPRESSOR_STATE_SIZE=compressor_state_cache.shape[1],
        LOAD_ROPE_POSITIONS=rope_position_cache is not None,
        COMPRESSED_STRIDE_BLOCK=compressed_key_cache.stride(0),
        COMPRESSED_STRIDE_TOKEN=compressed_key_cache.stride(1),
        COMPRESSED_SCALE_STRIDE_BLOCK=compressed_scale_cache.stride(0),
        COMPRESSED_SCALE_STRIDE_TOKEN=compressed_scale_cache.stride(1),
        COMPRESSED_PAGE_SIZE=compressed_key_cache.shape[1],
        MAIN_PAGE_SIZE=main_page_size,
        SEPARATE_INDEXER_INPUT=index_projection is not None,
        WRITE_BF16_QKV=write_bf16_qkv,
        FUSE_MAIN_C8_QUERY=fuse_main_c8_query,
        FUSE_MAIN_C8_KV_STORE=fuse_main_c8_kv,
        FUSE_QLI_QUERY=fuse_qli_query,
        SCALE_MIN=INT8_C8_SCALE_MIN,
        num_warps=1,
    )
    return q_output, kv_output, c8_query_out, qli_out


__all__ = ["try_qsa_c8_prepare"]
