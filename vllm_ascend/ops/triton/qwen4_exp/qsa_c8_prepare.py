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
from vllm_ascend.ops.triton.qwen4_exp.c8_utils import round_c8_symmetric
from vllm_ascend.ops.triton.qwen4_exp.prepare_qli_query import qli_padded_query_heads
from vllm_ascend.ops.triton.qwen4_exp.qsa_layout import resolve_qsa_kv_layout
from vllm_ascend.ops.triton.triton_utils import extract_slice, get_vectorcore_num, insert_slice

_COMPRESS_RATIO = 4
_MAIN_HEAD_DIM = 256
_INDEX_HEAD_DIM = 128
_ROPE_DIM = 64


@triton.jit
def _load_k_segments(row_ptr, stride, HALF_ROPE: tl.constexpr, TAIL_DIM: tl.constexpr):
    half = tl.arange(0, HALF_ROPE)
    tail = tl.arange(0, TAIL_DIM)
    return (
        tl.load(row_ptr + half * stride).to(tl.float32),
        tl.load(row_ptr + (half + HALF_ROPE) * stride).to(tl.float32),
        tl.load(row_ptr + (tail + 2 * HALF_ROPE) * stride).to(tl.float32),
    )


@triton.jit
def _rotary_half_row(cache_ptr, position, rows: tl.constexpr, stride: tl.constexpr, HALF_ROPE: tl.constexpr):
    clamped = tl.minimum(tl.maximum(position, 0), rows - 1)
    row = cache_ptr + clamped * stride
    offsets = tl.arange(0, HALF_ROPE)
    return tl.load(row + offsets).to(tl.float32), tl.load(row + HALF_ROPE + offsets).to(tl.float32)


@triton.jit(
    do_not_specialize=(
        "total_rows",
        "num_live_tokens",
        "num_store_rows",
        "front_core_num",
        "num_tokens_each_front_core",
        "num_tokens_each_tail_core",
        "num_k_work",
        "num_requests",
        "num_compressor_state_blocks",
        "raw_num_slots",
        "compressed_num_slots",
        "main_capacity",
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
    front_core_num,
    num_tokens_each_front_core,
    num_tokens_each_tail_core,
    num_k_work,
    num_requests,
    num_compressor_state_blocks,
    raw_num_slots,
    compressed_num_slots,
    main_capacity,
    position_stride_axis,
    position_stride_token,
    stride_raw_row,
    stride_compressor_state_block,
    stride_compressor_state_token,
    stride_compressor_state_dim,
    stride_rope_block,
    stride_rope_token,
    stride_rope_dim,
    stride_compressor_state_table_req,
    k_work_stride_row,
    k_work_stride_col,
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
    HEAD_SIZE: tl.constexpr,
    Q_SIZE: tl.constexpr,
    KV_SIZE: tl.constexpr,
    MAIN_EPS: tl.constexpr,
    MROPE_SECTION_H: tl.constexpr,
    MROPE_SECTION_W: tl.constexpr,
    ROPE_DIM: tl.constexpr,
    HALF_ROPE_DIM: tl.constexpr,
    INPUT_ROW_SIZE: tl.constexpr,
    INDEX_INPUT_ROW_SIZE: tl.constexpr,
    OUT_K_STRIDE_TOKEN: tl.constexpr,
    OUT_V_STRIDE_TOKEN: tl.constexpr,
    NUM_INDEX_Q_HEADS: tl.constexpr,
    PADDED_INDEX_Q_HEADS: tl.constexpr,
    INDEX_HEAD_SIZE: tl.constexpr,
    INDEX_Q_SIZE: tl.constexpr,
    INDEX_EPS: tl.constexpr,
    INDEX_K_EPS: tl.constexpr,
    QLI_HEAD_WEIGHT: tl.constexpr,
    ROTARY_CACHE_ROWS: tl.constexpr,
    ROTARY_CACHE_STRIDE: tl.constexpr,
    COMPRESSOR_STATE_SIZE: tl.constexpr,
    LOAD_ROPE_POSITIONS: tl.constexpr,
    COMPRESSED_STRIDE_BLOCK: tl.constexpr,
    COMPRESSED_STRIDE_TOKEN: tl.constexpr,
    COMPRESSED_STRIDE_DIM: tl.constexpr,
    COMPRESSED_SCALE_STRIDE_BLOCK: tl.constexpr,
    COMPRESSED_SCALE_STRIDE_TOKEN: tl.constexpr,
    COMPRESSED_PAGE_SIZE: tl.constexpr,
    COMPRESS_RATIO: tl.constexpr,
    MAIN_PAGE_SIZE: tl.constexpr,
    SEPARATE_INDEXER_INPUT: tl.constexpr,
    WRITE_BF16_QKV: tl.constexpr,
    FUSE_MAIN_C8_QUERY: tl.constexpr,
    FUSE_MAIN_C8_KV_STORE: tl.constexpr,
    FUSE_QLI_QUERY: tl.constexpr,
    QUANT_MAX: tl.constexpr,
    SCALE_MIN: tl.constexpr,
    VALUE_MIN: tl.constexpr = -128.0,
) -> None:
    block_idx = tl.program_id(0)
    num_programs = tl.num_programs(0)

    loop_num = num_tokens_each_front_core
    if block_idx >= front_core_num:
        loop_num = num_tokens_each_tail_core

    block_offset = num_tokens_each_front_core * block_idx
    if block_idx >= front_core_num:
        block_offset = (
            num_tokens_each_front_core * front_core_num + (block_idx - front_core_num) * num_tokens_each_tail_core
        )

    if loop_num > 0:
        q_rmsnorm_weight = tl.load(q_weight_ptr + tl.arange(0, HEAD_SIZE))
        k_rmsnorm_weight = tl.load(k_weight_ptr + tl.arange(0, HEAD_SIZE))
        q_rmsnorm_weight = (q_rmsnorm_weight.to(tl.float32) + 1.0).to(q_rmsnorm_weight.dtype)
        k_rmsnorm_weight = (k_rmsnorm_weight.to(tl.float32) + 1.0).to(k_rmsnorm_weight.dtype)
        if FUSE_QLI_QUERY:
            index_q_rmsnorm_weight = tl.load(index_q_weight_ptr + tl.arange(0, INDEX_HEAD_SIZE)).to(tl.float32) + 1.0
        if FUSE_MAIN_C8_KV_STORE:
            vs_2d = tl.load(main_v_scale_ptr + tl.arange(0, KV_SIZE)).to(tl.float32)

        cos_offsets = tl.arange(0, HALF_ROPE_DIM)
        h_mask = ((cos_offsets % 3) == 1) & (cos_offsets <= 3 * MROPE_SECTION_H)
        w_mask = ((cos_offsets % 3) == 2) & (cos_offsets <= 3 * MROPE_SECTION_W)
        t_mask = ~(h_mask | w_mask)

        for index in range(loop_num):
            token_id = (block_offset + index).to(tl.int64)
            in_q_offset = in_qkv_ptr + token_id * INPUT_ROW_SIZE
            in_q_gate_tensor = (
                tl.load(in_q_offset + tl.arange(0, Q_SIZE + Q_SIZE))
                .to(tl.float32)
                .reshape(NUM_Q_HEADS, HEAD_SIZE * 2)
            )
            in_q_tensor = extract_slice(
                in_q_gate_tensor,
                offsets=(0, 0),
                sizes=(NUM_Q_HEADS, HEAD_SIZE),
                strides=(1, 1),
            )
            in_gate_tensor = extract_slice(
                in_q_gate_tensor,
                offsets=(0, HEAD_SIZE),
                sizes=(NUM_Q_HEADS, HEAD_SIZE),
                strides=(1, 1),
            ).reshape(Q_SIZE)
            tl.store(out_gate_ptr + token_id * Q_SIZE + tl.arange(0, Q_SIZE), in_gate_tensor)

            in_k_offset = in_q_offset + 2 * Q_SIZE
            in_k_tensor = tl.load(in_k_offset + tl.arange(0, KV_SIZE)).to(tl.float32).reshape(NUM_KV_HEADS, HEAD_SIZE)
            in_v_offset = in_k_offset + KV_SIZE
            in_v_tensor = tl.load(in_v_offset + tl.arange(0, KV_SIZE))

            position_row = positions_ptr + token_id * position_stride_token
            t_pos = tl.minimum(tl.maximum(tl.load(position_row), 0), ROTARY_CACHE_ROWS - 1)
            h_pos = tl.minimum(tl.maximum(tl.load(position_row + position_stride_axis), 0), ROTARY_CACHE_ROWS - 1)
            w_pos = tl.minimum(tl.maximum(tl.load(position_row + 2 * position_stride_axis), 0), ROTARY_CACHE_ROWS - 1)
            t_cos_offset = cos_sin_ptr + t_pos.to(tl.int64) * ROTARY_CACHE_STRIDE
            h_cos_offset = cos_sin_ptr + h_pos.to(tl.int64) * ROTARY_CACHE_STRIDE
            w_cos_offset = cos_sin_ptr + w_pos.to(tl.int64) * ROTARY_CACHE_STRIDE

            t_cos = tl.load(t_cos_offset + cos_offsets, mask=t_mask, other=0)
            h_cos = tl.load(h_cos_offset + cos_offsets, mask=h_mask, other=0)
            w_cos = tl.load(w_cos_offset + cos_offsets, mask=w_mask, other=0)
            t_sin = tl.load(t_cos_offset + HALF_ROPE_DIM + cos_offsets, mask=t_mask, other=0)
            h_sin = tl.load(h_cos_offset + HALF_ROPE_DIM + cos_offsets, mask=h_mask, other=0)
            w_sin = tl.load(w_cos_offset + HALF_ROPE_DIM + cos_offsets, mask=w_mask, other=0)

            cos_half = (t_cos + h_cos + w_cos).to(tl.float32).reshape(1, HALF_ROPE_DIM)
            sin_half = (t_sin + h_sin + w_sin).to(tl.float32).reshape(1, HALF_ROPE_DIM)
            cos_tensor = tl.broadcast_to(cos_half, (2, HALF_ROPE_DIM)).reshape(1, ROPE_DIM)
            sin_tensor = tl.broadcast_to(sin_half, (2, HALF_ROPE_DIM)).reshape(1, ROPE_DIM)

            q_var = tl.sum(in_q_tensor * in_q_tensor, axis=1) / HEAD_SIZE
            q_rstd = (1 / tl.sqrt(q_var + MAIN_EPS)).reshape(NUM_Q_HEADS, 1)
            q_normalized = in_q_tensor * q_rstd * q_rmsnorm_weight

            k_var = tl.sum(in_k_tensor * in_k_tensor, axis=1) / HEAD_SIZE
            k_rstd = (1 / tl.sqrt(k_var + MAIN_EPS)).reshape(NUM_KV_HEADS, 1)
            k_normalized = in_k_tensor * k_rstd * k_rmsnorm_weight

            x1 = extract_slice(q_normalized, offsets=(0, 0), sizes=(NUM_Q_HEADS, HALF_ROPE_DIM), strides=(1, 1))
            x2 = extract_slice(
                q_normalized, offsets=(0, HALF_ROPE_DIM), sizes=(NUM_Q_HEADS, HALF_ROPE_DIM), strides=(1, 1)
            )
            cat_x = tl.zeros((NUM_Q_HEADS, ROPE_DIM), dtype=tl.float32)
            cat_x = insert_slice(cat_x, -x2, offsets=(0, 0), sizes=(NUM_Q_HEADS, HALF_ROPE_DIM), strides=(1, 1))
            cat_x = insert_slice(
                cat_x, x1, offsets=(0, HALF_ROPE_DIM), sizes=(NUM_Q_HEADS, HALF_ROPE_DIM), strides=(1, 1)
            )
            orig_q = extract_slice(q_normalized, offsets=(0, 0), sizes=(NUM_Q_HEADS, ROPE_DIM), strides=(1, 1))
            roped_q = cat_x * sin_tensor + orig_q * cos_tensor
            q_normalized = insert_slice(
                q_normalized, roped_q, offsets=(0, 0), sizes=(NUM_Q_HEADS, ROPE_DIM), strides=(1, 1)
            )

            y1 = extract_slice(k_normalized, offsets=(0, 0), sizes=(NUM_KV_HEADS, HALF_ROPE_DIM), strides=(1, 1))
            y2 = extract_slice(
                k_normalized, offsets=(0, HALF_ROPE_DIM), sizes=(NUM_KV_HEADS, HALF_ROPE_DIM), strides=(1, 1)
            )
            cat_y = tl.zeros((NUM_KV_HEADS, ROPE_DIM), dtype=tl.float32)
            cat_y = insert_slice(cat_y, -y2, offsets=(0, 0), sizes=(NUM_KV_HEADS, HALF_ROPE_DIM), strides=(1, 1))
            cat_y = insert_slice(
                cat_y, y1, offsets=(0, HALF_ROPE_DIM), sizes=(NUM_KV_HEADS, HALF_ROPE_DIM), strides=(1, 1)
            )
            orig_k = extract_slice(k_normalized, offsets=(0, 0), sizes=(NUM_KV_HEADS, ROPE_DIM), strides=(1, 1))
            roped_k = cat_y * sin_tensor + orig_k * cos_tensor
            k_normalized = insert_slice(
                k_normalized, roped_k, offsets=(0, 0), sizes=(NUM_KV_HEADS, ROPE_DIM), strides=(1, 1)
            )

            if WRITE_BF16_QKV:
                tl.store(out_q_ptr + token_id * Q_SIZE + tl.arange(0, Q_SIZE), q_normalized.reshape(Q_SIZE))
                tl.store(out_k_ptr + token_id * OUT_K_STRIDE_TOKEN + tl.arange(0, KV_SIZE), k_normalized.reshape(KV_SIZE))
                tl.store(out_v_ptr + token_id * OUT_V_STRIDE_TOKEN + tl.arange(0, KV_SIZE), in_v_tensor)

            if FUSE_MAIN_C8_QUERY:
                if token_id < num_live_tokens:
                    q_vals = q_normalized.to(tl.bfloat16).to(tl.float32)
                    q_sc = tl.maximum(tl.div_rn(tl.max(tl.abs(q_vals), axis=1), QUANT_MAX), SCALE_MIN)
                    q_rnd = round_c8_symmetric(q_vals, q_sc[:, None])
                    q_i8 = tl.minimum(tl.maximum(q_rnd, -QUANT_MAX), QUANT_MAX).to(tl.int8)
                    tl.store(main_q_codes_ptr + token_id * Q_SIZE + tl.arange(0, Q_SIZE), q_i8.reshape(Q_SIZE))
                    tl.store(main_q_scales_ptr + token_id * NUM_Q_HEADS + tl.arange(0, NUM_Q_HEADS), q_sc)

            if FUSE_MAIN_C8_KV_STORE:
                if token_id < num_store_rows:
                    main_slot = tl.load(main_slots_ptr + token_id).to(tl.int64)
                    if (main_slot >= 0) & (main_slot < main_capacity):
                        page = main_slot // MAIN_PAGE_SIZE
                        page_tok = main_slot % MAIN_PAGE_SIZE
                        k_vals = k_normalized.to(tl.bfloat16).to(tl.float32)
                        v_vals_flat = in_v_tensor.to(tl.float32)
                        d_idx = tl.arange(0, HEAD_SIZE)
                        for kv_h in tl.static_range(NUM_KV_HEADS):
                            k_h = extract_slice(
                                k_vals, offsets=(kv_h, 0), sizes=(1, HEAD_SIZE), strides=(1, 1)
                            ).reshape(HEAD_SIZE)
                            k_sc = tl.maximum(tl.div_rn(tl.max(tl.abs(k_h), 0), QUANT_MAX), SCALE_MIN)
                            k_q = tl.minimum(tl.maximum(round_c8_symmetric(k_h, k_sc), -QUANT_MAX), QUANT_MAX).to(
                                tl.int8
                            )
                            v_h = extract_slice(
                                v_vals_flat, offsets=(kv_h * HEAD_SIZE,), sizes=(HEAD_SIZE,), strides=(1,)
                            )
                            vs_h = extract_slice(vs_2d, offsets=(kv_h * HEAD_SIZE,), sizes=(HEAD_SIZE,), strides=(1,))
                            v_q = tl.extra.cann.libdevice.nearbyint(tl.div_rn(v_h, vs_h))
                            v_q = tl.minimum(tl.maximum(v_q, VALUE_MIN), QUANT_MAX).to(tl.int8)
                            tl.store(
                                main_key_cache_ptr
                                + page * stride_kc_page
                                + page_tok * stride_kc_token
                                + kv_h * stride_kc_head
                                + d_idx,
                                k_q,
                            )
                            tl.store(
                                main_value_cache_ptr
                                + page * stride_vc_page
                                + page_tok * stride_vc_token
                                + kv_h * stride_vc_head
                                + d_idx,
                                v_q,
                            )
                            tl.store(
                                main_key_scales_ptr
                                + page * stride_ks_page
                                + page_tok * stride_ks_token
                                + kv_h * stride_ks_head,
                                k_sc,
                            )

            if FUSE_QLI_QUERY:
                if token_id < num_live_tokens:
                    if SEPARATE_INDEXER_INPUT:
                        index_q_offset = index_projection_ptr + token_id * INDEX_INPUT_ROW_SIZE
                    else:
                        index_q_offset = in_q_offset + 2 * Q_SIZE + 2 * KV_SIZE
                    index_q_tensor = (
                        tl.load(index_q_offset + tl.arange(0, INDEX_Q_SIZE))
                        .to(tl.float32)
                        .reshape(NUM_INDEX_Q_HEADS, INDEX_HEAD_SIZE)
                    )
                    index_var = tl.sum(index_q_tensor * index_q_tensor, axis=1) / INDEX_HEAD_SIZE
                    index_rstd = tl.rsqrt(index_var + INDEX_EPS).reshape(NUM_INDEX_Q_HEADS, 1)
                    index_normalized = (index_q_tensor * index_rstd * index_q_rmsnorm_weight).to(tl.bfloat16)
                    index_first = extract_slice(
                        index_normalized, offsets=(0, 0), sizes=(NUM_INDEX_Q_HEADS, HALF_ROPE_DIM), strides=(1, 1)
                    )
                    index_second = extract_slice(
                        index_normalized,
                        offsets=(0, HALF_ROPE_DIM),
                        sizes=(NUM_INDEX_Q_HEADS, HALF_ROPE_DIM),
                        strides=(1, 1),
                    )
                    index_first_cos = (index_first * cos_half).to(tl.bfloat16)
                    index_second_sin = (index_second * sin_half).to(tl.bfloat16)
                    index_second_cos = (index_second * cos_half).to(tl.bfloat16)
                    index_first_sin = (index_first * sin_half).to(tl.bfloat16)
                    index_rotary = tl.zeros((NUM_INDEX_Q_HEADS, ROPE_DIM), dtype=tl.bfloat16)
                    index_rotary = insert_slice(
                        index_rotary,
                        (index_first_cos - index_second_sin).to(tl.bfloat16),
                        offsets=(0, 0),
                        sizes=(NUM_INDEX_Q_HEADS, HALF_ROPE_DIM),
                        strides=(1, 1),
                    )
                    index_rotary = insert_slice(
                        index_rotary,
                        (index_second_cos + index_first_sin).to(tl.bfloat16),
                        offsets=(0, HALF_ROPE_DIM),
                        sizes=(NUM_INDEX_Q_HEADS, HALF_ROPE_DIM),
                        strides=(1, 1),
                    )
                    index_normalized = insert_slice(
                        index_normalized,
                        index_rotary,
                        offsets=(0, 0),
                        sizes=(NUM_INDEX_Q_HEADS, ROPE_DIM),
                        strides=(1, 1),
                    )
                    iq_vals = index_normalized.to(tl.float32)
                    iq_sc = tl.maximum(tl.div_rn(tl.max(tl.abs(iq_vals), axis=1), QUANT_MAX), SCALE_MIN)
                    iq_i8 = tl.minimum(
                        tl.maximum(round_c8_symmetric(iq_vals, iq_sc[:, None]), -QUANT_MAX), QUANT_MAX
                    ).to(tl.int8)
                    qli_code_base = qli_q_codes_ptr + token_id * (PADDED_INDEX_Q_HEADS * INDEX_HEAD_SIZE)
                    qli_meta_base = token_id * PADDED_INDEX_Q_HEADS
                    if NUM_INDEX_Q_HEADS == PADDED_INDEX_Q_HEADS:
                        tl.store(
                            qli_code_base + tl.arange(0, PADDED_INDEX_Q_HEADS * INDEX_HEAD_SIZE),
                            iq_i8.reshape(PADDED_INDEX_Q_HEADS * INDEX_HEAD_SIZE),
                        )
                        tl.store(
                            qli_q_scales_ptr + qli_meta_base + tl.arange(0, PADDED_INDEX_Q_HEADS),
                            iq_sc.to(tl.float16),
                        )
                        tl.store(
                            qli_weights_ptr + qli_meta_base + tl.arange(0, PADDED_INDEX_Q_HEADS),
                            tl.full((PADDED_INDEX_Q_HEADS,), QLI_HEAD_WEIGHT, dtype=tl.float16),
                        )
                    else:
                        tl.store(
                            qli_code_base + tl.arange(0, PADDED_INDEX_Q_HEADS * INDEX_HEAD_SIZE),
                            tl.zeros((PADDED_INDEX_Q_HEADS * INDEX_HEAD_SIZE,), dtype=tl.int8),
                        )
                        tl.store(
                            qli_code_base + tl.arange(0, NUM_INDEX_Q_HEADS * INDEX_HEAD_SIZE),
                            iq_i8.reshape(NUM_INDEX_Q_HEADS * INDEX_HEAD_SIZE),
                        )
                        padded_heads = tl.arange(0, PADDED_INDEX_Q_HEADS)
                        tl.store(
                            qli_q_scales_ptr + qli_meta_base + padded_heads,
                            tl.full((PADDED_INDEX_Q_HEADS,), 1.0, dtype=tl.float16),
                        )
                        tl.store(
                            qli_q_scales_ptr + qli_meta_base + tl.arange(0, NUM_INDEX_Q_HEADS),
                            iq_sc.to(tl.float16),
                        )
                        padded_w = tl.where(padded_heads < NUM_INDEX_Q_HEADS, QLI_HEAD_WEIGHT, 0.0).to(tl.float16)
                        tl.store(qli_weights_ptr + qli_meta_base + padded_heads, padded_w)

    INDEX_TAIL_DIM: tl.constexpr = INDEX_HEAD_SIZE - ROPE_DIM
    MROPE_AXES: tl.constexpr = 3
    if block_idx < num_k_work:
        w_lo, w_hi, w_tail = _load_k_segments(index_k_weight_ptr, 1, HALF_ROPE_DIM, INDEX_TAIL_DIM)
        dims_k = tl.arange(0, INDEX_HEAD_SIZE)
        for work_id in range(block_idx, num_k_work, num_programs):
            request = tl.load(k_work_metadata_ptr + work_id * k_work_stride_row).to(tl.int64)
            work_in_request = tl.load(k_work_metadata_ptr + work_id * k_work_stride_row + k_work_stride_col).to(
                tl.int64
            )
            if (request >= 0) & (request < num_requests) & (work_in_request >= 0):
                query_start = tl.load(query_start_loc_ptr + request).to(tl.int64)
                query_end = tl.load(query_start_loc_ptr + request + 1).to(tl.int64)
                query_len = query_end - query_start
                if (query_len > 0) & (query_start >= 0) & (query_end <= num_live_tokens):
                    chunk_end = tl.load(logical_positions_ptr + query_end - 1).to(tl.int64)
                    if chunk_end >= 0:
                        chunk_start = chunk_end - query_len + 1
                        num_groups = (chunk_end + 1) // COMPRESS_RATIO - chunk_start // COMPRESS_RATIO
                        if work_in_request < num_groups:
                            first_boundary = ((chunk_start + COMPRESS_RATIO) // COMPRESS_RATIO) * COMPRESS_RATIO - 1
                            target_end = first_boundary + work_in_request * COMPRESS_RATIO
                            row = query_start + target_end - chunk_start
                            if (row >= query_start) & (row < query_end) & (row < num_live_tokens):
                                slot = tl.load(compressed_slots_ptr + row).to(tl.int64)
                                if (slot >= 0) & (slot < compressed_num_slots):
                                    end_position = tl.load(logical_positions_ptr + row).to(tl.int64)
                                    valid = end_position >= COMPRESS_RATIO - 1
                                    lo = tl.zeros((HALF_ROPE_DIM,), tl.bfloat16)
                                    hi = tl.zeros((HALF_ROPE_DIM,), tl.bfloat16)
                                    tail = tl.zeros((INDEX_TAIL_DIM,), tl.bfloat16)
                                    if valid:
                                        row_chunk_start = end_position - (row - query_start)
                                        first = end_position - COMPRESS_RATIO + 1
                                        read_state = (work_in_request == 0) & (first < row_chunk_start)
                                        state_block = tl.load(
                                            compressor_state_table_ptr + request * stride_compressor_state_table_req,
                                            mask=read_state,
                                            other=-1,
                                        ).to(tl.int64)
                                        state_valid = (
                                            (work_in_request == 0)
                                            & (state_block >= 0)
                                            & (state_block < num_compressor_state_blocks)
                                        )
                                        acc_lo = tl.zeros((HALF_ROPE_DIM,), tl.float32)
                                        acc_hi = tl.zeros((HALF_ROPE_DIM,), tl.float32)
                                        acc_tail = tl.zeros((INDEX_TAIL_DIM,), tl.float32)
                                        for tap in tl.static_range(COMPRESS_RATIO):
                                            position = first + tap
                                            raw_row = query_start + position - row_chunk_start
                                            if position >= row_chunk_start:
                                                if (
                                                    (raw_row >= query_start)
                                                    & (raw_row < query_end)
                                                    & (raw_row < num_live_tokens)
                                                ):
                                                    source_base = raw_keys_ptr + raw_row * stride_raw_row
                                                    a, b, c = _load_k_segments(
                                                        source_base, 1, HALF_ROPE_DIM, INDEX_TAIL_DIM
                                                    )
                                                    acc_lo += a
                                                    acc_hi += b
                                                    acc_tail += c
                                            elif state_valid:
                                                state_row = (
                                                    compressor_state_cache_ptr
                                                    + state_block * stride_compressor_state_block
                                                    + (position % COMPRESSOR_STATE_SIZE) * stride_compressor_state_token
                                                )
                                                a, b, c = _load_k_segments(
                                                    state_row,
                                                    stride_compressor_state_dim,
                                                    HALF_ROPE_DIM,
                                                    INDEX_TAIL_DIM,
                                                )
                                                acc_lo += a
                                                acc_hi += b
                                                acc_tail += c

                                        pooled_lo = (acc_lo / COMPRESS_RATIO).to(tl.bfloat16).to(tl.float32)
                                        pooled_hi = (acc_hi / COMPRESS_RATIO).to(tl.bfloat16).to(tl.float32)
                                        pooled_tail = (acc_tail / COMPRESS_RATIO).to(tl.bfloat16).to(tl.float32)
                                        pooled = tl.full((1, INDEX_HEAD_SIZE), 0.0, tl.float32)
                                        pooled = insert_slice(
                                            pooled,
                                            pooled_lo[None, :],
                                            offsets=(0, 0),
                                            sizes=(1, HALF_ROPE_DIM),
                                            strides=(1, 1),
                                        )
                                        pooled = insert_slice(
                                            pooled,
                                            pooled_hi[None, :],
                                            offsets=(0, HALF_ROPE_DIM),
                                            sizes=(1, HALF_ROPE_DIM),
                                            strides=(1, 1),
                                        )
                                        pooled = insert_slice(
                                            pooled,
                                            pooled_tail[None, :],
                                            offsets=(0, ROPE_DIM),
                                            sizes=(1, INDEX_TAIL_DIM),
                                            strides=(1, 1),
                                        )
                                        sum_sq = tl.sum(pooled * pooled, axis=1)
                                        scale = tl.rsqrt(sum_sq / INDEX_HEAD_SIZE + INDEX_K_EPS)
                                        n_lo = (pooled_lo * scale * (1.0 + w_lo)).to(tl.bfloat16).to(tl.float32)
                                        n_hi = (pooled_hi * scale * (1.0 + w_hi)).to(tl.bfloat16).to(tl.float32)
                                        tail = (pooled_tail * scale * (1.0 + w_tail)).to(tl.bfloat16)

                                        if LOAD_ROPE_POSITIONS:
                                            pos_0 = tl.full((), 0, tl.int64)
                                            pos_1 = tl.full((), 0, tl.int64)
                                            pos_2 = tl.full((), 0, tl.int64)
                                            if first >= row_chunk_start:
                                                raw_row = query_start + first - row_chunk_start
                                                if (
                                                    (raw_row >= query_start)
                                                    & (raw_row < query_end)
                                                    & (raw_row < num_live_tokens)
                                                ):
                                                    pos_base = positions_ptr + raw_row * position_stride_token
                                                    pos_0 = tl.load(pos_base).to(tl.int64)
                                                    pos_1 = tl.load(pos_base + position_stride_axis).to(tl.int64)
                                                    pos_2 = tl.load(pos_base + 2 * position_stride_axis).to(tl.int64)
                                            elif state_valid:
                                                pos_base = (
                                                    rope_cache_ptr
                                                    + state_block * stride_rope_block
                                                    + (first % COMPRESSOR_STATE_SIZE) * stride_rope_token
                                                )
                                                pos_0 = tl.load(pos_base).to(tl.int64)
                                                pos_1 = tl.load(pos_base + stride_rope_dim).to(tl.int64)
                                                pos_2 = tl.load(pos_base + 2 * stride_rope_dim).to(tl.int64)
                                            cos, sin = _rotary_half_row(
                                                cos_sin_ptr,
                                                pos_0,
                                                ROTARY_CACHE_ROWS,
                                                ROTARY_CACHE_STRIDE,
                                                HALF_ROPE_DIM,
                                            )
                                            lane = tl.arange(0, HALF_ROPE_DIM)
                                            if pos_1 != pos_0:
                                                cos_h, sin_h = _rotary_half_row(
                                                    cos_sin_ptr,
                                                    pos_1,
                                                    ROTARY_CACHE_ROWS,
                                                    ROTARY_CACHE_STRIDE,
                                                    HALF_ROPE_DIM,
                                                )
                                                h_m = lane % MROPE_AXES == 1
                                                cos, sin = tl.where(h_m, cos_h, cos), tl.where(h_m, sin_h, sin)
                                            if pos_2 != pos_0:
                                                cos_w, sin_w = _rotary_half_row(
                                                    cos_sin_ptr,
                                                    pos_2,
                                                    ROTARY_CACHE_ROWS,
                                                    ROTARY_CACHE_STRIDE,
                                                    HALF_ROPE_DIM,
                                                )
                                                w_m = lane % MROPE_AXES == 2
                                                cos, sin = tl.where(w_m, cos_w, cos), tl.where(w_m, sin_w, sin)
                                        else:
                                            cos, sin = _rotary_half_row(
                                                cos_sin_ptr,
                                                first,
                                                ROTARY_CACHE_ROWS,
                                                ROTARY_CACHE_STRIDE,
                                                HALF_ROPE_DIM,
                                            )

                                        lo_cos = (n_lo * cos).to(tl.bfloat16).to(tl.float32)
                                        hi_cos = (n_hi * cos).to(tl.bfloat16).to(tl.float32)
                                        lo_sin = (n_lo * sin).to(tl.bfloat16).to(tl.float32)
                                        hi_sin = (n_hi * sin).to(tl.bfloat16).to(tl.float32)
                                        lo = (lo_cos - hi_sin).to(tl.bfloat16)
                                        hi = (hi_cos + lo_sin).to(tl.bfloat16)

                                    dst_block = slot // COMPRESSED_PAGE_SIZE
                                    dst_token = slot % COMPRESSED_PAGE_SIZE
                                    destination = (
                                        compressed_cache_ptr
                                        + dst_block * COMPRESSED_STRIDE_BLOCK
                                        + dst_token * COMPRESSED_STRIDE_TOKEN
                                    )
                                    out_f32 = tl.full((1, INDEX_HEAD_SIZE), 0.0, tl.float32)
                                    out_f32 = insert_slice(
                                        out_f32,
                                        lo.to(tl.float32)[None, :],
                                        offsets=(0, 0),
                                        sizes=(1, HALF_ROPE_DIM),
                                        strides=(1, 1),
                                    )
                                    out_f32 = insert_slice(
                                        out_f32,
                                        hi.to(tl.float32)[None, :],
                                        offsets=(0, HALF_ROPE_DIM),
                                        sizes=(1, HALF_ROPE_DIM),
                                        strides=(1, 1),
                                    )
                                    out_f32 = insert_slice(
                                        out_f32,
                                        tail.to(tl.float32)[None, :],
                                        offsets=(0, ROPE_DIM),
                                        sizes=(1, INDEX_TAIL_DIM),
                                        strides=(1, 1),
                                    )
                                    row_scale = tl.maximum(
                                        tl.div_rn(tl.max(tl.abs(out_f32), axis=1), QUANT_MAX), SCALE_MIN
                                    )
                                    q_codes = tl.minimum(
                                        tl.maximum(round_c8_symmetric(out_f32, row_scale[:, None]), -QUANT_MAX),
                                        QUANT_MAX,
                                    ).to(tl.int8)
                                    tl.store(destination + dims_k[None, :] * COMPRESSED_STRIDE_DIM, q_codes)
                                    scale_dst = (
                                        compressed_scale_cache_ptr
                                        + dst_block * COMPRESSED_SCALE_STRIDE_BLOCK
                                        + dst_token * COMPRESSED_SCALE_STRIDE_TOKEN
                                    )
                                    tl.store(scale_dst + tl.arange(0, 1), row_scale.to(tl.float16))

                    if work_in_request == 0:
                        # Retire all historical ring-buffer reads on this core before overwriting the same ring.
                        tl.debug_barrier()
                        num_state_rows = tl.minimum(query_len, COMPRESSOR_STATE_SIZE)
                        for state_offset in range(num_state_rows):
                            raw_token = query_end - num_state_rows + state_offset
                            if (raw_token >= query_start) & (raw_token < query_end) & (raw_token < num_live_tokens):
                                raw_slot = tl.load(raw_slots_ptr + raw_token).to(tl.int64)
                                if (raw_slot >= 0) & (raw_slot < raw_num_slots):
                                    r_block = raw_slot // COMPRESSOR_STATE_SIZE
                                    r_tok = raw_slot % COMPRESSOR_STATE_SIZE
                                    raw_k_vec = tl.load(raw_keys_ptr + raw_token * stride_raw_row + dims_k)
                                    tl.store(
                                        compressor_state_cache_ptr
                                        + r_block * stride_compressor_state_block
                                        + r_tok * stride_compressor_state_token
                                        + dims_k * stride_compressor_state_dim,
                                        raw_k_vec,
                                    )
                                    if LOAD_ROPE_POSITIONS:
                                        pos_src = positions_ptr + raw_token * position_stride_token
                                        p0 = tl.load(pos_src).to(tl.int64)
                                        p1 = tl.load(pos_src + position_stride_axis).to(tl.int64)
                                        p2 = tl.load(pos_src + 2 * position_stride_axis).to(tl.int64)
                                        rope_dst = (
                                            rope_cache_ptr
                                            + r_block * stride_rope_block
                                            + r_tok * stride_rope_token
                                        )
                                        tl.store(rope_dst, p0)
                                        tl.store(rope_dst + stride_rope_dim, p1)
                                        tl.store(rope_dst + 2 * stride_rope_dim, p2)


def can_run_qsa_c8_prepare(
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
) -> bool:
    """Validate shapes, dtypes, strides, and power-of-two head tiles for ``qsa_c8_prepare``."""
    if (
        not HAS_TRITON
        or projection.device.type != "npu"
        or num_live_tokens <= 0
        or num_live_tokens > projection.shape[0]
        or head_size != _MAIN_HEAD_DIM
        or index_head_size != _INDEX_HEAD_DIM
        or rope_dim != _ROPE_DIM
        or compress_ratio != _COMPRESS_RATIO
        or num_q_heads <= 0
        or num_kv_heads <= 0
        or index_num_q_heads <= 0
        or (num_q_heads & (num_q_heads - 1)) != 0
        or (num_kv_heads & (num_kv_heads - 1)) != 0
        or (index_num_q_heads & (index_num_q_heads - 1)) != 0
    ):
        return False
    q_size = num_q_heads * head_size
    kv_size = num_kv_heads * head_size
    index_q_size = index_num_q_heads * index_head_size
    main_width = 2 * q_size + 2 * kv_size
    expected_width = main_width if index_projection is not None else main_width + index_q_size + index_head_size
    if (
        projection.dtype != torch.bfloat16
        or projection.ndim != 2
        or not projection.is_contiguous()
        or projection.shape[1] != expected_width
    ):
        return False
    if index_projection is not None and (
        index_projection.shape != (projection.shape[0], index_q_size + index_head_size)
        or index_projection.dtype != torch.bfloat16
        or index_projection.device != projection.device
        or not index_projection.is_contiguous()
    ):
        return False
    if (
        positions.device != projection.device
        or positions.dtype not in (torch.int32, torch.int64)
        or positions.shape[-1] < projection.shape[0]
        or (positions.ndim == 2 and positions.shape[0] not in (1, 3))
        or positions.ndim not in (1, 2)
    ):
        return False
    if (
        cos_sin.device != projection.device
        or cos_sin.dtype != torch.bfloat16
        or cos_sin.ndim != 2
        or cos_sin.shape[0] <= 0
        or cos_sin.shape[1] != rope_dim
        or cos_sin.stride(-1) != 1
    ):
        return False
    for weight, width in (
        (q_weight, head_size),
        (k_weight, head_size),
        (index_q_weight, index_head_size),
        (index_k_weight, index_head_size),
    ):
        if (
            weight.shape != (width,)
            or weight.dtype != torch.bfloat16
            or weight.device != projection.device
            or not weight.is_contiguous()
        ):
            return False
    if (
        k_work_metadata is None
        or k_work_metadata.ndim != 2
        or k_work_metadata.shape[1] != 2
        or k_work_metadata.shape[0] <= 0
        or k_work_metadata.device != projection.device
        or k_work_metadata.dtype not in (torch.int32, torch.int64)
    ):
        return False
    if (
        compressed_cache.dtype != torch.int8
        or compressed_cache.ndim != 4
        or compressed_cache.shape[2:] != (1, index_head_size + INT8_C8_SCALE_BYTES)
        or not compressed_cache.shape[0]
        or not compressed_cache.shape[1]
        or compressed_cache.device != projection.device
        or compressed_cache.stride(-1) != 1
    ):
        return False
    if (
        compressor_state_cache.dtype != torch.bfloat16
        or compressor_state_cache.ndim != 4
        or compressor_state_cache.shape[2:] != (1, index_head_size)
        or compressor_state_cache.shape[1] < compress_ratio - 1
        or not compressor_state_cache.shape[0]
        or compressor_state_cache.device != projection.device
        or compressor_state_cache.stride(-1) != 1
    ):
        return False
    if rope_position_cache is not None and (
        rope_position_cache.shape != (*compressor_state_cache.shape[:3], 3)
        or rope_position_cache.dtype != torch.int64
        or rope_position_cache.device != projection.device
    ):
        return False
    num_requests = query_start_loc.numel() - 1
    if (
        num_requests < 1
        or compressor_state_table.ndim != 2
        or compressor_state_table.shape[0] < num_requests
        or not compressor_state_table.shape[1]
        or compressor_state_table.device != projection.device
        or compressor_state_table.dtype not in (torch.int32, torch.int64)
    ):
        return False
    for vec, min_len in (
        (query_start_loc, num_requests + 1),
        (logical_positions, num_live_tokens),
        (compressed_slots, num_live_tokens),
        (raw_slots, num_live_tokens),
    ):
        if (
            vec.ndim != 1
            or vec.shape[0] < min_len
            or vec.stride(0) != 1
            or vec.device != projection.device
            or vec.dtype not in (torch.int32, torch.int64)
        ):
            return False
    return True


def qsa_c8_prepare(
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
    k_work_metadata: torch.Tensor,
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
    mrope_section: list[int],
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
) -> tuple[
    torch.Tensor | None,
    torch.Tensor | None,
    tuple[torch.Tensor, torch.Tensor] | None,
    tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None,
]:
    """Run main QKV norm/MRoPE/gate, optional main C8 Q/KV quant, QLI Q quant, and Indexer K compression+ring commit."""
    total_rows = projection.shape[0]
    q_size = num_q_heads * head_size
    kv_size = num_kv_heads * head_size
    index_q_size = index_num_q_heads * index_head_size
    main_width = 2 * q_size + 2 * kv_size
    flat_gate = gate_output.view(total_rows, q_size)
    if not flat_gate.is_contiguous():
        raise ValueError("Fused QSA C8 prepare requires a contiguous gate buffer")

    if write_bf16_qkv:
        q_output = torch.empty((total_rows, q_size), dtype=projection.dtype, device=projection.device)
        kv_output = torch.empty((2, total_rows, kv_size), dtype=projection.dtype, device=projection.device).transpose(
            0, 1
        )
        k_output = kv_output[:, 0]
        v_output = kv_output[:, 1]
        out_k_stride = k_output.stride(0)
        out_v_stride = v_output.stride(0)
    else:
        q_output = kv_output = None
        k_output = v_output = flat_gate
        out_k_stride = out_v_stride = q_size

    if fuse_main_c8_query:
        main_q_codes = torch.empty((num_live_tokens, num_q_heads, head_size), dtype=torch.int8, device=projection.device)
        main_q_scales = torch.empty((num_live_tokens, num_q_heads), dtype=torch.float32, device=projection.device)
        c8_query_out: tuple[torch.Tensor, torch.Tensor] | None = (main_q_codes, main_q_scales)
    else:
        main_q_codes = main_q_scales = flat_gate
        c8_query_out = None

    padded_index_heads = qli_padded_query_heads(index_num_q_heads)
    if fuse_qli_query:
        qli_codes = torch.empty(
            (num_live_tokens, padded_index_heads, index_head_size), dtype=torch.int8, device=projection.device
        )
        qli_scales = torch.empty((num_live_tokens, padded_index_heads), dtype=torch.float16, device=projection.device)
        qli_weights = torch.empty_like(qli_scales)
        qli_out: tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None = (qli_codes, qli_scales, qli_weights)
    else:
        qli_codes = qli_scales = qli_weights = flat_gate
        qli_out = None

    fuse_main_c8_kv = main_key_cache is not None
    if fuse_main_c8_kv:
        if (
            main_value_cache is None
            or main_key_scale_cache is None
            or main_v_scale is None
            or main_slot_mapping is None
        ):
            raise ValueError("Fused QSA C8 main KV store requires caches, scales, and slot_mapping")
        kc_view, vc_view = main_key_cache, main_value_cache
        kv_heads, kv_layout = resolve_qsa_kv_layout(kc_view)
        if kv_layout == "PA_BNBD":
            kc_view = kc_view.transpose(1, 2)
            vc_view = vc_view.transpose(1, 2)
        if (
            kv_heads != num_kv_heads
            or kc_view.shape[-1] != head_size
            or kc_view.dtype != torch.int8
            or vc_view.dtype != torch.int8
            or vc_view.shape != kc_view.shape
            or kc_view.stride(-1) != 1
            or vc_view.stride(-1) != 1
        ):
            raise ValueError("Incompatible INT8 C8 KV cache layout for fused prepare")
        slots_flat = main_slot_mapping.reshape(-1)
        if slots_flat.stride(0) != 1:
            raise ValueError("Fused QSA C8 prepare requires contiguous slot_mapping")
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
        kc_strides = kc_view.stride()[:3]
        vc_strides = vc_view.stride()[:3]
        ks_strides = ks_view.stride()
    else:
        kc_view = vc_view = ks_view = v_scale_flat = slots_flat = flat_gate
        num_store_rows = 0
        main_page_size = 128
        main_capacity = 0
        kc_strides = vc_strides = ks_strides = (0, 0, 0)

    raw_keys_view = (
        index_projection[:, index_q_size : index_q_size + index_head_size]
        if index_projection is not None
        else projection[:, main_width + index_q_size : main_width + index_q_size + index_head_size]
    )
    compressed_key_cache, compressed_scale_cache = qsa_int8_c8_indexer_cache_views(compressed_cache)
    load_rope_positions = rope_position_cache is not None
    rope_cache_arg = rope_position_cache if rope_position_cache is not None else compressor_state_cache

    pos_stride_axis = 0 if (positions.ndim == 1 or positions.shape[0] == 1) else positions.stride(0)
    pos_stride_token = positions.stride(-1)

    core_num = get_vectorcore_num()
    front_core_num = (total_rows % core_num) if total_rows > 0 else core_num
    if front_core_num == 0:
        front_core_num = core_num
    num_tokens_each_front_core = (total_rows + core_num - 1) // core_num
    num_tokens_each_tail_core = total_rows // core_num
    num_k_work = k_work_metadata.shape[0]
    block_dim = min(core_num, max(min(core_num, total_rows), num_k_work, 1))
    num_requests = query_start_loc.numel() - 1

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
        k_work_metadata,
        compressed_key_cache,
        compressed_scale_cache,
        total_rows,
        num_live_tokens,
        num_store_rows,
        front_core_num,
        num_tokens_each_front_core,
        num_tokens_each_tail_core,
        num_k_work,
        num_requests,
        compressor_state_cache.shape[0],
        compressor_state_cache.shape[0] * compressor_state_cache.shape[1],
        compressed_key_cache.shape[0] * compressed_key_cache.shape[1],
        main_capacity,
        pos_stride_axis,
        pos_stride_token,
        raw_keys_view.stride(0),
        compressor_state_cache.stride(0),
        compressor_state_cache.stride(1),
        compressor_state_cache.stride(3),
        rope_cache_arg.stride(0),
        rope_cache_arg.stride(1),
        rope_cache_arg.stride(3),
        compressor_state_table.stride(0),
        k_work_metadata.stride(0),
        k_work_metadata.stride(1),
        *kc_strides,
        *vc_strides,
        *ks_strides,
        NUM_Q_HEADS=num_q_heads,
        NUM_KV_HEADS=num_kv_heads,
        HEAD_SIZE=head_size,
        Q_SIZE=q_size,
        KV_SIZE=kv_size,
        MAIN_EPS=main_eps,
        MROPE_SECTION_H=mrope_section[1],
        MROPE_SECTION_W=mrope_section[2],
        ROPE_DIM=rope_dim,
        HALF_ROPE_DIM=rope_dim // 2,
        INPUT_ROW_SIZE=projection.shape[1],
        INDEX_INPUT_ROW_SIZE=index_projection.shape[1] if index_projection is not None else 0,
        OUT_K_STRIDE_TOKEN=out_k_stride,
        OUT_V_STRIDE_TOKEN=out_v_stride,
        NUM_INDEX_Q_HEADS=index_num_q_heads,
        PADDED_INDEX_Q_HEADS=padded_index_heads,
        INDEX_HEAD_SIZE=index_head_size,
        INDEX_Q_SIZE=index_q_size,
        INDEX_EPS=index_q_eps,
        INDEX_K_EPS=index_k_eps,
        QLI_HEAD_WEIGHT=1.0 / math.sqrt(index_head_size),
        ROTARY_CACHE_ROWS=cos_sin.shape[0],
        ROTARY_CACHE_STRIDE=cos_sin.stride(0),
        COMPRESSOR_STATE_SIZE=compressor_state_cache.shape[1],
        LOAD_ROPE_POSITIONS=load_rope_positions,
        COMPRESSED_STRIDE_BLOCK=compressed_key_cache.stride(0),
        COMPRESSED_STRIDE_TOKEN=compressed_key_cache.stride(1),
        COMPRESSED_STRIDE_DIM=compressed_key_cache.stride(3),
        COMPRESSED_SCALE_STRIDE_BLOCK=compressed_scale_cache.stride(0),
        COMPRESSED_SCALE_STRIDE_TOKEN=compressed_scale_cache.stride(1),
        COMPRESSED_PAGE_SIZE=compressed_key_cache.shape[1],
        COMPRESS_RATIO=compress_ratio,
        MAIN_PAGE_SIZE=main_page_size,
        SEPARATE_INDEXER_INPUT=index_projection is not None,
        WRITE_BF16_QKV=write_bf16_qkv,
        FUSE_MAIN_C8_QUERY=fuse_main_c8_query,
        FUSE_MAIN_C8_KV_STORE=fuse_main_c8_kv,
        FUSE_QLI_QUERY=fuse_qli_query,
        QUANT_MAX=float(INT8_C8_QUANT_MAX),
        SCALE_MIN=INT8_C8_SCALE_MIN,
        num_warps=1,
    )
    return q_output, kv_output, c8_query_out, qli_out


__all__ = [
    "can_run_qsa_c8_prepare",
    "qsa_c8_prepare",
]
