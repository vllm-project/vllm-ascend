# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Fused QSA support kernels used around the CANN LI-v2 and GBSA path."""

from __future__ import annotations

import torch
from vllm.triton_utils import HAS_TRITON, tl, triton

from vllm_ascend.ops.triton.qwen4_exp.qsa_layout import (
    GBSA_PAGE_SIZE,
    MXFP8_GROUP_SIZE,
    MXFP8_HEAD_DIM,
    resolve_qsa_kv_layout,
)
from vllm_ascend.ops.triton.triton_utils import (
    extract_slice,
    get_vectorcore_num,
    init_device_properties_triton,
    insert_slice,
)


def _get_vectorcore_num() -> int:
    try:
        return int(get_vectorcore_num())
    except AssertionError:
        init_device_properties_triton()
        return int(get_vectorcore_num())


_FUSED_INDEX_HEAD_DIM = 128
_FUSED_ROPE_DIM = 64
_FUSED_MROPE_SECTIONS = (11, 11, 10)
_E4M3_MAX = 448.0
_MXFP8_K_SCALES_PER_HEAD = MXFP8_HEAD_DIM // MXFP8_GROUP_SIZE

# Each index head contributes one independent row. Small tiles limit padding
# on short decode batches, while larger tiles reduce program count on prefill.
_INDEXER_SMALL_TILE_ROWS = 8
_INDEXER_LARGE_TILE_ROWS = 32
_INDEXER_LARGE_TILE_THRESHOLD = 1024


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
    stride_cache_block,
    stride_cache_head,
    stride_cache_token,
    stride_cache_dim,
    stride_rows_row,
    stride_rows_head,
    stride_rows_dim,
    num_rows,
    num_blocks,
    PAGE_SIZE: tl.constexpr,
    NUM_HEADS: tl.constexpr,
    WIDTH: tl.constexpr,
    BLOCK_D: tl.constexpr,
) -> None:
    row = tl.program_id(0)
    dims = tl.arange(0, BLOCK_D)
    slot = tl.load(slots_ptr + row)
    cache_capacity = num_blocks * PAGE_SIZE
    valid = (row < num_rows) & (slot >= 0) & (slot < cache_capacity)
    mask = valid & (dims < WIDTH)
    # Triton-Ascend can validate addresses before applying the store mask.
    # Keep every lane in bounds even when graph padding supplies an invalid
    # positive slot. Cast before multiplying by a potentially large stride so
    # the physical cache offset cannot overflow int32 either.
    safe_slot = tl.minimum(tl.maximum(slot, 0), cache_capacity - 1).to(tl.int64)
    block = safe_slot // PAGE_SIZE
    token = safe_slot % PAGE_SIZE
    base_cache = block * stride_cache_block + token * stride_cache_token + dims * stride_cache_dim
    base_row = row * stride_rows_row + dims * stride_rows_dim
    for h in tl.static_range(NUM_HEADS):
        values = tl.load(rows_ptr + base_row + h * stride_rows_head, mask=mask, other=0)
        tl.store(cache_ptr + base_cache + h * stride_cache_head, values, mask=mask)


@triton.jit
def _pool_qsa_group_per_slot(
    raw_keys_ptr,
    compressor_state_cache_ptr,
    raw_row_stride,
    stride_raw_dim,
    state_block_stride,
    state_token_stride,
    stride_compressor_state_dim,
    first_position,
    chunk_start_position,
    query_row_start,
    query_row_end,
    num_rows_i64,
    compressor_state_block,
    valid_compressor_state_block,
    dims,
    dim_mask,
    COMPRESSOR_STATE_SIZE: tl.constexpr,
    COMPRESS_RATIO: tl.constexpr,
    BLOCK_D: tl.constexpr,
):
    """Per-slot fallback for groups crossing the state ring or non-contiguous rows."""
    accumulator = tl.zeros((BLOCK_D,), dtype=tl.float32)
    for group_offset in tl.static_range(COMPRESS_RATIO):
        position = first_position + group_offset
        if position >= chunk_start_position:
            raw_row = query_row_start + position - chunk_start_position
            if (raw_row >= 0) & (raw_row >= query_row_start) & (raw_row < query_row_end) & (raw_row < num_rows_i64):
                accumulator += tl.load(
                    raw_keys_ptr + raw_row * raw_row_stride + dims * stride_raw_dim,
                    mask=dim_mask,
                    other=0.0,
                ).to(tl.float32)
        elif valid_compressor_state_block:
            ring_slot = position % COMPRESSOR_STATE_SIZE
            accumulator += tl.load(
                compressor_state_cache_ptr
                + compressor_state_block * state_block_stride
                + ring_slot * state_token_stride
                + dims * stride_compressor_state_dim,
                mask=dim_mask,
                other=0.0,
            ).to(tl.float32)
    return accumulator


@triton.jit
def _pool_qsa_group(
    raw_keys_ptr,
    compressor_state_cache_ptr,
    raw_row_stride,
    stride_raw_dim,
    state_block_stride,
    state_token_stride,
    stride_compressor_state_dim,
    end_position,
    chunk_start_position,
    query_row_start,
    query_row_end,
    num_rows_i64,
    compressor_state_block,
    valid_compressor_state_block,
    dims,
    dim_mask,
    COMPRESSOR_STATE_SIZE: tl.constexpr,
    COMPRESS_RATIO: tl.constexpr,
    BLOCK_D: tl.constexpr,
    RAW_ROWS_CONTIGUOUS: tl.constexpr,
):
    """Accumulate one completed QSA group from current chunk keys and ring history."""
    first_position = end_position - (COMPRESS_RATIO - 1)
    if RAW_ROWS_CONTIGUOUS:
        base_row = query_row_start + first_position - chunk_start_position
        all_from_current = (
            (first_position >= chunk_start_position)
            & (base_row >= 0)
            & (base_row >= query_row_start)
            & (base_row + COMPRESS_RATIO <= query_row_end)
            & (base_row + COMPRESS_RATIO <= num_rows_i64)
        )
        if all_from_current:
            # Fuse all COMPRESS_RATIO contiguous current-batch rows into one
            # 1D DMA burst (e.g. 4 * 128 = 512 BF16 = 1 KiB), then fold in strict
            # left-to-right FP32 order for bit-exact parity with per-slot pooling.
            BURST_ELEMS: tl.constexpr = COMPRESS_RATIO * BLOCK_D
            burst = tl.load(raw_keys_ptr + base_row * raw_row_stride + tl.arange(0, BURST_ELEMS)).to(tl.float32)
            accumulator = tl.zeros((BLOCK_D,), dtype=tl.float32)
            for group_offset in tl.static_range(COMPRESS_RATIO):
                accumulator += extract_slice(
                    burst,
                    offsets=(group_offset * BLOCK_D,),
                    sizes=(BLOCK_D,),
                    strides=(1,),
                )
        else:
            accumulator = _pool_qsa_group_per_slot(
                raw_keys_ptr,
                compressor_state_cache_ptr,
                raw_row_stride,
                stride_raw_dim,
                state_block_stride,
                state_token_stride,
                stride_compressor_state_dim,
                first_position,
                chunk_start_position,
                query_row_start,
                query_row_end,
                num_rows_i64,
                compressor_state_block,
                valid_compressor_state_block,
                dims,
                dim_mask,
                COMPRESSOR_STATE_SIZE,
                COMPRESS_RATIO,
                BLOCK_D,
            )
    else:
        accumulator = _pool_qsa_group_per_slot(
            raw_keys_ptr,
            compressor_state_cache_ptr,
            raw_row_stride,
            stride_raw_dim,
            state_block_stride,
            state_token_stride,
            stride_compressor_state_dim,
            first_position,
            chunk_start_position,
            query_row_start,
            query_row_end,
            num_rows_i64,
            compressor_state_block,
            valid_compressor_state_block,
            dims,
            dim_mask,
            COMPRESSOR_STATE_SIZE,
            COMPRESS_RATIO,
            BLOCK_D,
        )
    return accumulator


@triton.jit(
    do_not_specialize=[
        "stride_raw_row",
        "stride_raw_positions_row",
        "stride_compressor_state_block",
        "stride_compressor_state_token",
        "stride_rope_block",
        "stride_rope_token",
        "stride_compressor_state_table_req",
        "stride_pooled_row",
        "stride_positions_row",
        "num_rows",
        "num_compressor_state_blocks",
        "num_requests",
        "rotary_cache_rows",
        "rotary_cache_stride",
        "compressed_stride_block",
        "compressed_stride_token",
        "compressed_num_slots",
    ]
)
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
    stride_pooled_row,
    stride_pooled_dim,
    stride_positions_row,
    stride_positions_dim,
    num_rows,
    num_compressor_state_blocks,
    num_requests,
    COMPRESSOR_STATE_SIZE: tl.constexpr,
    COMPRESS_RATIO: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    BLOCK_D: tl.constexpr,
    LOAD_ROPE_POSITIONS: tl.constexpr,
    RAW_ROWS_CONTIGUOUS: tl.constexpr = False,
    norm_weight_ptr=None,
    rotary_cache_ptr=None,
    compressed_cache_ptr=None,
    rotary_cache_rows=0,
    rotary_cache_stride=0,
    compressed_stride_block=0,
    compressed_stride_token=0,
    COMPRESSED_STRIDE_DIM: tl.constexpr = 0,
    COMPRESSED_PAGE_SIZE: tl.constexpr = 1,
    compressed_num_slots=0,
    NORM_EPS: tl.constexpr = 1e-6,
    FUSE_NORM_STORE: tl.constexpr = False,
    ROTARY_DIM: tl.constexpr = _FUSED_ROPE_DIM,
    MROPE_SECTION_H: tl.constexpr = _FUSED_MROPE_SECTIONS[1],
    MROPE_SECTION_W: tl.constexpr = _FUSED_MROPE_SECTIONS[2],
) -> None:
    """Persistent 1D-DMA QSA group pooling with optional fused Norm/MRoPE/store."""
    # Partition contiguous row spans across physical AIV cores. Contiguous
    # chunks keep all cores balanced when COMPRESS_RATIO divides core count
    # (e.g. ratio=4 with 40/48 cores) and preserve L2 cache locality.
    pid = tl.program_id(0)
    num_progs = tl.num_programs(0)
    base_rows = num_rows // num_progs
    remainder = num_rows % num_progs
    if pid < remainder:
        loop_rows = base_rows + 1
        row_start = pid * loop_rows
    else:
        loop_rows = base_rows
        row_start = pid * base_rows + remainder

    dims = tl.arange(0, BLOCK_D)
    dim_mask = dims < HEAD_DIM
    HALF_ROPE: tl.constexpr = ROTARY_DIM // 2

    zero_i64 = tl.zeros((), dtype=tl.int64)
    num_rows_i64 = zero_i64 + num_rows
    num_requests_i64 = zero_i64 + num_requests
    num_state_blocks_i64 = zero_i64 + num_compressor_state_blocks
    raw_row_stride = zero_i64 + stride_raw_row
    raw_pos_row_stride = zero_i64 + stride_raw_positions_row
    state_block_stride = zero_i64 + stride_compressor_state_block
    state_token_stride = zero_i64 + stride_compressor_state_token
    rope_block_stride = zero_i64 + stride_rope_block
    rope_token_stride = zero_i64 + stride_rope_token
    table_req_stride = zero_i64 + stride_compressor_state_table_req
    pooled_row_stride = zero_i64 + stride_pooled_row
    pos_out_row_stride = zero_i64 + stride_positions_row

    if FUSE_NORM_STORE:
        # Hoist invariant norm weight and MRoPE axis masks once per AIV core.
        weight = tl.load(norm_weight_ptr + dims, mask=dim_mask, other=0.0).to(tl.float32) + 1.0
        rotary_offsets = tl.arange(0, HALF_ROPE)
        rotary_mod3 = rotary_offsets - (rotary_offsets // 3) * 3
        h_mask = (rotary_mod3 == 1) & (rotary_offsets < 3 * MROPE_SECTION_H)
        w_mask = (rotary_mod3 == 2) & (rotary_offsets < 3 * MROPE_SECTION_W)
        max_rotary_row = zero_i64 + rotary_cache_rows - 1
        rotary_row_stride = zero_i64 + rotary_cache_stride
        comp_block_stride = zero_i64 + compressed_stride_block
        comp_token_stride = zero_i64 + compressed_stride_token
        max_comp_slots = zero_i64 + compressed_num_slots
    else:
        position_dims = tl.arange(0, 4)

    for row_offset in range(loop_rows):
        row_i64 = (row_start + row_offset).to(tl.int64)
        compressed_slot = tl.load(compressed_slots_ptr + row_i64).to(tl.int64)
        if FUSE_NORM_STORE:
            active_slot = (compressed_slot >= 0) & (compressed_slot < max_comp_slots)
        else:
            active_slot = compressed_slot >= 0
            pooled_dst = pooled_ptr + row_i64 * pooled_row_stride + dims * stride_pooled_dim
            pos_dst = first_positions_ptr + row_i64 * pos_out_row_stride + position_dims * stride_positions_dim

        # Skip non-group rows (typically 75% of tokens for ratio=4) before
        # touching request metadata, history rings, norm, or rotary cache.
        if active_slot:
            request = tl.load(token_to_req_ptr + row_i64).to(tl.int64)
            end_position = tl.load(logical_positions_ptr + row_i64).to(tl.int64)
            valid_request = (request >= 0) & (request < num_requests_i64)
            safe_request = tl.minimum(tl.maximum(request, 0), num_requests_i64 - 1)
            query_row_start = tl.load(query_start_loc_ptr + safe_request, mask=valid_request, other=0).to(tl.int64)
            query_row_end = tl.load(query_start_loc_ptr + safe_request + 1, mask=valid_request, other=0).to(tl.int64)
            chunk_start_position = end_position - (row_i64 - query_row_start)
            compressor_state_block = tl.load(
                compressor_state_table_ptr + safe_request * table_req_stride,
                mask=valid_request,
                other=-1,
            ).to(tl.int64)
            valid_compressor_state_block = (compressor_state_block >= 0) & (
                compressor_state_block < num_state_blocks_i64
            )
            valid_row = (
                valid_request
                & (row_i64 >= query_row_start)
                & (row_i64 < query_row_end)
                & (end_position >= COMPRESS_RATIO - 1)
            )
            if FUSE_NORM_STORE:
                destination = (
                    compressed_cache_ptr
                    + (compressed_slot // COMPRESSED_PAGE_SIZE) * comp_block_stride
                    + (compressed_slot % COMPRESSED_PAGE_SIZE) * comp_token_stride
                    + dims * COMPRESSED_STRIDE_DIM
                )
            if valid_row:
                accumulator = _pool_qsa_group(
                    raw_keys_ptr,
                    compressor_state_cache_ptr,
                    raw_row_stride,
                    stride_raw_dim,
                    state_block_stride,
                    state_token_stride,
                    stride_compressor_state_dim,
                    end_position,
                    chunk_start_position,
                    query_row_start,
                    query_row_end,
                    num_rows_i64,
                    compressor_state_block,
                    valid_compressor_state_block,
                    dims,
                    dim_mask,
                    COMPRESSOR_STATE_SIZE,
                    COMPRESS_RATIO,
                    BLOCK_D,
                    RAW_ROWS_CONTIGUOUS,
                )
                first_position = end_position - COMPRESS_RATIO + 1
                if FUSE_NORM_STORE:
                    if LOAD_ROPE_POSITIONS:
                        pos_t = zero_i64
                        pos_h = zero_i64
                        pos_w = zero_i64
                        if first_position >= chunk_start_position:
                            raw_first_row = query_row_start + first_position - chunk_start_position
                            if (
                                (raw_first_row >= 0)
                                & (raw_first_row >= query_row_start)
                                & (raw_first_row < query_row_end)
                                & (raw_first_row < num_rows_i64)
                            ):
                                pos_base = raw_positions_ptr + raw_first_row * raw_pos_row_stride
                                pos_t = tl.load(pos_base).to(tl.int64)
                                pos_h = tl.load(pos_base + stride_raw_positions_dim).to(tl.int64)
                                pos_w = tl.load(pos_base + 2 * stride_raw_positions_dim).to(tl.int64)
                        elif valid_compressor_state_block:
                            ring_pos_slot = first_position % COMPRESSOR_STATE_SIZE
                            pos_base = (
                                rope_cache_ptr
                                + compressor_state_block * rope_block_stride
                                + ring_pos_slot * rope_token_stride
                            )
                            pos_t = tl.load(pos_base).to(tl.int64)
                            pos_h = tl.load(pos_base + stride_rope_dim).to(tl.int64)
                            pos_w = tl.load(pos_base + 2 * stride_rope_dim).to(tl.int64)
                        pos_t = tl.minimum(tl.maximum(pos_t, 0), max_rotary_row)
                        pos_h = tl.minimum(tl.maximum(pos_h, 0), max_rotary_row)
                        pos_w = tl.minimum(tl.maximum(pos_w, 0), max_rotary_row)
                        t_row = rotary_cache_ptr + pos_t * rotary_row_stride
                        h_row = rotary_cache_ptr + pos_h * rotary_row_stride
                        w_row = rotary_cache_ptr + pos_w * rotary_row_stride
                        cos_t = tl.load(t_row + rotary_offsets).to(tl.float32)
                        cos_h = tl.load(h_row + rotary_offsets).to(tl.float32)
                        cos_w = tl.load(w_row + rotary_offsets).to(tl.float32)
                        sin_t = tl.load(t_row + rotary_offsets + HALF_ROPE).to(tl.float32)
                        sin_h = tl.load(h_row + rotary_offsets + HALF_ROPE).to(tl.float32)
                        sin_w = tl.load(w_row + rotary_offsets + HALF_ROPE).to(tl.float32)
                        cos = tl.where(h_mask, cos_h, tl.where(w_mask, cos_w, cos_t))
                        sin = tl.where(h_mask, sin_h, tl.where(w_mask, sin_w, sin_t))
                    else:
                        pos_scalar = tl.minimum(tl.maximum(first_position, 0), max_rotary_row)
                        cache_row = rotary_cache_ptr + pos_scalar * rotary_row_stride
                        cos = tl.load(cache_row + rotary_offsets).to(tl.float32)
                        sin = tl.load(cache_row + rotary_offsets + HALF_ROPE).to(tl.float32)

                    # Keep the original materialization boundaries: pooling, normalization,
                    # both rotary products and the final add/sub all round to BF16.
                    pooled = (accumulator / COMPRESS_RATIO).to(tl.bfloat16).to(tl.float32)
                    variance = tl.sum(pooled * pooled, axis=0) / HEAD_DIM
                    normalized = (pooled * tl.rsqrt(variance + NORM_EPS) * weight).to(tl.bfloat16)
                    first = extract_slice(normalized, offsets=(0,), sizes=(HALF_ROPE,), strides=(1,))
                    second = extract_slice(normalized, offsets=(HALF_ROPE,), sizes=(HALF_ROPE,), strides=(1,))
                    first_cos = (first * cos).to(tl.bfloat16)
                    second_sin = (second * sin).to(tl.bfloat16)
                    second_cos = (second * cos).to(tl.bfloat16)
                    first_sin = (first * sin).to(tl.bfloat16)
                    rotated_first = (first_cos - second_sin).to(tl.bfloat16)
                    rotated_second = (second_cos + first_sin).to(tl.bfloat16)
                    values = insert_slice(normalized, rotated_first, offsets=(0,), sizes=(HALF_ROPE,), strides=(1,))
                    values = insert_slice(
                        values, rotated_second, offsets=(HALF_ROPE,), sizes=(HALF_ROPE,), strides=(1,)
                    )
                    tl.store(destination, values.to(compressed_cache_ptr.dtype.element_ty), mask=dim_mask)
                else:
                    tl.store(
                        pooled_dst,
                        (accumulator / COMPRESS_RATIO).to(pooled_ptr.dtype.element_ty),
                        mask=dim_mask,
                    )
                    if LOAD_ROPE_POSITIONS:
                        if first_position >= chunk_start_position:
                            raw_first_row = query_row_start + first_position - chunk_start_position
                            raw_first_valid = (
                                (raw_first_row >= 0)
                                & (raw_first_row >= query_row_start)
                                & (raw_first_row < query_row_end)
                                & (raw_first_row < num_rows_i64)
                            )
                            safe_raw_first_row = tl.minimum(tl.maximum(raw_first_row, 0), num_rows_i64 - 1)
                            position_values = tl.load(
                                raw_positions_ptr
                                + safe_raw_first_row * raw_pos_row_stride
                                + position_dims * stride_raw_positions_dim,
                                mask=raw_first_valid & (position_dims < 3),
                                other=0,
                            )
                        else:
                            ring_pos_slot = first_position % COMPRESSOR_STATE_SIZE
                            safe_state_block = tl.minimum(
                                tl.maximum(compressor_state_block, 0), num_state_blocks_i64 - 1
                            )
                            position_values = tl.load(
                                rope_cache_ptr
                                + safe_state_block * rope_block_stride
                                + ring_pos_slot * rope_token_stride
                                + position_dims * stride_rope_dim,
                                mask=valid_compressor_state_block & (position_dims < 3),
                                other=0,
                            )
                    else:
                        position_values = tl.zeros((4,), dtype=tl.int64) + first_position
                    tl.store(
                        pos_dst,
                        position_values.to(first_positions_ptr.dtype.element_ty),
                        mask=position_dims < 3,
                    )
            elif FUSE_NORM_STORE:
                # Match the legacy store mask, including zero results for invalid owners.
                tl.store(
                    destination,
                    tl.zeros((BLOCK_D,), dtype=compressed_cache_ptr.dtype.element_ty),
                    mask=dim_mask,
                )
            else:
                tl.store(pooled_dst, tl.zeros((BLOCK_D,), dtype=pooled_ptr.dtype.element_ty), mask=dim_mask)
                tl.store(
                    pos_dst,
                    tl.zeros((4,), dtype=first_positions_ptr.dtype.element_ty),
                    mask=position_dims < 3,
                )
        elif not FUSE_NORM_STORE:
            tl.store(pooled_dst, tl.zeros((BLOCK_D,), dtype=pooled_ptr.dtype.element_ty), mask=dim_mask)
            tl.store(
                pos_dst,
                tl.zeros((4,), dtype=first_positions_ptr.dtype.element_ty),
                mask=position_dims < 3,
            )


def pack_qsa_group_indices_npu(
    block_indices: torch.Tensor,
    query_positions: torch.Tensor,
    sequence_lengths: torch.Tensor,
    token_to_req: torch.Tensor,
    compress_ratio: int,
    token_topk: int,
    out: torch.Tensor | None = None,
) -> torch.Tensor:
    """Pack LI-v2 groups and the open-group tail into one fixed buffer.

    This index-only operation is independent of attention head/rotary width.
    Sequence lengths may be a strided one-dimensional view.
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
    if not block_indices.shape[0]:
        return out
    _pack_qsa_group_indices_kernel[(block_indices.shape[0],)](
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
        block_indices.shape[0],
        sequence_lengths.shape[0],
        BLOCK_TOPK=block_topk,
        COMPRESS_RATIO=compress_ratio,
        OUTPUT_WIDTH=output_width,
        num_warps=1,
    )
    return out


def qsa_store_cache_rows(
    cache: torch.Tensor,
    slot_mapping: torch.Tensor,
    rows: torch.Tensor,
    *,
    is_hnd: bool = False,
) -> None:
    """Store fixed-width rows in a strided QSA cache (NHD or HND)."""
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
    num_updates = min(slot_mapping.shape[0], rows.shape[0])
    slot_mapping = slot_mapping[:num_updates]
    rows = rows[:num_updates]
    if not num_updates:
        return
    _store_qsa_rows_kernel[(num_updates,)](
        cache,
        slot_mapping,
        rows,
        cache.stride(0),
        stride_cache_head,
        stride_cache_token,
        cache.stride(3),
        rows.stride(0),
        rows.stride(1),
        rows.stride(2),
        num_updates,
        num_blocks,
        PAGE_SIZE=page_size,
        NUM_HEADS=num_heads,
        WIDTH=width,
        BLOCK_D=triton.next_power_of_2(width),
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
    # TODO(A2/A3): Validate the INT8 indexer layout here when adding fused INT8 stores.
    return (
        raw_keys.ndim == 3
        and raw_keys.shape[1:] == (1, _FUSED_INDEX_HEAD_DIM)
        and norm_weight.shape == (_FUSED_INDEX_HEAD_DIM,)
        and norm_weight.is_contiguous()
        and norm_weight.dtype == raw_keys.dtype
        and norm_weight.device == raw_keys.device
        and compressed_cache.ndim == 4
        and compressed_cache.shape[2:] == (1, _FUSED_INDEX_HEAD_DIM)
        and all(compressed_cache.shape)
        and compressed_cache.dtype == raw_keys.dtype
        and compressed_cache.device == raw_keys.device
    )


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
    if raw_keys.ndim != 3 or raw_keys.shape[:2] != (rows, 1):
        raise ValueError("QSA raw keys must be [rows, 1, head_size]")
    if raw_positions.shape != (rows, 1, 3) or raw_positions.dtype != torch.int64:
        raise ValueError("QSA raw positions must be [rows, 1, 3] int64")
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
    head_dim = raw_keys.shape[2]
    block_d = triton.next_power_of_2(head_dim)
    # Use a single 1D DMA burst for all-current pooling when raw_keys rows are
    # tightly contiguous and COMPRESS_RATIO * HEAD_DIM is a small power of two.
    max_burst_elements = 2048
    raw_rows_contiguous = (
        compress_ratio > 1
        and (compress_ratio & (compress_ratio - 1)) == 0
        and raw_keys.shape[1] == 1
        and head_dim == block_d
        and compress_ratio * head_dim <= max_burst_elements
        and raw_keys.stride(0) == head_dim
        and raw_keys.stride(2) == 1
    )
    # Cap launch grid at physical AIV core count so each core reuses hoisted
    # norm weights and processes a balanced contiguous span of rows.
    _compress_qsa_groups_kernel[(min(rows, _get_vectorcore_num()),)](
        raw_keys,
        raw_positions,
        compressor_state_cache,
        rope_cache,
        compressor_state_block_table,
        token_to_req,
        query_start_loc,
        logical_positions,
        compressed_slots,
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
        pooled.stride(0),
        pooled.stride(2),
        first_positions.stride(0),
        first_positions.stride(1),
        rows,
        compressor_state_cache.shape[0],
        num_requests,
        COMPRESSOR_STATE_SIZE=compressor_state_cache.shape[1],
        COMPRESS_RATIO=compress_ratio,
        HEAD_DIM=head_dim,
        LOAD_ROPE_POSITIONS=load_rope_positions,
        BLOCK_D=block_d,
        RAW_ROWS_CONTIGUOUS=raw_rows_contiguous,
        norm_weight_ptr=norm_weight,
        rotary_cache_ptr=rotary_cache,
        compressed_cache_ptr=compressed_cache,
        rotary_cache_rows=rotary_cache.shape[0] if rotary_cache is not None else 0,
        rotary_cache_stride=rotary_cache.stride(0) if rotary_cache is not None else 0,
        compressed_stride_block=compressed_cache.stride(0) if compressed_cache is not None else 0,
        compressed_stride_token=compressed_cache.stride(1) if compressed_cache is not None else 0,
        COMPRESSED_STRIDE_DIM=compressed_cache.stride(3) if compressed_cache is not None else 0,
        COMPRESSED_PAGE_SIZE=compressed_cache.shape[1] if compressed_cache is not None else 1,
        compressed_num_slots=compressed_cache.shape[0] * compressed_cache.shape[1]
        if compressed_cache is not None
        else 0,
        NORM_EPS=norm_eps,
        FUSE_NORM_STORE=fuse_norm_store,
        ROTARY_DIM=_FUSED_ROPE_DIM,
        MROPE_SECTION_H=_FUSED_MROPE_SECTIONS[1],
        MROPE_SECTION_W=_FUSED_MROPE_SECTIONS[2],
    )
    return None if fuse_norm_store else (pooled, first_positions)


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
    "qsa_store_cache_rows",
    "quantize_qsa_indexer_rows",
    "store_qsa_mxfp8_kv",
]
