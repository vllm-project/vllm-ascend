# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Pool, normalize, rotate, and store QSA compressed keys in one AIV kernel."""

import torch
from vllm.triton_utils import HAS_TRITON, tl, triton

_PACKED_KEY_WORDS = 64
_PACKED_POSITION_WIDTH = 3
_PACKED_PAYLOAD_WIDTH = _PACKED_KEY_WORDS + _PACKED_POSITION_WIDTH


@triton.jit
def _load_segments(row, stride):
    half = tl.arange(0, 32)
    tail = tl.arange(0, 64)
    return (
        tl.load(row + half * stride).to(tl.float32),
        tl.load(row + (half + 32) * stride).to(tl.float32),
        tl.load(row + (tail + 64) * stride).to(tl.float32),
    )


@triton.jit
def _rotary_row(cache, position, rows: tl.constexpr, stride: tl.constexpr):
    position = tl.minimum(tl.maximum(position, 0), rows - 1)
    row = cache + position * stride
    offsets = tl.arange(0, 32)
    return tl.load(row + offsets).to(tl.float32), tl.load(row + 32 + offsets).to(tl.float32)


@triton.jit
def _compress_qsa_groups_norm_mrope_store_segments_kernel(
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
    LOAD_ROPE_POSITIONS: tl.constexpr,
    USE_SOURCE_ROW_MAP: tl.constexpr,
    RAW_POSITION_OFFSET: tl.constexpr,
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
) -> None:
    COMPRESS_RATIO: tl.constexpr = 4
    HEAD_DIM: tl.constexpr = 128
    row = tl.program_id(0)
    slot = tl.load(compressed_slots_ptr + row, mask=row < num_rows, other=-1)
    if (slot >= 0) & (slot < compressed_num_slots):
        request = tl.load(token_to_req_ptr + row)
        end_position = tl.load(logical_positions_ptr + row)
        request_valid = (request >= 0) & (request < num_requests)
        safe_request = tl.minimum(tl.maximum(request, 0), num_requests - 1)
        query_start = tl.load(query_start_loc_ptr + safe_request, mask=request_valid, other=0)
        query_end = tl.load(query_start_loc_ptr + safe_request + 1, mask=request_valid, other=0)
        valid = request_valid & (row >= query_start) & (row < query_end) & (end_position >= COMPRESS_RATIO - 1)

        lo = tl.zeros((32,), tl.bfloat16)
        hi = tl.zeros((32,), tl.bfloat16)
        tail = tl.zeros((64,), tl.bfloat16)
        if valid:
            chunk_start = end_position - (row - query_start)
            first = end_position - COMPRESS_RATIO + 1
            state_block = tl.load(
                compressor_state_table_ptr + safe_request * stride_compressor_state_table_req,
                mask=first < chunk_start,
                other=-1,
            )
            state_valid = (state_block >= 0) & (state_block < num_compressor_state_blocks)
            accumulator_lo = tl.zeros((32,), tl.float32)
            accumulator_hi = tl.zeros((32,), tl.float32)
            accumulator_tail = tl.zeros((64,), tl.float32)
            for tap in tl.static_range(COMPRESS_RATIO):
                position = first + tap
                raw_row = query_start + position - chunk_start
                if position >= chunk_start:
                    if (raw_row >= query_start) & (raw_row < query_end) & (raw_row < num_rows):
                        source_row = raw_row
                        if USE_SOURCE_ROW_MAP:
                            source_row = tl.load(source_row_map_ptr + raw_row)
                        if (source_row >= 0) & (source_row < num_source_rows):
                            source_base = raw_keys_ptr + source_row.to(tl.int64) * stride_raw_row
                            a, b, c = _load_segments(source_base, stride_raw_dim)
                            accumulator_lo += a
                            accumulator_hi += b
                            accumulator_tail += c
                elif state_valid:
                    state_row = (
                        compressor_state_cache_ptr
                        + state_block.to(tl.int64) * stride_compressor_state_block
                        + (position % COMPRESSOR_STATE_SIZE) * stride_compressor_state_token
                    )
                    a, b, c = _load_segments(state_row, stride_compressor_state_dim)
                    accumulator_lo += a
                    accumulator_hi += b
                    accumulator_tail += c

            pooled_lo = (accumulator_lo / COMPRESS_RATIO).to(tl.bfloat16).to(tl.float32)
            pooled_hi = (accumulator_hi / COMPRESS_RATIO).to(tl.bfloat16).to(tl.float32)
            pooled_tail = (accumulator_tail / COMPRESS_RATIO).to(tl.bfloat16).to(tl.float32)
            sum_sq = tl.sum(pooled_lo * pooled_lo, 0) + tl.sum(pooled_hi * pooled_hi, 0)
            sum_sq += tl.sum(pooled_tail * pooled_tail, 0)
            scale = tl.rsqrt(sum_sq / HEAD_DIM + norm_eps)
            w_lo, w_hi, w_tail = _load_segments(norm_weight_ptr, 1)
            n_lo = (pooled_lo * scale * (1.0 + w_lo)).to(tl.bfloat16).to(tl.float32)
            n_hi = (pooled_hi * scale * (1.0 + w_hi)).to(tl.bfloat16).to(tl.float32)
            tail = (pooled_tail * scale * (1.0 + w_tail)).to(tl.bfloat16)

            if LOAD_ROPE_POSITIONS:
                pos_0 = tl.full((), 0, tl.int64)
                pos_1 = tl.full((), 0, tl.int64)
                pos_2 = tl.full((), 0, tl.int64)
                if first >= chunk_start:
                    raw_row = query_start + first - chunk_start
                    if (raw_row >= query_start) & (raw_row < query_end) & (raw_row < num_rows):
                        source_row = raw_row
                        if USE_SOURCE_ROW_MAP:
                            source_row = tl.load(source_row_map_ptr + raw_row)
                        if (source_row >= 0) & (source_row < num_source_rows):
                            pos_base = (
                                raw_positions_ptr
                                + source_row.to(tl.int64) * stride_raw_positions_row
                                + RAW_POSITION_OFFSET * stride_raw_positions_dim
                            )
                            pos_0 = tl.load(pos_base).to(tl.int64)
                            pos_1 = tl.load(pos_base + stride_raw_positions_dim).to(tl.int64)
                            pos_2 = tl.load(pos_base + 2 * stride_raw_positions_dim).to(tl.int64)
                elif state_valid:
                    pos_base = (
                        rope_cache_ptr
                        + state_block.to(tl.int64) * stride_rope_block
                        + (first % COMPRESSOR_STATE_SIZE) * stride_rope_token
                    )
                    pos_0 = tl.load(pos_base).to(tl.int64)
                    pos_1 = tl.load(pos_base + stride_rope_dim).to(tl.int64)
                    pos_2 = tl.load(pos_base + 2 * stride_rope_dim).to(tl.int64)
                cos, sin = _rotary_row(rotary_cache_ptr, pos_0, rotary_cache_rows, rotary_cache_stride)
                lane = tl.arange(0, 32)
                if pos_1 != pos_0:
                    cos_h, sin_h = _rotary_row(rotary_cache_ptr, pos_1, rotary_cache_rows, rotary_cache_stride)
                    h_mask = lane % 3 == 1
                    cos, sin = tl.where(h_mask, cos_h, cos), tl.where(h_mask, sin_h, sin)
                if pos_2 != pos_0:
                    cos_w, sin_w = _rotary_row(rotary_cache_ptr, pos_2, rotary_cache_rows, rotary_cache_stride)
                    w_mask = (lane % 3 == 2) & (lane < 30)
                    cos, sin = tl.where(w_mask, cos_w, cos), tl.where(w_mask, sin_w, sin)
            else:
                cos, sin = _rotary_row(rotary_cache_ptr, first.to(tl.int64), rotary_cache_rows, rotary_cache_stride)

            lo_cos = (n_lo * cos).to(tl.bfloat16).to(tl.float32)
            hi_cos = (n_hi * cos).to(tl.bfloat16).to(tl.float32)
            lo_sin = (n_lo * sin).to(tl.bfloat16).to(tl.float32)
            hi_sin = (n_hi * sin).to(tl.bfloat16).to(tl.float32)
            lo = (lo_cos - hi_sin).to(tl.bfloat16)
            hi = (hi_cos + lo_sin).to(tl.bfloat16)

        slot64 = slot.to(tl.int64)
        destination = (
            compressed_cache_ptr
            + slot64 // compressed_page_size * compressed_stride_block
            + slot64 % compressed_page_size * compressed_stride_token
        )
        half = tl.arange(0, 32)
        tl.store(destination + half * compressed_stride_dim, lo)
        tl.store(destination + (half + 32) * compressed_stride_dim, hi)
        tl.store(destination + (tl.arange(0, 64) + 64) * compressed_stride_dim, tail)


def try_qsa_compress_groups_norm_rope_store(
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
    norm_weight: torch.Tensor,
    rotary_cache: torch.Tensor,
    compressed_cache: torch.Tensor,
    norm_eps: float,
    source_row_map: torch.Tensor | None = None,
    packed_payload: torch.Tensor | None = None,
) -> bool:
    """Launch the fused BF16 ratio-four layout, returning False for fallback."""
    rows = token_to_req.numel()
    if not HAS_TRITON or raw_keys.device.type != "npu" or compress_ratio != 4 or not rows:
        return False

    position_offset = 0
    if packed_payload is not None:
        if (
            packed_payload.ndim != 2
            or packed_payload.shape[1] != _PACKED_PAYLOAD_WIDTH
            or packed_payload.dtype != torch.int32
            or packed_payload.device != raw_keys.device
            or packed_payload.stride(1) != 1
        ):
            return False
        raw_keys = packed_payload.view(torch.bfloat16).reshape(packed_payload.shape[0], 1, -1)
        raw_positions = packed_payload
        position_offset = _PACKED_KEY_WORDS

    for tensor in (raw_keys, compressor_state_cache, compressed_cache, norm_weight, rotary_cache):
        if (
            not tensor.ndim
            or tensor.dtype != torch.bfloat16
            or tensor.device != raw_keys.device
            or tensor.stride(-1) != 1
        ):
            return False
    key_storage_width = 2 * _PACKED_PAYLOAD_WIDTH if packed_payload is not None else 128
    if raw_keys.ndim != 3 or raw_keys.shape[1:] != (1, key_storage_width):
        return False
    source_rows = raw_keys.shape[0]
    if source_row_map is None:
        if source_rows != rows:
            return False
    elif (
        source_row_map.shape != (rows,)
        or source_row_map.dtype != torch.int64
        or source_row_map.device != raw_keys.device
        or not source_row_map.is_contiguous()
        or (rows and not source_rows)
    ):
        return False
    position_rows = source_rows if source_row_map is not None and rope_cache is not None else rows
    if packed_payload is None:
        positions_valid = raw_positions.shape == (position_rows, 1, 3)
    else:
        positions_valid = raw_positions.shape == (position_rows, _PACKED_PAYLOAD_WIDTH)
    if not positions_valid or norm_weight.shape != (128,):
        return False
    if rotary_cache.ndim != 2 or rotary_cache.shape[1] != 64 or not rotary_cache.shape[0]:
        return False
    for cache in (compressor_state_cache, compressed_cache):
        if cache.ndim != 4 or cache.shape[2:] != (1, 128) or not cache.shape[0] or not cache.shape[1]:
            return False
    if compressor_state_cache.shape[1] < compress_ratio:
        return False

    num_requests = query_start_loc.numel() - 1
    if (
        num_requests < 1
        or compressor_state_block_table.ndim != 2
        or compressor_state_block_table.shape[0] < num_requests
        or not compressor_state_block_table.shape[1]
        or compressor_state_block_table.device != raw_keys.device
        or compressor_state_block_table.dtype not in (torch.int32, torch.int64)
    ):
        return False
    for vector, size in (
        (token_to_req, rows),
        (query_start_loc, num_requests + 1),
        (logical_positions, rows),
        (compressed_slots, rows),
    ):
        if (
            vector.shape != (size,)
            or vector.stride(0) != 1
            or vector.device != raw_keys.device
            or vector.dtype not in (torch.int32, torch.int64)
        ):
            return False

    load_rope_positions = rope_cache is not None
    if rope_cache is not None:
        if (
            (packed_payload is None and raw_positions.dtype != torch.int64)
            or raw_positions.device != raw_keys.device
            or rope_cache.shape != (*compressor_state_cache.shape[:3], 3)
            or rope_cache.dtype != torch.int64
            or rope_cache.device != raw_keys.device
        ):
            return False
    else:
        rope_cache = compressor_state_cache

    source_row_map_arg = token_to_req if source_row_map is None else source_row_map
    raw_position_dim_stride = raw_positions.stride(1) if packed_payload is not None else raw_positions.stride(2)
    _compress_qsa_groups_norm_mrope_store_segments_kernel[(rows,)](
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
        raw_position_dim_stride,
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
        LOAD_ROPE_POSITIONS=load_rope_positions,
        USE_SOURCE_ROW_MAP=source_row_map is not None,
        RAW_POSITION_OFFSET=position_offset,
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
        num_warps=1,
        num_stages=1,
    )
    return True
