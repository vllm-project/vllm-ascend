# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Pool, normalize, rotate, and store QSA compressed keys in one AIV kernel."""

import torch
from vllm.triton_utils import HAS_TRITON, tl, triton

from vllm_ascend.ops.triton.qwen4_exp.qsa import _qsa_indexer_div
from vllm_ascend.ops.triton.triton_utils import (
    extract_slice,
    get_vectorcore_num,  # noqa: F401
    insert_slice,
)

# QSA ratio-4 keys use a NeoX rotary prefix and an unrotated suffix.
_COMPRESS_RATIO = 4
_HEAD_DIM = 128
_ROPE_DIM = 64
_BF16_PER_WORD = 2
_PACKED_KEY_WORDS = _HEAD_DIM // _BF16_PER_WORD
_PACKED_POSITION_WIDTH = 3
_PACKED_PAYLOAD_WIDTH = _PACKED_KEY_WORDS + _PACKED_POSITION_WIDTH


@triton.jit
def _load_segments(row, stride, HALF_ROPE: tl.constexpr, TAIL_DIM: tl.constexpr):
    half = tl.arange(0, HALF_ROPE)
    tail = tl.arange(0, TAIL_DIM)
    return (
        tl.load(row + half * stride).to(tl.float32),
        tl.load(row + (half + HALF_ROPE) * stride).to(tl.float32),
        tl.load(row + (tail + 2 * HALF_ROPE) * stride).to(tl.float32),
    )


@triton.jit
def _rotary_row(cache, position, rows: tl.constexpr, stride: tl.constexpr, HALF_ROPE: tl.constexpr):
    position = tl.minimum(tl.maximum(position, 0), rows - 1)
    row = cache + position * stride
    offsets = tl.arange(0, HALF_ROPE)
    return tl.load(row + offsets).to(tl.float32), tl.load(row + HALF_ROPE + offsets).to(tl.float32)


@triton.jit
def _quantize_compressed_segments(lo, hi, tail):
    """Match the Indexer per-token/head E4M3 quantizer after BF16 MRoPE rounding."""
    lo = lo.to(tl.float32)
    hi = hi.to(tl.float32)
    tail = tail.to(tl.float32)
    absmax = tl.maximum(tl.maximum(tl.max(tl.abs(lo), 0), tl.max(tl.abs(hi), 0)), tl.max(tl.abs(tail), 0))
    scale = _qsa_indexer_div(absmax, 448.0)
    scale = tl.where(scale == 0.0, 1.0, scale)
    lo = _qsa_indexer_div(lo, scale).to(tl.float8e4nv).to(tl.uint8, bitcast=True)
    hi = _qsa_indexer_div(hi, scale).to(tl.float8e4nv).to(tl.uint8, bitcast=True)
    tail = _qsa_indexer_div(tail, scale).to(tl.float8e4nv).to(tl.uint8, bitcast=True)
    return lo, hi, tail, scale


@triton.jit(do_not_specialize=("num_requests",))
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
    raw_slots_ptr,
    COMMIT_STATE: tl.constexpr,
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
    compressed_scale_ptr,
    QUANTIZE_INDEXER: tl.constexpr,
    scale_stride_block: tl.constexpr,
    scale_stride_token: tl.constexpr,
    rotary_cache_rows: tl.constexpr,
    rotary_cache_stride: tl.constexpr,
    compressed_stride_block: tl.constexpr,
    compressed_stride_token: tl.constexpr,
    compressed_stride_dim: tl.constexpr,
    compressed_page_size: tl.constexpr,
    compressed_num_slots: tl.constexpr,
    COMPRESS_RATIO: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    ROPE_DIM: tl.constexpr,
    norm_eps: tl.constexpr,
    NUM_PROGS: tl.constexpr,
) -> None:
    HALF_ROPE: tl.constexpr = ROPE_DIM // 2
    # Interleaved [11, 11, 10] assigns complete T/H/W triplets, then T/H.
    MROPE_AXES: tl.constexpr = 3
    pid = tl.program_id(0).to(tl.int64)
    rows_per_prog = (num_rows + NUM_PROGS - 1) // NUM_PROGS
    row_start = pid * rows_per_prog
    row_end = tl.minimum(row_start + rows_per_prog, num_rows)
    if row_start >= row_end:
        return

    # Pin RMSNorm gamma and hoisted index masks once per persistent vector core.
    hd_ar = tl.arange(0, HEAD_DIM)
    w_full = 1.0 + tl.load(norm_weight_ptr + hd_ar).to(tl.float32)
    half_ar = tl.arange(0, HALF_ROPE)
    h_mask = (half_ar % MROPE_AXES) == 1
    w_mask = (half_ar % MROPE_AXES) == 2
    taps_ar = tl.arange(0, COMPRESS_RATIO)[:, None]
    hd_2d = hd_ar[None, :]

    row = row_start
    while row < row_end:
        slot = tl.load(compressed_slots_ptr + row)
        if (slot >= 0) & (slot < compressed_num_slots):
            request = tl.load(token_to_req_ptr + row)
            end_position = tl.load(logical_positions_ptr + row)
            request_valid = (request >= 0) & (request < num_requests)
            query_start = tl.load(query_start_loc_ptr + request, mask=request_valid, other=0)
            query_end = tl.load(query_start_loc_ptr + request + 1, mask=request_valid, other=0)
            valid = request_valid & (row >= query_start) & (row < query_end) & (end_position >= COMPRESS_RATIO - 1)

            out_bf16 = tl.zeros((HEAD_DIM,), tl.bfloat16)
            if valid:
                chunk_start = end_position - (row - query_start)
                first = end_position - COMPRESS_RATIO + 1
                if (first >= chunk_start) & (not USE_SOURCE_ROW_MAP) & (stride_raw_dim == 1):
                    # Contiguous 4-tap prefill fast-path: single 2D [4, HEAD_DIM] burst load.
                    base_row = (query_start + first - chunk_start).to(tl.int64)
                    taps = tl.load(raw_keys_ptr + (base_row + taps_ar) * stride_raw_row + hd_2d).to(tl.float32)
                    acc = tl.sum(taps, axis=0)
                else:
                    state_block = tl.load(
                        compressor_state_table_ptr + request * stride_compressor_state_table_req,
                        mask=first < chunk_start,
                        other=-1,
                    )
                    state_valid = (state_block >= 0) & (state_block < num_compressor_state_blocks)
                    acc = tl.zeros((HEAD_DIM,), tl.float32)
                    for tap in tl.static_range(COMPRESS_RATIO):
                        position = first + tap
                        raw_row = query_start + position - chunk_start
                        if position >= chunk_start:
                            if (raw_row >= query_start) & (raw_row < query_end) & (raw_row < num_rows):
                                source_row = tl.load(source_row_map_ptr + raw_row) if USE_SOURCE_ROW_MAP else raw_row
                                if (source_row >= 0) & (source_row < num_source_rows):
                                    source_base = raw_keys_ptr + source_row.to(tl.int64) * stride_raw_row
                                    acc += tl.load(source_base + hd_ar * stride_raw_dim).to(tl.float32)
                        elif state_valid:
                            state_row = (
                                compressor_state_cache_ptr
                                + state_block.to(tl.int64) * stride_compressor_state_block
                                + (position % COMPRESSOR_STATE_SIZE) * stride_compressor_state_token
                            )
                            acc += tl.load(state_row + hd_ar * stride_compressor_state_dim).to(tl.float32)

                pooled = (acc / COMPRESS_RATIO).to(tl.bfloat16).to(tl.float32)
                # Match the reference RMSNorm reduction rank and axis for BF16 rounding on A5.
                sum_sq = tl.sum((pooled * pooled)[None, :], axis=1)
                scale = tl.rsqrt(sum_sq / HEAD_DIM + norm_eps)
                normed = (pooled * scale * w_full).to(tl.bfloat16)

                if LOAD_ROPE_POSITIONS:
                    pos_0 = tl.full((), 0, tl.int64)
                    pos_1 = tl.full((), 0, tl.int64)
                    pos_2 = tl.full((), 0, tl.int64)
                    if first >= chunk_start:
                        raw_row = query_start + first - chunk_start
                        if (raw_row >= query_start) & (raw_row < query_end) & (raw_row < num_rows):
                            source_row = tl.load(source_row_map_ptr + raw_row) if USE_SOURCE_ROW_MAP else raw_row
                            if (source_row >= 0) & (source_row < num_source_rows):
                                pos_base = (
                                    raw_positions_ptr
                                    + source_row.to(tl.int64) * stride_raw_positions_row
                                    + RAW_POSITION_OFFSET * stride_raw_positions_dim
                                )
                                pos_0 = tl.load(pos_base).to(tl.int64)
                                pos_1 = tl.load(pos_base + stride_raw_positions_dim).to(tl.int64)
                                pos_2 = tl.load(pos_base + 2 * stride_raw_positions_dim).to(tl.int64)
                    else:
                        state_block = tl.load(compressor_state_table_ptr + request * stride_compressor_state_table_req)
                        if (state_block >= 0) & (state_block < num_compressor_state_blocks):
                            pos_base = (
                                rope_cache_ptr
                                + state_block.to(tl.int64) * stride_rope_block
                                + (first % COMPRESSOR_STATE_SIZE) * stride_rope_token
                            )
                            pos_0 = tl.load(pos_base).to(tl.int64)
                            pos_1 = tl.load(pos_base + stride_rope_dim).to(tl.int64)
                            pos_2 = tl.load(pos_base + 2 * stride_rope_dim).to(tl.int64)
                    cos, sin = _rotary_row(rotary_cache_ptr, pos_0, rotary_cache_rows, rotary_cache_stride, HALF_ROPE)
                    if pos_1 != pos_0:
                        cos_h, sin_h = _rotary_row(
                            rotary_cache_ptr, pos_1, rotary_cache_rows, rotary_cache_stride, HALF_ROPE
                        )
                        cos, sin = tl.where(h_mask, cos_h, cos), tl.where(h_mask, sin_h, sin)
                    if pos_2 != pos_0:
                        cos_w, sin_w = _rotary_row(
                            rotary_cache_ptr, pos_2, rotary_cache_rows, rotary_cache_stride, HALF_ROPE
                        )
                        cos, sin = tl.where(w_mask, cos_w, cos), tl.where(w_mask, sin_w, sin)
                else:
                    cos, sin = _rotary_row(
                        rotary_cache_ptr, first.to(tl.int64), rotary_cache_rows, rotary_cache_stride, HALF_ROPE
                    )

                n_lo = extract_slice(normed, offsets=(0,), sizes=(HALF_ROPE,), strides=(1,)).to(tl.float32)
                n_hi = extract_slice(normed, offsets=(HALF_ROPE,), sizes=(HALF_ROPE,), strides=(1,)).to(tl.float32)
                r_lo = ((n_lo * cos).to(tl.bfloat16).to(tl.float32) - (n_hi * sin).to(tl.bfloat16).to(tl.float32)).to(
                    tl.bfloat16
                )
                r_hi = ((n_hi * cos).to(tl.bfloat16).to(tl.float32) + (n_lo * sin).to(tl.bfloat16).to(tl.float32)).to(
                    tl.bfloat16
                )
                out_bf16 = insert_slice(normed, r_lo, offsets=(0,), sizes=(HALF_ROPE,), strides=(1,))
                out_bf16 = insert_slice(out_bf16, r_hi, offsets=(HALF_ROPE,), sizes=(HALF_ROPE,), strides=(1,))

            slot64 = slot.to(tl.int64)
            destination = (
                compressed_cache_ptr
                + slot64 // compressed_page_size * compressed_stride_block
                + slot64 % compressed_page_size * compressed_stride_token
            )
            if QUANTIZE_INDEXER:
                o32 = out_bf16.to(tl.float32)
                absmax = tl.max(tl.abs(o32), axis=0)
                q_scale = _qsa_indexer_div(absmax, 448.0)
                q_scale = tl.where(q_scale == 0.0, 1.0, q_scale)
                q_out = _qsa_indexer_div(o32, q_scale).to(tl.float8e4nv).to(tl.uint8, bitcast=True)
                scale_offset = (
                    slot64 // compressed_page_size * scale_stride_block
                    + slot64 % compressed_page_size * scale_stride_token
                )
                tl.store(compressed_scale_ptr + scale_offset, q_scale)
                tl.store(destination + hd_ar * compressed_stride_dim, q_out)
            else:
                tl.store(destination + hd_ar * compressed_stride_dim, out_bf16)
        row += 1

    if COMMIT_STATE:
        req = tl.load(token_to_req_ptr + row)
        req_ok = (req >= 0) & (req < num_requests)
        start = tl.load(query_start_loc_ptr + req, mask=req_ok, other=0)
        end = tl.load(query_start_loc_ptr + req + 1, mask=req_ok, other=0)
        span_ok = req_ok & (row >= start) & (row < end) & (end <= num_rows)
        chunk_pos = tl.load(logical_positions_ptr + row, mask=span_ok, other=-1) - (row - start)
        owner = tl.minimum(start + COMPRESS_RATIO - 1 - chunk_pos % COMPRESS_RATIO, end - 1)
        if span_ok & (chunk_pos >= 0) & (row == owner):
            tl.debug_barrier()
            dims = tl.arange(0, HEAD_DIM)
            state_cap = num_compressor_state_blocks * COMPRESSOR_STATE_SIZE
            for off in range(tl.minimum(end - start, COMPRESSOR_STATE_SIZE)):
                tok = end - 1 - off
                dest = tl.load(raw_slots_ptr + tok).to(tl.int64)
                if (dest >= 0) & (dest < state_cap):
                    blk = dest // COMPRESSOR_STATE_SIZE
                    idx = dest % COMPRESSOR_STATE_SIZE
                    key_dst = compressor_state_cache_ptr + blk * stride_compressor_state_block
                    key_src = raw_keys_ptr + tok * stride_raw_row
                    tl.store(
                        key_dst + idx * stride_compressor_state_token + dims * stride_compressor_state_dim,
                        tl.load(key_src + dims * stride_raw_dim),
                    )
                    pos_dst = rope_cache_ptr + blk * stride_rope_block + idx * stride_rope_token
                    pos_src = raw_positions_ptr + tok * stride_raw_positions_row
                    for axis in tl.static_range(3):
                        tl.store(pos_dst + axis * stride_rope_dim, tl.load(pos_src + axis * stride_raw_positions_dim))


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
    compressed_scale_cache: torch.Tensor | None = None,
    raw_slots: torch.Tensor | None = None,
) -> bool:
    """Launch ratio-four compression with BF16 or FP8 cache storage, returning False for fallback."""
    rows = token_to_req.numel()
    if not HAS_TRITON or raw_keys.device.type != "npu" or compress_ratio != _COMPRESS_RATIO or not rows:
        return False

    position_offset = 0
    if packed_payload is not None:
        if (
            packed_payload.ndim != 2
            or packed_payload.shape[1] != _PACKED_PAYLOAD_WIDTH
            or packed_payload.dtype != torch.int32
            or packed_payload.stride(1) != 1
        ):
            return False
        raw_keys = packed_payload.view(torch.bfloat16).unsqueeze(1)
        raw_positions = packed_payload
        position_offset = _PACKED_KEY_WORDS
    elif raw_keys.shape[1:] != (1, _HEAD_DIM) or raw_keys.dtype != torch.bfloat16 or raw_keys.stride(-1) != 1:
        return False

    quantized = compressed_scale_cache is not None
    expected_dtype = torch.float8_e4m3fn if quantized else torch.bfloat16
    if (
        compressed_cache.dtype != expected_dtype
        or compressed_cache.device != raw_keys.device
        or compressed_cache.stride(-1) != 1
    ):
        return False
    for tensor in (compressor_state_cache, norm_weight, rotary_cache):
        if tensor.dtype != torch.bfloat16 or tensor.stride(-1) != 1:
            return False
    source_rows = raw_keys.shape[0]
    if source_row_map is None:
        if source_rows != rows:
            return False
    elif source_row_map.shape != (rows,) or not source_row_map.is_contiguous() or not source_rows:
        return False
    position_rows = source_rows if rope_cache is not None else rows
    positions_valid = (
        raw_positions.shape == (position_rows, 1, _PACKED_POSITION_WIDTH)
        if packed_payload is None
        else source_rows == position_rows
    )
    if not positions_valid or norm_weight.shape != (_HEAD_DIM,):
        return False
    if rotary_cache.ndim != 2 or rotary_cache.shape[1] != _ROPE_DIM or not rotary_cache.shape[0]:
        return False
    for cache in (compressor_state_cache, compressed_cache):
        if cache.ndim != 4 or cache.shape[2:] != (1, _HEAD_DIM) or not cache.shape[0] or not cache.shape[1]:
            return False

    num_requests = query_start_loc.numel() - 1
    if num_requests < 1:
        return False
    for vector, size in (
        (token_to_req, rows),
        (query_start_loc, num_requests + 1),
        (logical_positions, rows),
        (compressed_slots, rows),
    ):
        if vector.shape != (size,) or vector.stride(0) != 1:
            return False

    load_rope_positions = rope_cache is not None
    if rope_cache is None:
        rope_cache = compressor_state_cache

    if raw_slots is not None:
        raw_slots = raw_slots.reshape(-1)[:rows].contiguous()
    source_row_map_arg = token_to_req if source_row_map is None else source_row_map
    raw_position_dim_stride = raw_positions.stride(1) if packed_payload is not None else raw_positions.stride(2)
    get_vcn = globals().get("get_vectorcore_num")
    try:
        vcn = int(get_vcn()) if callable(get_vcn) else 64
    except AssertionError:
        vcn = 64
    num_progs = max(1, min(vcn, rows))
    _compress_qsa_groups_norm_mrope_store_segments_kernel[(num_progs,)](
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
        raw_slots if raw_slots is not None else token_to_req,
        raw_slots is not None,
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
        COMPRESS_RATIO=_COMPRESS_RATIO,
        HEAD_DIM=_HEAD_DIM,
        ROPE_DIM=_ROPE_DIM,
        COMPRESSOR_STATE_SIZE=compressor_state_cache.shape[1],
        LOAD_ROPE_POSITIONS=load_rope_positions,
        USE_SOURCE_ROW_MAP=source_row_map is not None,
        RAW_POSITION_OFFSET=position_offset,
        norm_weight_ptr=norm_weight,
        rotary_cache_ptr=rotary_cache,
        compressed_cache_ptr=compressed_cache.view(torch.uint8) if quantized else compressed_cache,
        compressed_scale_ptr=compressed_scale_cache if quantized else compressed_cache,
        QUANTIZE_INDEXER=quantized,
        scale_stride_block=compressed_scale_cache.stride(0) if compressed_scale_cache is not None else 0,
        scale_stride_token=compressed_scale_cache.stride(1) if compressed_scale_cache is not None else 0,
        rotary_cache_rows=rotary_cache.shape[0],
        rotary_cache_stride=rotary_cache.stride(0),
        compressed_stride_block=compressed_cache.stride(0),
        compressed_stride_token=compressed_cache.stride(1),
        compressed_stride_dim=compressed_cache.stride(3),
        compressed_page_size=compressed_cache.shape[1],
        compressed_num_slots=compressed_cache.shape[0] * compressed_cache.shape[1],
        norm_eps=norm_eps,
        NUM_PROGS=num_progs,
        num_warps=1,
        num_stages=1,
    )
    return True
