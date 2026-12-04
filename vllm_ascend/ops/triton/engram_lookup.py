# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Engram lookup kernels; model code owns buffers and launch scheduling."""

import torch
from vllm.triton_utils import tl, triton

from vllm_ascend.ops.triton.triton_utils import init_device_properties_triton

_SCALE_GROUP = 32
_ENCODE_BLOCK = 128


@triton.jit
def _decode_e8m0(scale):
    # E8M0 has no sign or mantissa. 0 is 2^-127 (not FP32 zero),
    # and 255 is NaN (not FP32 infinity).
    # Ascend byte loads can sign-extend values >= 128 during widening.
    exponent = scale.to(tl.int32) & 0xFF
    bits = exponent << 23
    bits = tl.where(exponent == 0, 0x00400000, bits)
    bits = tl.where(exponent == 255, 0x7FC00000, bits)
    return bits.to(tl.float32, bitcast=True)


@triton.jit
def _dequantize_packed_engram_kernel(
    packed, scale_ptr, output, ROW_BYTES: tl.constexpr, E8M0: tl.constexpr, MXFP8: tl.constexpr
):
    row = tl.program_id(0)
    columns = tl.arange(0, 256)
    if MXFP8:
        codes = tl.load((packed + row * ROW_BYTES + columns).to(tl.pointer_type(tl.float8e4nv))).to(tl.float32)
    else:
        codes = tl.load(packed + row * ROW_BYTES + columns).to(tl.int8).to(tl.float32)
    if E8M0:
        scales = _decode_e8m0(tl.load(scale_ptr + row * ROW_BYTES + 256 + columns // 32))
    else:
        scales = tl.load(scale_ptr + row * (ROW_BYTES // 4) + 64 + columns // 32)
    tl.store(output + row * 256 + columns, (codes * scales).to(tl.bfloat16))


def dequantize_packed_engram(packed, output, rows, row_bytes, scale_dtype, code_dtype="I8"):
    if code_dtype not in ("I8", "INT8", "F8_E4M3"):
        raise ValueError("unsupported packed Engram code dtype")
    if scale_dtype not in ("F8_E8M0", "F32") or row_bytes != (264 if scale_dtype == "F8_E8M0" else 288):
        raise ValueError("unsupported packed Engram row format")
    if not output.is_contiguous() or output.numel() != rows * 256:
        raise ValueError("packed Engram requires contiguous output rows")
    init_device_properties_triton()
    scales = packed if scale_dtype == "F8_E8M0" else packed.view(torch.float32)
    _dequantize_packed_engram_kernel[(rows,)](
        packed,
        scales,
        output,
        ROW_BYTES=row_bytes,
        E8M0=scale_dtype == "F8_E8M0",
        MXFP8=code_dtype == "F8_E4M3",
        num_warps=4,
    )


@triton.jit(do_not_specialize=["size", "row_offset"])
def _engram_offload_encode_kernel(
    ids,
    owners,
    encoded,
    count,
    size,
    row_offset,
    ids_stride,
    vocab_start,
    vocab_end,
    ROWS_PER_OWNER: tl.constexpr,
    ROWS_PER_SLOT: tl.constexpr,
    TABLE_OFFSET: tl.constexpr,
    HEAD_START: tl.constexpr,
    LOCAL_HEADS: tl.constexpr,
    BLOCK: tl.constexpr,
):
    row = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    index = row + row_offset
    source = tl.load(
        ids + (index // LOCAL_HEADS).to(tl.int64) * ids_stride + HEAD_START + index % LOCAL_HEADS,
        row < size,
        other=-1,
    ).to(tl.int64)
    valid = (source >= vocab_start) & (source < vocab_end)
    safe_source = tl.where(valid, source, 0)
    owner = tl.load(owners + safe_source // ROWS_PER_OWNER)
    zero_owner = tl.load(owners)
    entry = owner * ROWS_PER_SLOT + TABLE_OFFSET + safe_source % ROWS_PER_OWNER
    tl.store(encoded + row, tl.where(valid, entry, zero_owner * ROWS_PER_SLOT), row < size)
    if tl.program_id(0) == 0:
        tl.store(count, size)


def encode_engram_offload(
    ids,
    owners,
    encoded,
    count,
    size,
    row_offset,
    rows_per_owner,
    rows_per_slot,
    table_offset,
    head_start,
    local_heads,
    vocab_start,
    vocab_end,
):
    """Write one chunk of rank-slot entry IDs and its count into caller-owned buffers."""
    init_device_properties_triton()
    _engram_offload_encode_kernel[(triton.cdiv(size, _ENCODE_BLOCK),)](
        ids,
        owners,
        encoded,
        count,
        size,
        row_offset,
        ids.stride(0),
        vocab_start,
        vocab_end,
        ROWS_PER_OWNER=rows_per_owner,
        ROWS_PER_SLOT=rows_per_slot,
        TABLE_OFFSET=table_offset,
        HEAD_START=head_start,
        LOCAL_HEADS=local_heads,
        BLOCK=_ENCODE_BLOCK,
    )


@triton.jit(do_not_specialize=["row_offset"])
def _engram_offload_decode_kernel(
    codes,
    scales,
    ids,
    output,
    row_offset,
    ids_stride,
    vocab_start,
    vocab_end,
    CODE_STRIDE: tl.constexpr,
    SCALE_STRIDE: tl.constexpr,
    WIDTH: tl.constexpr,
    GROUP: tl.constexpr,
    HEAD_START: tl.constexpr,
    LOCAL_HEADS: tl.constexpr,
    PAD_HEADS: tl.constexpr,
    QUANTIZED: tl.constexpr,
    MXFP8: tl.constexpr,
):
    row = tl.program_id(0)
    index = row + row_offset
    token = (index // LOCAL_HEADS).to(tl.int64)
    head = index % LOCAL_HEADS
    source = tl.load(ids + token * ids_stride + HEAD_START + head).to(tl.int64)
    valid = (source >= vocab_start) & (source < vocab_end)
    col = tl.arange(0, WIDTH)
    value = tl.load(codes + row * CODE_STRIDE + col).to(tl.float32)
    if QUANTIZED:
        scale = tl.load(scales + row * SCALE_STRIDE + col // GROUP)
        if MXFP8:
            scale = _decode_e8m0(scale)
        value = value * scale
    tl.store(output + (token * PAD_HEADS + head) * WIDTH + col, tl.where(valid, value, 0).to(tl.bfloat16))


def decode_engram_offload(codes, scales, ids, output, row_offset, head_start, local_heads, vocab_start, vocab_end):
    """Dequantize a staged chunk into the caller's token/head output, preserving padding."""
    init_device_properties_triton()
    _engram_offload_decode_kernel[(codes.shape[0],)](
        codes,
        scales,
        ids,
        output,
        row_offset,
        ids.stride(0),
        vocab_start,
        vocab_end,
        CODE_STRIDE=codes.stride(0),
        SCALE_STRIDE=scales.stride(0),
        WIDTH=codes.shape[1],
        GROUP=_SCALE_GROUP,
        HEAD_START=head_start,
        LOCAL_HEADS=local_heads,
        PAD_HEADS=output.shape[1],
        QUANTIZED=codes.dtype != torch.bfloat16,
        MXFP8=codes.dtype == torch.float8_e4m3fn,
    )


@triton.jit
def _engram_int8_gather_dequant_kernel(
    weight_ptr,
    scale_ptr,
    ids_ptr,
    output_ptr,
    rows,
    vocab_start,
    vocab_end,
    ids_stride_t,
    WIDTH: tl.constexpr,
    GROUP: tl.constexpr,
    HEAD_START: tl.constexpr,
    LOCAL_HEADS: tl.constexpr,
    PAD_HEADS: tl.constexpr,
    QUANTIZED: tl.constexpr,
    MXFP8: tl.constexpr,
):
    row = tl.program_id(0)
    if row >= rows:
        return
    offsets = tl.arange(0, WIDTH)
    # Row `row` is (token, local head); ids is [tokens, n_hash_cols] and this
    # shard owns heads [HEAD_START, HEAD_START + LOCAL_HEADS). Local heads are
    # written contiguously and the rest of PAD_HEADS stays untouched, so a
    # narrower shard never writes into the padding other ranks read.
    token = row // LOCAL_HEADS
    local = row % LOCAL_HEADS
    source_row = tl.load(ids_ptr + token * ids_stride_t + HEAD_START + local).to(tl.int64)
    # Same last line of defence as the host-uva kernel, and the same contract
    # as upstream's lookup: ids are global and only this shard's vocab range is
    # owned; anything else reads row 0 and is masked back to zero.
    owned = (source_row >= vocab_start) & (source_row < vocab_end)
    local_row = tl.where(owned, source_row - vocab_start, 0)
    codes = tl.load(weight_ptr + local_row * WIDTH + offsets).to(tl.float32)
    if QUANTIZED:
        scales = tl.load(scale_ptr + local_row * (WIDTH // GROUP) + offsets // GROUP)
        if MXFP8:
            scales = _decode_e8m0(scales)
        codes = codes * scales
    result = codes.to(tl.bfloat16)
    tl.store(
        output_ptr + (token * PAD_HEADS + local) * WIDTH + offsets,
        tl.where(owned, result, tl.zeros_like(result)),
    )


@triton.jit
def _engram_host_uva_gather_dequant_kernel(
    codes_ptrs,
    scales_ptrs,
    ids,
    output,
    rows,
    vocab_start,
    vocab_end,
    ids_stride_t,
    CHUNK: tl.constexpr,
    ROW_OFFSET: tl.constexpr,
    WIDTH: tl.constexpr,
    GROUP: tl.constexpr,
    HEAD_START: tl.constexpr,
    LOCAL_HEADS: tl.constexpr,
    PAD_HEADS: tl.constexpr,
    QUANTIZED: tl.constexpr,
    MXFP8: tl.constexpr,
):
    row = tl.program_id(0)
    if row < rows:
        token = row // LOCAL_HEADS
        head_local = row % LOCAL_HEADS
        index = tl.load(ids + token * ids_stride_t + HEAD_START + head_local).to(tl.int64)
        owned = (index >= vocab_start) & (index < vocab_end)
        local_row = tl.where(owned, index - vocab_start, 0) + ROW_OFFSET
        chunk = local_row // CHUNK
        local = local_row % CHUNK
        if MXFP8:
            codes = tl.load(codes_ptrs + chunk).to(tl.pointer_type(tl.float8e4nv))
        elif QUANTIZED:
            codes = tl.load(codes_ptrs + chunk).to(tl.pointer_type(tl.int8))
        else:
            codes = tl.load(codes_ptrs + chunk).to(tl.pointer_type(tl.bfloat16))
        col = tl.arange(0, WIDTH)
        value = tl.load(codes + local * WIDTH + col).to(tl.float32)
        if QUANTIZED:
            if MXFP8:
                scales = tl.load(scales_ptrs + chunk).to(tl.pointer_type(tl.uint8))
            else:
                scales = tl.load(scales_ptrs + chunk).to(tl.pointer_type(tl.float32))
            if MXFP8:
                # Read and decode each group scale once, then broadcast to
                # its values instead of gathering WIDTH repeated bytes.
                groups = tl.arange(0, WIDTH // GROUP)
                scale = tl.load(scales + local * (WIDTH // GROUP) + groups)
                scale = _decode_e8m0(scale)
                value = tl.reshape(value, (WIDTH // GROUP, GROUP)) * scale[:, None]
                value = tl.reshape(value, (WIDTH,))
            else:
                scale = tl.load(scales + local * (WIDTH // GROUP) + col // GROUP)
                value = value * scale
        result = value.to(tl.bfloat16)
        tl.store(
            output + (token * PAD_HEADS + head_local) * WIDTH + col,
            tl.where(owned, result, tl.zeros_like(result)),
        )


@triton.jit
def _stage_engram_mxfp8_kernel(
    values,
    scales,
    hashes,
    dst_values,
    dst_scales,
    live_tokens,
    HEADS: tl.constexpr,
    WIDTH: tl.constexpr,
    BLOCK: tl.constexpr,
):
    token = tl.program_id(0)
    base = tl.program_id(1) * BLOCK
    k = base + tl.arange(0, BLOCK)
    in_row = k < HEADS * WIDTH
    active = tl.load(hashes + token * HEADS + k // WIDTH, (token < live_tokens) & in_row, other=-1) >= 0
    addr = token * HEADS * WIDTH + k
    x = tl.load(values + addr, active & in_row, other=0)
    tl.store(dst_values + addr, x, in_row)

    # Each int16 stores two E8M0 scales, one per 32 activation channels.
    CHANNELS_PER_PACKED_SCALE: tl.constexpr = 64
    g = base // CHANNELS_PER_PACKED_SCALE + tl.arange(0, BLOCK // CHANNELS_PER_PACKED_SCALE)
    in_scale = g < HEADS * WIDTH // CHANNELS_PER_PACKED_SCALE
    valid_scale = (
        tl.load(
            hashes + token * HEADS + g // (WIDTH // CHANNELS_PER_PACKED_SCALE),
            (token < live_tokens) & in_scale,
            other=-1,
        )
        >= 0
    )
    sf_addr = token * (HEADS * WIDTH // CHANNELS_PER_PACKED_SCALE) + g
    # Two packed E8M0 unit scales for a zero or padded head.
    sf = tl.load(scales + sf_addr, valid_scale & in_scale, other=0x7F7F)
    tl.store(dst_scales + sf_addr, sf, in_scale)


@triton.jit
def _engram_fetched_mxfp8_dequant_kernel(
    values_ptr,
    scales_ptr,
    indices_ptr,
    output_ptr,
    tokens,
    values_stride_t,
    scales_stride_t,
    indices_stride_t,
    WIDTH: tl.constexpr,
    BLOCK_DIM: tl.constexpr,
    HEADS: tl.constexpr,
    SF_PACKS: tl.constexpr,
    GROUP: tl.constexpr,
):
    row = tl.program_id(0)
    token = row // HEADS
    head = row % HEADS
    columns = tl.arange(0, BLOCK_DIM)
    column_valid = columns < WIDTH
    values = tl.load(values_ptr + token * values_stride_t + head * WIDTH + columns, mask=column_valid, other=0.0).to(
        tl.float32
    )

    scale_group = columns // GROUP
    packed_scale = tl.load(
        scales_ptr + token * scales_stride_t + head * SF_PACKS + scale_group // 2,
        mask=column_valid,
        other=0,
    ).to(tl.uint16)
    scale_byte = tl.where(scale_group % 2 == 0, packed_scale & 0xFF, packed_scale >> 8).to(tl.uint8)
    scale = _decode_e8m0(scale_byte)
    valid = tl.load(indices_ptr + token * indices_stride_t + head) >= 0
    result = (values * scale).to(tl.bfloat16)
    tl.store(
        output_ptr + token * HEADS * WIDTH + head * WIDTH + columns,
        tl.where(valid, result, tl.zeros_like(result)),
        mask=column_valid,
    )


@triton.jit
def _mapped_engram_gather_dequant_kernel(
    bases_ptr,
    ids_ptr,
    output_ptr,
    ids_stride,
    vocab_start,
    vocab_end,
    ROWS_PER_OWNER: tl.constexpr,
    ROW_BYTES: tl.constexpr,
    WEIGHT_BYTES: tl.constexpr,
    WIDTH: tl.constexpr,
    GROUP: tl.constexpr,
    HEAD_START: tl.constexpr,
    LOCAL_HEADS: tl.constexpr,
    PAD_HEADS: tl.constexpr,
    QUANTIZED: tl.constexpr,
    MXFP8: tl.constexpr,
):
    row = tl.program_id(0)
    token = row // LOCAL_HEADS
    head = row % LOCAL_HEADS
    source = tl.load(ids_ptr + token.to(tl.int64) * ids_stride + HEAD_START + head).to(tl.int64)
    valid = (source >= vocab_start) & (source < vocab_end)
    source = tl.where(valid, source, 0).to(tl.uint32)
    owner = source // ROWS_PER_OWNER
    local_row = source % ROWS_PER_OWNER
    address = tl.load(bases_ptr + owner).to(tl.uint64) + local_row.to(tl.uint64) * ROW_BYTES
    if MXFP8:
        codes = address.to(tl.pointer_type(tl.uint8))
    elif QUANTIZED:
        codes = address.to(tl.pointer_type(tl.int8))
    else:
        codes = address.to(tl.pointer_type(tl.bfloat16))
    col = tl.arange(0, WIDTH)
    if MXFP8:
        # Decode E4M3FN from the packed byte mapping without requiring native
        # FP8 loads/casts, preserving subnormals, signed zero and NaN encodings.
        bits = tl.load(codes + col).to(tl.int32) & 0xFF
        exponent = (bits >> 3) & 0xF
        mantissa = bits & 7
        normal = ((bits & 0x80) << 24) | ((exponent + 120) << 23) | (mantissa << 20)
        subnormal = mantissa.to(tl.float32) * (2.0**-9) * tl.where(bits & 0x80, -1.0, 1.0)
        value = tl.where(exponent == 0, subnormal, normal.to(tl.float32, bitcast=True))
        value = tl.where((bits & 0x7F) == 0x7F, float("nan"), value)
    else:
        value = tl.load(codes + col).to(tl.float32)
    if QUANTIZED:
        if MXFP8:
            scales = (address + WEIGHT_BYTES).to(tl.pointer_type(tl.uint8))
            groups = tl.arange(0, WIDTH // GROUP)
            scale = _decode_e8m0(tl.load(scales + groups))
            value = tl.reshape(value, (WIDTH // GROUP, GROUP)) * scale[:, None]
            value = tl.reshape(value, (WIDTH,))
        else:
            scales = (address + WEIGHT_BYTES).to(tl.pointer_type(tl.float32))
            value = value * tl.load(scales + col // GROUP)
    tl.store(
        output_ptr + (token.to(tl.int64) * PAD_HEADS + head) * WIDTH + col,
        tl.where(valid, value, 0).to(tl.bfloat16),
    )


def mapped_engram_gather_dequant(
    bases, indices, out, rows_per_owner, row_bytes, weight_bytes, head_start, local_heads, vocab_start, vocab_end, dtype
):
    """Read registered MemFabric rank slots into out, leaving padded heads untouched.

    bases is an int64 NPU vector of table starts in owner order. IDs have contiguous
    columns; out is contiguous BF16. Each row stores
    contiguous codes followed by group-32 scales (INT8/FP32 or MXFP8/E8M0), or
    unquantized BF16 values. The pool must outlive this call and graph replays.
    """
    rows = indices.shape[0] * local_heads
    if rows == 0:
        return
    init_device_properties_triton()
    _mapped_engram_gather_dequant_kernel[(rows,)](
        bases,
        indices,
        out,
        indices.stride(0),
        vocab_start,
        vocab_end,
        ROWS_PER_OWNER=rows_per_owner,
        ROW_BYTES=row_bytes,
        WEIGHT_BYTES=weight_bytes,
        WIDTH=out.shape[-1],
        GROUP=_SCALE_GROUP,
        HEAD_START=head_start,
        LOCAL_HEADS=local_heads,
        PAD_HEADS=out.shape[1],
        QUANTIZED=dtype != torch.bfloat16,
        MXFP8=dtype == torch.float8_e4m3fn,
        num_warps=4,
    )


# HY4 uses per-row FP8 scales and also supports batched reads from a contiguous BF16 mapping.
_ENGRAM_REUSE_PLAN_ROWS = 128
_ENGRAM_REUSE_SETUP_READ_COST = 4096
_ENGRAM_REUSE_HEAD_TILE = 32
_ENGRAM_REUSE_COLUMN_TILE = 512


@triton.jit
def _flash_engram_mapped_rows_kernel(
    hashes,
    weight_ptrs,
    scale_ptrs,
    output,
    vocab_start,
    vocab_end,
    HASH_STRIDE: tl.constexpr,
    HEAD_START: tl.constexpr,
    LOCAL_HEADS: tl.constexpr,
    WIDTH: tl.constexpr,
    BLOCK: tl.constexpr,
    CHUNK: tl.constexpr,
    FP8: tl.constexpr,
):
    row = tl.program_id(0)
    token = row // LOCAL_HEADS
    head = HEAD_START + row % LOCAL_HEADS
    index = tl.load(hashes + token * HASH_STRIDE + head).to(tl.int64)
    local_row = tl.minimum(tl.maximum(index - vocab_start, 0), vocab_end - vocab_start - 1)
    chunk = local_row // CHUNK
    offset = local_row % CHUNK
    cols = tl.arange(0, BLOCK)
    addr = tl.load(weight_ptrs + chunk)
    if FP8:
        weight = addr.to(tl.pointer_type(tl.uint8))
        bits = tl.load(weight + offset * WIDTH + cols, cols < WIDTH, other=0)
        value = bits.to(tl.float8e4nv, bitcast=True).to(tl.float32)
        value = tl.where((bits & 127) == 127, float("nan"), value)
        scales = tl.load(scale_ptrs + chunk).to(tl.pointer_type(tl.bfloat16))
        value = value * tl.load(scales + offset).to(tl.float32)
    else:
        weight = addr.to(tl.pointer_type(tl.bfloat16))
        value = tl.load(weight + offset * WIDTH + cols, cols < WIDTH, other=0).to(tl.float32)
    # A negative hash is a padded row. Write the mask with the gathered values.
    tl.store(output + row * WIDTH + cols, tl.where(index >= 0, value, 0.0), cols < WIDTH)


@triton.jit
def _read_batched_bf16_rows(
    hashes,
    weight_ptrs,
    output,
    vocab_start,
    vocab_end,
    count,
    HASH_STRIDE: tl.constexpr,
    HEAD_START: tl.constexpr,
    HEADS: tl.constexpr,
    WIDTH: tl.constexpr,
    COLS: tl.constexpr,
    CORES: tl.constexpr,
    ROWS: tl.constexpr,
):
    # The mapped UVA buffer is one allocation. Its first chunk is the base
    # of the whole table. Keep large table offsets in 64-bit arithmetic.
    weight = tl.load(weight_ptrs).to(tl.pointer_type(tl.bfloat16))
    cols = tl.arange(0, COLS)
    tiles = tl.cdiv(count, ROWS)
    span = tl.cdiv(tiles, CORES)
    first_tile = tl.program_id(0) * span
    for tile in range(first_tile, tl.minimum(first_tile + span, tiles)):
        for lane in tl.static_range(ROWS):
            row = tile * ROWS + lane
            hash_at = (row // HEADS) * HASH_STRIDE + HEAD_START + row % HEADS
            index = tl.load(hashes + hash_at, row < count, other=-1).to(tl.int64)
            local = tl.minimum(tl.maximum(index - vocab_start, 0), vocab_end - vocab_start - 1)
            valid_col = cols < WIDTH
            value = tl.load(weight + local * WIDTH + cols, (index >= 0) & valid_col, other=0)
            tl.store(output + row * WIDTH + cols, value.to(tl.float32), (row < count) & valid_col)


@triton.jit
def _flash_engram_batched_bf16_kernel(
    hashes,
    weight_ptrs,
    output,
    vocab_start,
    vocab_end,
    count,
    HASH_STRIDE: tl.constexpr,
    HEAD_START: tl.constexpr,
    HEADS: tl.constexpr,
    WIDTH: tl.constexpr,
    COLS: tl.constexpr,
    CORES: tl.constexpr,
    ROWS: tl.constexpr,
):
    _read_batched_bf16_rows(
        hashes,
        weight_ptrs,
        output,
        vocab_start,
        vocab_end,
        count,
        HASH_STRIDE,
        HEAD_START,
        HEADS,
        WIDTH,
        COLS,
        CORES,
        ROWS,
    )


@triton.jit
def _plan_mapped_row_reuse(
    hashes,
    keys,
    ordered,
    order,
    representatives,
    saved_reads,
    tokens,
    HASH_STRIDE: tl.constexpr,
    HEAD_START: tl.constexpr,
    HEADS: tl.constexpr,
    HEAD_TILE: tl.constexpr,
    PLAN_ROWS: tl.constexpr,
    SEARCH_STEPS: tl.constexpr,
):
    block = tl.program_id(0)
    rows = block * PLAN_ROWS + tl.arange(0, PLAN_ROWS)
    valid_rows = rows < tokens
    key = tl.load(keys + rows, valid_rows, other=0)
    lower = tl.zeros((PLAN_ROWS,), dtype=tl.int32)
    upper = tl.full((PLAN_ROWS,), tokens, dtype=tl.int32)
    for _ in range(SEARCH_STEPS):
        middle = (lower + upper) // 2
        looking = valid_rows & (lower < upper)
        before_key = tl.load(ordered + middle, looking, other=0) < key
        lower = tl.where(looking & before_key, middle + 1, lower)
        upper = tl.where(looking & ~before_key, middle, upper)
    proposed_rows = tl.load(order + lower, valid_rows, other=0).to(tl.int32)
    matches = valid_rows & (proposed_rows != rows)
    positive = tl.zeros((PLAN_ROWS,), dtype=tl.int32)
    for first_head in range(0, HEADS, HEAD_TILE):
        heads = first_head + tl.arange(0, HEAD_TILE)
        active = valid_rows[:, None] & (heads[None, :] < HEADS)
        offsets = HEAD_START + heads[None, :]
        current = tl.load(hashes + rows[:, None] * HASH_STRIDE + offsets, active, other=-1)
        other = tl.load(hashes + proposed_rows[:, None] * HASH_STRIDE + offsets, active, other=-1)
        mismatched = tl.sum((current != other).to(tl.int32), axis=1)
        matches &= mismatched == 0
        positive += tl.sum((current >= 0).to(tl.int32), axis=1)
    tl.store(representatives + rows, tl.where(matches, proposed_rows, rows), valid_rows)
    tl.store(saved_reads + block, tl.sum(tl.where(matches, positive, 0), axis=0))


@triton.jit
def _should_reuse_mapped_rows(saved_reads, plans, min_saved_reads, PLAN_BLOCK: tl.constexpr):
    offsets = tl.arange(0, PLAN_BLOCK)
    return tl.sum(tl.load(saved_reads + offsets, offsets < plans, other=0), 0) >= min_saved_reads


@triton.jit
def _read_groupwise_int8_row(
    weight,
    scale,
    index,
    vocab_start,
    vocab_end,
    first_column,
    WIDTH: tl.constexpr,
    GROUP_SIZE: tl.constexpr,
    COLS: tl.constexpr,
):
    index = index.to(tl.int64)
    owned = (index >= vocab_start) & (index < vocab_end)
    local = tl.where(owned, index - vocab_start, 0)
    columns = first_column + tl.arange(0, COLS)
    mask = owned & (columns < WIDTH)
    code = tl.load(weight + local * WIDTH + columns, mask, other=0).to(tl.float32)
    groups: tl.constexpr = WIDTH // GROUP_SIZE
    if COLS % GROUP_SIZE == 0:
        # Read each contiguous scale once; broadcast its value only after the UVA load.
        group_tile: tl.constexpr = COLS // GROUP_SIZE
        group = first_column // GROUP_SIZE + tl.arange(0, group_tile)
        values = tl.load(scale + local * groups + group, owned & (group < groups), other=0)
        group_scale = tl.reshape(tl.broadcast_to(values[:, None], (group_tile, GROUP_SIZE)), (COLS,))
    else:
        group_scale = tl.load(scale + local * groups + columns // GROUP_SIZE, mask, other=0)
    return code * group_scale


@triton.jit
def _read_batched_int8_rows(
    hashes,
    weight_ptrs,
    scale_ptrs,
    output,
    vocab_start,
    vocab_end,
    count,
    HASH_ROW_STRIDE: tl.constexpr,
    HASH_HEAD_STRIDE: tl.constexpr,
    HEAD_START: tl.constexpr,
    HEADS: tl.constexpr,
    WIDTH: tl.constexpr,
    GROUP_SIZE: tl.constexpr,
    COLS: tl.constexpr,
    CORES: tl.constexpr,
    ROWS: tl.constexpr,
):
    # Both UVA buffers are contiguous allocations; their first chunk is the table base.
    weight = tl.load(weight_ptrs).to(tl.pointer_type(tl.int8))
    scale = tl.load(scale_ptrs).to(tl.pointer_type(tl.float32))
    col = tl.arange(0, COLS)
    valid_col = col < WIDTH
    tiles = tl.cdiv(count, ROWS)
    span = tl.cdiv(tiles, CORES)
    first_tile = tl.program_id(0) * span
    for tile in range(first_tile, tl.minimum(first_tile + span, tiles)):
        for lane in tl.static_range(ROWS):
            row = tile * ROWS + lane
            token = row // HEADS
            head = HEAD_START + row % HEADS
            index = tl.load(hashes + token * HASH_ROW_STRIDE + head * HASH_HEAD_STRIDE, row < count, other=-1).to(
                tl.int64
            )
            values = _read_groupwise_int8_row(weight, scale, index, vocab_start, vocab_end, 0, WIDTH, GROUP_SIZE, COLS)
            tl.store(output + row * WIDTH + col, values, (row < count) & valid_col)


@triton.jit
def _read_adaptive_mapped_rows(
    hashes,
    representatives,
    saved_reads,
    weight_ptrs,
    scale_ptrs,
    output,
    vocab_start,
    vocab_end,
    tokens,
    plans,
    min_saved_reads,
    HASH_STRIDE: tl.constexpr,
    HEAD_START: tl.constexpr,
    HEADS: tl.constexpr,
    WIDTH: tl.constexpr,
    HEAD_TILE: tl.constexpr,
    REUSE_COLS: tl.constexpr,
    DIRECT_COLS: tl.constexpr,
    CORES: tl.constexpr,
    ROWS_PER_TILE: tl.constexpr,
    PLAN_BLOCK: tl.constexpr,
    GROUP_SIZE: tl.constexpr,
):
    if _should_reuse_mapped_rows(saved_reads, plans, min_saved_reads, PLAN_BLOCK):
        if GROUP_SIZE > 0:
            weight = tl.load(weight_ptrs).to(tl.pointer_type(tl.int8))
            scale = tl.load(scale_ptrs).to(tl.pointer_type(tl.float32))
        else:
            weight = tl.load(weight_ptrs).to(tl.pointer_type(tl.bfloat16))
        columns = tl.arange(0, REUSE_COLS)
        span = tl.cdiv(tokens, CORES)
        start = tl.program_id(0) * span
        for token in range(start, tl.minimum(start + span, tokens)):
            representative = tl.load(representatives + token)
            if representative == token:
                for first_head in range(0, HEADS, HEAD_TILE):
                    for head_offset in tl.static_range(HEAD_TILE):
                        head = first_head + head_offset
                        if head < HEADS:
                            hash_id = tl.load(hashes + token * HASH_STRIDE + HEAD_START + head)
                            for first_column in range(0, WIDTH, REUSE_COLS):
                                column = first_column + columns
                                if GROUP_SIZE > 0:
                                    values = _read_groupwise_int8_row(
                                        weight,
                                        scale,
                                        hash_id,
                                        vocab_start,
                                        vocab_end,
                                        first_column,
                                        WIDTH,
                                        GROUP_SIZE,
                                        REUSE_COLS,
                                    )
                                else:
                                    local = tl.minimum(
                                        tl.maximum(hash_id.to(tl.int64) - vocab_start, 0), vocab_end - vocab_start - 1
                                    )
                                    values = tl.load(
                                        weight + local * WIDTH + column,
                                        (hash_id >= 0) & (column < WIDTH),
                                        other=0,
                                    )
                                offset = (token * HEADS + head) * WIDTH + column
                                tl.store(output + offset, values, column < WIDTH)
    elif GROUP_SIZE > 0:
        _read_batched_int8_rows(
            hashes,
            weight_ptrs,
            scale_ptrs,
            output,
            vocab_start,
            vocab_end,
            tokens * HEADS,
            HASH_STRIDE,
            1,
            HEAD_START,
            HEADS,
            WIDTH,
            GROUP_SIZE,
            DIRECT_COLS,
            CORES,
            ROWS_PER_TILE,
        )
    else:
        _read_batched_bf16_rows(
            hashes,
            weight_ptrs,
            output,
            vocab_start,
            vocab_end,
            tokens * HEADS,
            HASH_STRIDE,
            HEAD_START,
            HEADS,
            WIDTH,
            DIRECT_COLS,
            CORES,
            ROWS_PER_TILE,
        )


@triton.jit
def _expand_mapped_reused_rows(
    output,
    representatives,
    saved_reads,
    tokens,
    plans,
    min_saved_reads,
    ROW_WIDTH: tl.constexpr,
    BLOCK_WIDTH: tl.constexpr,
    CORES: tl.constexpr,
    PLAN_BLOCK: tl.constexpr,
):
    if _should_reuse_mapped_rows(saved_reads, plans, min_saved_reads, PLAN_BLOCK):
        span = tl.cdiv(tokens, CORES)
        begin = tl.program_id(0) * span
        cols = tl.arange(0, BLOCK_WIDTH)
        for token in range(begin, tl.minimum(begin + span, tokens)):
            representative = tl.load(representatives + token)
            # A representative always maps to itself. Only duplicate rows are written here.
            if representative != token:
                for block in range(tl.cdiv(ROW_WIDTH, BLOCK_WIDTH)):
                    offset = block * BLOCK_WIDTH + cols
                    value = tl.load(output + representative * ROW_WIDTH + offset, offset < ROW_WIDTH, other=0)
                    tl.store(output + token * ROW_WIDTH + offset, value, offset < ROW_WIDTH)


def _plan_adaptive_mapped_rows(hashes, head_start, head_end):
    tokens = hashes.size(0)
    local_heads = head_end - head_start
    key = hashes[:, head_end - 1].contiguous()
    ordered, order = torch.sort(key)
    representatives = torch.empty(tokens, dtype=torch.int32, device=hashes.device)
    plans = triton.cdiv(tokens, _ENGRAM_REUSE_PLAN_ROWS)
    saved_reads = torch.empty(plans, dtype=torch.int32, device=hashes.device)
    # Sort one hash to find candidates; validate every local head before sharing
    # rows. Padded heads do not read the host table, so exclude them from savings.
    _plan_mapped_row_reuse[(plans,)](
        hashes,
        key,
        ordered,
        order,
        representatives,
        saved_reads,
        tokens,
        hashes.stride(0),
        head_start,
        local_heads,
        triton.next_power_of_2(min(local_heads, _ENGRAM_REUSE_HEAD_TILE)),
        _ENGRAM_REUSE_PLAN_ROWS,
        tokens.bit_length(),
    )
    return representatives, saved_reads


def _minimum_saved_mapped_reads(tokens, local_heads):
    # Charge fixed planning overhead and an allowance for copying reused rows in device memory.
    return _ENGRAM_REUSE_SETUP_READ_COST + triton.cdiv(3 * tokens * local_heads, 4)


def _gather_adaptive_mapped_rows(
    hashes,
    weight_ptrs,
    output,
    vocab_start,
    vocab_end,
    head_start,
    head_end,
    cores,
    rows_per_tile,
    vector_cores,
    scale_ptrs=None,
    group_size=0,
):
    tokens, local_heads, width = output.shape
    representatives, saved_reads = _plan_adaptive_mapped_rows(hashes, head_start, head_end)
    plans = saved_reads.numel()
    plan_block = triton.next_power_of_2(plans)
    min_saved_reads = _minimum_saved_mapped_reads(tokens, local_heads)
    _read_adaptive_mapped_rows[(cores,)](
        hashes,
        representatives,
        saved_reads,
        weight_ptrs,
        weight_ptrs if scale_ptrs is None else scale_ptrs,
        output,
        vocab_start,
        vocab_end,
        tokens,
        plans,
        min_saved_reads,
        hashes.stride(0),
        head_start,
        local_heads,
        width,
        min(local_heads, _ENGRAM_REUSE_HEAD_TILE),
        triton.next_power_of_2(min(width, _ENGRAM_REUSE_COLUMN_TILE)),
        triton.next_power_of_2(width),
        cores,
        rows_per_tile,
        plan_block,
        group_size,
    )
    expand_cores = min(tokens, vector_cores)
    _expand_mapped_reused_rows[(expand_cores,)](
        output,
        representatives,
        saved_reads,
        tokens,
        plans,
        min_saved_reads,
        local_heads * width,
        min(triton.next_power_of_2(local_heads * width), 4096),
        expand_cores,
        plan_block,
    )
    return output


def try_gather_flash_engram_int8_rows(
    hashes, weight_ptrs, scale_ptrs, head_start, head_end, vocab_start, vocab_end, *, codes, scales
):
    """Return FP32 HY4 rows from contiguous host mappings, or None for unsupported inputs.

    The caller owns both host mappings and keeps them registered while queued
    work uses their NPU pointers. Codes and scales supply the table metadata.
    """
    from vllm_ascend.device.device_config import is_950
    from vllm_ascend.ops.triton.triton_utils import get_vectorcore_num, init_device_properties_triton

    if hashes.device.type != "npu":
        return None

    if (
        weight_ptrs is None
        or scale_ptrs is None
        or weight_ptrs.device != hashes.device
        or scale_ptrs.device != hashes.device
        or hashes.ndim != 2
        or hashes.dtype not in (torch.int32, torch.int64)
        or not 0 <= head_start <= head_end <= hashes.size(1)
        or vocab_start < 0
        or codes.dtype != torch.int8
        or scales.dtype != torch.float32
        or codes.ndim != 2
        or scales.ndim != 2
        or not codes.is_contiguous()
        or not scales.is_contiguous()
        or not codes.size(0) == scales.size(0) == vocab_end - vocab_start
    ):
        return None
    width, groups = codes.size(1), scales.size(1)
    if not width or not groups or width % groups:
        return None

    tokens, heads = hashes.size(0), head_end - head_start
    output = torch.empty((tokens, heads, width), dtype=torch.float32, device=hashes.device)
    if not output.numel():
        return output
    if vocab_end == vocab_start:
        return None
    init_device_properties_triton()
    count = tokens * heads
    rows_per_tile = 4
    vector_cores = get_vectorcore_num()
    cores = min(vector_cores, triton.cdiv(count, rows_per_tile))

    if (tokens - 1) * heads >= _minimum_saved_mapped_reads(tokens, heads) and is_950():
        if hashes.stride(1) != 1:
            hashes = hashes.contiguous()
        return _gather_adaptive_mapped_rows(
            hashes,
            weight_ptrs,
            output,
            vocab_start,
            vocab_end,
            head_start,
            head_end,
            cores,
            rows_per_tile,
            vector_cores,
            scale_ptrs=scale_ptrs,
            group_size=width // groups,
        )
    _read_batched_int8_rows[(cores,)](
        hashes,
        weight_ptrs,
        scale_ptrs,
        output,
        vocab_start,
        vocab_end,
        count,
        hashes.stride(0),
        hashes.stride(1),
        head_start,
        heads,
        width,
        width // groups,
        triton.next_power_of_2(width),
        cores,
        rows_per_tile,
    )
    return output


def gather_flash_engram_rows(
    hashes, weight_ptrs, scale_ptrs, head_start, head_end, vocab_start, vocab_end, *, width, chunk_rows, contiguous_bf16
):
    """Gather FP32 rows from HY4 host mappings, optionally applying one BF16 scale per FP8 row."""
    from vllm_ascend.device.device_config import is_950
    from vllm_ascend.ops.triton.triton_utils import get_vectorcore_num, init_device_properties_triton

    tokens, local_heads = hashes.size(0), head_end - head_start
    output = torch.empty((tokens, local_heads, width), dtype=torch.float32, device=hashes.device)
    if output.numel():
        init_device_properties_triton()
        # Mapped gather kernels address adjacent hash columns with unit stride.
        if hashes.stride(-1) != 1:
            hashes = hashes.contiguous()
        if scale_ptrs is None and contiguous_bf16:
            count = tokens * local_heads
            rows_per_tile = 4
            vector_cores = get_vectorcore_num()
            cores = min(32, vector_cores, triton.cdiv(count, rows_per_tile))

            # Even ideal reuse leaves one token's host reads. Skip planning
            # when that upper bound cannot cover the estimated cost.
            max_saved_reads = (tokens - 1) * local_heads
            if max_saved_reads >= _minimum_saved_mapped_reads(tokens, local_heads) and is_950():
                return _gather_adaptive_mapped_rows(
                    hashes,
                    weight_ptrs,
                    output,
                    vocab_start,
                    vocab_end,
                    head_start,
                    head_end,
                    cores,
                    rows_per_tile,
                    vector_cores,
                )
            _flash_engram_batched_bf16_kernel[(cores,)](
                hashes,
                weight_ptrs,
                output,
                vocab_start,
                vocab_end,
                count,
                hashes.stride(0),
                head_start,
                local_heads,
                width,
                triton.next_power_of_2(width),
                cores,
                rows_per_tile,
            )
            return output
        _flash_engram_mapped_rows_kernel[(tokens * local_heads,)](
            hashes,
            weight_ptrs,
            weight_ptrs if scale_ptrs is None else scale_ptrs,
            output,
            vocab_start,
            vocab_end,
            hashes.stride(0),
            head_start,
            local_heads,
            width,
            triton.next_power_of_2(width),
            chunk_rows,
            scale_ptrs is not None,
        )
    return output


@triton.jit
def _lookup_norm_kernel(
    source,
    hashes,
    gamma,
    output,
    row_stride: tl.constexpr,
    head_stride: tl.constexpr,
    col_stride: tl.constexpr,
    hash_row_stride: tl.constexpr,
    hash_head_stride: tl.constexpr,
    heads: tl.constexpr,
    width: tl.constexpr,
    epsilon: tl.constexpr,
    block: tl.constexpr,
):
    row = tl.program_id(0)
    head = tl.program_id(1)
    col = tl.arange(0, block)
    valid = tl.load(hashes + row * hash_row_stride + head * hash_head_stride) >= 0
    value = tl.load(
        source + row * row_stride + head * head_stride + col * col_stride,
        col < width,
        0,
    ).to(tl.float32)
    value = tl.where(valid, value, 0.0)
    inverse = tl.rsqrt(tl.sum(value * value, 0) / width + epsilon)
    weight = tl.load(gamma + head * width + col, col < width, 0).to(tl.float32)
    normalized = (value * inverse) * weight
    tl.store(output + (row * heads + head) * width + col, normalized, col < width)


def fused_lookup_norm(source, hashes, gamma, epsilon, output_dtype):
    rows, heads, width = source.shape
    output = torch.empty(source.shape, device=source.device, dtype=output_dtype)
    _lookup_norm_kernel[(rows, heads)](
        source,
        hashes,
        gamma,
        output,
        source.stride(0),
        source.stride(1),
        source.stride(2),
        hashes.stride(0),
        hashes.stride(1),
        heads,
        width,
        epsilon,
        triton.next_power_of_2(width),
        enable_fp_fusion=False,
        enable_graph_optimize=False,
    )
    return output


@triton.jit(do_not_specialize=["tokens"])
def _apply_lookup_norm_with_inverse(
    rows,
    inverse,
    gamma,
    output,
    tokens,
    HEADS: tl.constexpr,
    WIDTH: tl.constexpr,
    BLOCK: tl.constexpr,
    CORES: tl.constexpr,
):
    tiles = tl.cdiv(tokens, BLOCK)
    tiles_per_core = tl.cdiv(tiles, CORES)
    start = tl.program_id(0) * tiles_per_core
    stop = tl.minimum(start + tiles_per_core, tiles)
    col = tl.arange(0, triton.next_power_of_2(HEADS * WIDTH))
    gamma_live = col < HEADS * WIDTH
    weight = tl.load(gamma + col, gamma_live, other=0)
    for tile in range(start, stop):
        token = tile * BLOCK + tl.arange(0, BLOCK)
        index = token[:, None] * (HEADS * WIDTH) + col[None, :]
        valid = (token[:, None] < tokens) & gamma_live[None, :]
        value = tl.load(rows + index, valid, other=0)
        rstd = tl.load(inverse + token[:, None] * HEADS + col[None, :] // WIDTH, valid, other=0)
        tl.store(output + index, (value * rstd) * weight[None, :], valid)


@triton.jit(do_not_specialize=["groups"])
def _apply_lookup_norm(
    rows,
    gamma,
    output,
    groups,
    EPS: tl.constexpr,
    HEADS: tl.constexpr,
    WIDTH: tl.constexpr,
    BLOCK: tl.constexpr,
    CORES: tl.constexpr,
):
    tiles = tl.cdiv(groups, BLOCK)
    tiles_per_core = tl.cdiv(tiles, CORES)
    start = tl.program_id(0) * tiles_per_core
    stop = tl.minimum(start + tiles_per_core, tiles)
    col = tl.arange(0, triton.next_power_of_2(WIDTH))
    group_lane = tl.arange(0, BLOCK)
    if BLOCK % HEADS == 0:
        weight = tl.load(gamma + (group_lane[:, None] % HEADS) * WIDTH + col[None, :], col[None, :] < WIDTH, other=0)
    for tile in range(start, stop):
        group = tile * BLOCK + group_lane
        valid = (group[:, None] < groups) & (col[None, :] < WIDTH)
        if BLOCK % HEADS != 0:
            weight = tl.load(gamma + (group[:, None] % HEADS) * WIDTH + col[None, :], col[None, :] < WIDTH, other=0)
        index = group[:, None] * WIDTH + col[None, :]
        value = tl.load(rows + index, valid, other=0)
        mean = tl.sum(value * value, axis=1) * (1.0 / WIDTH)
        # CANN takes the FP32 sqrt first, then corrects the reciprocal.
        # A direct rsqrt rounds differently on Ascend 950.
        root = tl.sqrt(mean + EPS)
        inv = 1.0 / root
        inv = tl.fma(inv, tl.fma(-root, inv, 1.0), inv)
        tl.store(output + index, (value * inv[:, None]) * weight, valid)


def apply_lookup_norm(rows, gamma, dtype, eps, *, inverse=None):
    from vllm_ascend.ops.triton.triton_utils import get_vectorcore_num, init_device_properties_triton

    tokens, heads, width = rows.shape
    out = torch.empty_like(rows, dtype=dtype)
    init_device_properties_triton()
    if inverse is None:
        groups = tokens * heads
        block = 64
        cores = min(triton.cdiv(groups, block), get_vectorcore_num())
        _apply_lookup_norm[(cores,)](rows, gamma, out, groups, eps, heads, width, block, cores, enable_fp_fusion=False)
    else:
        # The kernel spans all local heads per token. Bound its live tile as TP shrinks.
        block = min(16, max(1, 4096 // triton.next_power_of_2(heads * width)))
        cores = min(triton.cdiv(tokens, block), get_vectorcore_num())
        _apply_lookup_norm_with_inverse[(cores,)](
            rows, inverse, gamma, out, tokens, heads, width, block, cores, enable_fp_fusion=False
        )
    return out


@triton.jit
def _scatter_engram_rows(
    source,
    output0,
    output1,
    output2,
    output3,
    strides: tl.constexpr,
    N: tl.constexpr,
    HEADS: tl.constexpr,
    DIM: tl.constexpr,
    SOURCE_LAYER: tl.constexpr,
    BLOCK: tl.constexpr,
):
    layer = tl.program_id(1)
    i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    valid = i < N
    value = tl.load(source + layer * SOURCE_LAYER + i, valid, other=0).to(tl.float32)
    token = i // (HEADS * DIM)
    head = (i // DIM) % HEADS
    channel = i % DIM
    if layer == 0:
        offset = token * strides[0][0] + head * strides[0][1] + channel * strides[0][2]
        tl.store(output0 + offset, value, valid)
    elif layer == 1:
        offset = token * strides[1][0] + head * strides[1][1] + channel * strides[1][2]
        tl.store(output1 + offset, value, valid)
    elif layer == 2:
        offset = token * strides[2][0] + head * strides[2][1] + channel * strides[2][2]
        tl.store(output2 + offset, value, valid)
    else:
        offset = token * strides[3][0] + head * strides[3][1] + channel * strides[3][2]
        tl.store(output3 + offset, value, valid)


def scatter_engram_rows(source, outputs):
    """Convert stacked BF16 NPU rows into existing FP32 graph buffers once.

    Returns False for unsupported layouts so callers retain their old copies.
    Performs no allocation, address-table upload, or device-to-host conversion.
    """
    # Ascend launch ABI requires explicit output pointer arguments. The current
    # HY4 model has four Engram layers; other layouts retain the original copies.
    if len(outputs) != 4 or source.ndim != 4 or not source.is_contiguous():
        return False
    if source.dtype != torch.bfloat16 or source.device.type != "npu":
        return False
    if source.shape[0] != len(outputs):
        return False
    shape = tuple(source.shape[1:])
    if any(tuple(out.shape) != shape or out.dtype != torch.float32 or out.device != source.device for out in outputs):
        return False
    # Outputs are distinct, persistent layer buffers owned by model_state.
    size = source[0].numel()
    if size:
        _scatter_engram_rows[(triton.cdiv(size, 256), len(outputs))](
            source,
            outputs[0],
            outputs[1],
            outputs[2],
            outputs[3],
            tuple(tuple(out.stride()) for out in outputs),
            size,
            shape[1],
            shape[2],
            source.stride(0),
            256,
        )
    return True


@triton.jit
def _pack_engram_row_hashes(
    src,
    dst,
    S0: tl.constexpr,
    S1: tl.constexpr,
    S2: tl.constexpr,
    T: tl.constexpr,
    H: tl.constexpr,
    N: tl.constexpr,
    BLOCK: tl.constexpr,
):
    i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    value = tl.load(src + (i // (T * H)) * S0 + ((i // H) % T) * S1 + (i % H) * S2, i < N, other=0)
    tl.store(dst + i, value, i < N)


def pack_engram_row_hashes(hashes, output):
    """Pack a strided [layers, tokens, heads] view into preallocated contiguous storage."""
    _, tokens, heads = hashes.shape
    block = 256
    _pack_engram_row_hashes[(triton.cdiv(hashes.numel(), block),)](
        hashes, output, *hashes.stride(), tokens, heads, hashes.numel(), block
    )
