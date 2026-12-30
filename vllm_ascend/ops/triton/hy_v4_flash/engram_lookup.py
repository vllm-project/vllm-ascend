# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Isolated HY4 Engram lookup, normalization and persistent-buffer writes."""

from __future__ import annotations

import torch
from vllm.triton_utils import tl, triton

from vllm_ascend.ops.triton.triton_utils import init_device_properties_triton

# HY4 uses per-row FP8 scales and also supports batched reads from a contiguous BF16 mapping.
_ENGRAM_REUSE_PLAN_ROWS = 128

_ENGRAM_REUSE_SETUP_READ_COST = 4096

_ENGRAM_REUSE_HEAD_TILE = 32

_ENGRAM_REUSE_COLUMN_TILE = 512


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


@triton.jit(do_not_specialize=["count"])
def _decode_engram_rows_kernel(
    hashes,
    weight0,
    weight1,
    weight2,
    weight3,
    out0,
    out1,
    out2,
    out3,
    count,
    LAYER_STRIDE: tl.constexpr,
    HEADS: tl.constexpr,
    WIDTH: tl.constexpr,
    COLS: tl.constexpr,
    END0: tl.constexpr,
    END1: tl.constexpr,
    END2: tl.constexpr,
    END3: tl.constexpr,
    CORES: tl.constexpr,
    ROWS: tl.constexpr,
):
    layer = tl.program_id(1)
    if layer == 0:
        ptrs, output, end = weight0, out0, END0
    elif layer == 1:
        ptrs, output, end = weight1, out1, END1
    elif layer == 2:
        ptrs, output, end = weight2, out2, END2
    else:
        ptrs, output, end = weight3, out3, END3
    # A token prefix retains the full capture capacity between layers.
    _read_batched_bf16_rows(
        hashes + layer * LAYER_STRIDE, ptrs, output, 0, end, count, HEADS, 0, HEADS, WIDTH, COLS, CORES, ROWS
    )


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
    # Read each contiguous scale once; broadcast its value only after the UVA load.
    group_tile: tl.constexpr = COLS // GROUP_SIZE
    group = first_column // GROUP_SIZE + tl.arange(0, group_tile)
    values = tl.load(scale + local * groups + group, owned & (group < groups), other=0)
    group_scale = tl.reshape(tl.broadcast_to(values[:, None], (group_tile, GROUP_SIZE)), (COLS,))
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
    # Distribute the tail across programs (48 tiles use all 32 programs).
    for tile in range(tl.program_id(0), tiles, CORES):
        for lane in tl.static_range(ROWS):
            row = tile * ROWS + lane
            token = row // HEADS
            head = HEAD_START + row % HEADS
            index = tl.load(hashes + token * HASH_ROW_STRIDE + head * HASH_HEAD_STRIDE, row < count, other=-1).to(
                tl.int64
            )
            # Invalid IDs are masked by _read_groupwise_int8_row.
            values = _read_groupwise_int8_row(weight, scale, index, vocab_start, vocab_end, 0, WIDTH, GROUP_SIZE, COLS)
            tl.store(output + row * WIDTH + col, values, (row < count) & valid_col)


@triton.jit(do_not_specialize=["count", "stride"])
def _decode_four_int8_rows(
    hashes,
    w0,
    w1,
    w2,
    w3,
    s0,
    s1,
    s2,
    s3,
    o0,
    o1,
    o2,
    o3,
    count,
    stride,
    heads: tl.constexpr,
    width: tl.constexpr,
    cols: tl.constexpr,
    end0: tl.constexpr,
    end1: tl.constexpr,
    end2: tl.constexpr,
    end3: tl.constexpr,
    cores: tl.constexpr,
):
    layer = tl.program_id(1)
    if layer == 0:
        weight, scales, output, end = w0, s0, o0, end0
    elif layer == 1:
        weight, scales, output, end = w1, s1, o1, end1
    elif layer == 2:
        weight, scales, output, end = w2, s2, o2, end2
    else:
        weight, scales, output, end = w3, s3, o3, end3
    _read_batched_int8_rows(
        hashes + layer * stride,
        weight,
        scales,
        output,
        0,
        end,
        count,
        heads,
        1,
        0,
        heads,
        width,
        16,
        cols,
        cores,
        4,
    )


@triton.jit
def _read_packed128_rows(ptrs, ids, output, end, count, CHUNK: tl.constexpr, CORES: tl.constexpr, ROWS: tl.constexpr):
    # Each mapped row has 24 words of INT8 codes, six unmodified FP32 scales,
    # and two padding words. The low byte of each word is the first channel.
    lane = tl.arange(0, 32)
    col = tl.arange(0, 128)
    for tile in range(tl.program_id(0), tl.cdiv(count, ROWS), CORES):
        for i in tl.static_range(ROWS):
            row = tile * ROWS + i
            if ROWS == 1:
                index = tl.load(ids + row).to(tl.int64)
            else:
                index = tl.load(ids + row, row < count, other=-1).to(tl.int64)
            valid = (index >= 0) & (index < end)
            x = tl.minimum(tl.maximum(index, 0), end - 1)
            base = tl.load(ptrs + x // CHUNK).to(tl.pointer_type(tl.int32))
            raw = tl.load(base + (x % CHUNK) * 32 + lane)
            scale = tl.gather(raw, 24 + lane // 4, 0).to(tl.float32, bitcast=True)
            p0 = ((raw << 24) >> 24).to(tl.float32) * scale
            p1 = ((raw << 16) >> 24).to(tl.float32) * scale
            p2 = ((raw << 8) >> 24).to(tl.float32) * scale
            p3 = (raw >> 24).to(tl.float32) * scale
            values = tl.reshape(tl.join(tl.join(p0, p2), tl.join(p1, p3)), (128,))
            tl.store(output + row * 96 + col, tl.where(valid, values, 0.0), (row < count) & (col < 96))


@triton.jit(do_not_specialize=["count", "stride"])
def _decode_four_packed128_rows(
    hashes,
    w0,
    w1,
    w2,
    w3,
    o0,
    o1,
    o2,
    o3,
    count,
    stride,
    END0: tl.constexpr,
    END1: tl.constexpr,
    END2: tl.constexpr,
    END3: tl.constexpr,
    CHUNK: tl.constexpr,
    CORES: tl.constexpr,
    ROWS: tl.constexpr = 1,
):
    layer = tl.program_id(1)
    if layer == 0:
        ptrs, output, end = w0, o0, END0
    elif layer == 1:
        ptrs, output, end = w1, o1, END1
    elif layer == 2:
        ptrs, output, end = w2, o2, END2
    else:
        ptrs, output, end = w3, o3, END3
    # The graph input slice retains its capacity stride between layers.
    _read_packed128_rows(ptrs, hashes + layer * stride, output, end, count, CHUNK, CORES, ROWS)


@triton.jit(do_not_specialize=["count"])
def _single_packed128_rows(ptrs, hashes, output, count, END: tl.constexpr, CHUNK: tl.constexpr, CORES: tl.constexpr):
    _read_packed128_rows(ptrs, hashes, output, END, count, CHUNK, CORES, 1)


def _packed128_valid(ptrs, end, chunk_rows, out, tokens, device):
    return (
        end > 0
        and chunk_rows > 0
        and ptrs is not None
        and ptrs.dtype == torch.int64
        and ptrs.device == device
        and ptrs.ndim == 1
        and ptrs.is_contiguous()
        and ptrs.numel() >= (end + chunk_rows - 1) // chunk_rows
        and out.shape == (tokens, 16, 96)
        and out.dtype == torch.float32
        and out.device == device
        and out.is_contiguous()
    )


def try_gather_decode_engram_rows_packed128(hashes, weight_ptrs, vocab_ends, outputs, *, chunk_rows):
    """Gather all four packed tables, or decline without modifying the graph buffers."""
    if (
        not (len(weight_ptrs) == len(vocab_ends) == len(outputs) == 4)
        or hashes.ndim != 3
        or hashes.shape[0] != 4
        or hashes.shape[2] != 16
        or hashes.device.type != "npu"
        or hashes.dtype != torch.int32
        or hashes.stride(1) != 16
        or hashes.stride(2) != 1
    ):
        return False
    tokens = hashes.shape[1]
    if not all(
        _packed128_valid(p, end, chunk_rows, out, tokens, hashes.device)
        for p, end, out in zip(weight_ptrs, vocab_ends, outputs, strict=True)
    ):
        return False
    if tokens:
        # Fixed launch shape across decode buckets. Two rows per tile amortize the loop overhead.
        cores = 64
        _decode_four_packed128_rows[(cores, 4)](
            hashes, *weight_ptrs, *outputs, tokens * 16, hashes.stride(0), *vocab_ends, chunk_rows, cores, 2
        )
    return True


def gather_engram_rows_packed128(hashes, ptrs, vocab_end, *, chunk_rows, out=None):
    """Read one packed table into an optional caller-owned FP32 output, zeroing invalid IDs."""
    if (
        hashes.ndim != 2
        or hashes.shape[1] != 16
        or hashes.device.type != "npu"
        or hashes.dtype not in (torch.int32, torch.int64)
    ):
        raise ValueError("Invalid HY4 packed128 Engram hashes")
    tokens = hashes.shape[0]
    if out is None:
        out = torch.empty((tokens, 16, 96), device=hashes.device, dtype=torch.float32)
    if not _packed128_valid(ptrs, vocab_end, chunk_rows, out, tokens, hashes.device):
        raise ValueError("Invalid HY4 packed128 mapping or output")
    if tokens:
        cores = 64
        _single_packed128_rows[(cores,)](ptrs, hashes.contiguous(), out, tokens * 16, vocab_end, chunk_rows, cores)
    return out


def try_gather_decode_engram_rows(hashes, weight_ptrs, vocab_ends, outputs, *, scale_ptrs=None):
    """Gather four complete BF16 or group-16 INT8 tables into the existing Decode graph inputs in one launch."""
    layers = 4
    if not (len(weight_ptrs) == len(vocab_ends) == len(outputs) == layers):
        return False
    if hashes.ndim != 3 or hashes.shape[0] != layers or hashes.dtype != torch.int32:
        return False
    _, tokens, heads = hashes.shape
    if hashes.stride(1) != heads or hashes.stride(2) != 1 or not heads or outputs[0].ndim != 3:
        return False
    width = outputs[0].shape[2]
    if not width or any(
        out.shape != (tokens, heads, width)
        or out.dtype != torch.float32
        or out.device != hashes.device
        or not out.is_contiguous()
        or ptrs.dtype != torch.int64
        or ptrs.device != hashes.device
        or not ptrs.numel()
        or end <= 0
        for out, ptrs, end in zip(outputs, weight_ptrs, vocab_ends, strict=True)
    ):
        return False
    # Both decode paths use a fixed grid across token buckets.
    cores = 32
    if scale_ptrs is not None:
        if (
            width % 16
            or len(scale_ptrs) != layers
            or any(ptrs.dtype != torch.int64 or ptrs.device != hashes.device or not ptrs.numel() for ptrs in scale_ptrs)
        ):
            return False
        if tokens:
            count = tokens * heads
            _decode_four_int8_rows[(cores, layers)](
                hashes,
                *weight_ptrs,
                *scale_ptrs,
                *outputs,
                count,
                hashes.stride(0),
                heads,
                width,
                triton.next_power_of_2(width),
                *vocab_ends,
                cores,
            )
        return True
    if tokens:
        rows_per_tile = 4
        _decode_engram_rows_kernel[(cores, layers)](
            hashes,
            *weight_ptrs,
            *outputs,
            tokens * heads,
            hashes.stride(0),
            heads,
            width,
            triton.next_power_of_2(width),
            *vocab_ends,
            cores,
            rows_per_tile,
        )
    return True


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
def _read_adaptive_mapped_rows(
    hashes,
    representatives,
    saved_reads,
    weight_ptrs,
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
):
    if _should_reuse_mapped_rows(saved_reads, plans, min_saved_reads, PLAN_BLOCK):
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


def gather_flash_engram_rows(
    hashes,
    weight_ptrs,
    scale_ptrs,
    head_start,
    head_end,
    vocab_start,
    vocab_end,
    *,
    width,
    chunk_rows,
    contiguous_bf16,
    out=None,
    int8_group=0,
):
    """Gather BF16/FP8 rows or dequantize grouped INT8 host mappings to FP32."""
    from vllm_ascend.device.device_config import is_950
    from vllm_ascend.ops.triton.triton_utils import get_vectorcore_num, init_device_properties_triton

    if int8_group is None or int8_group < 0 or (int8_group and width % int8_group):
        raise ValueError("HY4 INT8 Engram group size must divide the row width")
    if int8_group and (scale_ptrs is None or contiguous_bf16):
        raise ValueError("HY4 INT8 Engram requires mapped FP32 group scales and INT8 storage")
    tokens, local_heads = hashes.size(0), head_end - head_start
    shape = (tokens, local_heads, width)
    if out is None:
        out = torch.empty(shape, dtype=torch.float32, device=hashes.device)
    elif out.shape != shape or out.dtype != torch.float32 or out.device != hashes.device or not out.is_contiguous():
        raise ValueError("HY4 mapped Engram output must be a contiguous FP32 tensor on the hash device")
    output = out
    if output.numel():
        # Mapped gather kernels address adjacent hash columns with unit stride.
        if hashes.stride(-1) != 1:
            hashes = hashes.contiguous()
        if scale_ptrs is None and contiguous_bf16:
            init_device_properties_triton()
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

        host_uva_engram_gather(
            weight_ptrs,
            scale_ptrs,
            hashes,
            output,
            chunk_rows=chunk_rows,
            vocab_start=vocab_start,
            vocab_end=vocab_end,
            head_start=head_start,
            local_heads=local_heads,
            group_size=int8_group or 32,
            row_fp8=scale_ptrs is not None and not int8_group,
            clamp_ids=True,
            mask_shard=bool(int8_group),
        )
    return output


def fused_lookup_norm(source, hashes, gamma, epsilon, output_dtype):
    tokens, heads, width = source.shape
    output = torch.empty(source.shape, device=source.device, dtype=output_dtype)
    if tokens:
        layer_norm_fwd_npu(
            source.flatten(1),
            gamma.flatten(),
            None,
            epsilon,
            out=output.flatten(1),
            group_size=width,
            is_rms_norm=True,
            row_mask=hashes.contiguous(),
            rstd_mode="rsqrt",
            return_rstd=False,
        )
    return output


def apply_lookup_norm(rows, gamma, dtype, eps, *, inverse=None):
    tokens, heads, width = rows.shape
    output = torch.empty_like(rows, dtype=dtype)
    if tokens:
        layer_norm_fwd_npu(
            rows.flatten(1),
            gamma.flatten(),
            None,
            eps,
            out=output.flatten(1),
            group_size=width,
            is_rms_norm=True,
            inverse=None if inverse is None else inverse.reshape(tokens, heads),
            rstd_mode="corrected_reciprocal",
            return_rstd=False,
        )
    return output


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


# HY4 has different output/rounding contracts from the shared Engram kernels.
# Keep these specializations local so legacy kernels and their cache keys stay intact.
@triton.jit
def _engram_host_uva_gather_dequant_kernel(
    codes_ptrs,
    scales_ptrs,
    ids,
    output,
    vocab_start,
    vocab_end,
    ids_stride_t,
    CHUNK: tl.constexpr,
    WIDTH: tl.constexpr,
    GROUP: tl.constexpr,
    HEAD_START: tl.constexpr,
    LOCAL_HEADS: tl.constexpr,
    PAD_HEADS: tl.constexpr,
    QUANTIZED: tl.constexpr,
    BLOCK_WIDTH: tl.constexpr,
    ROW_FP8: tl.constexpr = False,
    CLAMP_IDS: tl.constexpr = False,
    MASK_SHARD: tl.constexpr = True,
):
    # Every launched program owns one row; the host wrapper pads column lanes.
    row = tl.program_id(0)
    token = row // LOCAL_HEADS
    head_local = row % LOCAL_HEADS
    index = tl.load(ids + token * ids_stride_t + HEAD_START + head_local).to(tl.int64)
    owned = (index >= vocab_start) & (index < vocab_end)
    if CLAMP_IDS:
        local_row = tl.minimum(tl.maximum(index - vocab_start, 0), vocab_end - vocab_start - 1)
    else:
        local_row = tl.where(owned, index - vocab_start, 0)
    if not MASK_SHARD:
        owned = index >= 0
    chunk = local_row // CHUNK
    local = local_row % CHUNK
    if ROW_FP8:
        codes = tl.load(codes_ptrs + chunk).to(tl.pointer_type(tl.uint8))
    elif QUANTIZED:
        codes = tl.load(codes_ptrs + chunk).to(tl.pointer_type(tl.int8))
    else:
        codes = tl.load(codes_ptrs + chunk).to(tl.pointer_type(tl.bfloat16))
    col = tl.arange(0, BLOCK_WIDTH)
    if ROW_FP8:
        bits = tl.load(codes + local * WIDTH + col, col < WIDTH, other=0)
        value = bits.to(tl.float8e4nv, bitcast=True).to(tl.float32)
        value = tl.where((bits & 127) == 127, float("nan"), value)
        scales = tl.load(scales_ptrs + chunk).to(tl.pointer_type(tl.bfloat16))
        value *= tl.load(scales + local).to(tl.float32)
    else:
        value = tl.load(codes + local * WIDTH + col, col < WIDTH, other=0).to(tl.float32)
        if QUANTIZED:
            scales = tl.load(scales_ptrs + chunk).to(tl.pointer_type(tl.float32))
            scale = tl.load(scales + local * (WIDTH // GROUP) + col // GROUP, col < WIDTH, other=0)
            value = value * scale
    result = value.to(output.dtype.element_ty)
    output_row = row if PAD_HEADS == LOCAL_HEADS else token * PAD_HEADS + head_local
    tl.store(output + output_row * WIDTH + col, tl.where(owned, result, tl.zeros_like(result)), col < WIDTH)


def host_uva_engram_gather(
    codes_ptrs,
    scales_ptrs,
    ids,
    output,
    *,
    chunk_rows,
    vocab_start,
    vocab_end,
    head_start,
    local_heads,
    group_size=32,
    row_fp8=False,
    clamp_ids=False,
    mask_shard=True,
):
    """Gather chunked BF16/INT8 or per-row FP8 mappings into caller-owned rows.

    Output is contiguous [tokens, padded_heads, width], BF16 or FP32. INT8
    scales are FP32 per group; row_fp8 uses BF16 per-row scales. By default
    IDs outside this shard are zero. clamp_ids clamps reads to the owned
    range; mask_shard=False retains nonnegative out-of-shard IDs as well.
    Both mappings must outlive graph replay.
    """
    if row_fp8 and scales_ptrs is None:
        raise ValueError("Per-row FP8 gather requires mapped BF16 scales")
    rows = ids.shape[0] * local_heads
    if rows:
        init_device_properties_triton()
        _engram_host_uva_gather_dequant_kernel[(rows,)](
            codes_ptrs,
            scales_ptrs,
            ids,
            output,
            vocab_start,
            vocab_end,
            ids.stride(0),
            CHUNK=chunk_rows,
            WIDTH=output.shape[-1],
            GROUP=group_size,
            HEAD_START=head_start,
            LOCAL_HEADS=local_heads,
            PAD_HEADS=output.shape[1],
            QUANTIZED=scales_ptrs is not None,
            ROW_FP8=row_fp8,
            CLAMP_IDS=clamp_ids,
            BLOCK_WIDTH=triton.next_power_of_2(output.shape[-1]),
            MASK_SHARD=mask_shard,
            num_warps=4,
        )
    return output


# Adapted from fla/modules/layernorm_gated.py, Copyright (c) 2024, Tri Dao.
# Retain the qualified arithmetic, launch choices and optional RMS statistics.
_ACTIVATION_SWISH = 0
_ACTIVATION_SIGMOID = 1


def _activation_id(activation: str) -> int:
    if activation in ("swish", "silu"):
        return _ACTIVATION_SWISH
    if activation == "sigmoid":
        return _ACTIVATION_SIGMOID
    raise ValueError(f"Unsupported activation: {activation}")


@triton.heuristics({"HAS_BIAS": lambda args: args["B"] is not None})
@triton.heuristics({"HAS_Z": lambda args: args["Z"] is not None})
@triton.heuristics({"HAS_ROW_MASK": lambda args: args["RowMask"] is not None})
@triton.heuristics({"HAS_INVERSE": lambda args: args["Inverse"] is not None})
@triton.jit(do_not_specialize=["stride_x_row", "stride_y_row", "stride_z_row", "M", "N", "eps"])
def _layer_norm_fwd_1pass_kernel_npu(
    X,  # pointer to the input
    Y,  # pointer to the output
    W,  # pointer to the weights
    B,  # pointer to the biases
    Z,  # pointer to the other branch
    Mean,  # pointer to the mean
    Rstd,  # pointer to the 1/std
    stride_x_row,  # how much to increase the pointer when moving by 1 row
    stride_y_row,
    stride_z_row,
    M,  # number of rows in X
    N,  # number of columns in X
    eps,  # epsilon to avoid division by zero
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    HAS_BIAS: tl.constexpr,
    HAS_Z: tl.constexpr,
    NORM_BEFORE_GATE: tl.constexpr,
    IS_RMS_NORM: tl.constexpr,
    ACTIVATION: tl.constexpr,
    RowMask=None,
    Inverse=None,
    GROUPS: tl.constexpr = 1,
    HAS_ROW_MASK: tl.constexpr = False,
    HAS_INVERSE: tl.constexpr = False,
    RSTD_MODE: tl.constexpr = 0,
    RMS_WIDTH: tl.constexpr = 0,
):
    # Map the program id to the row of X and Y it should compute.
    pid_m = tl.program_id(0)
    group = tl.program_id(1)
    if not IS_RMS_NORM:
        Mean += group * M
    if Rstd is not None:
        Rstd += group * M
    W += group * N
    if HAS_BIAS:
        B += group * N

    # Compute row indices for this program
    rows = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    cols = tl.arange(0, BLOCK_N)

    # Mask for valid rows and cols
    row_mask = rows < M
    col_mask = cols < N

    # Load weight once (broadcasted over rows)
    w = tl.load(W + cols, mask=col_mask).to(tl.float32)
    if HAS_BIAS:
        b = tl.load(B + cols, mask=col_mask).to(tl.float32)

    # Load X: shape [BLOCK_M, BLOCK_N]
    x_ptrs = X + rows[:, None] * stride_x_row + cols[None, :] + group * N
    x = tl.load(x_ptrs, mask=row_mask[:, None] & col_mask[None, :]).to(tl.float32)
    if HAS_ROW_MASK:
        live = tl.load(RowMask + rows * GROUPS + group, row_mask, other=-1) >= 0
        x = tl.where(live[:, None], x, 0.0)

    # Load Z if needed
    if HAS_Z:
        z_ptrs = Z + rows[:, None] * stride_z_row + cols[None, :] + group * N
        z = tl.load(z_ptrs, mask=row_mask[:, None] & col_mask[None, :]).to(tl.float32)
        if not NORM_BEFORE_GATE:
            if ACTIVATION == 0:
                x *= z * tl.sigmoid(z)
            else:
                x *= tl.sigmoid(z)

    # Compute statistics per row
    if not IS_RMS_NORM:
        mean = tl.sum(x, axis=1) / N  # [BLOCK_M]
        xbar = tl.where(col_mask[None, :], x - mean[:, None], 0.0)
        var = tl.sum(xbar * xbar, axis=1) / N
        tl.store(Mean + rows, mean, mask=row_mask)
    else:
        xbar = tl.where(col_mask[None, :], x, 0.0)
        if RMS_WIDTH:
            var = tl.sum(xbar * xbar, axis=1) * (1.0 / RMS_WIDTH)
        else:
            var = tl.sum(xbar * xbar, axis=1) / N

    if HAS_INVERSE:
        rstd = tl.load(Inverse + rows * GROUPS + group, row_mask, other=0)
    elif RSTD_MODE == 1:
        rstd = tl.rsqrt(var + eps)
    else:
        root = tl.sqrt(var + eps)
        rstd = 1.0 / root  # [BLOCK_M]
        if RSTD_MODE == 2:
            rstd = tl.fma(rstd, tl.fma(-root, rstd, 1.0), rstd)
    if Rstd is not None:
        tl.store(Rstd + rows, rstd, mask=row_mask)

    # Normalize
    if not IS_RMS_NORM:
        x_hat = (x - mean[:, None]) * rstd[:, None]
    else:
        x_hat = x * rstd[:, None]

    y = x_hat * w[None, :]
    if HAS_BIAS:
        y += b[None, :]

    # Post-gate
    if HAS_Z and NORM_BEFORE_GATE:
        if ACTIVATION == 0:
            y *= z * tl.sigmoid(z)
        else:
            y *= tl.sigmoid(z)

    # Store output
    y_ptrs = Y + rows[:, None] * stride_y_row + cols[None, :] + group * N
    tl.store(y_ptrs, y, mask=row_mask[:, None] & col_mask[None, :])


def layer_norm_fwd_npu(
    x,
    weight,
    bias,
    eps,
    z=None,
    out=None,
    group_size=None,
    norm_before_gate=True,
    is_rms_norm=False,
    activation: str = "swish",
    *,
    row_mask=None,
    inverse=None,
    rstd_mode: str = "reciprocal",
    return_rstd: bool = True,
):
    M, N = x.shape
    if group_size is None:
        group_size = N
    assert N % group_size == 0
    ngroups = N // group_size
    modes = {"reciprocal": 0, "rsqrt": 1, "corrected_reciprocal": 2}
    if rstd_mode not in modes:
        raise ValueError(f"Unsupported reciprocal standard deviation: {rstd_mode}")
    if row_mask is not None or inverse is not None:
        assert is_rms_norm
        for tensor in (row_mask, inverse):
            if tensor is not None:
                assert tensor.shape == (M, ngroups) and tensor.is_contiguous()

    assert x.stride(-1) == 1
    if z is not None:
        assert z.stride(-1) == 1
        assert z.shape == (M, N)
    assert weight.shape == (N,)
    assert weight.stride(-1) == 1
    if bias is not None:
        assert bias.stride(-1) == 1
        assert bias.shape == (N,)
    # allocate output
    if out is not None:
        assert out.shape == x.shape
    else:
        out = torch.empty_like(x)
    assert out.stride(-1) == 1
    mean = torch.empty((ngroups * M,), dtype=torch.float32, device=x.device) if not is_rms_norm else None
    rstd = torch.empty((ngroups * M,), dtype=torch.float32, device=x.device) if return_rstd else None

    MAX_FUSED_SIZE = 65536 // x.element_size()
    BLOCK_N = min(MAX_FUSED_SIZE, triton.next_power_of_2(group_size))
    if group_size > BLOCK_N:
        raise RuntimeError(f"layer_norm_fwd_npu: Feature dim too large, got {group_size}, max supported is {BLOCK_N}.")

    # Choose BLOCK_M: e.g., 16, 32, 64 — depends on NPU vector core capacity
    BLOCK_M = 64  # Tune this based on your NPU's register/shared memory
    strict_rms = rstd_mode != "reciprocal" or inverse is not None or row_mask is not None
    if strict_rms:
        BLOCK_M = min(BLOCK_M, triton.next_power_of_2(max(M, 1)))

    # Now grid is (num blocks over M, num groups)
    grid = (triton.cdiv(M, BLOCK_M), ngroups)
    _layer_norm_fwd_1pass_kernel_npu[grid](
        x,
        out,
        weight,
        bias,
        z,
        mean,
        rstd,
        x.stride(0),
        out.stride(0),
        z.stride(0) if z is not None else 0,
        M,
        group_size,
        eps,
        BLOCK_M=BLOCK_M,
        BLOCK_N=BLOCK_N,
        NORM_BEFORE_GATE=norm_before_gate,
        IS_RMS_NORM=is_rms_norm,
        ACTIVATION=_activation_id(activation),
        RowMask=row_mask,
        Inverse=inverse,
        GROUPS=ngroups,
        RSTD_MODE=modes[rstd_mode],
        RMS_WIDTH=group_size if strict_rms else 0,
        **({"enable_fp_fusion": False, "enable_graph_optimize": False} if strict_rms else {}),
        # Remove multibuffer if not needed
    )
    return out, mean, rstd
