# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""HY4 Flash Engram hash, row lookup and gate kernels."""

import torch
from vllm.triton_utils import tl, triton

from vllm_ascend.ops.triton.engram_hash import _engram_req_index_kernel


@triton.jit
def _flash_hash_and_store(
    input_ids,
    lookback,
    token_map,
    multipliers,
    primes,
    offsets,
    output,
    num_tokens,
    vocab_size,
    pad_id,
    pad_token_id,
    req,
    start,
    token,
    layer,
    valid,
    store_mask,
    MAX_NGRAM: tl.constexpr,
    HEADS: tl.constexpr,
    VISUAL_IDS: tl.constexpr,
    BLOCK_T: tl.constexpr,
):
    current = tl.load(input_ids + token, valid, other=-1)
    invalid = ~valid | (current < 0) | (current >= vocab_size) | (current == pad_token_id)
    for visual_id in tl.static_range(len(VISUAL_IDS)):
        invalid |= current == VISUAL_IDS[visual_id]

    rolling = tl.full((BLOCK_T,), 0, tl.int64)
    blocked = tl.full((BLOCK_T,), False, tl.int1)
    head = tl.arange(0, HEADS)
    width: tl.constexpr = (MAX_NGRAM - 1) * HEADS
    for shift in tl.static_range(MAX_NGRAM):
        index = token - shift
        in_batch = index >= start
        previous = tl.load(input_ids + index, valid & in_batch, other=-1)
        history_index = start - 1 - index
        history = tl.load(
            lookback + req * (MAX_NGRAM - 1) + history_index,
            valid & ~in_batch,
            other=-1,
        )
        ids = tl.where(in_batch, previous, history)
        blocked |= (ids < 0) | (ids >= vocab_size)
        source = tl.load(token_map + ids, valid & ~blocked, other=pad_id).to(tl.int64)
        multiplier = tl.load(multipliers + layer * MAX_NGRAM + shift)
        rolling ^= source * multiplier
        if shift > 0:
            col = (shift - 1) * HEADS + head
            prime = tl.load(primes + layer * width + col)
            offset = tl.load(offsets + layer * width + col)
            remainder = rolling[:, None] % prime[None, :]
            result = tl.where(remainder < 0, remainder + prime[None, :], remainder) + offset[None, :]
            result = tl.where(invalid[:, None], -1, result).to(tl.int32)
            tl.store(output + (layer * num_tokens + token[:, None]) * width + col[None, :], result, store_mask[:, None])


@triton.jit(do_not_specialize=["num_tokens", "num_reqs", "num_valid"])
def _flash_prefill_hash_kernel(
    input_ids,
    lookback,
    starts,
    req_ids,
    token_map,
    multipliers,
    primes,
    offsets,
    output,
    num_tokens,
    num_reqs,
    num_valid,
    vocab_size,
    pad_id,
    pad_token_id,
    MAX_NGRAM: tl.constexpr,
    HEADS: tl.constexpr,
    VISUAL_IDS: tl.constexpr,
    BLOCK_T: tl.constexpr,
):
    token = tl.program_id(0) * BLOCK_T + tl.arange(0, BLOCK_T)
    layer = tl.program_id(1)
    valid = token < num_valid
    req = tl.load(req_ids + token, valid, other=0)
    start = tl.load(starts + req, valid & (req < num_reqs), other=0)
    _flash_hash_and_store(
        input_ids,
        lookback,
        token_map,
        multipliers,
        primes,
        offsets,
        output,
        num_tokens,
        vocab_size,
        pad_id,
        pad_token_id,
        req,
        start,
        token,
        layer,
        valid,
        token < num_tokens,
        MAX_NGRAM,
        HEADS,
        VISUAL_IDS,
        BLOCK_T,
    )


@triton.jit(do_not_specialize=["num_tokens", "num_reqs"])
def _flash_prefill_hash_by_request(
    input_ids,
    lookback,
    starts,
    token_map,
    multipliers,
    primes,
    offsets,
    output,
    num_tokens,
    num_reqs,
    vocab_size,
    pad_id,
    pad_token_id,
    MAX_NGRAM: tl.constexpr,
    HEADS: tl.constexpr,
    VISUAL_IDS: tl.constexpr,
    BLOCK_T: tl.constexpr,
):
    req = tl.program_id(1)
    layer = tl.program_id(2)
    padding = req >= num_reqs
    start = tl.load(starts + req)
    stop = tl.load(starts + req + 1, not padding, other=num_tokens)
    token = start + tl.program_id(0) * BLOCK_T + tl.arange(0, BLOCK_T)
    valid = (token < stop) & ~padding
    _flash_hash_and_store(
        input_ids,
        lookback,
        token_map,
        multipliers,
        primes,
        offsets,
        output,
        num_tokens,
        vocab_size,
        pad_id,
        pad_token_id,
        req,
        start,
        token,
        layer,
        valid,
        token < stop,
        MAX_NGRAM,
        HEADS,
        VISUAL_IDS,
        BLOCK_T,
    )


def flash_prefill_hash(
    input_ids,
    lookback,
    starts,
    num_valid,
    token_map,
    multipliers,
    primes,
    offsets,
    output,
    pad_id,
    pad_token_id,
    visual_ids,
    *,
    query_starts=None,
):
    num_tokens = input_ids.numel()
    num_reqs = lookback.shape[0]
    layers, max_ngram = multipliers.shape
    block_t = 32
    if query_starts is not None and num_reqs <= 16:
        lengths = [end - start for start, end in zip(query_starts, query_starts[1:])]
        if num_valid < num_tokens:
            lengths.append(num_tokens - num_valid)
        tiles = [triton.cdiv(length, block_t) for length in lengths]
        tile_count = max(tiles)
        if tile_count * len(tiles) <= 2 * sum(tiles):
            _flash_prefill_hash_by_request[(tile_count, len(tiles), layers)](
                input_ids,
                lookback,
                starts,
                token_map,
                multipliers,
                primes,
                offsets,
                output,
                num_tokens,
                num_reqs,
                token_map.numel(),
                pad_id,
                pad_token_id,
                max_ngram,
                primes.shape[-1],
                visual_ids,
                block_t,
            )
            return
    req_ids = input_ids.new_empty((num_tokens,), dtype=starts.dtype)
    _engram_req_index_kernel[(triton.cdiv(num_valid, block_t),)](
        starts,
        req_ids,
        num_valid,
        num_reqs,
        starts.stride(0),
        BLOCK_T=block_t,
    )
    _flash_prefill_hash_kernel[(triton.cdiv(num_tokens, block_t), layers)](
        input_ids,
        lookback,
        starts,
        req_ids,
        token_map,
        multipliers,
        primes,
        offsets,
        output,
        num_tokens,
        num_reqs,
        num_valid,
        token_map.numel(),
        pad_id,
        pad_token_id,
        max_ngram,
        primes.shape[-1],
        visual_ids,
        block_t,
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
            index = tl.minimum(tl.maximum(index, vocab_start), vocab_end - 1)
            values = _read_groupwise_int8_row(weight, scale, index, vocab_start, vocab_end, 0, WIDTH, GROUP_SIZE, COLS)
            tl.store(output + row * WIDTH + col, values, (row < count) & valid_col)


def gather_decode_int8_rows(hashes, weight_ptrs, scale_ptrs, out, vocab_end):
    tokens, heads, width = out.shape
    count = tokens * heads
    if count:
        cores = min(32, triton.cdiv(count, 4))
        _read_batched_int8_rows[(cores,)](
            hashes,
            weight_ptrs,
            scale_ptrs,
            out,
            0,
            vocab_end,
            count,
            hashes.stride(0),
            hashes.stride(1),
            0,
            heads,
            width,
            16,
            triton.next_power_of_2(width),
            cores,
            4,
        )


@triton.jit(do_not_specialize=["count"])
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
    stride: tl.constexpr,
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


def gather_four_decode_int8_rows(hashes, weights, scales, outputs, ends):
    _, tokens, heads = hashes.shape
    width = outputs[0].shape[-1]
    count = tokens * heads
    if count:
        cores = min(32, triton.cdiv(count, 4))
        _decode_four_int8_rows[(cores, 4)](
            hashes,
            *weights,
            *scales,
            *outputs,
            count,
            hashes.stride(0),
            heads,
            width,
            triton.next_power_of_2(width),
            *ends,
            cores,
        )


def try_gather_decode_engram_rows(hashes, weight_ptrs, vocab_ends, outputs):
    """Gather four complete BF16 tables into the existing Decode graph inputs in one launch."""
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
    if tokens:
        # Match the batched BF16 gather's four-row tiles. Keep the grid fixed
        # across speculative batch sizes so the token count stays dynamic.
        cores, rows_per_tile = 32, 4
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
):
    """Gather FP32 rows from HY4 host mappings into an optional graph buffer."""
    from vllm_ascend.device.device_config import is_950
    from vllm_ascend.ops.triton.triton_utils import get_vectorcore_num, init_device_properties_triton

    tokens, local_heads = hashes.size(0), head_end - head_start
    shape = (tokens, local_heads, width)
    if out is None:
        out = torch.empty(shape, dtype=torch.float32, device=hashes.device)
    elif out.shape != shape or out.dtype != torch.float32 or out.device != hashes.device or not out.is_contiguous():
        raise ValueError("HY4 mapped Engram output must be a contiguous FP32 tensor on the hash device")
    output = out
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


# HY4 applies per-channel residual scales and rounds the gate intermediates to the activation dtype.
_RESIDUAL_BLOCK = 1024


@triton.jit
def _residual_kernel(
    hidden,
    value,
    gamma,
    inverse,
    gate,
    scales,
    hashes,
    output,
    rows: tl.constexpr,
    channels: tl.constexpr,
    width: tl.constexpr,
    hash_width: tl.constexpr,
    hash_block: tl.constexpr,
    block: tl.constexpr,
):
    row_channel = tl.program_id(0)
    row = row_channel // channels
    channel = row_channel % channels
    column = tl.program_id(1) * block + tl.arange(0, block)
    live = column < width
    source = tl.load(value + row * width + column, live, 0).to(tl.float32)
    gain = tl.load(gamma + column, live, 0).to(tl.float32)
    rstd = tl.load(inverse + row).to(tl.float32)
    # Preserve gamma * value * inverse ordering, with contraction disabled.
    signal = (gain * source) * rstd
    probability = tl.load(gate + row_channel).to(tl.float32)
    offset = tl.load(scales + channel * width + column, live, 0).to(tl.float32)
    residual = ((probability + offset) * signal).to(tl.bfloat16).to(tl.float32)
    hash_index = tl.arange(0, hash_block)
    index = tl.load(hashes + row * hash_width + hash_index, hash_index < hash_width, -1)
    any_valid = tl.sum((index >= 0).to(tl.int32), 0) > 0
    residual = tl.where(any_valid, residual, 0.0)
    previous = tl.load(hidden + row_channel * width + column, live, 0).to(tl.float32)
    result = (previous + residual).to(tl.bfloat16)
    tl.store(output + row_channel * width + column, result, live)


def fused_residual(hidden, value, gamma, inverse, gate, scales, hashes):
    rows, channels, width = hidden.shape
    output = torch.empty_like(hidden)
    _residual_kernel[(rows * channels, triton.cdiv(width, _RESIDUAL_BLOCK))](
        hidden,
        value,
        gamma,
        inverse,
        gate,
        scales,
        hashes,
        output,
        rows,
        channels,
        width,
        hashes.shape[1],
        triton.next_power_of_2(hashes.shape[1]),
        _RESIDUAL_BLOCK,
        enable_fp_fusion=False,
    )
    return output


@triton.jit
def _norm_dot_gate_kernel(
    key,
    query,
    gamma_key,
    gamma_query,
    output,
    key_row_stride: tl.constexpr,
    key_col_stride: tl.constexpr,
    query_row_stride: tl.constexpr,
    query_col_stride: tl.constexpr,
    width: tl.constexpr,
    eps_key: tl.constexpr,
    eps_query: tl.constexpr,
    scale: tl.constexpr,
    block: tl.constexpr,
):
    row = tl.program_id(0)
    col = tl.arange(0, block)
    live = col < width
    k = tl.load(key + row * key_row_stride + col * key_col_stride, live, 0).to(tl.float32)
    q = tl.load(query + row * query_row_stride + col * query_col_stride, live, 0).to(tl.float32)
    wk = tl.load(gamma_key + col, live, 0).to(tl.float32)
    wq = tl.load(gamma_query + col, live, 0).to(tl.float32)
    ik = tl.rsqrt(tl.sum(k * k, 0) / width + eps_key)
    iq = tl.rsqrt(tl.sum(q * q, 0) / width + eps_query)
    nk = ((k * ik) * wk).to(key.dtype.element_ty).to(tl.float32)
    nq = ((q * iq) * wq).to(query.dtype.element_ty).to(tl.float32)
    product = (nk * nq).to(output.dtype.element_ty).to(tl.float32)
    dot = tl.sum(product, 0).to(output.dtype.element_ty).to(tl.float32)
    scaled = (dot * scale).to(output.dtype.element_ty).to(tl.float32)
    floor = tl.full((), 1.0e-6, tl.float32).to(output.dtype.element_ty).to(tl.float32)
    magnitude = tl.maximum(tl.abs(scaled), floor, propagate_nan=tl.PropagateNan.ALL)
    magnitude = magnitude.to(output.dtype.element_ty).to(tl.float32)
    root = tl.sqrt(magnitude).to(output.dtype.element_ty).to(tl.float32)
    sign = tl.where(scaled > 0, 1.0, tl.where(scaled < 0, -1.0, 0.0))
    logit = (root * sign).to(output.dtype.element_ty).to(tl.float32)
    tl.store(output + row, tl.sigmoid(logit))


def fused_norm_dot_gate(key, query, key_norm, query_norm):
    rows, width = key.shape
    output = torch.empty((rows,), device=key.device, dtype=torch.promote_types(key.dtype, query.dtype))
    eps_key = key_norm.eps if key_norm.eps is not None else torch.finfo(torch.float32).eps
    eps_query = query_norm.eps if query_norm.eps is not None else torch.finfo(torch.float32).eps
    _norm_dot_gate_kernel[(rows,)](
        key,
        query,
        key_norm.weight,
        query_norm.weight,
        output,
        key.stride(0),
        key.stride(1),
        query.stride(0),
        query.stride(1),
        width,
        eps_key,
        eps_query,
        width**-0.5,
        triton.next_power_of_2(width),
        enable_fp_fusion=False,
    )
    return output


@triton.jit
def _norm_dot_gate_many_kernel(
    key,
    query,
    gamma_key,
    gamma_query,
    output,
    key_row_stride: tl.constexpr,
    key_col_stride: tl.constexpr,
    channels: tl.constexpr,
    width: tl.constexpr,
    eps_key: tl.constexpr,
    eps_query: tl.constexpr,
    scale: tl.constexpr,
    block: tl.constexpr,
):
    row = tl.program_id(0)
    channel = tl.program_id(1)
    col = tl.arange(0, block)
    live = col < width
    k = tl.load(key + row * key_row_stride + channel * width + col * key_col_stride, live, 0).to(tl.float32)
    q = tl.load(query + (row * channels + channel) * width + col, live, 0).to(tl.float32)
    wk = tl.load(gamma_key + channel * width + col, live, 0).to(tl.float32)
    wq = tl.load(gamma_query + channel * width + col, live, 0).to(tl.float32)
    ik = tl.rsqrt(tl.sum(k * k, 0) / width + eps_key)
    iq = tl.rsqrt(tl.sum(q * q, 0) / width + eps_query)
    nk = ((k * ik) * wk).to(key.dtype.element_ty).to(tl.float32)
    nq = ((q * iq) * wq).to(query.dtype.element_ty).to(tl.float32)
    product = (nk * nq).to(output.dtype.element_ty).to(tl.float32)
    dot = tl.sum(product, 0).to(output.dtype.element_ty).to(tl.float32)
    scaled = (dot * scale).to(output.dtype.element_ty).to(tl.float32)
    floor = tl.full((), 1.0e-6, tl.float32).to(output.dtype.element_ty).to(tl.float32)
    magnitude = tl.maximum(tl.abs(scaled), floor, propagate_nan=tl.PropagateNan.ALL)
    magnitude = magnitude.to(output.dtype.element_ty).to(tl.float32)
    root = tl.sqrt(magnitude).to(output.dtype.element_ty).to(tl.float32)
    sign = tl.where(scaled > 0, 1.0, tl.where(scaled < 0, -1.0, 0.0))
    logit = (root * sign).to(output.dtype.element_ty).to(tl.float32)
    tl.store(output + row * channels + channel, tl.sigmoid(logit))


def fused_norm_dot_gates(first_key, query, gamma_key, gamma_query, eps_key, eps_query):
    """Run the unchanged per-channel reduction in independent grid programs."""
    rows, channels, width = query.shape
    output = torch.empty((rows, channels), device=query.device, dtype=torch.promote_types(first_key.dtype, query.dtype))
    if rows:
        _norm_dot_gate_many_kernel[(rows, channels)](
            first_key,
            query,
            gamma_key,
            gamma_query,
            output,
            first_key.stride(0),
            first_key.stride(1),
            channels,
            width,
            eps_key,
            eps_query,
            width**-0.5,
            triton.next_power_of_2(width),
            enable_fp_fusion=False,
        )
    return output


@triton.jit
def _flash_prefill_gate(raw, SCALE: tl.constexpr, dtype: tl.constexpr):
    # Match HY4's eager rounding at every intermediate dtype conversion.
    scaled = (raw.to(tl.float32) * SCALE).to(dtype).to(tl.float32)
    magnitude = tl.maximum(tl.abs(scaled), 1.0e-6).to(dtype).to(tl.float32)
    root = tl.sqrt(magnitude).to(dtype).to(tl.float32)
    signed = (root * tl.where(scaled > 0, 1.0, tl.where(scaled < 0, -1.0, 0.0))).to(dtype).to(tl.float32)
    gate = 1.0 / (1.0 + tl.exp(-signed))
    return gate.to(dtype)


@triton.jit(do_not_specialize=["rows"])
def _engram_gate_epilogue(
    dot, gates, rows, SCALE: tl.constexpr, CHANNEL: tl.constexpr, CHANNELS: tl.constexpr, BLOCK: tl.constexpr
):
    row = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    raw = tl.load(dot + row, row < rows, other=0)
    dtype: tl.constexpr = dot.dtype.element_ty
    gate = _flash_prefill_gate(raw, SCALE, dtype)
    tl.store(gates + row * CHANNELS + CHANNEL, gate, row < rows)


def engram_gate_epilogue(dot, gates, channel, scale):
    rows, channels = gates.shape
    block = 256
    _engram_gate_epilogue[(triton.cdiv(rows, block),)](
        dot,
        gates,
        rows,
        scale,
        channel,
        channels,
        block,
        enable_fp_fusion=False,
    )


@triton.jit(do_not_specialize=["rows"])
def _engram_gates(
    dot0,
    dot1,
    dot2,
    dot3,
    gates,
    rows,
    SCALE: tl.constexpr,
    BLOCK: tl.constexpr,
):
    row = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    channel = tl.program_id(1)
    dot = tl.where(channel < 2, tl.where(channel == 0, dot0, dot1), tl.where(channel == 2, dot2, dot3))
    raw = tl.load(dot + row, row < rows, other=0)
    dtype: tl.constexpr = dot.dtype.element_ty
    gate = _flash_prefill_gate(raw, SCALE, dtype)
    tl.store(gates + row * 4 + channel, gate, row < rows)


def engram_gates(dots, scale):
    rows = dots[0].numel()
    gates = dots[0].new_empty((rows, 4))
    block = 256
    _engram_gates[(triton.cdiv(rows, block), 4)](*dots, gates, rows, scale, block, enable_fp_fusion=False)
    return gates


@triton.jit(do_not_specialize=["tokens"])
def _engram_residual(
    hidden,
    hashes,
    gates,
    scales,
    signal,
    gamma,
    inverse,
    output,
    tokens,
    WIDTH: tl.constexpr,
    CHANNELS: tl.constexpr,
    HEADS: tl.constexpr,
    HASH_ROW: tl.constexpr,
    HASH_COL: tl.constexpr,
    BLOCK: tl.constexpr,
    NORMALIZE: tl.constexpr,
):
    token = tl.program_id(0)
    channel = tl.program_id(1)
    col = tl.program_id(2) * BLOCK + tl.arange(0, BLOCK)
    head = tl.arange(0, triton.next_power_of_2(HEADS))
    hashes_in_row = tl.load(hashes + token * HASH_ROW + head * HASH_COL, head < HEADS, other=-1)
    active = tl.sum((hashes_in_row >= 0).to(tl.int32), 0) > 0
    gate = tl.load(gates + token * CHANNELS + channel).to(tl.float32)
    scale = tl.load(scales + channel * WIDTH + col, col < WIDTH, other=0)
    value = tl.load(signal + token * WIDTH + col, col < WIDTH, other=0).to(tl.float32)
    if NORMALIZE:
        weight = tl.load(gamma + col, col < WIDTH, other=0)
        row_inverse = tl.load(inverse + token)
        value = (weight * value) * row_inverse
    offset = (token * CHANNELS + channel) * WIDTH + col
    orig = tl.load(hidden + offset, col < WIDTH, other=0).to(tl.float32)
    dtype: tl.constexpr = hidden.dtype.element_ty
    residual = ((gate + scale) * value).to(dtype).to(tl.float32)
    tl.store(output + offset, (orig + tl.where(active, residual, 0.0)).to(dtype), col < WIDTH)


def engram_residual(hidden, hashes, gates, scales, signal, *, gamma=None, inverse=None):
    tokens, channels, width = hidden.shape
    output = torch.empty_like(hidden)
    block = triton.next_power_of_2(width)
    _engram_residual[(tokens, channels, triton.cdiv(width, block))](
        hidden,
        hashes,
        gates,
        scales,
        signal,
        signal if gamma is None else gamma,
        signal if inverse is None else inverse,
        output,
        tokens,
        width,
        channels,
        hashes.shape[1],
        *hashes.stride(),
        block,
        gamma is not None,
        enable_fp_fusion=False,
    )
    return output


@triton.jit(do_not_specialize=["tokens"])
def _engram_gate_residual(
    hidden,
    hashes,
    dot0,
    dot1,
    dot2,
    dot3,
    scales,
    signal,
    gamma,
    inverse,
    output,
    tokens,
    WIDTH: tl.constexpr,
    HEADS: tl.constexpr,
    HASH_ROW: tl.constexpr,
    HASH_COL: tl.constexpr,
    GATE_SCALE: tl.constexpr,
    ROWS: tl.constexpr,
    COLS: tl.constexpr,
):
    row = tl.program_id(0) * ROWS + tl.arange(0, ROWS)
    channel = tl.program_id(1)
    col = tl.program_id(2) * COLS + tl.arange(0, COLS)
    head = tl.arange(0, triton.next_power_of_2(HEADS))
    valid_row = row < tokens
    h = tl.load(
        hashes + row[:, None] * HASH_ROW + head[None, :] * HASH_COL,
        valid_row[:, None] & (head[None, :] < HEADS),
        other=-1,
    )
    active = tl.sum((h >= 0).to(tl.int32), 1) > 0

    dot = tl.where(channel < 2, tl.where(channel == 0, dot0, dot1), tl.where(channel == 2, dot2, dot3))
    raw = tl.load(dot + row, valid_row, other=0)
    dtype: tl.constexpr = hidden.dtype.element_ty
    gate = _flash_prefill_gate(raw, GATE_SCALE, dtype).to(tl.float32)

    valid = valid_row[:, None] & (col[None, :] < WIDTH)
    value = tl.load(signal + row[:, None] * WIDTH + col[None, :], valid, other=0).to(tl.float32)
    weight = tl.load(gamma + col, col < WIDTH, other=0)
    rstd = tl.load(inverse + row, valid_row, other=0)
    value = (weight[None, :] * value) * rstd[:, None]
    scale = tl.load(scales + channel * WIDTH + col, col < WIDTH, other=0)
    offset = (row[:, None] * 4 + channel) * WIDTH + col[None, :]
    orig = tl.load(hidden + offset, valid, other=0).to(tl.float32)
    residual = ((gate[:, None] + scale[None, :]) * value).to(dtype).to(tl.float32)
    tl.store(output + offset, (orig + tl.where(active[:, None], residual, 0.0)).to(dtype), valid)


def engram_gate_residual(hidden, hashes, dots, scales, value, gamma, inverse, scale):
    tokens, channels, width = hidden.shape
    result = torch.empty_like(hidden)
    rows, cols = 8, 1024
    _engram_gate_residual[(triton.cdiv(tokens, rows), channels, triton.cdiv(width, cols))](
        hidden,
        hashes,
        *dots,
        scales,
        value,
        gamma,
        inverse,
        result,
        tokens,
        width,
        hashes.shape[1],
        *hashes.stride(),
        scale,
        rows,
        cols,
        enable_fp_fusion=False,
    )
    return result


@triton.jit
def _add_halves(source, width: tl.constexpr):
    lane = tl.arange(0, width // 2)
    return tl.gather(source, lane, 0) + tl.gather(source, lane + width // 2, 0)


@triton.jit
def _fold_1024(source):
    source = _add_halves(source, 1024)
    source = _add_halves(source, 512)
    source = _add_halves(source, 256)
    return _add_halves(source, 128)


@triton.jit
def _reduce_3072(a, b, c):
    # Combine the first and last 1024 elements before folding to 64 lanes.
    return tl.sum(_fold_1024(a + c) + _fold_1024(b), 0)


@triton.jit
def _rstd(a, b, c, eps: tl.constexpr):
    mean = _reduce_3072(a * a, b * b, c * c) * (1.0 / 3072)
    return tl.div_rn(1.0, tl.sqrt(mean + eps))


@triton.jit
def _prod(key, query, k_inv, q_inv, key_weight, query_weight, index):
    kw = tl.load(key_weight + index).to(tl.float32)
    qw = tl.load(query_weight + index).to(tl.float32)
    # Round both RMSNorm outputs and their product to BF16.
    kn = ((key * k_inv) * kw).to(tl.bfloat16).to(tl.float32)
    qn = ((query * q_inv) * qw).to(tl.bfloat16).to(tl.float32)
    return (kn * qn).to(tl.bfloat16).to(tl.float32)


@triton.jit(do_not_specialize=["key_stride"])
def _engram_gate_dot_ordered(
    key,
    hidden,
    key_weight,
    query_weight,
    dot,
    key_stride,
    CHANNEL: tl.constexpr,
    EPS: tl.constexpr,
):
    row = tl.program_id(0)
    col = tl.arange(0, 1024)
    k = key + row * key_stride + col
    q = hidden + (row * 4 + CHANNEL) * 3072 + col
    k0 = tl.load(k).to(tl.float32)
    k1 = tl.load(k + 1024).to(tl.float32)
    k2 = tl.load(k + 2048).to(tl.float32)
    q0 = tl.load(q).to(tl.float32)
    q1 = tl.load(q + 1024).to(tl.float32)
    q2 = tl.load(q + 2048).to(tl.float32)
    kinv = _rstd(k0, k1, k2, EPS)
    qinv = _rstd(q0, q1, q2, EPS)
    p0 = _prod(k0, q0, kinv, qinv, key_weight, query_weight, col)
    p1 = _prod(k1, q1, kinv, qinv, key_weight, query_weight, col + 1024)
    p2 = _prod(k2, q2, kinv, qinv, key_weight, query_weight, col + 2048)
    dot_value = _reduce_3072(p0, p1, p2)
    tl.store(dot + row, dot_value.to(tl.bfloat16))


def gate_dot(key, hidden, key_weight, query_weight, channel, epsilon):
    tokens = hidden.shape[0]
    dot = hidden.new_empty(tokens)
    _engram_gate_dot_ordered[(tokens,)](
        key,
        hidden,
        key_weight,
        query_weight,
        dot,
        key.stride(0),
        channel,
        epsilon,
        enable_fp_fusion=False,
    )
    return dot


@triton.jit
def _load_square(value, offset):
    x = tl.load(value + offset).to(tl.float32)
    return x * x


@triton.jit(do_not_specialize=["value_stride"])
def _engram_gate_value_inverse(value, inverse, value_stride, EPS: tl.constexpr):
    row = tl.program_id(0)
    col = tl.arange(0, 1024)
    offset = row * value_stride + col

    # CANN's 3072-wide row reduction adds the tail to the first half,
    # folds each half into a 64-lane vector, then reduces their sum.
    left = _load_square(value, offset) + _load_square(value, offset + 2048)
    right = _load_square(value, offset + 1024)
    mean = tl.sum(_fold_1024(left) + _fold_1024(right), 0) * (1.0 / 3072)
    tl.store(inverse + row, tl.div_rn(1.0, tl.sqrt(mean + EPS)))


def gate_value_inverse(value, epsilon):
    tokens = value.shape[0]
    inverse = value.new_empty(tokens, dtype=torch.float32)
    _engram_gate_value_inverse[(tokens,)](
        value,
        inverse,
        value.stride(0),
        epsilon,
        enable_fp_fusion=False,
    )
    return inverse


@triton.jit(do_not_specialize=["rows"])
def _engram_norm_squares(
    key,
    query,
    key_square,
    query_square,
    rows,
    QUERY_STRIDE: tl.constexpr,
    TILE_ROWS: tl.constexpr,
    TILE_COLS: tl.constexpr,
):
    row = tl.program_id(0) * TILE_ROWS + tl.arange(0, TILE_ROWS)
    col = tl.program_id(1) * TILE_COLS + tl.arange(0, TILE_COLS)
    idx = row[:, None] * 3072 + col[None, :]
    qidx = row[:, None] * QUERY_STRIDE + col[None, :]
    valid = row[:, None] < rows
    k = tl.load(key + idx, valid, other=0).to(tl.float32)
    q = tl.load(query + qidx, valid, other=0).to(tl.float32)
    tl.store(key_square + idx, k * k, valid)
    tl.store(query_square + idx, q * q, valid)


@triton.jit(do_not_specialize=["rows"])
def _engram_norm_products(
    key,
    query,
    kw,
    qw,
    ki,
    qi,
    output,
    rows,
    QUERY_STRIDE: tl.constexpr,
    TILE_ROWS: tl.constexpr,
    TILE_COLS: tl.constexpr,
):
    row = tl.program_id(0) * TILE_ROWS + tl.arange(0, TILE_ROWS)
    col = tl.program_id(1) * TILE_COLS + tl.arange(0, TILE_COLS)
    idx = row[:, None] * 3072 + col[None, :]
    qidx = row[:, None] * QUERY_STRIDE + col[None, :]
    valid = row[:, None] < rows
    k = tl.load(key + idx, valid, other=0).to(tl.float32)
    q = tl.load(query + qidx, valid, other=0).to(tl.float32)
    k_inv = tl.load(ki + row, row < rows, other=0)
    q_inv = tl.load(qi + row, row < rows, other=0)
    k_weight = tl.load(kw + col).to(tl.float32)
    q_weight = tl.load(qw + col).to(tl.float32)
    # Match the native BF16 outputs of both RMSNorms before multiplying.
    kn = ((k * k_inv[:, None]) * k_weight[None, :]).to(tl.bfloat16).to(tl.float32)
    qn = ((q * q_inv[:, None]) * q_weight[None, :]).to(tl.bfloat16).to(tl.float32)
    tl.store(output + idx, (kn * qn).to(tl.bfloat16), valid)


def engram_normalized_dot(key, query, key_weight, query_weight):
    rows = key.shape[0]
    eps = torch.finfo(torch.float32).eps
    tile_rows = 8
    squares = torch.empty((2, rows, 3072), device=key.device, dtype=torch.float32)
    grid = (triton.cdiv(rows, tile_rows), 3)
    _engram_norm_squares[grid](key, query, squares[0], squares[1], rows, query.stride(0), tile_rows, 1024)
    inv = (squares.view(-1, 3072).mean(-1) + eps).rsqrt().view(2, rows)
    output = torch.empty_like(key)
    _engram_norm_products[grid](
        key,
        query,
        key_weight,
        query_weight,
        inv[0],
        inv[1],
        output,
        rows,
        query.stride(0),
        tile_rows,
        1024,
        enable_fp_fusion=False,
    )
    # Use the original reduction order for the dot product.
    return output.sum(-1)


@triton.jit(do_not_specialize=["count"])
def _engram_value_squares(x, square, count, TILE: tl.constexpr):
    i = tl.program_id(0) * TILE + tl.arange(0, TILE)
    value = tl.load(x + i, i < count, other=0).to(tl.float32)
    tl.store(square + i, value * value, i < count)


def engram_value_inverse(value, epsilon):
    square = torch.empty_like(value, dtype=torch.float32)
    tile = 4096
    _engram_value_squares[(triton.cdiv(value.numel(), tile),)](value, square, value.numel(), tile)
    return (square.mean(-1, keepdim=True) + epsilon).rsqrt()


@triton.jit(do_not_specialize=["rows"])
def _engram_qk_squares(
    key0,
    key1,
    key2,
    key3,
    query,
    squares,
    rows,
    WIDTH: tl.constexpr,
    CHANNELS: tl.constexpr,
    TILE_ROWS: tl.constexpr,
    TILE_COLS: tl.constexpr,
):
    channel = tl.program_id(2)
    key = tl.where(channel < 2, tl.where(channel == 0, key0, key1), tl.where(channel == 2, key2, key3))
    row = tl.program_id(0) * TILE_ROWS + tl.arange(0, TILE_ROWS)
    col = tl.program_id(1) * TILE_COLS + tl.arange(0, TILE_COLS)
    index = row[:, None] * WIDTH + col[None, :]
    mask = row[:, None] < rows
    k = tl.load(key + index, mask, other=0).to(tl.float32)
    q = tl.load(query + (row[:, None] * CHANNELS + channel) * WIDTH + col[None, :], mask, other=0).to(tl.float32)
    offset = squares + channel * (2 * rows * WIDTH) + index
    tl.store(offset, k * k, mask)
    tl.store(offset + rows * WIDTH, q * q, mask)


@triton.jit(do_not_specialize=["rows"])
def _engram_qk_products(
    key0,
    key1,
    key2,
    key3,
    query,
    key_weight,
    query_weight,
    inv0,
    inv1,
    inv2,
    inv3,
    output,
    rows,
    WIDTH: tl.constexpr,
    CHANNELS: tl.constexpr,
    TILE_ROWS: tl.constexpr,
    TILE_COLS: tl.constexpr,
):
    channel = tl.program_id(2)
    key = tl.where(channel < 2, tl.where(channel == 0, key0, key1), tl.where(channel == 2, key2, key3))
    row = tl.program_id(0) * TILE_ROWS + tl.arange(0, TILE_ROWS)
    col = tl.program_id(1) * TILE_COLS + tl.arange(0, TILE_COLS)
    index = row[:, None] * WIDTH + col[None, :]
    mask = row[:, None] < rows
    k = tl.load(key + index, mask, other=0).to(tl.float32)
    q = tl.load(query + (row[:, None] * CHANNELS + channel) * WIDTH + col[None, :], mask, other=0).to(tl.float32)
    inverse = tl.where(channel < 2, tl.where(channel == 0, inv0, inv1), tl.where(channel == 2, inv2, inv3))
    inv_offset = inverse + row
    ik = tl.load(inv_offset, row < rows, other=0)
    iq = tl.load(inv_offset + rows, row < rows, other=0)
    kw = tl.load(key_weight + channel * WIDTH + col).to(tl.float32)
    qw = tl.load(query_weight + channel * WIDTH + col).to(tl.float32)
    nk = ((k * ik[:, None]) * kw[None, :]).to(tl.bfloat16).to(tl.float32)
    nq = ((q * iq[:, None]) * qw[None, :]).to(tl.bfloat16).to(tl.float32)
    tl.store(output + channel * rows * WIDTH + index, (nk * nq).to(tl.bfloat16), mask)


def engram_batched_dots(keys, query, key_weight, query_weight):
    rows, channels, width = query.shape
    tile_rows, tile_cols = 8, 1024
    grid = (triton.cdiv(rows, tile_rows), width // tile_cols, channels)
    squares = torch.empty((channels, 2, rows, width), device=query.device, dtype=torch.float32)
    _engram_qk_squares[grid](*keys, query, squares, rows, width, channels, tile_rows, tile_cols)
    # Keep the original per-channel reduction geometry and BF16 rounding.
    eps = torch.finfo(torch.float32).eps
    inverses = tuple((channel.view(-1, width).mean(-1) + eps).rsqrt() for channel in squares.unbind(0))
    del squares
    products = query.new_empty((channels, rows, width))
    _engram_qk_products[grid](
        *keys,
        query,
        key_weight,
        query_weight,
        *inverses,
        products,
        rows,
        width,
        channels,
        tile_rows,
        tile_cols,
        enable_fp_fusion=False,
    )
    return tuple(channel.sum(-1) for channel in products.unbind(0))
