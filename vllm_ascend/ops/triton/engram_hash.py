# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Engram hash kernels; model code owns buffers and launch scheduling."""

from vllm.triton_utils import tl, triton


@triton.jit(do_not_specialize=["num_tokens", "num_query_rows"])
def _engram_req_index_kernel(
    query_start_loc,
    req_ids,
    num_tokens,
    num_query_rows,
    query_stride,
    BLOCK_T: tl.constexpr,
):
    """Map each token to the request row whose chunk contains it.

    Split out of ``_hash_ids_kernel``: the Ascend bishengir backend aborts on
    the per-token search when it shares a kernel with the hash body
    ("LLVM ERROR: The buffer memory has been released"), while both halves
    compile on their own. Hoisting also runs the search once per token instead
    of once per (token, layer) program.
    """
    token = tl.program_id(0) * BLOCK_T + tl.arange(0, BLOCK_T)
    valid = token < num_tokens
    lo = tl.full((BLOCK_T,), 0, tl.int32)
    hi = tl.full((BLOCK_T,), num_query_rows, tl.int32)
    while tl.sum((lo < hi).to(tl.int32), 0) > 0:
        mid = (lo + hi) // 2
        end = tl.load(query_start_loc + (mid + 1) * query_stride, lo < hi, other=0)
        right = token >= end
        active = lo < hi
        lo = tl.where(active & right, mid + 1, lo)
        hi = tl.where(active & ~right, mid, hi)
    tl.store(req_ids + token, tl.minimum(lo, num_query_rows - 1), mask=valid)


@triton.jit(
    do_not_specialize=[
        "num_tokens",
        "num_slots",
        "num_table_rows",
        "max_blocks",
        "image_token_id",
        "image_pad_token_id",
    ]
)
def _hash_ids_kernel(
    input_ids,
    token_map,
    dead_mask,
    positions,
    block_table,
    query_start_loc,
    req_ids,
    multipliers,
    primes,
    offsets,
    cache,
    lookback_token_ids,
    lookback_dead_mask,
    output,
    num_tokens,
    num_slots,
    pad_id,
    input_stride,
    mask_stride,
    position_stride,
    table_stride,
    table_col_stride,
    query_stride,
    num_table_rows,
    max_blocks,
    cache_block_size,
    MAX_NGRAM: tl.constexpr,
    num_heads,
    BLOCK_T: tl.constexpr,
    BLOCK_H: tl.constexpr,
    dead_id,
    lookback_depth,
    lookback_row_stride,
    lookback_col_stride,
    lookback_mask_row_stride,
    lookback_mask_col_stride,
    valid_token_count_ptr=None,
    mask_out=None,
    image_token_id=-1,
    image_pad_token_id=-1,
    FUSED_DEAD_MASK: tl.constexpr = False,
    HAS_VALID_COUNT: tl.constexpr = False,
    WRITE_MASK: tl.constexpr = False,
    BLOCKED_MASK: tl.constexpr = False,
    LAYER_FIRST: tl.constexpr = False,
):
    token = tl.program_id(0) * BLOCK_T + tl.arange(0, BLOCK_T)
    layer = tl.program_id(1)
    num_layers = tl.num_programs(1)
    valid = token < num_tokens
    if HAS_VALID_COUNT:
        valid_count = tl.load(valid_token_count_ptr)
        token_valid = valid & (token < valid_count)
    else:
        token_valid = valid
    # The request search lives in _engram_req_index_kernel (see its docstring).
    req = tl.load(req_ids + token, valid, other=0).to(tl.int64)
    chunk_idx = tl.load(query_start_loc + req * query_stride)
    chunk_idx = tl.minimum(chunk_idx, num_tokens - 1).to(tl.int64)
    chunk_start = tl.load(positions + chunk_idx * position_stride)
    position = tl.load(positions + token * position_stride, valid, other=0).to(tl.int64)
    head = tl.arange(0, BLOCK_H)
    blocked = ~token_valid if HAS_VALID_COUNT else tl.full((BLOCK_T,), False, tl.int1)
    rolling = tl.full((BLOCK_T,), 0, tl.int64)
    for shift in tl.static_range(MAX_NGRAM):
        lookback = position - shift
        in_batch = lookback >= chunk_start
        batch_idx = tl.maximum(token - shift, 0)
        batch_token = tl.load(input_ids + batch_idx * input_stride, token_valid & in_batch, other=0)
        if FUSED_DEAD_MASK:
            batch_dead = (batch_token == image_token_id) | (batch_token == image_pad_token_id)
            batch_source = tl.load(token_map + batch_token, token_valid & in_batch & ~batch_dead, other=dead_id)
        else:
            batch_source = tl.load(token_map + batch_token, valid & in_batch, other=0)
            batch_dead = tl.load(dead_mask + batch_idx * mask_stride, valid & in_batch, other=False)
        batch_source = tl.where(batch_dead, dead_id, batch_source)
        if WRITE_MASK and shift == 0:
            if layer == 0:
                active = token_valid & ~batch_dead
                tl.store(mask_out + token, ~active if BLOCKED_MASK else active, mask=valid)

        col = chunk_start - 1 - lookback
        in_window = token_valid & ~in_batch & (col >= 0) & (col < lookback_depth)
        col = tl.minimum(tl.maximum(col, 0), lookback_depth - 1)
        window_token = tl.load(
            lookback_token_ids + req * lookback_row_stride + col * lookback_col_stride,
            in_window,
            other=-1,
        )
        known = in_window & (window_token >= 0)
        if FUSED_DEAD_MASK:
            window_dead = (window_token == image_token_id) | (window_token == image_pad_token_id)
            window_source = tl.load(token_map + window_token, known & ~window_dead, other=dead_id)
        else:
            window_source = tl.load(token_map + window_token, known, other=0)
            window_dead = tl.load(
                lookback_dead_mask + req * lookback_mask_row_stride + col * lookback_mask_col_stride,
                known,
                other=False,
            )
        window_source = tl.where(window_dead, dead_id, window_source)

        if cache is not None:
            clamped = tl.minimum(tl.maximum(lookback, 0), max_blocks * cache_block_size - 1)
            block_row = tl.minimum(req, num_table_rows - 1)
            needs_cache = token_valid & ~in_batch & ~known
            block = tl.load(
                block_table + block_row * table_stride + (clamped // cache_block_size) * table_col_stride,
                needs_cache,
                other=0,
            ).to(tl.int64)
            slot = tl.minimum(
                tl.maximum(block * cache_block_size + clamped % cache_block_size, 0),
                num_slots - 1,
            )
            fallback = tl.load(cache + slot, needs_cache, other=0)
        else:
            fallback = tl.full((BLOCK_T,), pad_id, tl.int32)
        source = tl.where(in_batch, batch_source, tl.where(known, window_source, fallback)).to(tl.int64)
        blocked |= (lookback < 0) | (source == dead_id)
        value = tl.where(blocked, pad_id, source)
        multiplier = tl.load(multipliers + layer * MAX_NGRAM + shift)
        rolling ^= value * multiplier
        if shift > 0:
            col = (shift - 1) * num_heads + head
            param_offset = layer * (MAX_NGRAM - 1) * num_heads + col
            prime = tl.load(primes + param_offset, head < num_heads, other=1)
            offset = tl.load(offsets + param_offset, head < num_heads, other=0)
            hashed = rolling[:, None] % prime[None, :] + offset[None, :]
            if LAYER_FIRST:
                out_offset = (layer * num_tokens + token.to(tl.int64))[:, None] * ((MAX_NGRAM - 1) * num_heads) + col[
                    None, :
                ]
            else:
                out_offset = (token.to(tl.int64) * num_layers + layer)[:, None] * ((MAX_NGRAM - 1) * num_heads) + col[
                    None, :
                ]
            tl.store(output + out_offset, hashed, valid[:, None] & (head < num_heads))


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
