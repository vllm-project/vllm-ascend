# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""HY4 Engram history/hash preparation and optional fused RoPE outputs."""

from vllm.triton_utils import tl, triton

from vllm_ascend.ops.triton.engram_hash import _engram_req_index_kernel
from vllm_ascend.ops.triton.engram_lookback import _gather_lookback_kernel
from vllm_ascend.ops.triton.hy_v4_flash.mrope_factors import has_prefill_rope_row, prefill_rope_position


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
    num_reqs,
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
    max_token = tl.maximum(num_tokens - 1, 0)
    max_req = tl.maximum(num_reqs - 1, 0)
    max_vocab = tl.maximum(vocab_size - 1, 0)
    safe_token = tl.minimum(tl.maximum(token, 0), max_token)
    safe_req = tl.minimum(tl.maximum(req, 0), max_req)
    current = tl.load(input_ids + safe_token, valid, other=-1)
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
        safe_index = tl.minimum(tl.maximum(index, 0), max_token)
        previous = tl.load(input_ids + safe_index, valid & in_batch, other=-1)
        if shift == 0:
            ids = previous
        else:
            history_index = start - 1 - index
            safe_history_index = tl.minimum(tl.maximum(history_index, 0), MAX_NGRAM - 2)
            history = tl.load(
                lookback + safe_req * (MAX_NGRAM - 1) + safe_history_index,
                valid & ~in_batch,
                other=-1,
            )
            ids = tl.where(in_batch, previous, history)
        blocked |= (ids < 0) | (ids >= vocab_size)
        safe_ids = tl.minimum(tl.maximum(ids, 0), max_vocab)
        source = tl.load(token_map + safe_ids, valid & ~blocked, other=pad_id).to(tl.int64)
        multiplier = tl.load(multipliers + layer * MAX_NGRAM + shift)
        rolling ^= source * multiplier
        if shift > 0:
            col = (shift - 1) * HEADS + head
            prime = tl.load(primes + layer * width + col)
            offset = tl.load(offsets + layer * width + col)
            remainder = rolling[:, None] % prime[None, :]
            result = tl.where(remainder < 0, remainder + prime[None, :], remainder) + offset[None, :]
            result = tl.where(invalid[:, None], -1, result).to(tl.int32)
            tl.store(
                output + (layer * num_tokens + safe_token[:, None]) * width + col[None, :],
                result,
                store_mask[:, None],
            )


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
    safe_token = tl.minimum(tl.maximum(token, 0), tl.maximum(num_tokens - 1, 0))
    req = tl.load(req_ids + safe_token, valid, other=0)
    safe_req = tl.minimum(tl.maximum(req, 0), tl.maximum(num_reqs - 1, 0))
    start = tl.load(starts + safe_req, valid & (req < num_reqs), other=0)
    _flash_hash_and_store(
        input_ids,
        lookback,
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
    stop = tl.load(starts + tl.minimum(req + 1, num_reqs), not padding, other=num_tokens)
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
        num_reqs,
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


@triton.jit
def _fused_engram_hash_kernel(
    ids,
    starts,
    mapping,
    computed,
    all_ids,
    token_map,
    multipliers,
    primes,
    offsets,
    output,
    rope_positions,
    rope_prefill,
    rope_delta,
    rope_linear,
    prefill_lens,
    packed_output,
    ALL_STRIDE: tl.constexpr,
    OUT_LAYER_STRIDE: tl.constexpr,
    OUT_TOKEN_STRIDE: tl.constexpr,
    OUT_HEAD_STRIDE: tl.constexpr,
    NREQ: tl.constexpr,
    NTOK: tl.constexpr,
    VOCAB: tl.constexpr,
    DEPTH: tl.constexpr,
    NHEAD: tl.constexpr,
    TOTAL_HEADS: tl.constexpr,
    MAX_QUERY: tl.constexpr,
    PAD_ID: tl.constexpr,
    PAD_TOKEN: tl.constexpr,
    VISUAL_IDS: tl.constexpr,
    BLOCK: tl.constexpr,
    PAD_BLOCK: tl.constexpr,
    WITH_ROPE: tl.constexpr,
    ROPE_BLOCK: tl.constexpr,
    ROPE_DIMS: tl.constexpr,
    ROPE_STRIDE: tl.constexpr,
    PREFILL_STRIDE: tl.constexpr,
    WITH_PACKED_OUTPUT: tl.constexpr,
):
    layer = tl.program_id(0)
    req = tl.program_id(1)
    if req == NREQ:
        # Disjoint stores from request programs; covers even an all-empty batch.
        end = tl.load(starts + NREQ)
        pad_lane = tl.arange(0, PAD_BLOCK)
        token = pad_lane // TOTAL_HEADS
        pad_head = pad_lane % TOTAL_HEADS
        tl.store(
            output + layer * OUT_LAYER_STRIDE + token * OUT_TOKEN_STRIDE + pad_head * OUT_HEAD_STRIDE,
            -1,
            (token >= end) & (token < NTOK),
        )
        if WITH_PACKED_OUTPUT:
            tl.store(
                packed_output + (layer * NTOK + token) * TOTAL_HEADS + pad_head, -1, (token >= end) & (token < NTOK)
            )
    else:
        first = tl.load(starts + req)
        stop = tl.load(starts + req + 1)
        state = tl.load(mapping + req)
        num_computed = tl.load(computed + state)
        lane = tl.arange(0, BLOCK)
        local = lane // TOTAL_HEADS
        head = lane % TOTAL_HEADS
        position = first + local
        live = (local < MAX_QUERY) & (position < stop) & (position < NTOK)
        if WITH_ROPE:
            if layer == 0:
                # Use contiguous token lanes, independent of the hash heads.
                rope_lane = tl.arange(0, ROPE_BLOCK)
                rope_index = first + rope_lane
                rope_live = (rope_lane < MAX_QUERY) & (rope_index < stop) & (rope_index < NTOK)
                prefill_len = tl.load(prefill_lens + state)
                delta = tl.load(rope_delta + state)
                orig_pos = num_computed + rope_lane
                use_rope_table = has_prefill_rope_row(rope_linear, state, num_computed < prefill_len)
                for dim in tl.static_range(ROPE_DIMS):
                    pos = prefill_rope_position(
                        rope_prefill + (state.to(tl.int64) * ROPE_DIMS + dim) * PREFILL_STRIDE,
                        orig_pos,
                        delta,
                        rope_live,
                        use_rope_table,
                    )
                    tl.store(rope_positions + dim * ROPE_STRIDE + rope_index, pos, rope_live)
        current = tl.load(ids + tl.maximum(position, 0), live, other=-1).to(tl.int64)
        invalid = (current < 0) | (current >= VOCAB) | (current == PAD_TOKEN)
        for visual in tl.static_range(len(VISUAL_IDS)):
            invalid = invalid | (current == VISUAL_IDS[visual])
        rolling = tl.full((BLOCK,), 0, tl.int64)
        blocked = tl.full((BLOCK,), False, tl.int1)
        for shift in tl.static_range(DEPTH + 1):
            preceding = local - shift
            in_current = preceding >= 0
            input_pos = tl.maximum(position - shift, 0)
            history_pos = num_computed + preceding
            safe_history_pos = tl.maximum(history_pos, 0)
            current_source = tl.load(ids + input_pos, live & in_current, other=-1)
            history_source = tl.load(
                all_ids + state * ALL_STRIDE + safe_history_pos,
                live & ~in_current & (history_pos >= 0),
                other=-1,
            )
            source = tl.where(in_current, current_source, history_source).to(tl.int64)
            blocked = blocked | (source < 0) | (source >= VOCAB)
            safe_source = tl.minimum(tl.maximum(source, 0), VOCAB - 1)
            mapped = tl.load(token_map + safe_source, live, other=0).to(tl.int64)
            mapped = tl.where(blocked, PAD_ID, mapped).to(tl.int64)
            factor = tl.load(multipliers + layer * (DEPTH + 1) + shift)
            rolling = rolling ^ (mapped * factor)
            if shift > 0:
                order_head = (shift - 1) * NHEAD + head % NHEAD
                prime = tl.load(primes + layer * TOTAL_HEADS + order_head)
                offset = tl.load(offsets + layer * TOTAL_HEADS + order_head)
                # Triton integer remainder is truncating. PyTorch '%' with a
                # positive prime is floor remainder, also for signed overflow.
                rem = rolling % prime
                rem = tl.where(rem < 0, rem + prime, rem)
                value = tl.where(invalid, -1, rem + offset).to(tl.int32)
                write = live & (head // NHEAD == shift - 1)
                tl.store(
                    output + layer * OUT_LAYER_STRIDE + position * OUT_TOKEN_STRIDE + head * OUT_HEAD_STRIDE,
                    value,
                    write,
                )
                if WITH_PACKED_OUTPUT:
                    tl.store(packed_output + (layer * NTOK + position) * TOTAL_HEADS + head, value, write)


# One target anchor and up to seven DFly proposals fit in the decode hash tile.
MAX_FUSED_QUERY_LEN = 8


def fused_engram_hashes(
    input_ids,
    query_start_loc,
    idx_mapping,
    num_computed_tokens,
    all_token_ids,
    token_map,
    multipliers,
    primes,
    offsets,
    pad_id,
    pad_token_id,
    visual_ids,
    output,
    *,
    num_reqs=None,
    max_query_len=MAX_FUSED_QUERY_LEN,
    rope_state=None,
    prefill_lens=None,
    packed_output=None,
):
    """Write integer-exact hashes including -1 padding in one kernel launch.

    All tensor inputs are NPU tensors. max_query_len is a host-side upper bound,
    not a device reduction; caller must ensure it covers the batch's query size.
    Metadata and history rows are contiguous, as allocated by ModelState.
    Output may be a noncontiguous capacity slice; packed_output is contiguous
    with the same shape and dtype. These model-owned layouts are fixed at setup.
    """
    nreq = idx_mapping.numel() if num_reqs is None else num_reqs
    layers, ntok, total_heads = output.shape
    depth = multipliers.shape[1] - 1
    if layers == 0 or ntok == 0:
        return output
    linear = None
    if rope_state is not None:
        positions = rope_state.positions
        prefill = rope_state.prefill_positions.gpu
        delta = rope_state.prefill_delta.gpu
        linear = getattr(rope_state, "prefill_linear", None)
        dims, pos_stride, prefill_stride = rope_state.num_dims, positions.stride(0), rope_state.max_model_len
    else:
        positions = prefill = delta = prefill_lens = input_ids
        dims, pos_stride, prefill_stride = 0, 0, 0
    _fused_engram_hash_kernel[(layers, nreq + 1)](
        input_ids,
        query_start_loc,
        idx_mapping,
        num_computed_tokens,
        all_token_ids,
        token_map,
        multipliers,
        primes,
        offsets,
        output,
        positions,
        prefill,
        delta,
        linear.gpu if linear is not None else None,
        prefill_lens,
        output if packed_output is None else packed_output,
        all_token_ids.stride(0),
        *output.stride(),
        nreq,
        ntok,
        token_map.numel(),
        depth,
        total_heads // depth,
        total_heads,
        max_query_len,
        pad_id,
        pad_token_id,
        tuple(visual_ids),
        triton.next_power_of_2(max_query_len * total_heads),
        triton.next_power_of_2(ntok * total_heads),
        rope_state is not None,
        triton.next_power_of_2(max_query_len),
        dims,
        pos_stride,
        prefill_stride,
        packed_output is not None,
    )
    return output


def gather_engram_lookback(output, idx_mapping, num_computed_tokens, all_token_ids):
    """Gather each request's preceding tokens into its preallocated history row."""
    num_reqs, depth = output.shape
    if num_reqs:
        _gather_lookback_kernel[(num_reqs,)](
            output,
            idx_mapping,
            num_computed_tokens,
            all_token_ids,
            all_token_ids.stride(0),
            num_reqs,
            DEPTH=depth,
            BLOCK_DEPTH=triton.next_power_of_2(depth),
        )
