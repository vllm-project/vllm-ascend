# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
from vllm.triton_utils import tl, triton

from vllm_ascend.ops.triton.hy_v4_flash.rope import has_prefill_rope_row, prefill_rope_position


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


@triton.jit
def _target_embedding_prepare_kernel(
    ids,
    weight,
    output,
    ID_STRIDE: tl.constexpr,
    WEIGHT_ROW: tl.constexpr,
    WEIGHT_COL: tl.constexpr,
    OUTPUT_ROW: tl.constexpr,
    OUTPUT_COL: tl.constexpr,
    HIDDEN: tl.constexpr,
    BLOCK: tl.constexpr,
):
    row = tl.program_id(0)
    col = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    token = tl.load(ids + row * ID_STRIDE).to(tl.int64)
    token = tl.maximum(token, 0)
    values = tl.load(weight + token * WEIGHT_ROW + col * WEIGHT_COL, col < HIDDEN, other=0)
    tl.store(output + row * OUTPUT_ROW + col * OUTPUT_COL, values, col < HIDDEN)
