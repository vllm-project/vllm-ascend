# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Candidate transport and causal metadata for a token-sharded indexer."""

import torch
from vllm.triton_utils import tl, triton

from vllm_ascend.ops.triton.sparse_index_remap import _remap_sorted_values, _sort
from vllm_ascend.ops.triton.triton_utils import get_vectorcore_num, init_device_properties_triton

# Bound the on-chip sort tile, independently of the requested output width.
SORT_TILE_SIZE = 2048
MAX_PARTIAL_GLOBAL_TILE_SIZE = 512
# Decoded INT32 owner compaction needs at least one 32-byte vector.
MIN_VECTOR_TILE_SIZE = 8
GATHER_INPUT_TILE_SIZE = 16384
# Bound repeated FP32 source reads per row. Global tiles run independently;
# owner compaction processes output tiles sequentially within a row.
GATHER_READ_BUDGET = 393216
OWNER_GATHER_READ_BUDGET = 65536
PACK_ROWS_PER_PROGRAM = 8
PACK_COL_BLOCK = 256
# Bound resident merge searches; larger tiles increase dependent gather work.
MERGE_TILE_SIZE = 256
MERGE_RANKS_PER_GROUP = 4
MIN_GROUPED_MERGE_SAVING_PERCENT = 10
MIN_FUSED_SORT_ROW_PERCENT = 75
INT32_SORT_KEY_BIAS = tl.constexpr(0x3F800000)


def use_sorted_candidate_pack(local_k: int, topk: int, *, return_local: bool = False) -> bool:
    # Full global selection pays for padded compare/exchange lanes. Above
    # Top512, partial output tiles are faster with the native stable sorts.
    full_tile = topk > 0 and topk & (topk - 1) == 0
    return max(local_k, topk) <= SORT_TILE_SIZE and (return_local or topk <= MAX_PARTIAL_GLOBAL_TILE_SIZE or full_tile)


@triton.jit
def _encode_int32_sort_key(value):
    # Monotone normal FP32 bit patterns retain all 31 nonnegative INT32 bits:
    # [-4, -min_normal] followed by [min_normal, 4). No rounding or subnormals.
    bits = tl.where(value < (1 << 30), -INT32_SORT_KEY_BIAS - value, value - INT32_SORT_KEY_BIAS)
    return bits.to(tl.float32, bitcast=True)


@triton.jit
def _decode_int32_sort_key(key):
    bits = key.to(tl.int32, bitcast=True)
    return tl.where(bits < 0, -INT32_SORT_KEY_BIAS - bits, bits + INT32_SORT_KEY_BIAS)


@triton.jit
def _candidate_row_valid(visible_lengths_ptr, row, rows):
    if visible_lengths_ptr is not None:
        return tl.load(visible_lengths_ptr + row, row < rows, 0) > 0
    return row < rows


@triton.jit(do_not_specialize=["rows"])
def _pack_candidates(
    indices_ptr,
    scores_ptr,
    packed_ptr,
    rows,
    INDEX_ROW_STRIDE: tl.constexpr,
    SCORE_ROW_STRIDE: tl.constexpr,
    INDEX_COL_STRIDE: tl.constexpr,
    SCORE_COL_STRIDE: tl.constexpr,
    K: tl.constexpr,
    WORLD: tl.constexpr,
    RANK: tl.constexpr,
    INTERLEAVE: tl.constexpr,
    BLOCK: tl.constexpr,
    ROWS_PER_PROGRAM: tl.constexpr,
    visible_lengths_ptr,
):
    col = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)[None, :]
    lanes = tl.program_id(1) * (2 * BLOCK) + tl.arange(0, 2 * BLOCK)[None, :]
    row = tl.program_id(0) * ROWS_PER_PROGRAM + tl.arange(0, ROWS_PER_PROGRAM)[:, None]
    mask = (col < K) & _candidate_row_valid(visible_lengths_ptr, row, rows)
    local = tl.load(indices_ptr + row * INDEX_ROW_STRIDE + col * INDEX_COL_STRIDE, mask, -1)
    # Pack either BF16 or FP32 QLI scores as FP32 comparison keys.
    score = tl.load(scores_ptr + row * SCORE_ROW_STRIDE + col * SCORE_COL_STRIDE, mask, -float("inf")).to(tl.float32)
    valid = (local >= 0) & (tl.abs(score) < float("inf"))
    local = tl.where(valid, local, 0).to(tl.int32)
    # Recover the remainder algebraically so mapping needs only one division.
    local_block = local // INTERLEAVE
    global_id = local + (local_block * (WORLD - 1) + RANK) * INTERLEAVE
    global_id = tl.where(valid, global_id, -1)
    score = tl.where(valid, score, -float("inf"))
    pair = tl.reshape(tl.join(global_id, score.to(tl.int32, bitcast=True)), (ROWS_PER_PROGRAM, 2 * BLOCK))
    tl.store(packed_ptr + row * K * 2 + lanes, pair, (lanes < 2 * K) & (row < rows))


@triton.jit
def _finalize_candidates(
    idx,
    score,
    col,
    K: tl.constexpr,
    BLOCK: tl.constexpr,
    WORLD: tl.constexpr = 1,
    RANK: tl.constexpr = -1,
    INTERLEAVE: tl.constexpr = 1,
):
    valid = (col < K) & (tl.abs(score) < float("inf"))
    # Avoid converting the invalid +inf sentinel to an integer.
    result = tl.where(valid, idx, -1).to(tl.int32)
    if RANK >= 0:
        # Global score/ID selection is already complete. Sort unique position
        # keys only to compact this owner's winners without reordering ties.
        block = result // INTERLEAVE
        cycle = block // WORLD
        owner = block - cycle * WORLD
        keep = (col < K) & valid & (result >= 0) & (owner == RANK)
        local = cycle * INTERLEAVE + (result - block * INTERLEAVE)
        order = _sort(tl.where(keep, col.to(tl.float32), float("inf")), descending=False)
        lookup = tl.minimum(order, BLOCK - 1).to(tl.int32)
        selected = tl.gather(local.to(tl.float32, bitcast=True), lookup, 0).to(tl.int32, bitcast=True)
        result = tl.where(order < float("inf"), selected, -1)
    return result


@triton.jit
def _sort_candidate_pairs(scores, ids, LOG_BLOCK: tl.constexpr, FIRST_STAGE: tl.constexpr = 1):
    """Exact score-desc/ID-asc order; the value-only A5 sort loses ID ties."""
    col = tl.arange(0, 1 << LOG_BLOCK)
    # Keep compare/exchange buffers loop-carried. Fully unrolling the sorting
    # network makes the A5 compiler retain >1 MiB of stage temporaries.
    for stage in tl.range(FIRST_STAGE, LOG_BLOCK + 1, loop_unroll_factor=1):
        for step in tl.range(stage - 1, -1, -1, loop_unroll_factor=1):
            partner = col ^ (1 << step)
            other_scores = tl.gather(scores, partner, 0)
            other_ids = tl.gather(ids, partner, 0)
            other_better = (other_scores > scores) | ((other_scores == scores) & (other_ids < ids))
            keep_better = ((col & (1 << stage)) == 0) == ((col & (1 << step)) == 0)
            # Equal score/ID pairs are interchangeable, including signed zero.
            swap = other_better == keep_better
            scores = tl.where(swap, other_scores, scores)
            ids = tl.where(swap, other_ids, ids)
    return scores, ids


@triton.jit(do_not_specialize=["num_rows"])
def _pack_sorted_candidates(
    indices_ptr,
    scores_ptr,
    packed_ptr,
    num_rows,
    INDEX_ROW_STRIDE: tl.constexpr,
    INDEX_COL_STRIDE: tl.constexpr,
    SCORE_ROW_STRIDE: tl.constexpr,
    SCORE_COL_STRIDE: tl.constexpr,
    WORLD_SIZE: tl.constexpr,
    RANK: tl.constexpr,
    INTERLEAVE: tl.constexpr,
    LOCAL_K: tl.constexpr,
    LOG_BLOCK: tl.constexpr,
    SCORE_BITS: tl.constexpr,
    visible_lengths_ptr=None,
):
    """Sort by descending score/ascending ID and pack global ID/score bits."""
    INT32_KEY_BITS: tl.constexpr = 31
    FP32_STORAGE_BITS: tl.constexpr = 32
    FP32_MAGNITUDE_MASK: tl.constexpr = 0x7FFFFFFF
    FP32_SIGN_MASK: tl.constexpr = -0x80000000
    BLOCK: tl.constexpr = 1 << LOG_BLOCK
    DIGIT_BITS: tl.constexpr = INT32_KEY_BITS - LOG_BLOCK
    # Identity mapping preserves the full nonnegative INT32 ID range.
    IDENTITY: tl.constexpr = WORLD_SIZE == 1 and RANK == 0 and INTERLEAVE == 1
    ID_BITS: tl.constexpr = 31 if IDENTITY else 20
    tile_start = tl.program_id(1) * BLOCK if LOCAL_K > BLOCK else 0
    candidate_offsets = tl.arange(0, BLOCK)
    input_offsets = tile_start + candidate_offsets
    packed_offsets = tile_start * 2 + tl.arange(0, 2 * BLOCK)
    # Flat, loop-carried rows avoid the larger live set of a row/column tile.
    for row_idx in range(tl.program_id(0), num_rows, tl.num_programs(0)):
        active = _candidate_row_valid(visible_lengths_ptr, row_idx, num_rows)
        local_ids = tl.load(
            indices_ptr + row_idx * INDEX_ROW_STRIDE + input_offsets * INDEX_COL_STRIDE,
            (input_offsets < LOCAL_K) & active,
            -1,
        )
        raw_scores = tl.load(
            scores_ptr + row_idx * SCORE_ROW_STRIDE + input_offsets * SCORE_COL_STRIDE,
            (input_offsets < LOCAL_K) & active,
            0,
        )
        candidate_scores = raw_scores.to(tl.float32)
        valid = (local_ids.to(tl.float32) >= 0) & (tl.abs(candidate_scores) < float("inf"))
        # This rank's local-to-global map is strictly increasing. Sorting
        # local keys preserves global-ID ties without rounding mapped IDs.
        local_id_keys = tl.where(valid, local_ids, 0).to(tl.int32)
        candidate_scores = tl.where(valid, candidate_scores, -float("inf"))
        # LSD radix order: [descending score key | ascending local ID].
        # Each pass adds the current position to make equal digits stable
        # and recover the permutation. Reversible FP32 keys carry 31 bits,
        # leaving more digit bits than numerical FP32 conversion permits.
        for bit_offset in tl.static_range(0, ID_BITS + SCORE_BITS, DIGIT_BITS):
            score_bits = candidate_scores.to(tl.int32, bitcast=True)
            # +/-0 compare equal; preserve the original payload.
            score_bits = tl.where((score_bits & FP32_MAGNITUDE_MASK) == 0, 0, score_bits)
            # Flip the sign bit for positive scores and invert the
            # ascending encoding to sort scores in descending order.
            descending_score_key = tl.where(score_bits < 0, score_bits, ~(score_bits ^ FP32_SIGN_MASK)) >> (
                FP32_STORAGE_BITS - SCORE_BITS
            )
            if bit_offset >= ID_BITS:
                digit = descending_score_key >> (bit_offset - ID_BITS)
            elif bit_offset + DIGIT_BITS <= ID_BITS:
                digit = local_id_keys.to(tl.int32) >> bit_offset
            else:
                digit = (local_id_keys.to(tl.int32) >> bit_offset) | (descending_score_key << (ID_BITS - bit_offset))
            digit &= (1 << min(DIGIT_BITS, ID_BITS + SCORE_BITS - bit_offset)) - 1
            stable_digit_key = digit * BLOCK + candidate_offsets
            sorted_digit_keys = _sort(_encode_int32_sort_key(stable_digit_key), descending=False)
            permutation = _decode_int32_sort_key(sorted_digit_keys) & (BLOCK - 1)
            candidate_scores = tl.gather(candidate_scores, permutation, 0)
            local_id_keys = tl.gather(local_id_keys, permutation, 0)
        sorted_local_ids = tl.where(tl.abs(candidate_scores) < float("inf"), local_id_keys, 0).to(tl.int32)
        global_ids = sorted_local_ids + (sorted_local_ids // INTERLEAVE * (WORLD_SIZE - 1) + RANK) * INTERLEAVE
        output_ids = tl.where(tl.abs(candidate_scores) < float("inf"), global_ids, -1)
        packed_pairs = tl.reshape(tl.join(output_ids, candidate_scores.to(tl.int32, bitcast=True)), (2 * BLOCK,))
        tl.store(packed_ptr + row_idx * LOCAL_K * 2 + packed_offsets, packed_pairs, packed_offsets < 2 * LOCAL_K)


@triton.jit
def _merge_partition(source, left_start, right_start, left_length, right_length, diagonal, STEPS: tl.constexpr):
    lower = tl.maximum(0, diagonal - right_length)
    upper = tl.minimum(diagonal, left_length)
    for _ in range(STEPS):
        middle = (lower + upper) // 2
        right = diagonal - middle
        active = lower < upper
        left_probe = tl.minimum(middle, tl.maximum(left_length - 1, 0))
        right_probe = tl.maximum(right - 1, 0)
        left_id = tl.load(source + (left_start + left_probe) * 2, active, -1)
        left_score = tl.load(source + (left_start + left_probe) * 2 + 1, active, 0).to(tl.float32, bitcast=True)
        right_id = tl.load(source + (right_start + right_probe) * 2, active & (right > 0), -1)
        right_score = tl.load(source + (right_start + right_probe) * 2 + 1, active & (right > 0), 0).to(
            tl.float32, bitcast=True
        )
        left_key = tl.where(left_id >= 0, left_id, 2147483647)
        right_key = tl.where(right_id >= 0, right_id, 2147483647)
        # Equal pairs from the left run precede the right run, including +/-0.
        before = (left_score > right_score) | ((left_score == right_score) & (left_key <= right_key))
        advance = (right > 0) & before
        lower = tl.where(active & advance, middle + 1, lower)
        upper = tl.where(active & ~advance, middle, upper)
    return lower


@triton.jit(do_not_specialize=["rows"])
def _merge_sorted_runs(
    source,
    output,
    rows,
    WIDTH: tl.constexpr,
    RUN: tl.constexpr,
    BLOCK: tl.constexpr,
    SEARCH_STEPS: tl.constexpr,
    LOCAL_SEARCH_STEPS: tl.constexpr,
):
    """Partition contiguous output tiles, then merge their inputs on chip."""
    PAIRS: tl.constexpr = tl.cdiv(WIDTH, 2 * RUN)
    TILE_WIDTH: tl.constexpr = min(2 * RUN, WIDTH)
    TILES: tl.constexpr = tl.cdiv(TILE_WIDTH, BLOCK)
    work_count = rows * PAIRS * TILES
    for work in range(tl.program_id(0), work_count, tl.num_programs(0)):
        tile = work % TILES
        row = work // TILES % rows
        pair = work // (TILES * rows)
        lane = tl.arange(0, BLOCK)
        left_start = row * WIDTH + 2 * pair * RUN
        right_start = row * WIDTH + tl.minimum((2 * pair + 1) * RUN, WIDTH - 1)
        left_length = tl.minimum(RUN, WIDTH - 2 * pair * RUN)
        right_length = tl.maximum(0, tl.minimum(RUN, WIDTH - (2 * pair + 1) * RUN))
        output_length = left_length + right_length
        begin = tl.minimum(tile * BLOCK, output_length)
        end = tl.minimum((tile + 1) * BLOCK, output_length)
        left_begin = _merge_partition(source, left_start, right_start, left_length, right_length, begin, SEARCH_STEPS)
        left_end = _merge_partition(source, left_start, right_start, left_length, right_length, end, SEARCH_STEPS)
        right_begin = begin - left_begin
        left_count = left_end - left_begin
        right_count = end - begin - left_count
        pair_lanes = tl.arange(0, 2 * BLOCK)
        left_pair = tl.load(source + (left_start + left_begin) * 2 + pair_lanes, pair_lanes < left_count * 2, 0)
        right_pair = tl.load(source + (right_start + right_begin) * 2 + pair_lanes, pair_lanes < right_count * 2, 0)
        left_ids, left_bits = tl.split(tl.reshape(left_pair, (BLOCK, 2)))
        right_ids, right_bits = tl.split(tl.reshape(right_pair, (BLOCK, 2)))
        left_scores = left_bits.to(tl.float32, bitcast=True)
        right_scores = right_bits.to(tl.float32, bitcast=True)
        left_scores = tl.where(left_ids >= 0, left_scores, -float("inf"))
        right_scores = tl.where(right_ids >= 0, right_scores, -float("inf"))
        # Scores distinguish invalid entries from the valid INT32_MAX ID.
        # Reuse the ID arrays as keys rather than retaining duplicate buffers.
        left_ids = tl.where(left_ids >= 0, left_ids, 2147483647)
        right_ids = tl.where(right_ids >= 0, right_ids, 2147483647)
        # Each output lane searches only the two resident input slices.
        diagonal = tl.minimum(lane, end - begin)
        lower = tl.maximum(0, diagonal - right_count)
        upper = tl.minimum(diagonal, left_count)
        for _ in range(LOCAL_SEARCH_STEPS):
            middle = (lower + upper) // 2
            right = diagonal - middle
            left_probe = tl.minimum(middle, BLOCK - 1)
            right_probe = tl.maximum(right - 1, 0)
            left_score = tl.gather(left_scores, left_probe, 0)
            right_score = tl.gather(right_scores, right_probe, 0)
            left_key = tl.gather(left_ids, left_probe, 0)
            right_key = tl.gather(right_ids, right_probe, 0)
            before = (left_score > right_score) | ((left_score == right_score) & (left_key <= right_key))
            active = lower < upper
            advance = (right > 0) & before
            lower = tl.where(active & advance, middle + 1, lower)
            upper = tl.where(active & ~advance, middle, upper)
        right = diagonal - lower
        left_probe = tl.minimum(lower, BLOCK - 1)
        right_probe = tl.minimum(right, BLOCK - 1)
        left_score = tl.gather(left_scores, left_probe, 0)
        right_score = tl.gather(right_scores, right_probe, 0)
        left_id = tl.gather(left_ids, left_probe, 0)
        right_id = tl.gather(right_ids, right_probe, 0)
        take_left = (lower < left_count) & (
            (right >= right_count) | (left_score > right_score) | ((left_score == right_score) & (left_id <= right_id))
        )
        idx = tl.where(take_left, left_id, right_id)
        score = tl.where(take_left, left_score, right_score)
        idx = tl.where((lane < end - begin) & (tl.abs(score) < float("inf")), idx, -1)
        score = tl.where(lane < end - begin, score, -float("inf"))
        pair = tl.reshape(tl.join(idx, score.to(tl.int32, bitcast=True)), (2 * BLOCK,))
        offsets = tile * (2 * BLOCK) + pair_lanes
        tl.store(output + left_start * 2 + offsets, pair, offsets < output_length * 2)


def _merge_local_runs(packed, run_width: int):
    rows, width, _ = packed.shape
    cores = get_vectorcore_num()
    while run_width < width:
        merged = torch.empty_like(packed)
        _merge_sorted_runs[(min(rows * triton.cdiv(width, MERGE_TILE_SIZE), cores),)](
            packed,
            merged,
            rows,
            width,
            run_width,
            MERGE_TILE_SIZE,
            run_width.bit_length(),
            MERGE_TILE_SIZE.bit_length(),
            multibuffer=False,
        )
        packed = merged
        run_width *= 2
    return packed


@triton.jit
def _gather_candidate_keys(
    ids,
    order,
    col,
    COUNT: tl.constexpr,
    WIDTH: tl.constexpr,
    INPUT_BLOCK: tl.constexpr,
    TAIL_BLOCK: tl.constexpr,
    BLOCK: tl.constexpr,
):
    indices = tl.load(order + col, col < WIDTH, 0).to(tl.int32)
    offsets = tl.arange(0, INPUT_BLOCK)
    result = tl.full((BLOCK,), float("inf"), tl.float32)
    full: tl.constexpr = COUNT // INPUT_BLOCK * INPUT_BLOCK
    for start in range(0, full, INPUT_BLOCK):
        values = tl.load(ids + start + offsets)
        position = indices - start
        selected = tl.gather(values, tl.minimum(tl.maximum(position, 0), INPUT_BLOCK - 1), 0)
        result = tl.where((position >= 0) & (position < INPUT_BLOCK), selected, result)
    if full < COUNT:
        tail_offsets = tl.arange(0, TAIL_BLOCK)
        values = tl.load(ids + full + tail_offsets, full + tail_offsets < COUNT, 0)
        position = indices - full
        selected = tl.gather(values, tl.minimum(tl.maximum(position, 0), TAIL_BLOCK - 1), 0)
        result = tl.where(position >= 0, selected, result)
    return tl.where(col < WIDTH, result, float("inf"))


@triton.jit
def _finalize_owner_tile(
    ids,
    output,
    start,
    written,
    WIDTH: tl.constexpr,
    K: tl.constexpr,
    WORLD: tl.constexpr,
    RANK: tl.constexpr,
    INTERLEAVE: tl.constexpr,
    BLOCK: tl.constexpr,
    WORLD_BITS: tl.constexpr,
    INTERLEAVE_BITS: tl.constexpr,
    order,
    COUNT: tl.constexpr,
    INPUT_BLOCK: tl.constexpr,
    INPUT_TAIL: tl.constexpr,
):
    col = tl.arange(0, BLOCK)
    position = start + col
    if order is None:
        key = tl.load(ids + position, position < WIDTH, float("inf"))
    else:
        key = _gather_candidate_keys(ids, order, position, COUNT, WIDTH, INPUT_BLOCK, INPUT_TAIL, BLOCK)
    idx = _decode_int32_sort_key(key)
    # Unpacking gives every invalid candidate a +inf ID key; finite keys
    # already prove score validity, so finalization needs no score buffer.
    idx = tl.where(key < float("inf"), idx, -1)
    local, count = _remap_sorted_values(
        idx, col, BLOCK, WORLD_BITS, RANK, INTERLEAVE_BITS, BLOCK, WORLD, INTERLEAVE, COUNT=True
    )
    # Initialize before compacting: earlier tiles cannot reach this tile.
    tl.store(output + position, -1, position < K)
    tl.store(output + written + col, local, col < count)
    return written + count


@triton.jit(do_not_specialize=["rows"])
def _finalize_owner_candidates(
    ids,
    output,
    rows,
    WIDTH: tl.constexpr,
    K: tl.constexpr,
    WORLD: tl.constexpr,
    RANK: tl.constexpr,
    INTERLEAVE: tl.constexpr,
    BLOCK: tl.constexpr,
    TAIL_BLOCK: tl.constexpr,
    WORLD_BITS: tl.constexpr,
    INTERLEAVE_BITS: tl.constexpr,
    order=None,
    COUNT: tl.constexpr = 0,
    INPUT_BLOCK: tl.constexpr = 0,
    INPUT_TAIL: tl.constexpr = 0,
):
    FULL: tl.constexpr = K // BLOCK * BLOCK
    for row in range(tl.program_id(0), rows, tl.num_programs(0)):
        source = ids + row * (COUNT if order is not None else WIDTH)
        row_order = order + row * COUNT if order is not None else None
        written = tl.full((), 0, tl.int32)
        for start in range(0, FULL, BLOCK):
            written = _finalize_owner_tile(
                source,
                output + row * K,
                start,
                written,
                WIDTH,
                K,
                WORLD,
                RANK,
                INTERLEAVE,
                BLOCK,
                WORLD_BITS,
                INTERLEAVE_BITS,
                row_order,
                COUNT,
                INPUT_BLOCK,
                INPUT_TAIL,
            )
        if K > FULL:
            # A short final tile must not pay for another full-width sort.
            _finalize_owner_tile(
                source,
                output + row * K,
                FULL,
                written,
                WIDTH,
                K,
                WORLD,
                RANK,
                INTERLEAVE,
                TAIL_BLOCK,
                WORLD_BITS,
                INTERLEAVE_BITS,
                row_order,
                COUNT,
                INPUT_BLOCK,
                INPUT_TAIL,
            )


@triton.jit(do_not_specialize=["rows"])
def _unpack_candidates(packed, ids, scores, rows, K: tl.constexpr, WORLD: tl.constexpr, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    tiles: tl.constexpr = tl.cdiv(K, BLOCK)
    rank = tl.program_id(1) // tiles
    tile = tl.program_id(1) % tiles
    col = tile * BLOCK + tl.arange(0, BLOCK)
    lanes = tile * (2 * BLOCK) + tl.arange(0, 2 * BLOCK)
    pair = tl.load(packed + (rank * rows + row) * (2 * K) + lanes, lanes < K * 2, 0)
    idx, bits = tl.split(tl.reshape(pair, (BLOCK, 2)))
    score = bits.to(tl.float32, bitcast=True)
    valid = (idx >= 0) & (tl.abs(score) < float("inf"))
    # Native INT32 sort is much slower than sorting reversible FP32 keys.
    key = _encode_int32_sort_key(idx)
    tl.store(ids + row * WORLD * K + rank * K + col, tl.where(valid, key, float("inf")), col < K)
    tl.store(scores + row * WORLD * K + rank * K + col, tl.where(valid, score, -float("inf")), col < K)


@triton.jit
def _gather_global_candidates(
    ids,
    order,
    output,
    COUNT: tl.constexpr,
    WIDTH: tl.constexpr,
    OUTPUT_WIDTH: tl.constexpr,
    INPUT_BLOCK: tl.constexpr,
    TAIL_BLOCK: tl.constexpr,
    OUTPUT_BLOCK: tl.constexpr,
):
    row = tl.program_id(0)
    col = tl.program_id(1) * OUTPUT_BLOCK + tl.arange(0, OUTPUT_BLOCK)
    key = _gather_candidate_keys(
        ids + row * COUNT, order + row * COUNT, col, COUNT, WIDTH, INPUT_BLOCK, TAIL_BLOCK, OUTPUT_BLOCK
    )
    result = tl.where(key < float("inf"), _decode_int32_sort_key(key), -1)
    tl.store(output + row * OUTPUT_WIDTH + col, result, col < OUTPUT_WIDTH)


@triton.jit
def _finalize_global_candidates(ids, output, WIDTH: tl.constexpr, K: tl.constexpr):
    # Global outputs have no prefix dependency: use independent column tiles
    # to retain the native path's parallelism and small launch signature.
    BLOCK: tl.constexpr = 256
    row = tl.program_id(0)
    col = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    key = tl.load(ids + row * WIDTH + col, col < WIDTH, float("inf"))
    result = tl.where(key < float("inf"), _decode_int32_sort_key(key), -1)
    tl.store(output + row * K + col, result, col < K)


def _merge_candidates_native(packed, output, rows, world_size, topk, local_rank, interleave):
    count = world_size * packed.shape[1]
    ids = torch.empty((rows, count), dtype=torch.float32, device=packed.device)
    scores = torch.empty_like(ids)
    unpack_block = min(SORT_TILE_SIZE, triton.next_power_of_2(packed.shape[1]))
    _unpack_candidates[(rows, world_size * triton.cdiv(packed.shape[1], unpack_block))](
        packed, ids, scores, rows, packed.shape[1], world_size, unpack_block
    )
    sorted_ids, id_order = torch.sort(ids, dim=-1, stable=True)
    scores = torch.gather(scores, -1, id_order)
    del ids, id_order
    score_order = torch.argsort(scores, dim=-1, descending=True, stable=True)
    del scores
    width = min(topk, count)
    gather_block = min(SORT_TILE_SIZE, max(MIN_VECTOR_TILE_SIZE, triton.next_power_of_2(width)))
    gather_tail = max(MIN_VECTOR_TILE_SIZE, triton.next_power_of_2(count % GATHER_INPUT_TILE_SIZE))
    source_width = count // GATHER_INPUT_TILE_SIZE * GATHER_INPUT_TILE_SIZE
    if count > source_width:
        source_width += gather_tail
    read_budget = GATHER_READ_BUDGET if local_rank is None else OWNER_GATHER_READ_BUDGET
    resident = source_width * triton.cdiv(topk, gather_block) <= read_budget
    if resident and local_rank is None:
        # Contiguous GM reads followed by on-chip gathers avoid the A3
        # random-load lowering and native index-cast/slice launches.
        _gather_global_candidates[(rows, triton.cdiv(topk, gather_block))](
            sorted_ids,
            score_order,
            output,
            count,
            width,
            topk,
            GATHER_INPUT_TILE_SIZE,
            gather_tail,
            gather_block,
            multibuffer=False,
        )
        return output
    if resident:
        # Fuse owner gathering with its ordered compaction, avoiding a second
        # Triton dispatch and the intermediate selected-key allocation.
        selected_ids, selection_order = sorted_ids, score_order
    else:
        selected_ids = torch.gather(sorted_ids, -1, score_order[:, :width])
        selection_order = None
    del sorted_ids, score_order
    if local_rank is None:
        _finalize_global_candidates[(rows, triton.cdiv(topk, 256))](selected_ids, output, width, topk)
        return output
    init_device_properties_triton()
    # Sub-32-byte decoded tiles lose INT32 payloads in owner compaction on
    # the tested A3 compiler; padding to one vector preserves the exact IDs.
    block = min(SORT_TILE_SIZE, max(MIN_VECTOR_TILE_SIZE, triton.next_power_of_2(topk)))
    _finalize_owner_candidates[(min(rows, get_vectorcore_num()),)](
        selected_ids,
        output,
        rows,
        width,
        topk,
        world_size,
        local_rank,
        interleave,
        block,
        max(MIN_VECTOR_TILE_SIZE, triton.next_power_of_2(topk % block)),
        world_size.bit_length() - 1,
        interleave.bit_length() - 1,
        order=selection_order,
        COUNT=count if resident else 0,
        INPUT_BLOCK=GATHER_INPUT_TILE_SIZE if resident else 0,
        INPUT_TAIL=gather_tail if resident else 0,
        multibuffer=False,
    )
    return output


@triton.jit(do_not_specialize=["ROWS"])
def _merge_owner_prefix(
    packed,
    output,
    ROWS,
    WORLD: tl.constexpr,
    OWNER: tl.constexpr,
    INTERLEAVE: tl.constexpr,
    K: tl.constexpr,
    LOCAL_K: tl.constexpr,
    LOG_BLOCK: tl.constexpr,
    TILE: tl.constexpr,
    BLOCK_RANKS: tl.constexpr,
    SEARCH_STEPS: tl.constexpr,
):
    """Select an owner's exact sorted prefix without sorting other owners."""
    BLOCK: tl.constexpr = 1 << LOG_BLOCK
    col = tl.arange(0, BLOCK)
    lanes = tl.arange(0, 2 * TILE)
    ranks = tl.arange(0, BLOCK_RANKS)
    for row in range(tl.program_id(0), ROWS, tl.num_programs(0)):
        own = packed + (OWNER * ROWS + row) * LOCAL_K * 2
        own_lanes = tl.arange(0, 2 * BLOCK)
        if min(K, LOCAL_K) >= BLOCK:
            own_pair = tl.load(own + own_lanes)
        else:
            own_pair = tl.load(own + own_lanes, own_lanes < min(K, LOCAL_K) * 2, 0)
        own_ids, own_bits = tl.split(tl.reshape(own_pair, (BLOCK, 2)))
        own_scores = own_bits.to(tl.float32, bitcast=True)
        own_valid = (own_ids.to(tl.float32) >= 0) & (tl.abs(own_scores) < float("inf"))
        if min(K, LOCAL_K) < BLOCK:
            own_valid &= col < min(K, LOCAL_K)
        upper = tl.sum(own_valid.to(tl.float32), 0).to(tl.int32)
        if min(K, LOCAL_K) > BLOCK:
            # Sorted invalid entries form a suffix. Locate its boundary
            # without keeping an arbitrarily large owner vector on chip.
            begin = tl.full((), 0, tl.int32)
            end = tl.full((), min(K, LOCAL_K), tl.int32)
            while begin < end:
                middle = (begin + end) // 2
                valid_id = tl.load(own + middle * 2)
                begin = tl.where(valid_id >= 0, middle + 1, begin)
                end = tl.where(valid_id >= 0, end, middle)
            upper = begin
        tail_id = tl.load(own + (upper - 1) * 2, upper > 0, -1).to(tl.float32)
        tail_score = tl.load(own + (upper - 1) * 2 + 1, upper > 0, 0).to(tl.float32, bitcast=True)
        head_score = tl.load(own + 1, upper > 0, 0).to(tl.float32, bitcast=True)
        equal_scores = (upper > 0) & (head_score == tail_score)
        head_mask = (ranks.to(tl.float32) < WORLD) & (ranks != OWNER) & (upper > 0)
        # A3's strided masked loads can still fault on padded peer addresses.
        # Bound the addresses as well as the mask for non-power-of-two worlds.
        peer_rank = tl.minimum(ranks, WORLD - 1)
        peer_id = tl.load(packed + (peer_rank * ROWS + row) * LOCAL_K * 2, head_mask, -1).to(tl.float32)
        peer_score = tl.load(packed + (peer_rank * ROWS + row) * LOCAL_K * 2 + 1, head_mask, 0).to(
            tl.float32, bitcast=True
        )
        peer_valid = (peer_id >= 0) & (tl.abs(peer_score) < float("inf"))
        before_tail = peer_valid & ((peer_score > tail_score) | ((peer_score == tail_score) & (peer_id < tail_id)))
        # If even the worst own candidate precedes every peer head, all own
        # valid entries are winners. Other rows search their exact cutoff.
        lower = tl.where(tl.sum(before_tail.to(tl.float32), 0) == 0.0, upper, 0)
        peer_peak = tl.max(tl.where(peer_valid, peer_score, -float("inf")), 0)
        # A peer head beyond the owner's observed score span hints at skew.
        # This chooses a probe only; exact counts still establish all bounds.
        skewed = (peer_peak - head_score) > (head_score - tail_score)
        pivot = tl.where(skewed, 0, tl.minimum(tl.full((), K // WORLD, tl.int32), upper - 1))
        # Three interpolation probes are followed by enough bisections for
        # every possible boundary. Estimates affect work only, never selection.
        iteration = tl.full((), 0, tl.int32)
        while (lower < upper) & (iteration < SEARCH_STEPS):
            pivot_id = tl.load(own + pivot * 2).to(tl.float32)
            pivot_score = tl.load(own + pivot * 2 + 1).to(tl.float32, bitcast=True)
            pivot_valid = (pivot_id >= 0) & (tl.abs(pivot_score) < float("inf"))
            count = pivot.to(tl.float32)
            for rank in range(WORLD):
                if rank != OWNER:
                    start = tl.full((), 0, tl.int32)
                    amount = tl.full((), TILE, tl.float32)
                    # Sorted peers cannot have a better candidate after
                    # the first tile containing any non-better candidate.
                    while (start < min(K, LOCAL_K)) & (amount == TILE):
                        address = packed + (rank * ROWS + row) * LOCAL_K * 2 + start * 2 + lanes
                        if min(K, LOCAL_K) % TILE == 0:
                            pair = tl.load(address)
                        else:
                            pair = tl.load(address, start * 2 + lanes < min(K, LOCAL_K) * 2, 0)
                        raw_ids, bits = tl.split(tl.reshape(pair, (TILE, 2)))
                        ids = raw_ids.to(tl.float32)
                        scores = bits.to(tl.float32, bitcast=True)
                        valid = (ids >= 0) & (tl.abs(scores) < float("inf"))
                        if min(K, LOCAL_K) % TILE:
                            valid &= start + tl.arange(0, TILE) < min(K, LOCAL_K)
                        better = valid & ((scores > pivot_score) | ((scores == pivot_score) & (ids < pivot_id)))
                        amount = tl.sum(better.to(tl.float32), 0)
                        count += amount
                        start += TILE
            selected = pivot_valid & (count < K)
            # Let S be the number of better peer entries. Monotonicity
            # makes K-S an upper bound after a selected pivot, or a lower
            # bound after a rejected valid pivot. Invalid pivots only
            # reduce the upper bound.
            jump = (K - count + pivot.to(tl.float32)).to(tl.int32)
            lower = tl.where(selected, pivot + 1, tl.where(pivot_valid, tl.maximum(lower, jump), lower))
            upper = tl.where(selected, tl.minimum(upper, jump), pivot)
            if equal_scores & pivot_valid & (lower < upper):
                block_begin = pivot_id.to(tl.int32) // INTERLEAVE * INTERLEAVE
                block_last = block_begin + INTERLEAVE - 1
                block_start = tl.sum(
                    (own_valid & (own_ids.to(tl.float32) < block_begin.to(tl.float32))).to(tl.float32), 0
                ).to(tl.int32)
                block_end = tl.sum(
                    (own_valid & (own_ids.to(tl.float32) <= block_last.to(tl.float32))).to(tl.float32), 0
                ).to(tl.int32)
                for start in range(BLOCK, min(K, LOCAL_K), BLOCK):
                    extra_ids = tl.load(own + (start + col) * 2, start + col < min(K, LOCAL_K), -1)
                    extra_valid = (start + col < min(K, LOCAL_K)) & (extra_ids >= 0)
                    block_start += tl.sum((extra_valid & (extra_ids < block_begin)).to(tl.int32), 0)
                    block_end += tl.sum((extra_valid & (extra_ids <= block_last)).to(tl.int32), 0)
                # No peer can insert an equal-score ID inside this owner's
                # interleave block. K-S either solves the boundary in this
                # block or proves that the entire block can be skipped.
                if (jump >= block_start) & (jump <= block_end):
                    lower, upper = jump, jump
                else:
                    lower = tl.where(jump > block_end, tl.maximum(lower, block_end), lower)
                    upper = tl.where(jump < block_start, tl.minimum(upper, block_start), upper)
            if iteration < 2:
                estimate = (pivot.to(tl.float32) + (K - count) / WORLD).to(tl.int32)
                pivot = tl.minimum(tl.maximum(estimate, lower), upper - 1)
            else:
                pivot = (lower + upper) // 2
            iteration += 1
        block = own_ids // INTERLEAVE
        local = block // WORLD * INTERLEAVE + own_ids - block * INTERLEAVE
        result = tl.where(col.to(tl.float32) < lower.to(tl.float32), local, -1)
        tl.store(output + row * K + col, result, col < K)
        for start in range(BLOCK, K, BLOCK):
            positions = start + col
            extra_ids = tl.load(own + positions * 2, positions < min(K, LOCAL_K), -1)
            extra_block = extra_ids // INTERLEAVE
            extra_local = extra_block // WORLD * INTERLEAVE + extra_ids - extra_block * INTERLEAVE
            tl.store(output + row * K + positions, tl.where(positions < lower, extra_local, -1), positions < K)


@triton.jit(do_not_specialize=["ROWS"])
def _merge_candidates(
    packed,
    output,
    ROWS,
    LOCAL_K: tl.constexpr,
    K: tl.constexpr,
    WORLD: tl.constexpr,
    RANK: tl.constexpr,
    INTERLEAVE: tl.constexpr,
    LOG_BLOCK: tl.constexpr,
    PRESORTED: tl.constexpr = False,
    GROUP_SIZE: tl.constexpr = 0,
    OWNER_WORLD: tl.constexpr = 0,
):
    # Each launch assigns a complete row or rank-group row to one program.
    # The next launch consumes partial winners after the stream boundary;
    # programs within a launch never read one another's intermediate state.
    BLOCK: tl.constexpr = 1 << LOG_BLOCK
    col = tl.arange(0, BLOCK)
    GROUPS: tl.constexpr = tl.cdiv(WORLD, GROUP_SIZE) if GROUP_SIZE else 1
    for work in range(tl.program_id(0), ROWS * GROUPS, tl.num_programs(0)):
        if GROUP_SIZE:
            group = work // ROWS
            row = work - group * ROWS
            first_rank = group * GROUP_SIZE
            end_rank = tl.minimum(first_rank + GROUP_SIZE, WORLD)
        else:
            row = work
            first_rank = 0
            end_rank = WORLD
        best_ids = tl.full((BLOCK,), float("inf"), tl.float32)
        best_scores = tl.full((BLOCK,), -float("inf"), tl.float32)
        for rank in range(first_rank, end_rank):
            for start in range(0, LOCAL_K, BLOCK):
                lanes = tl.arange(0, 2 * BLOCK)
                pair = tl.load(
                    packed + (rank * ROWS + row) * (2 * LOCAL_K) + start * 2 + lanes, lanes < (LOCAL_K - start) * 2, 0
                )
                raw_ids, bits = tl.split(tl.reshape(pair, (BLOCK, 2)))
                ids = tl.where(start + col < LOCAL_K, raw_ids, -1).to(tl.float32)
                scores = bits.to(tl.float32, bitcast=True)
                valid = (ids >= 0) & (tl.abs(scores) < float("inf"))
                ids = tl.where(valid, ids, float("inf"))
                scores = tl.where(valid, scores, -float("inf"))
                if not PRESORTED:
                    scores, ids = _sort_candidate_pairs(scores, ids, LOG_BLOCK)
                if rank == first_rank and start == 0:
                    # The first sorted tile already is the exact current Top-K.
                    best_scores, best_ids = scores, ids
                else:
                    # The first bitonic compare discards the losing half. Its
                    # K winners remain bitonic; sorting the discarded K is wasted.
                    reverse = BLOCK - 1 - col
                    incoming_scores = tl.gather(scores, reverse, 0)
                    incoming_ids = tl.gather(ids, reverse, 0)
                    take = (incoming_scores > best_scores) | (
                        (incoming_scores == best_scores) & (incoming_ids < best_ids)
                    )
                    scores = tl.where(take, incoming_scores, best_scores)
                    ids = tl.where(take, incoming_ids, best_ids)
                    best_scores, best_ids = _sort_candidate_pairs(scores, ids, LOG_BLOCK, LOG_BLOCK)
        if GROUP_SIZE:
            # A group may discard everything below its own K winners: each
            # discarded entry already has K better entries in the same group.
            ids = tl.where(tl.abs(best_scores) < float("inf"), best_ids, -1).to(tl.int32)
            pair = tl.reshape(tl.join(ids, best_scores.to(tl.int32, bitcast=True)), (2 * BLOCK,))
            lanes = tl.arange(0, 2 * BLOCK)
            tl.store(output + work * K * 2 + lanes, pair, lanes < 2 * K)
        else:
            owners: tl.constexpr = OWNER_WORLD if OWNER_WORLD else WORLD
            result = _finalize_candidates(best_ids, best_scores, col, K, BLOCK, owners, RANK, INTERLEAVE)
            tl.store(output + row * K + col, result, col < K)


@triton.jit(do_not_specialize=["rows"])
def _prepare_local_sort_inputs(
    indices_ptr,
    scores_ptr,
    keys_ptr,
    values_ptr,
    rows,
    INDEX_ROW: tl.constexpr,
    INDEX_COL: tl.constexpr,
    SCORE_ROW: tl.constexpr,
    SCORE_COL: tl.constexpr,
    K: tl.constexpr,
    visible_lengths_ptr,
):
    col = tl.arange(0, K)
    for row in range(tl.program_id(0), rows, tl.num_programs(0)):
        mask = _candidate_row_valid(visible_lengths_ptr, row, rows)
        local = tl.load(indices_ptr + row * INDEX_ROW + col * INDEX_COL, mask, -1)
        score = tl.load(scores_ptr + row * SCORE_ROW + col * SCORE_COL, mask, -float("inf"))
        valid = (local >= 0) & (tl.abs(score) < float("inf"))
        # Only the non-identity local-ID contract reaches this path (<2**20).
        tl.store(keys_ptr + row * K + col, tl.where(valid, local.to(tl.float32), float("inf")))
        tl.store(values_ptr + row * K + col, tl.where(valid, score, -float("inf")))


def _sort_local_candidates(indices, scores, visible_lengths):
    keys = torch.empty(indices.shape, dtype=torch.float32, device=indices.device)
    values = torch.empty_like(keys)
    rows, _, topk = indices.shape
    _prepare_local_sort_inputs[(min(rows, get_vectorcore_num()),)](
        indices,
        scores,
        keys,
        values,
        rows,
        indices.stride(0),
        indices.stride(-1),
        scores.stride(0),
        scores.stride(-1),
        topk,
        visible_lengths,
    )
    sorted_keys, id_order = torch.sort(keys, dim=-1, stable=True)
    values = torch.gather(values, -1, id_order)
    ordered_scores, score_order = torch.sort(values, dim=-1, descending=True, stable=True)
    return torch.gather(sorted_keys, -1, score_order), ordered_scores


def pack_local_candidates(
    indices,
    scores,
    world_size: int,
    rank: int,
    interleave: int,
    *,
    sort_candidates=False,
    fuse_sort=True,
    visible_lengths=None,
):
    """Pack local candidates as global INT32 IDs and FP32 score-bit pairs.

    Scores must be BF16 or FP32; indices and scores have shape [rows, 1, topk].
    The current supported input contract requires valid local token IDs in
    [0, 2**20); identity geometry (world=1, rank=0, interleave=1) accepts all
    nonnegative INT32 IDs. Negative IDs remain invalid-candidate sentinels. The bound
    applies to token IDs before global mapping, not candidate-array positions.
    Callers must ensure this bound; it is not validated by the wrapper.
    Sorting preserves score-descending/ID-ascending order. Full FP32 tiles
    with low occupancy/merge work or ``fuse_sort=False`` retain native
    preparation; other widths fuse sorting with packing. Large inputs merge
    bounded sorted runs.
    ``visible_lengths`` defaults to None. If supplied, it is a contiguous
    INT32 tensor of shape [rows] or [rows, 1] on the candidate device.
    Zero denotes padding or an empty local prefix. Pack masks those rows
    before reading either candidate buffer. Positive lengths leave candidate
    filtering to the ID and score checks. Candidate inputs are read-only.
    """
    rows, _, topk = indices.shape
    if visible_lengths is not None and (
        visible_lengths.shape not in ((rows,), (rows, 1))
        or visible_lengths.dtype != torch.int32
        or visible_lengths.device != indices.device
        or not visible_lengths.is_contiguous()
    ):
        raise ValueError("visible_lengths must be contiguous INT32 with shape [rows] or [rows, 1] on the same device")
    if scores.dtype not in (torch.bfloat16, torch.float32):
        raise TypeError(f"scores must have dtype torch.bfloat16 or torch.float32, got {scores.dtype}")
    score_bits = 16 if scores.dtype == torch.bfloat16 else 32
    packed = torch.empty((rows, topk, 2), dtype=torch.int32, device=indices.device)
    if rows and topk:
        if sort_candidates and scores.dtype == torch.float32 and topk == SORT_TILE_SIZE:
            init_device_properties_triton()
            levels = SORT_TILE_SIZE.bit_length() - 1
            # Keep the established native preparation when a full FP32 tile
            # lacks the row occupancy/merge work to amortize its radix passes.
            # Identity packing accepts 31-bit IDs and retains exact radix keys.
            identity = world_size == 1 and rank == 0 and interleave == 1
            if not identity and (
                not fuse_sort
                or rows * 100 < get_vectorcore_num() * MIN_FUSED_SORT_ROW_PERCENT
                or (world_size - 1) * levels < levels * (levels + 1) // 2
            ):
                indices, scores = _sort_local_candidates(indices, scores, visible_lengths)
                visible_lengths = None
                sort_candidates = False
        if sort_candidates and topk > 1:
            init_device_properties_triton()
            cores = get_vectorcore_num()
            block = min(SORT_TILE_SIZE, triton.next_power_of_2(topk))
            log_block = block.bit_length() - 1
            _pack_sorted_candidates[(min(rows, cores), triton.cdiv(topk, block))](
                indices,
                scores,
                packed,
                rows,
                indices.stride(0),
                indices.stride(-1),
                scores.stride(0),
                scores.stride(-1),
                world_size,
                rank,
                interleave,
                topk,
                log_block,
                SCORE_BITS=score_bits,
                visible_lengths_ptr=visible_lengths,
                multibuffer=False,
            )
            return _merge_local_runs(packed, block)
        block = PACK_COL_BLOCK
        rows_per_program = PACK_ROWS_PER_PROGRAM
        _pack_candidates[(triton.cdiv(rows, rows_per_program), triton.cdiv(topk, block))](
            indices,
            scores,
            packed,
            rows,
            indices.stride(0),
            scores.stride(0),
            indices.stride(-1),
            scores.stride(-1),
            topk,
            world_size,
            rank,
            interleave,
            block,
            rows_per_program,
            visible_lengths,
        )
    return packed


def merge_packed_candidates(
    packed,
    rows: int,
    world_size: int,
    topk: int,
    *,
    local_rank: int | None = None,
    interleave: int = 1,
    out=None,
    presorted=False,
    owner_sharded=False,
):
    """Fuse exact Top-K and owner compaction.

    ``owner_sharded`` additionally promises that rank r contains only owner r
    IDs, as guaranteed by pack_local_candidates. Presorted alone is weaker.
    """
    local_k = packed.shape[1]
    output = torch.empty((rows, 1, topk), dtype=torch.int32, device=packed.device) if out is None else out
    if rows == 0 or topk == 0:
        return output
    if local_k == 0:
        return output.fill_(-1)
    # A full output tile retains the original single-launch selection even
    # with wider local inputs; splitting it regresses eager dispatch latency.
    if topk != SORT_TILE_SIZE and not use_sorted_candidate_pack(local_k, topk, return_local=local_rank is not None):
        return _merge_candidates_native(packed, output, rows, world_size, topk, local_rank, interleave)
    init_device_properties_triton()
    cores = get_vectorcore_num()
    programs = min(rows, cores)
    block = min(SORT_TILE_SIZE, triton.next_power_of_2(topk))
    if presorted and owner_sharded and local_rank is not None and 0 <= local_rank < world_size:
        tile = min(block, triton.next_power_of_2(max(1, 2 * block // world_size)))
        _merge_owner_prefix[(programs,)](
            packed,
            output,
            rows,
            world_size,
            local_rank,
            interleave,
            topk,
            local_k,
            block.bit_length() - 1,
            tile,
            triton.next_power_of_2(world_size),
            (min(topk, local_k) - 1).bit_length() + 4,
            multibuffer=False,
        )
        return output
    owners = world_size
    # These are host integers. Triton's constexpr wrappers add measurable
    # Python dispatch overhead to small eager batches.
    groups = (world_size + MERGE_RANKS_PER_GROUP - 1) // MERGE_RANKS_PER_GROUP
    row_waves = (rows + programs - 1) // programs
    group_waves = (rows * groups + cores - 1) // cores
    serial_work = row_waves * (world_size - 1)
    grouped_work = group_waves * (MERGE_RANKS_PER_GROUP - 1) + row_waves * (groups - 1)
    # Extra scratch traffic and a second launch need enough saved merge
    # waves to pay off. The Q1..512 sweep supports this 10% margin; large
    # batches with already balanced row ownership keep the single pass.
    if presorted and groups > 1 and grouped_work * 100 <= serial_work * (100 - MIN_GROUPED_MERGE_SAVING_PERCENT):
        partial = torch.empty((groups * rows, topk, 2), dtype=torch.int32, device=packed.device)
        _merge_candidates[(min(rows * groups, cores),)](
            packed,
            partial,
            rows,
            local_k,
            topk,
            world_size,
            -1,
            interleave,
            block.bit_length() - 1,
            True,
            GROUP_SIZE=MERGE_RANKS_PER_GROUP,
            multibuffer=False,
            enable_auto_vectorize_v2=False if block < SORT_TILE_SIZE else None,
        )
        packed, world_size, local_k = partial, groups, topk
    _merge_candidates[(programs,)](
        packed,
        output,
        rows,
        local_k,
        topk,
        world_size,
        -1 if local_rank is None else local_rank,
        interleave,
        block.bit_length() - 1,
        presorted,
        OWNER_WORLD=owners,
        multibuffer=False,
        # V2 vectorization corrupts loop-carried compare/exchange values for
        # sub-2048 tiles. Preserve the default lowering for full-size tiles.
        enable_auto_vectorize_v2=False if block < SORT_TILE_SIZE else None,
    )
    return output


@triton.jit(do_not_specialize=["REQUESTS", "ROWS"])
def _local_lengths_small_batch(
    seq_lens,
    query_ends,
    key_lengths,
    visible_lengths,
    REQUESTS,
    ROWS,
    WORLD: tl.constexpr,
    RANK: tl.constexpr,
    INTERLEAVE: tl.constexpr,
    BLOCK_REQUESTS: tl.constexpr,
    BLOCK_ROWS: tl.constexpr,
):
    request = tl.arange(0, BLOCK_REQUESTS)
    row = tl.program_id(0) * BLOCK_ROWS + tl.arange(0, BLOCK_ROWS)
    seq = tl.load(seq_lens + request, request < REQUESTS, 0).to(tl.int32)
    end = tl.load(query_ends + request, request < REQUESTS, 0).to(tl.int32)
    start = tl.load(query_ends + request - 1, (request > 0) & (request < REQUESTS), 0).to(tl.int32)
    if tl.program_id(0) == 0:
        local = seq // (WORLD * INTERLEAVE) * INTERLEAVE
        local += tl.minimum(tl.maximum(seq % (WORLD * INTERLEAVE) - RANK * INTERLEAVE, 0), INTERLEAVE)
        tl.store(key_lengths + request, local, request < REQUESTS)
    # All request bounds fit in UB for the common decode batches. A bounded
    # row/request mask avoids dependent random GM loads during binary search.
    own = (row[:, None] >= start[None, :]) & (row[:, None] < end[None, :])
    own &= request[None, :] < REQUESTS
    visible = tl.maximum(seq[None, :] - end[None, :] + row[:, None] + 1, 0)
    visible = tl.sum(tl.where(own, visible, 0), 1)
    local = visible // (WORLD * INTERLEAVE) * INTERLEAVE
    local += tl.minimum(tl.maximum(visible % (WORLD * INTERLEAVE) - RANK * INTERLEAVE, 0), INTERLEAVE)
    tl.store(visible_lengths + row, local, row < ROWS)


@triton.jit(do_not_specialize=["REQUESTS", "ROWS"])
def _local_lengths(
    seq_lens,
    query_ends,
    key_lengths,
    visible_lengths,
    REQUESTS,
    ROWS,
    WORLD: tl.constexpr,
    RANK: tl.constexpr,
    INTERLEAVE: tl.constexpr,
    BLOCK: tl.constexpr,
    STEPS: tl.constexpr,
):
    offsets = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    length = tl.load(seq_lens + offsets, offsets < REQUESTS, 0)
    local = length // (WORLD * INTERLEAVE) * INTERLEAVE
    local += tl.minimum(tl.maximum(length % (WORLD * INTERLEAVE) - RANK * INTERLEAVE, 0), INTERLEAVE)
    tl.store(key_lengths + offsets, local, offsets < REQUESTS)
    # Upper_bound on device query ends also handles empty requests. Values
    # change on graph replay without rebuilding or copying a CPU row map.
    lower = tl.full((BLOCK,), 0, tl.int32)
    upper = tl.full((BLOCK,), 0, tl.int32) + REQUESTS
    for _ in range(STEPS):
        mid = (lower + upper) // 2
        end = tl.load(query_ends + mid, mid < REQUESTS, 2147483647)
        right = (mid < REQUESTS) & (end <= offsets)
        lower = tl.where(right, mid + 1, lower)
        upper = tl.where(right, upper, mid)
    request = tl.minimum(lower, REQUESTS - 1)
    seq = tl.load(seq_lens + request)
    end = tl.load(query_ends + request)
    total = tl.load(query_ends + REQUESTS - 1)
    visible = tl.maximum(seq - end + offsets + 1, 0)
    visible = tl.where(offsets < total, visible, 0)
    local = visible // (WORLD * INTERLEAVE) * INTERLEAVE
    local += tl.minimum(tl.maximum(visible % (WORLD * INTERLEAVE) - RANK * INTERLEAVE, 0), INTERLEAVE)
    tl.store(visible_lengths + offsets, local, offsets < ROWS)


@triton.jit(do_not_specialize=["ROWS"])
def _zero_visible_lengths(visible_lengths, ROWS, BLOCK: tl.constexpr):
    row = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    tl.store(visible_lengths + row, 0, row < ROWS)


def build_local_lengths(
    seq_lens, query_ends, key_lengths, visible_lengths, world_size: int, rank: int, interleave: int
):
    """Write stable metadata buffers used by native causal local QLI."""
    requests, rows = seq_lens.numel(), visible_lengths.numel()
    if requests == 0:
        if rows:
            _zero_visible_lengths[(triton.cdiv(rows, 256),)](visible_lengths, rows, 256)
        return
    if requests <= 32 and rows:
        _local_lengths_small_batch[(triton.cdiv(rows, 32),)](
            seq_lens,
            query_ends,
            key_lengths,
            visible_lengths,
            requests,
            rows,
            world_size,
            rank,
            interleave,
            triton.next_power_of_2(requests),
            32,
        )
        return
    _local_lengths[(triton.cdiv(max(requests, rows), 128),)](
        seq_lens,
        query_ends,
        key_lengths,
        visible_lengths,
        requests,
        rows,
        world_size,
        rank,
        interleave,
        128,
        requests.bit_length(),
    )


@triton.jit(do_not_specialize=["REQUESTS"])
def _local_key_lengths(
    seq_lens,
    key_lengths,
    REQUESTS,
    WORLD: tl.constexpr,
    RANK: tl.constexpr,
    INTERLEAVE: tl.constexpr,
    BLOCK: tl.constexpr,
):
    request = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    seq = tl.load(seq_lens + request, request < REQUESTS, 0).to(tl.int32)
    cycle = WORLD * INTERLEAVE
    local = seq // cycle * INTERLEAVE
    local += tl.minimum(tl.maximum(seq % cycle - RANK * INTERLEAVE, 0), INTERLEAVE)
    tl.store(key_lengths + request, local, request < REQUESTS)


def build_local_key_lengths(seq_lens, key_lengths, world_size: int, rank: int, interleave: int) -> None:
    """Build local cache lengths when QLI computes causal rows internally."""
    requests = seq_lens.numel()
    if requests:
        _local_key_lengths[(triton.cdiv(requests, 128),)](
            seq_lens, key_lengths, requests, world_size, rank, interleave, 128
        )
