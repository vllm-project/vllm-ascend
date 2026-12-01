# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Candidate transport and causal metadata for a token-sharded indexer."""

import torch
from vllm.triton_utils import tl, triton

from vllm_ascend.ops.triton.sparse_index_remap import _sort
from vllm_ascend.ops.triton.triton_utils import get_vectorcore_num, init_device_properties_triton

# Bound the on-chip sort tile, independently of the requested output width.
SORT_TILE_SIZE = 2048
PACK_ROWS_PER_PROGRAM = 8
PACK_COL_BLOCK = 256
MERGE_RANKS_PER_GROUP = 4
MIN_GROUPED_MERGE_SAVING_PERCENT = 10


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
    PACKED: tl.constexpr = False,
):
    """Sort by descending score/ascending ID and pack global ID/score bits."""
    FP32_SIGNIFICAND_BITS: tl.constexpr = 24
    FP32_STORAGE_BITS: tl.constexpr = 32
    FP32_MAGNITUDE_MASK: tl.constexpr = 0x7FFFFFFF
    FP32_SIGN_MASK: tl.constexpr = -0x80000000
    BLOCK: tl.constexpr = 1 << LOG_BLOCK
    DIGIT_BITS: tl.constexpr = FP32_SIGNIFICAND_BITS - LOG_BLOCK
    # Identity mapping also serves global candidates from context chunks.
    IDENTITY: tl.constexpr = WORLD_SIZE == 1 and RANK == 0 and INTERLEAVE == 1
    ID_BITS: tl.constexpr = 31 if IDENTITY else (24 if PACKED else 20)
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
        if PACKED:
            candidate_scores = raw_scores.to(tl.float32, bitcast=True)
        else:
            candidate_scores = raw_scores.to(tl.float32)
        valid = (local_ids.to(tl.float32) >= 0) & (tl.abs(candidate_scores) < float("inf"))
        # This rank's local-to-global map is strictly increasing. Sorting
        # local keys preserves global-ID ties without rounding mapped IDs.
        local_id_keys = tl.where(valid, local_ids, 0).to(tl.int32)
        candidate_scores = tl.where(valid, candidate_scores, -float("inf"))
        # LSD radix order: [descending score key | ascending local ID].
        # Each pass adds the current position to make equal digits stable
        # and recover the permutation; digit + position fits in 24 bits.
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
            stable_digit_key = digit.to(tl.float32) * BLOCK + candidate_offsets.to(tl.float32)
            sorted_digit_keys = _sort(stable_digit_key, descending=False)
            permutation = (sorted_digit_keys - tl.floor(sorted_digit_keys * (1.0 / BLOCK)) * BLOCK).to(tl.int32)
            candidate_scores = tl.gather(candidate_scores, permutation, 0)
            local_id_keys = tl.gather(local_id_keys.to(tl.float32, bitcast=True), permutation, 0).to(
                tl.int32, bitcast=True
            )
        sorted_local_ids = tl.where(tl.abs(candidate_scores) < float("inf"), local_id_keys, 0).to(tl.int32)
        if PACKED:
            global_ids = sorted_local_ids
        else:
            global_ids = sorted_local_ids + (sorted_local_ids // INTERLEAVE * (WORLD_SIZE - 1) + RANK) * INTERLEAVE
        output_ids = tl.where(tl.abs(candidate_scores) < float("inf"), global_ids, -1)
        packed_pairs = tl.reshape(tl.join(output_ids, candidate_scores.to(tl.int32, bitcast=True)), (2 * BLOCK,))
        tl.store(packed_ptr + row_idx * LOCAL_K * 2 + packed_offsets, packed_pairs, packed_offsets < 2 * LOCAL_K)


@triton.jit(do_not_specialize=["ROWS"])
def _merge_sorted_runs(
    source,
    output,
    ROWS,
    WIDTH: tl.constexpr,
    RUN: tl.constexpr,
    RUNS: tl.constexpr,
    OUTPUT_WIDTH: tl.constexpr,
    BLOCK: tl.constexpr,
    RANK_MAJOR: tl.constexpr,
    SEARCH_STEPS: tl.constexpr,
):
    """Stable two-way merge with bounded tiles and disjoint output positions."""
    tiles: tl.constexpr = tl.cdiv(max(RUN, OUTPUT_WIDTH) if RANK_MAJOR else WIDTH, BLOCK)
    work_count = ROWS * (RUNS if RANK_MAJOR else 1) * tiles
    for work in range(tl.program_id(0), work_count, tl.num_programs(0)):
        tile = work % tiles
        row = work // tiles % ROWS
        col = tile * BLOCK + tl.arange(0, BLOCK)
        if RANK_MAJOR:
            run = work // (tiles * ROWS)
            position = col
            own_start = (run * ROWS + row) * WIDTH
            peer = tl.minimum(run ^ 1, RUNS - 1)
            peer_start = (peer * ROWS + row) * WIDTH
            own_length = WIDTH
            peer_length = tl.where((run ^ 1) < RUNS, WIDTH, 0)
            output_start = (run // 2 * ROWS + row) * OUTPUT_WIDTH
        else:
            run = col // RUN
            position = col % RUN
            own_start = row * WIDTH + run * RUN
            peer = tl.minimum(run ^ 1, RUNS - 1)
            peer_start = row * WIDTH + peer * RUN
            own_length = tl.minimum(RUN, WIDTH - run * RUN)
            peer_length = tl.where((run ^ 1) < RUNS, tl.minimum(RUN, WIDTH - peer * RUN), 0)
            output_start = row * WIDTH + run // 2 * (2 * RUN)
        active = position < own_length
        idx = tl.load(source + (own_start + position) * 2, active, -1)
        score = tl.load(source + (own_start + position) * 2 + 1, active, 0).to(tl.float32, bitcast=True)
        key = tl.where(idx >= 0, idx, 2147483647)
        score = tl.where(active, score, -float("inf"))
        lo = tl.full((BLOCK,), 0, tl.int32)
        hi = tl.full((BLOCK,), 0, tl.int32) + peer_length
        for _ in range(SEARCH_STEPS):
            mid = (lo + hi) // 2
            probe = tl.minimum(mid, tl.maximum(peer_length - 1, 0))
            peer_id = tl.load(source + (peer_start + probe) * 2, active & (lo < hi), -1)
            peer_score = tl.load(source + (peer_start + probe) * 2 + 1, active & (lo < hi), 0).to(
                tl.float32, bitcast=True
            )
            peer_key = tl.where(peer_id >= 0, peer_id, 2147483647)
            # Equal pairs from the left run precede pairs from the right run.
            before = (peer_score > score) | (
                (peer_score == score) & ((peer_key < key) | ((peer_key == key) & (run % 2 == 1)))
            )
            lo = tl.where(active & (lo < hi) & before, mid + 1, lo)
            hi = tl.where(active & (lo < hi) & ~before, mid, hi)
        destination = position + lo
        limit = OUTPUT_WIDTH if RANK_MAJOR else 2 * RUN
        write = active & (destination < limit)
        tl.store(output + (output_start + destination) * 2, idx, write)
        tl.store(output + (output_start + destination) * 2 + 1, score.to(tl.int32, bitcast=True), write)
        if RANK_MAJOR:
            # An unpaired last run can be shorter than the next level's width.
            pad = (peer_length == 0) & (col >= WIDTH) & (col < OUTPUT_WIDTH)
            tl.store(output + (output_start + col) * 2, -1, pad)
            invalid_bits = tl.full((), -float("inf"), tl.float32).to(tl.int32, bitcast=True)
            tl.store(output + (output_start + col) * 2 + 1, invalid_bits, pad)


def _merge_local_runs(packed, run_width: int):
    rows, width, _ = packed.shape
    cores = get_vectorcore_num()
    while run_width < width:
        merged = torch.empty_like(packed)
        _merge_sorted_runs[(min(rows * triton.cdiv(width, PACK_COL_BLOCK), cores),)](
            packed,
            merged,
            rows,
            width,
            run_width,
            triton.cdiv(width, run_width),
            width,
            PACK_COL_BLOCK,
            False,
            run_width.bit_length(),
            multibuffer=False,
        )
        packed = merged
        run_width *= 2
    return packed


def _sort_packed_candidates(packed):
    rows, width, _ = packed.shape
    block = min(SORT_TILE_SIZE, triton.next_power_of_2(width))
    sorted_pairs = torch.empty_like(packed)
    _pack_sorted_candidates[(min(rows, get_vectorcore_num()), triton.cdiv(width, block))](
        packed[..., 0],
        packed[..., 1],
        sorted_pairs,
        rows,
        width * 2,
        2,
        width * 2,
        2,
        1,
        0,
        1,
        width,
        block.bit_length() - 1,
        32,
        PACKED=True,
        multibuffer=False,
    )
    return _merge_local_runs(sorted_pairs, block)


@triton.jit(do_not_specialize=["ROWS"])
def _finalize_merged_candidates(
    packed,
    output,
    ROWS,
    WIDTH: tl.constexpr,
    K: tl.constexpr,
    WORLD: tl.constexpr,
    RANK: tl.constexpr,
    INTERLEAVE: tl.constexpr,
    BLOCK: tl.constexpr,
):
    col = tl.arange(0, BLOCK)
    for row in range(tl.program_id(0), ROWS, tl.num_programs(0)):
        written = tl.full((), 0, tl.int32)
        for start in range(0, K, BLOCK):
            position = start + col
            idx = tl.load(packed + (row * WIDTH + position) * 2, position < min(WIDTH, K), -1)
            if RANK < 0:
                tl.store(output + row * K + position, idx, position < K)
            else:
                block = idx // INTERLEAVE
                cycle = block // WORLD
                keep = (position < min(WIDTH, K)) & (idx >= 0) & (block - cycle * WORLD == RANK)
                local = cycle * INTERLEAVE + idx - block * INTERLEAVE
                order = tl.cumsum(keep.to(tl.int32), 0)
                tl.store(output + row * K + written + order - 1, local, keep)
                written += tl.sum(keep.to(tl.int32), 0)
        if RANK >= 0:
            for start in range(0, K, BLOCK):
                position = start + col
                tl.store(output + row * K + position, -1, (position >= written) & (position < K))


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


def pack_local_candidates(
    indices, scores, world_size: int, rank: int, interleave: int, *, sort_candidates=False, visible_lengths=None
):
    """Pack local candidates as global INT32 IDs and FP32 score-bit pairs.

    Scores must be BF16 or FP32; indices and scores have shape [rows, 1, topk].
    The current supported input contract requires valid local token IDs in
    [0, 2**20); identity geometry (world=1, rank=0, interleave=1) accepts all
    nonnegative INT32 IDs. Negative IDs remain invalid-candidate sentinels. The bound
    applies to token IDs before global mapping, not candidate-array positions.
    Callers must ensure this bound; it is not validated by the wrapper.
    Sorting fuses score-descending/ID-ascending ordering with packing. Large
    inputs merge bounded sorted runs before transport.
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
        if sort_candidates:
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
    if topk <= SORT_TILE_SIZE:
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
        )
        return output
    if not presorted:
        packed = _sort_packed_candidates(packed)
    owners = world_size
    while world_size > 1:
        groups = (world_size + 1) // 2
        width = min(topk, local_k * 2)
        # Oversized scatter tiles fail A3 lowering for short sorted runs.
        merge_block = min(PACK_COL_BLOCK, triton.next_power_of_2(local_k))
        partial = torch.empty((groups * rows, width, 2), dtype=torch.int32, device=packed.device)
        _merge_sorted_runs[(min(rows * world_size * triton.cdiv(max(local_k, width), merge_block), cores),)](
            packed,
            partial,
            rows,
            local_k,
            local_k,
            world_size,
            width,
            merge_block,
            True,
            local_k.bit_length(),
            multibuffer=False,
        )
        packed, world_size, local_k = partial, groups, width
    _finalize_merged_candidates[(programs,)](
        packed,
        output,
        rows,
        local_k,
        topk,
        owners,
        -1 if local_rank is None else local_rank,
        interleave,
        PACK_COL_BLOCK,
        multibuffer=False,
    )
    return output


@triton.jit
def dcp_local_length(length, WORLD: tl.constexpr, RANK: tl.constexpr, INTERLEAVE: tl.constexpr):
    cycle = WORLD * INTERLEAVE
    return length // cycle * INTERLEAVE + tl.minimum(tl.maximum(length % cycle - RANK * INTERLEAVE, 0), INTERLEAVE)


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
        local = dcp_local_length(seq, WORLD, RANK, INTERLEAVE)
        tl.store(key_lengths + request, local, request < REQUESTS)
    # All request bounds fit in UB for the common decode batches. A bounded
    # row/request mask avoids dependent random GM loads during binary search.
    own = (row[:, None] >= start[None, :]) & (row[:, None] < end[None, :])
    own &= request[None, :] < REQUESTS
    visible = tl.maximum(seq[None, :] - end[None, :] + row[:, None] + 1, 0)
    visible = tl.sum(tl.where(own, visible, 0), 1)
    local = dcp_local_length(visible, WORLD, RANK, INTERLEAVE)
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
    local = dcp_local_length(length, WORLD, RANK, INTERLEAVE)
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
    local = dcp_local_length(visible, WORLD, RANK, INTERLEAVE)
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
    local = dcp_local_length(seq, WORLD, RANK, INTERLEAVE)
    tl.store(key_lengths + request, local, request < REQUESTS)


def build_local_key_lengths(seq_lens, key_lengths, world_size: int, rank: int, interleave: int) -> None:
    """Build local cache lengths when QLI computes causal rows internally."""
    requests = seq_lens.numel()
    if requests:
        _local_key_lengths[(triton.cdiv(requests, 128),)](
            seq_lens, key_lengths, requests, world_size, rank, interleave, 128
        )
