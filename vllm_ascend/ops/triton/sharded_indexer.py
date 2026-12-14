# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Candidate transport and causal metadata for a token-sharded indexer."""

import torch
from vllm.triton_utils import tl, triton

from vllm_ascend.device.hardware_profile import HardwareCapability, get_current_hardware_profile
from vllm_ascend.ops.triton.sparse_index_remap import _sort
from vllm_ascend.ops.triton.triton_utils import get_vectorcore_num, init_device_properties_triton

# Bound the paired-sort live set to the Kimi Top-K shape.
MAX_FUSED_TOPK = 2048
# The native M3 local TopK has 16 entries. Other small shapes keep their route.
BLOCK_FUSED_TOPK = tl.constexpr(16)
PACK_ROWS_PER_PROGRAM = 8
PACK_COL_BLOCK = 256
MERGE_RANKS_PER_GROUP = 4
MIN_GROUPED_MERGE_SAVING_PERCENT = 10
MIN_FUSED_SORT_ROW_PERCENT = 75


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
def _unpack_candidates(
    packed, id_keys, scores, ROWS: tl.constexpr, K: tl.constexpr, WORLD: tl.constexpr, BLOCK: tl.constexpr
):
    row = tl.program_id(0)
    tiles = tl.cdiv(K, BLOCK)
    rank = tl.program_id(1) // tiles
    tile = tl.program_id(1) - rank * tiles
    col = tile * BLOCK + tl.arange(0, BLOCK)
    lanes = tile * (2 * BLOCK) + tl.arange(0, 2 * BLOCK)
    source = (rank * ROWS + row) * (2 * K) + lanes
    pair = tl.load(packed + source, lanes < K * 2, 0)
    idx, bits = tl.split(tl.reshape(pair, (BLOCK, 2)))
    score = bits.to(tl.float32, bitcast=True)
    # Model length is guarded at 2**24 by AscendSFAIndexer. Every valid ID
    # is therefore exact in the FP32 sort key; invalid entries sort last.
    key = tl.where(idx.to(tl.float32) >= 0, idx.to(tl.float32), float("inf"))
    tl.store(id_keys + row * WORLD * K + rank * K + col, key, col < K)
    tl.store(scores + row * WORLD * K + rank * K + col, score, col < K)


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
def _select_candidates(
    selected_keys,
    sorted_scores,
    output,
    N: tl.constexpr,
    K: tl.constexpr,
    BLOCK: tl.constexpr,
    WORLD: tl.constexpr = 1,
    RANK: tl.constexpr = -1,
    INTERLEAVE: tl.constexpr = 1,
):
    row = tl.program_id(0)
    col = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    score = tl.load(sorted_scores + row * N + col, col < K, -float("inf"))
    idx = tl.load(selected_keys + row * K + col, col < K, 0)
    result = _finalize_candidates(idx, score, col, K, BLOCK, WORLD, RANK, INTERLEAVE)
    tl.store(output + row * K + col, result, col < K)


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
    LOG_BLOCK: tl.constexpr,
    SCORE_BITS: tl.constexpr,
    visible_lengths_ptr,
):
    """Sort by descending score/ascending ID and pack global ID/score bits."""
    FP32_SIGNIFICAND_BITS: tl.constexpr = 24
    FP32_STORAGE_BITS: tl.constexpr = 32
    FP32_MAGNITUDE_MASK: tl.constexpr = 0x7FFFFFFF
    FP32_SIGN_MASK: tl.constexpr = -0x80000000
    BLOCK: tl.constexpr = 1 << LOG_BLOCK
    DIGIT_BITS: tl.constexpr = FP32_SIGNIFICAND_BITS - LOG_BLOCK
    # Caller guarantees valid local token IDs fit in 20 bits.
    ID_BITS: tl.constexpr = 20
    candidate_offsets = tl.arange(0, BLOCK)
    packed_offsets = tl.arange(0, 2 * BLOCK)
    # Flat, loop-carried rows avoid the larger live set of a row/column tile.
    for row_idx in range(tl.program_id(0), num_rows, tl.num_programs(0)):
        active = _candidate_row_valid(visible_lengths_ptr, row_idx, num_rows)
        local_ids = tl.load(
            indices_ptr + row_idx * INDEX_ROW_STRIDE + candidate_offsets * INDEX_COL_STRIDE,
            active,
            -1,
        )
        candidate_scores = tl.load(
            scores_ptr + row_idx * SCORE_ROW_STRIDE + candidate_offsets * SCORE_COL_STRIDE,
            active,
            -float("inf"),
        ).to(tl.float32)
        valid = (local_ids.to(tl.float32) >= 0) & (tl.abs(candidate_scores) < float("inf"))
        # This rank's local-to-global map is strictly increasing. Sorting
        # local keys preserves global-ID ties without rounding mapped IDs.
        local_id_keys = tl.where(valid, local_ids.to(tl.float32), 0.0)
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
            local_id_keys = tl.gather(local_id_keys, permutation, 0)
        sorted_local_ids = tl.where(tl.abs(candidate_scores) < float("inf"), local_id_keys, 0).to(tl.int32)
        global_ids = sorted_local_ids + (sorted_local_ids // INTERLEAVE * (WORLD_SIZE - 1) + RANK) * INTERLEAVE
        output_ids = tl.where(tl.abs(candidate_scores) < float("inf"), global_ids, -1)
        packed_pairs = tl.reshape(tl.join(output_ids, candidate_scores.to(tl.int32, bitcast=True)), (2 * BLOCK,))
        tl.store(packed_ptr + row_idx * BLOCK * 2 + packed_offsets, packed_pairs)


@triton.jit(do_not_specialize=["ROWS"])
def _merge_owner_prefix(
    packed,
    output,
    ROWS,
    WORLD: tl.constexpr,
    OWNER: tl.constexpr,
    INTERLEAVE: tl.constexpr,
    LOG_BLOCK: tl.constexpr,
    TILE: tl.constexpr,
    BLOCK_RANKS: tl.constexpr,
    USE_ENDPOINTS: tl.constexpr,
):
    """Select an owner's exact sorted prefix without sorting other owners."""
    K: tl.constexpr = 1 << LOG_BLOCK
    col = tl.arange(0, K)
    lanes = tl.arange(0, 2 * TILE)
    ranks = tl.arange(0, BLOCK_RANKS)
    for row in range(tl.program_id(0), ROWS, tl.num_programs(0)):
        own = packed + (OWNER * ROWS + row) * K * 2
        own_pair = tl.load(own + tl.arange(0, 2 * K))
        own_ids, own_bits = tl.split(tl.reshape(own_pair, (K, 2)))
        own_scores = own_bits.to(tl.float32, bitcast=True)
        own_valid = (own_ids.to(tl.float32) >= 0) & (tl.abs(own_scores) < float("inf"))
        upper = tl.sum(own_valid.to(tl.float32), 0).to(tl.int32)
        tail_id = tl.load(own + (upper - 1) * 2, upper > 0, -1).to(tl.float32)
        tail_score = tl.load(own + (upper - 1) * 2 + 1, upper > 0, 0).to(tl.float32, bitcast=True)
        head_score = tl.load(own + 1, upper > 0, 0).to(tl.float32, bitcast=True)
        equal_scores = (upper > 0) & (head_score == tail_score)
        head_mask = (ranks.to(tl.float32) < WORLD) & (ranks != OWNER) & (upper > 0)
        # A3's strided masked loads can still fault on padded peer addresses.
        # Bound the addresses as well as the mask for non-power-of-two worlds.
        peer_rank = tl.minimum(ranks, WORLD - 1)
        peer_id = tl.load(packed + (peer_rank * ROWS + row) * K * 2, head_mask, -1).to(tl.float32)
        peer_score = tl.load(packed + (peer_rank * ROWS + row) * K * 2 + 1, head_mask, 0).to(tl.float32, bitcast=True)
        peer_valid = (peer_id >= 0) & (tl.abs(peer_score) < float("inf"))
        if WORLD <= 24 and not USE_ENDPOINTS:
            # A sorted peer with an invalid head has no valid candidates.
            # Bits 0 through 23 sum to at most 2**24 - 1, so FP32 is exact.
            # Bit 24 plus bit 0 would round, so larger groups scan all peers.
            peer_bits = tl.where(peer_valid, 1 << ranks, 0)
            active_peers = tl.sum(peer_bits.to(tl.float32), 0).to(tl.int32)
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
        if USE_ENDPOINTS:
            # Each tile of a sorted peer has exactly one ordered upper endpoint.
            end_col = (tl.arange(0, K // TILE) + 1) * TILE - 1
            peer_base = (peer_rank * ROWS + row) * (2 * K)
            endpoints = packed + peer_base[:, None] + end_col[None, :] * 2
            end_ids = tl.load(endpoints).to(tl.float32)
            end_scores = tl.load(endpoints + 1).to(tl.float32, bitcast=True)
            end_valid = (end_ids >= 0) & (tl.abs(end_scores) < float("inf"))
        iteration = tl.full((), 0, tl.int32)
        while (lower < upper) & (iteration < LOG_BLOCK + 4):
            pivot_id = tl.load(own + pivot * 2).to(tl.float32)
            pivot_score = tl.load(own + pivot * 2 + 1).to(tl.float32, bitcast=True)
            pivot_valid = (pivot_id >= 0) & (tl.abs(pivot_score) < float("inf"))
            if USE_ENDPOINTS:
                # A full tile is better iff its last candidate precedes the pivot.
                ahead = end_valid & ((end_scores > pivot_score) | ((end_scores == pivot_score) & (end_ids < pivot_id)))
                n_full = tl.sum(ahead.to(tl.float32), 1).to(tl.int32)
                offset = n_full * TILE
                # A completely better peer needs no residual tile. Clamp the
                # address even for the lanes masked out in the final reduction.
                ptrs = packed + (peer_base + 2 * tl.minimum(offset, K - TILE))[:, None] + lanes[None, :]
                pair = tl.load(ptrs)
                raw_ids, bits = tl.split(tl.reshape(pair, (BLOCK_RANKS, TILE, 2)))
                ids = raw_ids.to(tl.float32)
                scores = bits.to(tl.float32, bitcast=True)
                valid = (ids >= 0) & (tl.abs(scores) < float("inf"))
                better = valid & ((scores > pivot_score) | ((scores == pivot_score) & (ids < pivot_id)))
                residual = tl.sum(better.to(tl.float32), 1)
                per_peer = offset.to(tl.float32) + tl.where(offset < K, residual, 0.0)
                # Padded lanes read the last real peer but must not count it again.
                count = pivot.to(tl.float32) + tl.sum(tl.where(head_mask, per_peer, 0.0), 0)
            else:
                count = pivot.to(tl.float32)
                for rank in range(WORLD):
                    visit_peer = rank != OWNER
                    if WORLD <= 24:
                        visit_peer = (active_peers & (1 << rank)) != 0
                    if visit_peer:
                        start = tl.full((), 0, tl.int32)
                        amount = tl.full((), TILE, tl.float32)
                        # Sorted peers cannot have a better candidate after
                        # the first tile containing any non-better candidate.
                        while (start < K) & (amount == TILE):
                            pair = tl.load(packed + (rank * ROWS + row) * K * 2 + start * 2 + lanes)
                            raw_ids, bits = tl.split(tl.reshape(pair, (TILE, 2)))
                            ids = raw_ids.to(tl.float32)
                            scores = bits.to(tl.float32, bitcast=True)
                            valid = (ids >= 0) & (tl.abs(scores) < float("inf"))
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
        tl.store(output + row * K + col, result)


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
        if K == BLOCK_FUSED_TOPK:
            # Small candidate sets fit in one row: sort all ranks together.
            # Clamp masked peer addresses as well as their load masks.
            owner = tl.minimum(first_rank + col // LOCAL_K, end_rank - 1)
            source = (owner * ROWS + row) * (2 * LOCAL_K) + col % LOCAL_K * 2
            active = col < (end_rank - first_rank) * LOCAL_K
            ids = tl.load(packed + source, active, -1).to(tl.float32)
            bits = tl.load(packed + source + 1, active, 0)
            scores = bits.to(tl.float32, bitcast=True)
            valid = active & (ids >= 0) & (tl.abs(scores) < float("inf"))
            ids = tl.where(valid, ids, float("inf"))
            scores = tl.where(valid, scores, -float("inf"))
            best_scores, best_ids = _sort_candidate_pairs(scores, ids, LOG_BLOCK)
        else:
            for rank in range(first_rank, end_rank):
                for start in range(0, LOCAL_K, BLOCK):
                    lanes = tl.arange(0, 2 * BLOCK)
                    pair = tl.load(
                        packed + (rank * ROWS + row) * (2 * LOCAL_K) + start * 2 + lanes,
                        lanes < (LOCAL_K - start) * 2,
                        0,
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


def select_local_candidates(indices, scores, world_size: int, rank: int, interleave: int, *, out=None):
    """Fuse final score masking, local remap and stable compaction."""
    output = torch.empty_like(indices, dtype=torch.int32) if out is None else out
    if indices.numel() == 0:
        return output
    topk = indices.shape[-1]
    rows = indices.numel() // topk
    _select_candidates[(rows, 1)](
        indices,
        scores,
        output,
        scores.numel() // rows,
        topk,
        triton.next_power_of_2(topk),
        WORLD=world_size,
        RANK=rank,
        INTERLEAVE=interleave,
    )
    return output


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
    BLOCK: tl.constexpr,
    visible_lengths_ptr,
):
    col = tl.arange(0, BLOCK)
    for row in range(tl.program_id(0), rows, tl.num_programs(0)):
        mask = (col < K) & _candidate_row_valid(visible_lengths_ptr, row, rows)
        local = tl.load(indices_ptr + row * INDEX_ROW + col * INDEX_COL, mask, -1)
        score = tl.load(scores_ptr + row * SCORE_ROW + col * SCORE_COL, mask, -float("inf")).to(tl.float32)
        valid = (local >= 0) & (tl.abs(score) < float("inf"))
        tl.store(keys_ptr + row * K + col, tl.where(valid, local.to(tl.float32), float("inf")), col < K)
        tl.store(values_ptr + row * K + col, tl.where(valid, score, -float("inf")), col < K)


def _local_sort_inputs(indices, scores, visible_lengths=None):
    keys = torch.empty(indices.shape, dtype=torch.float32, device=indices.device)
    values = torch.empty_like(keys)
    rows, _, topk = indices.shape
    if rows and topk:
        init_device_properties_triton()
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
            1 << (topk - 1).bit_length(),
            visible_lengths,
        )
    return keys, values


def _sort_local_candidates(indices, scores, visible_lengths=None):
    """Return exact FP32 ID keys and scores in score-desc/ID-asc order."""
    # For one owner the local-to-global mapping is strictly increasing.
    # The backend's 2**24 length bound makes these FP32 ID keys exact.
    keys, values = _local_sort_inputs(indices, scores, visible_lengths)
    sorted_keys, id_order = torch.sort(keys, dim=-1, stable=True)
    values = torch.gather(values, -1, id_order)
    ordered_scores, score_order = torch.sort(values, dim=-1, descending=True, stable=True)
    # Reuse sort values instead of gathering INT64 permutations. Pack restores
    # INT32 IDs and masks the +inf keys belonging to invalid scores.
    return torch.gather(sorted_keys, -1, score_order), ordered_scores


@triton.jit(do_not_specialize=["rows"])
def _pack_bf16_local14(
    indices,
    scores,
    packed,
    visible_lengths,
    rows,
    K: tl.constexpr,
    WORLD: tl.constexpr,
    RANK: tl.constexpr,
    INTERLEAVE: tl.constexpr,
):
    """Exact BF16 descending, then 14-bit local ID ascending for a DCP owner."""
    row = tl.program_id(0)
    col = row * K + tl.arange(0, K)
    active = _candidate_row_valid(visible_lengths, row, rows)
    local = tl.load(indices + col, active, -1)
    score = tl.load(scores + col, active, 0.0)
    bits = score.to(tl.int16, bitcast=True).to(tl.int32)
    mag = bits & 0x7FFF
    sign = bits < 0
    valid = (local >= 0) & (mag < 0x7F80)

    # Map finite scores to [-32639,32639] in descending order. Give
    # +/-0 two adjacent buckets, interleaving by ID before the sign bit.
    order = tl.where(sign, mag, -mag)
    # An even bias leaves the low 15 bits free at zero. The smallest
    # finite key is (bias - 32639) << 14, above the FP32 subnormal range.
    bias: tl.constexpr = (1 << 15) + (1 << 9)
    high = order + bias + (order > 0).to(tl.int32)
    low = tl.where(mag == 0, local * 2 + sign.to(tl.int32), local)
    # The bias makes all keys positive normal FP32 bit patterns, including
    # the invalid sentinel. Sorting the keys directly avoids a gather.
    key = tl.where(valid, (high << 14) | low, 0x60000000)
    keys = _sort(key.to(tl.float32, bitcast=True), descending=False).to(tl.int32, bitcast=True)

    bucket = (keys >> 14) - bias
    payload = keys & 0x3FFF
    zero = (bucket == 0) | (bucket == 1)
    local_id = tl.where(zero, (keys & 0x7FFF) >> 1, payload)
    negative = (bucket > 1) | (zero & ((payload & 1) != 0))
    abs_bits = tl.where(bucket > 0, bucket - 1, -bucket)
    out_bits = (abs_bits | (negative.to(tl.int32) << 15)) << 16
    gid = local_id + ((local_id // INTERLEAVE) * (WORLD - 1) + RANK) * INTERLEAVE
    keep = keys != 0x60000000
    # -0x00800000 is the signed INT32 bit pattern for FP32 -inf.
    pairs = tl.join(tl.where(keep, gid, -1), tl.where(keep, out_bits, -0x00800000))
    tl.store(packed + row * (2 * K) + tl.arange(0, 2 * K), tl.reshape(pairs, (2 * K,)))


def _owner_scan_tile(world_size: int, topk: int) -> int:
    return min(topk, triton.next_power_of_2(max(1, 2 * topk // world_size)))


def _use_parallel_candidates(world_size: int, topk: int) -> bool:
    # Keep a single merge group or a partially filled rank vector on the
    # regular path. Preload at most one serial scan tile of endpoints per row.
    if world_size <= MERGE_RANKS_PER_GROUP or world_size & (world_size - 1):
        return False
    return world_size * world_size <= _owner_scan_tile(world_size, topk)


def pack_local_candidates(
    indices,
    scores,
    world_size: int,
    rank: int,
    interleave: int,
    *,
    sort_candidates=False,
    fuse_sort=False,
    max_local_tokens: int | None = None,
    visible_lengths=None,
):
    """Pack local candidates as global INT32 IDs and FP32 score-bit pairs.

    Scores must be BF16 or FP32; indices and scores have shape [rows, 1, topk].
    The current supported input contract requires valid local token IDs in
    [0, 2**20); negative IDs remain invalid-candidate sentinels. This bound
    applies to token IDs before global mapping, not candidate-array positions.
    Callers must ensure this bound; it is not validated by the wrapper.
    Sorting orders scores descending, then IDs ascending. ``fuse_sort`` permits
    fused sorting. For native QLI with unique valid IDs, callers may provide
    max_local_tokens as a tighter exclusive upper bound on every local ID.
    None keeps the general sorting path.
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
    if rows:
        if sort_candidates and fuse_sort and topk == MAX_FUSED_TOPK:
            # Small decode batches cannot amortize the general radix sort.
            # Use only host metadata to prove that every local ID fits.
            if (
                rows <= 8
                and max_local_tokens is not None
                and 0 < max_local_tokens <= 1 << 14
                and scores.dtype == torch.bfloat16
                and indices.dtype == torch.int32
                and indices.shape == scores.shape == (rows, 1, topk)
                and indices.is_contiguous()
                and scores.is_contiguous()
                and _use_parallel_candidates(world_size, topk)
            ):
                _pack_bf16_local14[(rows,)](
                    indices,
                    scores,
                    packed,
                    visible_lengths,
                    rows,
                    topk,
                    world_size,
                    rank,
                    interleave,
                    multibuffer=False,
                )
                return packed
            init_device_properties_triton()
            cores = get_vectorcore_num()
            log_block = MAX_FUSED_TOPK.bit_length() - 1
            local_sort_levels = log_block * (log_block + 1) // 2
            serial_merge_levels = (world_size - 1) * log_block
            # The A3/A5 sweep finds that fused sorting needs both row
            # occupancy and enough downstream merge work to pay off.
            # Remaining small workloads use native preparation and the
            # exact owner-prefix merge. No device-model whitelist is needed.
            if rows * 100 >= cores * MIN_FUSED_SORT_ROW_PERCENT and serial_merge_levels >= local_sort_levels:
                _pack_sorted_candidates[(min(rows, cores),)](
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
                    log_block,
                    SCORE_BITS=score_bits,
                    visible_lengths_ptr=visible_lengths,
                    multibuffer=False,
                )
                return packed
        if sort_candidates:
            indices, scores = _sort_local_candidates(indices, scores, visible_lengths)
            visible_lengths = None  # Sort inputs already contain sentinels.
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
    if rows == 0:
        return output
    small_topk = topk == local_k == BLOCK_FUSED_TOPK and world_size * local_k <= MAX_FUSED_TOPK
    if topk == MAX_FUSED_TOPK or small_topk:
        init_device_properties_triton()
        cores = get_vectorcore_num()
        programs = min(rows, cores)
        block = triton.next_power_of_2(world_size * local_k) if small_topk else MAX_FUSED_TOPK
        if (
            presorted
            and not small_topk
            and owner_sharded
            and local_rank is not None
            and 0 <= local_rank < world_size
            and local_k == topk
        ):
            block_ranks = triton.next_power_of_2(world_size)
            use_endpoints = _use_parallel_candidates(world_size, block) and get_current_hardware_profile().supports(
                HardwareCapability.NATIVE_INT8_SPARSE
            )
            if use_endpoints:
                tile = block // block_ranks
            else:
                tile = _owner_scan_tile(world_size, block)
            _merge_owner_prefix[(programs,)](
                packed,
                output,
                rows,
                world_size,
                local_rank,
                interleave,
                block.bit_length() - 1,
                tile,
                block_ranks,
                use_endpoints,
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
    count = world_size * local_k
    keys = torch.empty((rows, count), dtype=torch.float32, device=packed.device)
    values = torch.empty_like(keys)
    block = min(2048, triton.next_power_of_2(local_k))
    _unpack_candidates[(rows, world_size * triton.cdiv(local_k, block))](
        packed, keys, values, rows, local_k, world_size, block
    )
    sorted_keys, id_order = torch.sort(keys, dim=-1, stable=True)
    sorted_scores = torch.gather(values, -1, id_order)
    ordered_scores, score_order = torch.sort(sorted_scores, dim=-1, descending=True, stable=True)
    # Reuse both sorts' values instead of following two dependent random GM
    # indices in Triton. The native gather vectorizes the remaining lookup;
    # the final kernel only reads contiguous IDs and comparator scores.
    selected_keys = torch.gather(sorted_keys, -1, score_order[:, :topk])
    if local_rank is not None:
        select_local_candidates(
            selected_keys, ordered_scores, world_size, local_rank, interleave, out=output.view(rows, topk)
        )
        return output
    _select_candidates[(rows, triton.cdiv(topk, 256))](
        selected_keys,
        ordered_scores,
        output,
        count,
        topk,
        256,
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
