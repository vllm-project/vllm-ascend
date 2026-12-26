# Adapt from https://github.com/vllm-project/vllm/blob/main/vllm/v1/worker/gpu/sample/penalties.py.
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
#
# Copyright (c) 2025 Huawei Technologies Co., Ltd. All Rights Reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# This file is a part of the vllm-ascend project.
#

import torch
from vllm.triton_utils import tl, triton

import vllm_ascend.envs as envs
from vllm_ascend.ops.triton.triton_utils import (
    get_vectorcore_num,
    init_device_properties_triton,
)

# Empirically verified power-of-2 UB ceiling on Ascend 910B/A3 (192 KB VectorCore UB)
# across Atlas A3 (48 VC) and Ascend 910B4 (40 VC).
_MAX_VOCAB_BLOCK_SIZE = 4096
_MIN_ADAPTIVE_BLOCK_SIZE = 512


def _get_num_workers() -> int:
    try:
        return get_vectorcore_num()
    except AssertionError:
        init_device_properties_triton()
        return get_vectorcore_num()


def _select_vocab_block_size(
    num_tokens: int,
    vocab_size: int,
    num_workers: int,
) -> int:
    """Select power-of-2 vocab tile size maximizing single-wave core occupancy
    within the 192 KB VectorCore UB budget without introducing extra waves."""
    if vocab_size < _MAX_VOCAB_BLOCK_SIZE:
        return max(32, int(triton.next_power_of_2(vocab_size)))

    block_size = _MAX_VOCAB_BLOCK_SIZE
    while block_size > _MIN_ADAPTIVE_BLOCK_SIZE:
        half_bs = block_size // 2
        if num_tokens * triton.cdiv(vocab_size, half_bs) <= num_workers:
            block_size = half_bs
        else:
            break
    return block_size


@triton.jit
def _penalties_kernel_legacy(
    logits_ptr,
    logits_stride,
    expanded_idx_mapping_ptr,
    token_ids_ptr,
    expanded_local_pos_ptr,
    repetition_penalty_ptr,
    frequency_penalty_ptr,
    presence_penalty_ptr,
    prompt_bin_mask_ptr,
    prompt_bin_mask_stride,
    output_bin_counts_ptr,
    output_bin_counts_stride,
    vocab_size,
    NUM_VOCAB_BLOCKS: tl.constexpr,
    VOCAB_GRID_SIZE: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
):
    token_idx = tl.program_id(0)
    req_state_idx = tl.load(expanded_idx_mapping_ptr + token_idx)
    rep_penalty = tl.load(repetition_penalty_ptr + req_state_idx)
    freq_penalty = tl.load(frequency_penalty_ptr + req_state_idx)
    pres_penalty = tl.load(presence_penalty_ptr + req_state_idx)

    use_rep_penalty = rep_penalty != 1.0
    use_freq_penalty = freq_penalty != 0.0
    use_pres_penalty = pres_penalty != 0.0

    # NPU doesn't support chained 'or' operations like 'A or B or C'
    use_penalty = use_rep_penalty or use_freq_penalty
    use_penalty = use_penalty or use_pres_penalty
    if not use_penalty:
        return

    vocab_program_idx = tl.program_id(1)
    for vocab_block_idx in tl.range(
        vocab_program_idx,
        NUM_VOCAB_BLOCKS,
        VOCAB_GRID_SIZE,
    ):
        block = vocab_block_idx * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
        mask = block < vocab_size
        logits = tl.load(logits_ptr + token_idx * logits_stride + block, mask=mask)
        logits = logits.to(tl.float32)

        base_output_counts = tl.load(
            output_bin_counts_ptr + req_state_idx * output_bin_counts_stride + block,
            mask=mask,
            other=0,
        )

        pos = tl.load(expanded_local_pos_ptr + token_idx)
        start_idx = token_idx - pos
        output_bin_counts = base_output_counts
        for prev_pos in tl.range(pos):
            prev_token = tl.load(token_ids_ptr + start_idx + prev_pos + 1)
            token_match = block == prev_token
            output_bin_counts = output_bin_counts + token_match.to(tl.int32)
        output_bin_mask = output_bin_counts != 0

        if use_rep_penalty:
            packed_block = vocab_block_idx * BLOCK_SIZE // 32 + tl.arange(0, BLOCK_SIZE // 32)
            packed_mask = tl.load(
                prompt_bin_mask_ptr + req_state_idx * prompt_bin_mask_stride + packed_block,
                mask=packed_block < tl.cdiv(vocab_size, 32),
                other=0,
            )
            bit_masks = 1 << tl.arange(0, 32)
            bit_masks_expanded = bit_masks[None, :]
            packed_expanded = packed_mask[:, None]
            bits_matrix = (packed_expanded & bit_masks_expanded) != 0
            prompt_bin_mask = bits_matrix.reshape(BLOCK_SIZE)

            scale = tl.where(prompt_bin_mask | output_bin_mask, rep_penalty, 1.0)
            logits *= tl.where(logits > 0, 1.0 / scale, scale)

        logits -= freq_penalty * output_bin_counts
        logits -= pres_penalty * output_bin_mask
        tl.store(logits_ptr + token_idx * logits_stride + block, logits, mask=mask)


@triton.jit
def _apply_penalties_tile(
    logits_row_ptr,
    counts_row_ptr,
    pmask_row_ptr,
    vb,
    blk_offs,
    w_offs,
    bit_masks,
    vocab_size,
    num_words,
    rep_penalty,
    inv_rep,
    freq_penalty,
    pres_penalty,
    WORDS_PER_BLK: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
    MASKED: tl.constexpr,
    USE_REP: tl.constexpr,
    USE_FREQ: tl.constexpr,
    USE_PRES: tl.constexpr,
):
    block = vb * BLOCK_SIZE + blk_offs
    if MASKED:
        mask = block < vocab_size
        logits = tl.load(logits_row_ptr + block, mask=mask).to(tl.float32)
        counts = tl.load(counts_row_ptr + block, mask=mask, other=0)
    else:
        logits = tl.load(logits_row_ptr + block).to(tl.float32)
        counts = tl.load(counts_row_ptr + block)

    if USE_REP or USE_PRES:
        out_mask = counts != 0

    if USE_REP:
        w_idx = vb * WORDS_PER_BLK + w_offs
        if MASKED:
            packed = tl.load(pmask_row_ptr + w_idx, mask=w_idx < num_words, other=0)
        else:
            packed = tl.load(pmask_row_ptr + w_idx)
        prompt_mask = ((packed[:, None] & bit_masks) != 0).reshape(BLOCK_SIZE)
        factor = tl.where(logits > 0.0, inv_rep, rep_penalty)
        logits = tl.where(prompt_mask | out_mask, logits * factor, logits)

    if USE_FREQ:
        logits -= freq_penalty * counts.to(tl.float32)

    if USE_PRES:
        logits = tl.where(out_mask, logits - pres_penalty, logits)

    if MASKED:
        tl.store(logits_row_ptr + block, logits, mask=mask)
    else:
        tl.store(logits_row_ptr + block, logits)


@triton.jit
def _apply_penalties_slice(
    logits_row_ptr,
    counts_row_ptr,
    pmask_row_ptr,
    lo,
    hi_full,
    hi,
    blk_offs,
    w_offs,
    bit_masks,
    vocab_size,
    num_words,
    rep_penalty,
    inv_rep,
    freq_penalty,
    pres_penalty,
    WORDS_PER_BLK: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
    USE_REP: tl.constexpr,
    USE_FREQ: tl.constexpr,
    USE_PRES: tl.constexpr,
):
    for vb in tl.range(lo, hi_full):
        _apply_penalties_tile(
            logits_row_ptr,
            counts_row_ptr,
            pmask_row_ptr,
            vb,
            blk_offs,
            w_offs,
            bit_masks,
            vocab_size,
            num_words,
            rep_penalty,
            inv_rep,
            freq_penalty,
            pres_penalty,
            WORDS_PER_BLK=WORDS_PER_BLK,
            BLOCK_SIZE=BLOCK_SIZE,
            MASKED=False,
            USE_REP=USE_REP,
            USE_FREQ=USE_FREQ,
            USE_PRES=USE_PRES,
        )
    for vb in tl.range(tl.maximum(lo, hi_full), hi):
        _apply_penalties_tile(
            logits_row_ptr,
            counts_row_ptr,
            pmask_row_ptr,
            vb,
            blk_offs,
            w_offs,
            bit_masks,
            vocab_size,
            num_words,
            rep_penalty,
            inv_rep,
            freq_penalty,
            pres_penalty,
            WORDS_PER_BLK=WORDS_PER_BLK,
            BLOCK_SIZE=BLOCK_SIZE,
            MASKED=True,
            USE_REP=USE_REP,
            USE_FREQ=USE_FREQ,
            USE_PRES=USE_PRES,
        )


@triton.jit(do_not_specialize=["total_tiles"])
def _penalties_kernel(
    logits_ptr,
    logits_stride,
    expanded_idx_mapping_ptr,
    token_ids_ptr,
    expanded_local_pos_ptr,
    repetition_penalty_ptr,
    frequency_penalty_ptr,
    presence_penalty_ptr,
    prompt_bin_mask_ptr,
    prompt_bin_mask_stride,
    output_bin_counts_ptr,
    output_bin_counts_stride,
    vocab_size,
    total_tiles,
    NUM_VOCAB_BLOCKS: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(0)
    programs = tl.num_programs(0)

    # Balanced persistent 1D work partitioning: each VectorCore receives either
    # `quotient + 1` or `quotient` contiguous (token_idx, vocab_block) tiles.
    quotient = total_tiles // programs
    remainder = total_tiles % programs
    start = pid * quotient + tl.minimum(pid, remainder)
    end = start + quotient + tl.where(pid < remainder, 1, 0)
    if start >= end:
        return

    first_row = start // NUM_VOCAB_BLOCKS
    last_row = (end - 1) // NUM_VOCAB_BLOCKS
    num_words = tl.cdiv(vocab_size, 32)
    WORDS_PER_BLK: tl.constexpr = BLOCK_SIZE // 32
    w_offs = tl.arange(0, WORDS_PER_BLK)
    bit_masks = (1 << tl.arange(0, 32))[None, :]
    blk_offs = tl.arange(0, BLOCK_SIZE)
    full_blocks = vocab_size // BLOCK_SIZE

    for token_idx in tl.range(first_row, last_row + 1):
        req_state_idx = tl.load(expanded_idx_mapping_ptr + token_idx)
        rep_penalty = tl.load(repetition_penalty_ptr + req_state_idx)
        freq_penalty = tl.load(frequency_penalty_ptr + req_state_idx)
        pres_penalty = tl.load(presence_penalty_ptr + req_state_idx)

        use_rep = rep_penalty != 1.0
        use_freq = freq_penalty != 0.0
        use_pres = pres_penalty != 0.0

        # NPU doesn't support chained 'or' operations like 'A or B or C'
        use_penalty = use_rep or use_freq
        use_penalty = use_penalty or use_pres
        if use_penalty:
            inv_rep = tl.where(use_rep, 1.0 / rep_penalty, 1.0)
            pos = tl.load(expanded_local_pos_ptr + token_idx)
            start_idx = token_idx - pos

            row_base = token_idx * NUM_VOCAB_BLOCKS
            lo = tl.maximum(start - row_base, 0)
            hi = tl.minimum(end - row_base, NUM_VOCAB_BLOCKS)

            # Hoist speculative draft-token range check to slice granularity.
            slice_lo = lo * BLOCK_SIZE
            slice_hi = hi * BLOCK_SIZE
            has_draft_in_slice = 0
            for prev_pos in tl.range(pos):
                prev_tok = tl.load(token_ids_ptr + start_idx + prev_pos + 1)
                if (prev_tok >= slice_lo) & (prev_tok < slice_hi):
                    has_draft_in_slice = 1

            logits_row_ptr = logits_ptr + token_idx * logits_stride
            counts_row_ptr = output_bin_counts_ptr + req_state_idx * output_bin_counts_stride
            pmask_row_ptr = prompt_bin_mask_ptr + req_state_idx * prompt_bin_mask_stride

            if has_draft_in_slice == 0:
                hi_full = tl.minimum(hi, full_blocks)
                if use_rep:
                    use_fp = use_freq or use_pres
                    if use_fp:
                        _apply_penalties_slice(
                            logits_row_ptr,
                            counts_row_ptr,
                            pmask_row_ptr,
                            lo,
                            hi_full,
                            hi,
                            blk_offs,
                            w_offs,
                            bit_masks,
                            vocab_size,
                            num_words,
                            rep_penalty,
                            inv_rep,
                            freq_penalty,
                            pres_penalty,
                            WORDS_PER_BLK=WORDS_PER_BLK,
                            BLOCK_SIZE=BLOCK_SIZE,
                            USE_REP=True,
                            USE_FREQ=True,
                            USE_PRES=True,
                        )
                    else:
                        _apply_penalties_slice(
                            logits_row_ptr,
                            counts_row_ptr,
                            pmask_row_ptr,
                            lo,
                            hi_full,
                            hi,
                            blk_offs,
                            w_offs,
                            bit_masks,
                            vocab_size,
                            num_words,
                            rep_penalty,
                            inv_rep,
                            freq_penalty,
                            pres_penalty,
                            WORDS_PER_BLK=WORDS_PER_BLK,
                            BLOCK_SIZE=BLOCK_SIZE,
                            USE_REP=True,
                            USE_FREQ=False,
                            USE_PRES=False,
                        )
                else:
                    if use_freq and (not use_pres):
                        _apply_penalties_slice(
                            logits_row_ptr,
                            counts_row_ptr,
                            pmask_row_ptr,
                            lo,
                            hi_full,
                            hi,
                            blk_offs,
                            w_offs,
                            bit_masks,
                            vocab_size,
                            num_words,
                            rep_penalty,
                            inv_rep,
                            freq_penalty,
                            pres_penalty,
                            WORDS_PER_BLK=WORDS_PER_BLK,
                            BLOCK_SIZE=BLOCK_SIZE,
                            USE_REP=False,
                            USE_FREQ=True,
                            USE_PRES=False,
                        )
                    elif use_pres and (not use_freq):
                        _apply_penalties_slice(
                            logits_row_ptr,
                            counts_row_ptr,
                            pmask_row_ptr,
                            lo,
                            hi_full,
                            hi,
                            blk_offs,
                            w_offs,
                            bit_masks,
                            vocab_size,
                            num_words,
                            rep_penalty,
                            inv_rep,
                            freq_penalty,
                            pres_penalty,
                            WORDS_PER_BLK=WORDS_PER_BLK,
                            BLOCK_SIZE=BLOCK_SIZE,
                            USE_REP=False,
                            USE_FREQ=False,
                            USE_PRES=True,
                        )
                    else:
                        _apply_penalties_slice(
                            logits_row_ptr,
                            counts_row_ptr,
                            pmask_row_ptr,
                            lo,
                            hi_full,
                            hi,
                            blk_offs,
                            w_offs,
                            bit_masks,
                            vocab_size,
                            num_words,
                            rep_penalty,
                            inv_rep,
                            freq_penalty,
                            pres_penalty,
                            WORDS_PER_BLK=WORDS_PER_BLK,
                            BLOCK_SIZE=BLOCK_SIZE,
                            USE_REP=False,
                            USE_FREQ=True,
                            USE_PRES=True,
                        )
            else:
                for vb in tl.range(lo, hi):
                    vb_start = vb * BLOCK_SIZE
                    vb_end = vb_start + BLOCK_SIZE
                    block = vb_start + blk_offs
                    mask = block < vocab_size
                    logits = tl.load(logits_row_ptr + block, mask=mask).to(tl.float32)
                    counts = tl.load(counts_row_ptr + block, mask=mask, other=0)
                    for prev_pos in tl.range(pos):
                        prev_tok = tl.load(token_ids_ptr + start_idx + prev_pos + 1)
                        if (prev_tok >= vb_start) & (prev_tok < vb_end):
                            counts = counts + (block == prev_tok).to(tl.int32)
                    out_mask = counts != 0
                    if use_rep:
                        w_idx = vb * WORDS_PER_BLK + w_offs
                        packed = tl.load(pmask_row_ptr + w_idx, mask=w_idx < num_words, other=0)
                        prompt_mask = ((packed[:, None] & bit_masks) != 0).reshape(BLOCK_SIZE)
                        factor = tl.where(logits > 0.0, inv_rep, rep_penalty)
                        logits = tl.where(prompt_mask | out_mask, logits * factor, logits)
                    if use_freq:
                        logits -= freq_penalty * counts.to(tl.float32)
                    if use_pres:
                        logits = tl.where(out_mask, logits - pres_penalty, logits)
                    tl.store(logits_row_ptr + block, logits, mask=mask)


def apply_penalties(
    logits: torch.Tensor,
    expanded_idx_mapping: torch.Tensor,
    token_ids: torch.Tensor,
    expanded_local_pos: torch.Tensor,
    repetition_penalty: torch.Tensor,
    frequency_penalty: torch.Tensor,
    presence_penalty: torch.Tensor,
    prompt_bin_mask: torch.Tensor,
    output_bin_counts: torch.Tensor,
) -> None:
    num_tokens, vocab_size = logits.shape
    if num_tokens == 0 or vocab_size == 0:
        return

    if envs.VLLM_ASCEND_DISABLE_PENALTIES_OPT:
        BLOCK_SIZE = 4096
        num_vocab_blocks = triton.cdiv(vocab_size, BLOCK_SIZE)
        vocab_grid_size = min(num_vocab_blocks, 65535 // num_tokens)
        _penalties_kernel_legacy[(num_tokens, vocab_grid_size)](
            logits,
            logits.stride(0),
            expanded_idx_mapping,
            token_ids,
            expanded_local_pos,
            repetition_penalty,
            frequency_penalty,
            presence_penalty,
            prompt_bin_mask,
            prompt_bin_mask.stride(0),
            output_bin_counts,
            output_bin_counts.stride(0),
            vocab_size,
            NUM_VOCAB_BLOCKS=num_vocab_blocks,
            VOCAB_GRID_SIZE=vocab_grid_size,
            BLOCK_SIZE=BLOCK_SIZE,
        )
        return

    num_workers = _get_num_workers()
    block_size = _select_vocab_block_size(num_tokens, vocab_size, num_workers)
    num_vocab_blocks = triton.cdiv(vocab_size, block_size)
    total_tiles = num_tokens * num_vocab_blocks
    grid_size = min(num_workers, total_tiles)

    _penalties_kernel[(grid_size,)](
        logits,
        logits.stride(0),
        expanded_idx_mapping,
        token_ids,
        expanded_local_pos,
        repetition_penalty,
        frequency_penalty,
        presence_penalty,
        prompt_bin_mask,
        prompt_bin_mask.stride(0),
        output_bin_counts,
        output_bin_counts.stride(0),
        vocab_size,
        total_tiles,
        NUM_VOCAB_BLOCKS=num_vocab_blocks,
        BLOCK_SIZE=block_size,
    )


@triton.jit
def _bincount_kernel(
    expanded_idx_mapping_ptr,
    all_token_ids_ptr,
    all_token_ids_stride,
    prompt_len_ptr,
    prefill_len_ptr,
    prompt_bin_mask_ptr,
    prompt_bin_mask_stride,
    output_bin_counts_ptr,
    output_bin_counts_stride,
    BLOCK_SIZE: tl.constexpr,
):
    token_idx = tl.program_id(0)
    block_idx = tl.program_id(1)
    req_state_idx = tl.load(expanded_idx_mapping_ptr + token_idx)

    prefill_len = tl.load(prefill_len_ptr + req_state_idx)
    if block_idx * BLOCK_SIZE >= prefill_len:
        return

    prompt_len = tl.load(prompt_len_ptr + req_state_idx)
    block = block_idx * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    if block_idx * BLOCK_SIZE < prompt_len:
        mask = block < prompt_len
        prompt_tokens = tl.load(
            all_token_ids_ptr + req_state_idx * all_token_ids_stride + block,
            mask=mask,
            other=0,
        )
        idx = prompt_tokens // 32

        bit_idx = prompt_tokens % 32
        bit = tl.full((BLOCK_SIZE,), 1, tl.int32) << bit_idx

        tl.atomic_or(
            prompt_bin_mask_ptr + req_state_idx * prompt_bin_mask_stride + idx,
            bit,
            mask=mask,
        )

    if (block_idx + 1) * BLOCK_SIZE >= prompt_len:
        mask = block < prefill_len
        mask &= block >= prompt_len
        output_tokens = tl.load(
            all_token_ids_ptr + req_state_idx * all_token_ids_stride + block,
            mask=mask,
            other=0,
        )
        tl.atomic_add(
            output_bin_counts_ptr + req_state_idx * output_bin_counts_stride + output_tokens,
            1,
            mask=mask,
        )


def bincount(
    expanded_idx_mapping: torch.Tensor,
    all_token_ids: torch.Tensor,
    prompt_len: torch.Tensor,
    prefill_len: torch.Tensor,
    prompt_bin_mask: torch.Tensor,
    output_bin_counts: torch.Tensor,
    max_prefill_len: int,
) -> None:
    prompt_bin_mask[expanded_idx_mapping] = 0
    output_bin_counts[expanded_idx_mapping] = 0
    num_tokens = expanded_idx_mapping.shape[0]
    BLOCK_SIZE = 1024
    num_blocks = triton.cdiv(max_prefill_len, BLOCK_SIZE)
    _bincount_kernel[(num_tokens, num_blocks)](
        expanded_idx_mapping,
        all_token_ids,
        all_token_ids.stride(0),
        prompt_len,
        prefill_len,
        prompt_bin_mask,
        prompt_bin_mask.stride(0),
        output_bin_counts,
        output_bin_counts.stride(0),
        BLOCK_SIZE=BLOCK_SIZE,
    )
