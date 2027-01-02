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
from vllm_ascend.ops.triton.triton_utils import get_vectorcore_num, init_device_properties_triton

# Fixed tile and packed-mask format; request/work counts remain runtime values.
WORDS_PER_BLOCK = 128
BITS_PER_WORD = tl.constexpr(32)
FLAGS_PER_LOAD = tl.constexpr(4)
FLAG_PACK_MULTIPLIER = tl.constexpr(0x01020408)

VOCAB_BLOCK_SIZE = 4096
_VOCAB_BLOCK_SIZE_CANDIDATES = (4096, 2048, 1024, 512)


def _select_vocab_block_size(num_tokens: int, vocab_size: int, num_workers: int) -> int:
    """Pick the largest UB-safe block size that utilizes at least half of vector cores."""
    target_tiles = (num_workers + 1) // 2
    for block_size in _VOCAB_BLOCK_SIZE_CANDIDATES:
        if num_tokens * triton.cdiv(vocab_size, block_size) >= target_tiles:
            return block_size
    return _VOCAB_BLOCK_SIZE_CANDIDATES[-1]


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
    total_tiles,
    tiles_per_worker,
    NUM_VOCAB_BLOCKS: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
):
    # One program per vector core, each owning a contiguous run of the flattened
    # (token, vocab_block) space.
    start = tl.program_id(0) * tiles_per_worker
    end = tl.minimum(start + tiles_per_worker, total_tiles)
    if start >= end:
        return

    first_row = start // NUM_VOCAB_BLOCKS
    last_row = (end - 1) // NUM_VOCAB_BLOCKS

    for token_idx in tl.range(first_row, last_row + 1):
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
        if use_penalty:
            pos = tl.load(expanded_local_pos_ptr + token_idx)
            start_idx = token_idx - pos
            row_base = token_idx * NUM_VOCAB_BLOCKS
            lo = tl.maximum(start - row_base, 0)
            hi = tl.minimum(end - row_base, NUM_VOCAB_BLOCKS)

            for vocab_block_idx in tl.range(lo, hi):
                block = vocab_block_idx * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
                mask = block < vocab_size
                logits = tl.load(logits_ptr + token_idx * logits_stride + block, mask=mask)
                logits = logits.to(tl.float32)

                base_output_counts = tl.load(
                    output_bin_counts_ptr + req_state_idx * output_bin_counts_stride + block,
                    mask=mask,
                    other=0,
                )

                # Accumulate draft token counts from previous positions directly into
                # output_bin_counts (preserves its native tensor layout, avoiding an
                # expensive shared-memory layout conversion after the loop).
                output_bin_counts = base_output_counts
                for prev_pos in tl.range(pos):
                    prev_token = tl.load(token_ids_ptr + start_idx + prev_pos + 1)
                    token_match = block == prev_token
                    output_bin_counts = output_bin_counts + token_match.to(tl.int32)
                output_bin_mask = output_bin_counts != 0

                # Apply repetition penalties.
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

                    # If token appears in prompt or output, apply, otherwise use 1.0 for no-op.
                    scale = tl.where(prompt_bin_mask | output_bin_mask, rep_penalty, 1.0)
                    # If logits are positive, divide by penalty, otherwise multiply by penalty.
                    logits *= tl.where(logits > 0, 1.0 / scale, scale)

                # Apply frequency penalties.
                logits -= freq_penalty * output_bin_counts
                # Apply presence penalties.
                logits -= pres_penalty * output_bin_mask
                # Store back to logits.
                tl.store(logits_ptr + token_idx * logits_stride + block, logits, mask=mask)


@triton.jit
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
    tiles_per_worker,
    NUM_VOCAB_BLOCKS: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
):
    # One program per vector core, each owning a contiguous run of the flattened
    # (token, vocab_block) space.
    start = tl.program_id(0) * tiles_per_worker
    end = tl.minimum(start + tiles_per_worker, total_tiles)
    if start >= end:
        return

    first_row = start // NUM_VOCAB_BLOCKS
    last_row = (end - 1) // NUM_VOCAB_BLOCKS
    num_packed_words = tl.cdiv(vocab_size, 32)

    for token_idx in tl.range(first_row, last_row + 1):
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
        if use_penalty:
            # Precompute scalar reciprocal once per token to avoid a vector division per vocab block.
            inv_rep_penalty = tl.where(use_rep_penalty, 1.0 / rep_penalty, 1.0)
            pos = tl.load(expanded_local_pos_ptr + token_idx)
            start_idx = token_idx - pos
            row_base = token_idx * NUM_VOCAB_BLOCKS
            lo = tl.maximum(start - row_base, 0)
            hi = tl.minimum(end - row_base, NUM_VOCAB_BLOCKS)

            # Scalar pre-scan: check if any speculative draft token lands in [lo, hi) blocks.
            slice_start = lo * BLOCK_SIZE
            slice_end = hi * BLOCK_SIZE
            has_draft_in_slice = pos < 0
            for prev_pos in tl.range(pos):
                prev_token = tl.load(token_ids_ptr + start_idx + prev_pos + 1)
                ge_s = prev_token >= slice_start
                lt_e = prev_token < slice_end
                hit = ge_s and lt_e
                has_draft_in_slice = has_draft_in_slice or hit

            if has_draft_in_slice:
                for vocab_block_idx in tl.range(lo, hi):
                    block = vocab_block_idx * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
                    mask = block < vocab_size
                    logits = tl.load(logits_ptr + token_idx * logits_stride + block, mask=mask)
                    logits = logits.to(tl.float32)

                    output_bin_counts = tl.load(
                        output_bin_counts_ptr + req_state_idx * output_bin_counts_stride + block,
                        mask=mask,
                        other=0,
                    )

                    for prev_pos in tl.range(pos):
                        prev_token = tl.load(token_ids_ptr + start_idx + prev_pos + 1)
                        token_match = block == prev_token
                        output_bin_counts = output_bin_counts + token_match.to(tl.int32)
                    output_bin_mask = output_bin_counts != 0

                    if use_rep_penalty:
                        packed_block = vocab_block_idx * BLOCK_SIZE // 32 + tl.arange(0, BLOCK_SIZE // 32)
                        packed_mask = tl.load(
                            prompt_bin_mask_ptr + req_state_idx * prompt_bin_mask_stride + packed_block,
                            mask=packed_block < num_packed_words,
                            other=0,
                        )
                        bit_masks_expanded = (1 << tl.arange(0, 32))[None, :]
                        bits_matrix = (packed_mask[:, None] & bit_masks_expanded) != 0
                        prompt_bin_mask = bits_matrix.reshape(BLOCK_SIZE)
                        scale = tl.where(
                            prompt_bin_mask | output_bin_mask,
                            tl.where(logits > 0, inv_rep_penalty, rep_penalty),
                            1.0,
                        )
                        logits *= scale

                    logits -= freq_penalty * output_bin_counts
                    logits -= pres_penalty * output_bin_mask
                    tl.store(logits_ptr + token_idx * logits_stride + block, logits, mask=mask)
            else:
                for vocab_block_idx in tl.range(lo, hi):
                    block = vocab_block_idx * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
                    mask = block < vocab_size
                    logits = tl.load(logits_ptr + token_idx * logits_stride + block, mask=mask)
                    logits = logits.to(tl.float32)

                    output_bin_counts = tl.load(
                        output_bin_counts_ptr + req_state_idx * output_bin_counts_stride + block,
                        mask=mask,
                        other=0,
                    )
                    output_bin_mask = output_bin_counts != 0

                    if use_rep_penalty:
                        packed_block = vocab_block_idx * BLOCK_SIZE // 32 + tl.arange(0, BLOCK_SIZE // 32)
                        packed_mask = tl.load(
                            prompt_bin_mask_ptr + req_state_idx * prompt_bin_mask_stride + packed_block,
                            mask=packed_block < num_packed_words,
                            other=0,
                        )
                        bit_masks_expanded = (1 << tl.arange(0, 32))[None, :]
                        bits_matrix = (packed_mask[:, None] & bit_masks_expanded) != 0
                        prompt_bin_mask = bits_matrix.reshape(BLOCK_SIZE)
                        scale = tl.where(
                            prompt_bin_mask | output_bin_mask,
                            tl.where(logits > 0, inv_rep_penalty, rep_penalty),
                            1.0,
                        )
                        logits *= scale

                    logits -= freq_penalty * output_bin_counts
                    logits -= pres_penalty * output_bin_mask
                    tl.store(logits_ptr + token_idx * logits_stride + block, logits, mask=mask)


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
    if num_tokens == 0:
        return
    num_workers = max(1, get_vectorcore_num())
    if envs.VLLM_ASCEND_DISABLE_PENALTIES_OPT:
        num_vocab_blocks = triton.cdiv(vocab_size, VOCAB_BLOCK_SIZE)
        total_tiles = num_tokens * num_vocab_blocks
        tiles_per_worker = triton.cdiv(total_tiles, num_workers)
        _penalties_kernel_legacy[(num_workers,)](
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
            tiles_per_worker,
            NUM_VOCAB_BLOCKS=num_vocab_blocks,
            BLOCK_SIZE=VOCAB_BLOCK_SIZE,
        )
        return

    block_size = _select_vocab_block_size(num_tokens, vocab_size, num_workers)
    num_vocab_blocks = triton.cdiv(vocab_size, block_size)
    total_tiles = num_tokens * num_vocab_blocks
    grid_size = min(num_workers, total_tiles)
    tiles_per_worker = triton.cdiv(total_tiles, grid_size)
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
        tiles_per_worker,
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
    prompt_flag_ptr,
    prompt_flag_stride,
    output_bin_counts_ptr,
    output_bin_counts_stride,
    num_requests,
    num_token_blocks,
    BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(0)
    programs = tl.num_programs(0)
    tiles = num_requests * num_token_blocks
    quotient = tiles // programs
    remainder = tiles % programs
    first = pid * quotient + tl.minimum(pid, remainder)
    count = quotient + (pid < remainder)
    for tile in range(first, first + count):
        token_idx = tile // num_token_blocks
        block_idx = tile % num_token_blocks
        req_state_idx = tl.load(expanded_idx_mapping_ptr + token_idx)
        prefill_len = tl.load(prefill_len_ptr + req_state_idx)
        start = block_idx * BLOCK_SIZE
        if start < prefill_len:
            prompt_len = tl.load(prompt_len_ptr + req_state_idx)
            block = start + tl.arange(0, BLOCK_SIZE)
            if start < prompt_len:
                mask = block < prompt_len
                prompt_tokens = tl.load(all_token_ids_ptr + req_state_idx * all_token_ids_stride + block, mask=mask)
                tl.store(prompt_flag_ptr + token_idx * prompt_flag_stride + prompt_tokens, 1, mask=mask)
            if start + BLOCK_SIZE >= prompt_len:
                mask = (block < prefill_len) & (block >= prompt_len)
                output_tokens = tl.load(all_token_ids_ptr + req_state_idx * all_token_ids_stride + block, mask=mask)
                tl.atomic_add(
                    output_bin_counts_ptr + req_state_idx * output_bin_counts_stride + output_tokens,
                    1,
                    mask=mask,
                )


@triton.jit
def _pack_prompt_bin_mask_kernel(
    expanded_idx_mapping_ptr,
    prompt_flag_words_ptr,
    prompt_flag_words_stride,
    prompt_bin_mask_ptr,
    prompt_bin_mask_stride,
    num_requests,
    num_word_blocks,
    num_words,
    WORDS_PER_BLOCK: tl.constexpr,
):
    pid = tl.program_id(0)
    programs = tl.num_programs(0)
    tiles = num_requests * num_word_blocks
    quotient = tiles // programs
    remainder = tiles % programs
    first = pid * quotient + tl.minimum(pid, remainder)
    count = quotient + (pid < remainder)
    for tile in range(first, first + count):
        token_idx = tile // num_word_blocks
        word_block_idx = tile % num_word_blocks
        req_state_idx = tl.load(expanded_idx_mapping_ptr + token_idx)
        words = word_block_idx * WORDS_PER_BLOCK + tl.arange(0, WORDS_PER_BLOCK)
        word_mask = words < num_words
        # Scratch is zero-padded to whole bitmap words. Every uint32 load
        # is in bounds, including the last word's unused vocabulary bytes.
        # Four 0/1 bytes a,b,c,d become a+2*b+4*c+8*d in the high byte
        # of the uint32 product; its value is at most 15, with no carries.
        groups = tl.arange(0, BITS_PER_WORD // FLAGS_PER_LOAD)
        flag_words = prompt_flag_words_ptr + token_idx * prompt_flag_words_stride
        flags = tl.load(
            flag_words + words[:, None] * (BITS_PER_WORD // FLAGS_PER_LOAD) + groups[None, :],
            mask=word_mask[:, None],
            other=0,
        ).to(tl.uint32)
        nibbles = (flags * FLAG_PACK_MULTIPLIER) >> (BITS_PER_WORD - BITS_PER_WORD // FLAGS_PER_LOAD)
        packed = tl.sum(nibbles << (groups[None, :] * FLAGS_PER_LOAD), axis=1).to(tl.int32)
        tl.store(prompt_bin_mask_ptr + req_state_idx * prompt_bin_mask_stride + words, packed, mask=word_mask)


def bincount(
    expanded_idx_mapping: torch.Tensor,
    all_token_ids: torch.Tensor,
    prompt_len: torch.Tensor,
    prefill_len: torch.Tensor,
    prompt_bin_mask: torch.Tensor,
    output_bin_counts: torch.Tensor,
    max_prefill_len: int,
) -> None:
    num_requests = expanded_idx_mapping.shape[0]
    if num_requests == 0:
        return
    num_words = prompt_bin_mask.shape[1]
    BLOCK_SIZE = 1024
    num_token_blocks = triton.cdiv(max_prefill_len, BLOCK_SIZE)
    num_word_blocks = triton.cdiv(num_words, WORDS_PER_BLOCK)
    init_device_properties_triton()
    vector_cores = get_vectorcore_num()
    output_bin_counts[expanded_idx_mapping] = 0
    # Rounded rows keep the final word's unused flag bytes zero and aligned.
    prompt_flag = torch.zeros(
        num_requests, num_words * BITS_PER_WORD.value, dtype=torch.int8, device=prompt_bin_mask.device
    )
    if num_token_blocks > 0:
        _bincount_kernel[(min(vector_cores, num_requests * num_token_blocks),)](
            expanded_idx_mapping,
            all_token_ids,
            all_token_ids.stride(0),
            prompt_len,
            prefill_len,
            prompt_flag,
            prompt_flag.stride(0),
            output_bin_counts,
            output_bin_counts.stride(0),
            num_requests,
            num_token_blocks,
            BLOCK_SIZE=BLOCK_SIZE,
        )
    prompt_flag_words = prompt_flag.view(torch.int32)
    _pack_prompt_bin_mask_kernel[(min(vector_cores, num_requests * num_word_blocks),)](
        expanded_idx_mapping,
        prompt_flag_words,
        prompt_flag_words.stride(0),
        prompt_bin_mask,
        prompt_bin_mask.stride(0),
        num_requests,
        num_word_blocks,
        num_words,
        WORDS_PER_BLOCK=WORDS_PER_BLOCK,
    )
