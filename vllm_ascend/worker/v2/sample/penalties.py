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

from vllm_ascend.device.hardware_profile import HardwareCapability, get_current_hardware_profile
from vllm_ascend.ops.triton.triton_utils import get_vectorcore_num, init_device_properties_triton

# Fixed tile and packed-mask format; request/work counts remain runtime values.
WORDS_PER_BLOCK = 128
SHORT_MAX_ROWS = 64
# A2/A3 benefit from limiting concurrent atomic writers after a separate clear.
# Use the measured limits for the 16-token and 64-token tiles, respectively.
SHORT_16_PROGRAMS = 4
SHORT_64_PROGRAMS = 5
CLEAR_BLOCK_SIZE = 4096
BITS_PER_WORD = tl.constexpr(32)
FLAGS_PER_LOAD = tl.constexpr(4)
FLAG_PACK_MULTIPLIER = tl.constexpr(0x01020408)

VOCAB_BLOCK_SIZE = 4096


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
    num_vocab_blocks = triton.cdiv(vocab_size, VOCAB_BLOCK_SIZE)
    num_workers = max(1, get_vectorcore_num())
    total_tiles = num_tokens * num_vocab_blocks
    tiles_per_worker = triton.cdiv(total_tiles, num_workers)
    _penalties_kernel[(num_workers,)](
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
        req_state_idx = tl.load(expanded_idx_mapping_ptr + token_idx).to(tl.int64)
        prefill_len = tl.load(prefill_len_ptr + req_state_idx)
        start = block_idx * BLOCK_SIZE
        if start < prefill_len:
            prompt_len = tl.load(prompt_len_ptr + req_state_idx)
            block = start + tl.arange(0, BLOCK_SIZE)
            if start < prompt_len:
                mask = block < prompt_len
                prompt_tokens = tl.load(all_token_ids_ptr + req_state_idx * all_token_ids_stride + block, mask=mask)
                tl.store(prompt_flag_ptr + token_idx.to(tl.int64) * prompt_flag_stride + prompt_tokens, 1, mask=mask)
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
        req_state_idx = tl.load(expanded_idx_mapping_ptr + token_idx).to(tl.int64)
        words = word_block_idx * WORDS_PER_BLOCK + tl.arange(0, WORDS_PER_BLOCK)
        word_mask = words < num_words
        # Scratch is zero-padded to whole bitmap words. Every uint32 load
        # is in bounds, including the last word's unused vocabulary bytes.
        # Four 0/1 bytes a,b,c,d become a+2*b+4*c+8*d in the high byte
        # of the uint32 product; its value is at most 15, with no carries.
        groups = tl.arange(0, BITS_PER_WORD // FLAGS_PER_LOAD)
        flag_words = prompt_flag_words_ptr + token_idx.to(tl.int64) * prompt_flag_words_stride
        flags = tl.load(
            flag_words + words[:, None] * (BITS_PER_WORD // FLAGS_PER_LOAD) + groups[None, :],
            mask=word_mask[:, None],
            other=0,
        ).to(tl.uint32)
        nibbles = (flags * FLAG_PACK_MULTIPLIER) >> (BITS_PER_WORD - BITS_PER_WORD // FLAGS_PER_LOAD)
        packed = tl.sum(nibbles << (groups[None, :] * FLAGS_PER_LOAD), axis=1).to(tl.int32)
        tl.store(prompt_bin_mask_ptr + req_state_idx * prompt_bin_mask_stride + words, packed, mask=word_mask)


@triton.jit
def _owned_slot_count(mapping, row, entry, num_requests, MAX_ROWS: tl.constexpr):
    # Only the first occurrence owns a slot. Each earlier match cancels
    # up to MAX_ROWS later matches, so only the owner gets a positive count.
    lanes = tl.arange(0, MAX_ROWS)
    slots = tl.load(mapping + lanes, mask=lanes < num_requests, other=-1)
    weights = tl.where(lanes < entry, -MAX_ROWS, 1)
    # Slot IDs fit in int32 even when their offsets need int64.
    matches = slots.to(tl.int32) == row.to(tl.int32)
    return tl.sum(tl.where(matches, weights, 0), axis=0)


@triton.jit
def _fill_bincount_row(dst, size, index, value, SINGLE: tl.constexpr, BLOCK: tl.constexpr):
    # For a single token, generate the final row directly in the clear pass.
    for start in range(0, size, BLOCK):
        cols = start + tl.arange(0, BLOCK)
        if SINGLE:
            tl.store(dst + cols, tl.where(cols == index, value, 0), mask=cols < size)
        else:
            tl.store(dst + cols, 0, mask=cols < size)


@triton.jit
def _clear_bincount_kernel(
    mapping_ptr,
    counts_ptr,
    counts_stride,
    mask_ptr,
    mask_stride,
    num_requests,
    vocab_size,
    mask_width,
    MAX_ROWS: tl.constexpr,
    SCRATCH: tl.constexpr,
    BLOCK: tl.constexpr,
):
    # Balance contiguous count tiles across cores. Only the first tile of
    # each row clears its mask, even when a row spans several programs.
    pid = tl.program_id(0)
    programs = tl.num_programs(0)
    row_tiles = tl.cdiv(vocab_size, BLOCK)
    total = num_requests * row_tiles
    lo = pid * total // programs
    hi = (pid + 1) * total // programs
    for entry in range(lo // row_tiles, tl.cdiv(hi, row_tiles)):  # type: tl.tensor
        row = tl.load(mapping_ptr + entry).to(tl.int64)
        first = tl.maximum(lo - entry * row_tiles, 0) * BLOCK
        end = tl.minimum((hi - entry * row_tiles) * BLOCK, vocab_size)
        if _owned_slot_count(mapping_ptr, row, entry, num_requests, MAX_ROWS) > 0:
            _fill_bincount_row(counts_ptr + row * counts_stride + first, end - first, 0, 0, False, BLOCK)
            if not SCRATCH and first == 0:
                _fill_bincount_row(mask_ptr + row * mask_stride, mask_width, 0, 0, False, BLOCK)
        # Dense scratch belongs to entries, including those sharing a slot.
        if SCRATCH and first == 0:
            _fill_bincount_row(mask_ptr + entry.to(tl.int64) * mask_stride, mask_width, 0, 0, False, BLOCK)


@triton.jit
def _pack_short_prompt(tokens, mask, prompt_len, BLOCK: tl.constexpr):
    # Only the first lane for a word writes it. Repeated tokens contribute
    # one bit, either by OR or by dropping duplicate ids before summation.
    lane = tl.arange(0, BLOCK)
    ids = tl.load(tokens + lane, mask=lane < prompt_len, other=0).to(tl.int32)
    words = ids >> 5
    same_word = words[:, None] == words[None, :]
    earlier = lane[None, :] < lane[:, None]
    first = tl.sum((same_word & earlier).to(tl.int32), axis=1) == 0
    bits = tl.full((BLOCK,), 1, tl.int32) << (ids & 31)
    if BLOCK == 16:
        values = tl.where(lane < prompt_len, bits, 0)
        packed = tl.reduce_or(tl.where(same_word, values[None, :], 0), axis=1)
    else:
        same_id = ids[:, None] == ids[None, :]
        unique = tl.sum((same_id & earlier).to(tl.int32), axis=1) == 0
        values = tl.where((lane < prompt_len) & unique, bits, 0)
        packed = tl.sum(tl.where(same_word, values[None, :], 0), axis=1)
    tl.store(mask + words, packed, mask=first & (lane < prompt_len))


@triton.jit
def _short_bincount_kernel(
    mapping_ptr,
    token_ids_ptr,
    token_stride,
    prompt_len_ptr,
    prefill_len_ptr,
    mask_ptr,
    mask_stride,
    counts_ptr,
    counts_stride,
    num_requests,
    vocab_size,
    num_words,
    MAX_ROWS: tl.constexpr,
    TOKEN_BLOCK: tl.constexpr,
    CLEAR_BLOCK: tl.constexpr,
):
    for entry in range(tl.program_id(0), num_requests, tl.num_programs(0)):
        row = tl.load(mapping_ptr + entry).to(tl.int64)
        copies = _owned_slot_count(mapping_ptr, row, entry, num_requests, MAX_ROWS)
        if copies > 0:
            tokens = token_ids_ptr + row * token_stride
            mask = mask_ptr + row * mask_stride
            counts = counts_ptr + row * counts_stride
            prompt_len = tl.load(prompt_len_ptr + row)
            length = tl.load(prefill_len_ptr + row)
            if TOKEN_BLOCK == 1:
                token = tl.load(tokens, mask=length == 1, other=0).to(tl.int32)
                bit = tl.full((1,), 1, tl.int32) << (token & 31)
                count = tl.where(length > prompt_len, copies, 0)
                packed = tl.where(prompt_len == 1, bit, 0)
                _fill_bincount_row(counts, vocab_size, token, count, True, CLEAR_BLOCK)
                _fill_bincount_row(mask, num_words, token >> 5, packed, True, CLEAR_BLOCK)
            else:
                if CLEAR_BLOCK:
                    _fill_bincount_row(counts, vocab_size, 0, 0, False, CLEAR_BLOCK)
                    _fill_bincount_row(mask, num_words, 0, 0, False, CLEAR_BLOCK)
                    tl.debug_barrier()
                if TOKEN_BLOCK == 16:
                    _pack_short_prompt(tokens, mask, prompt_len, 16)
                elif prompt_len <= 32:
                    _pack_short_prompt(tokens, mask, prompt_len, 32)
                else:
                    _pack_short_prompt(tokens, mask, prompt_len, 64)
                if length > prompt_len:
                    idx = tl.arange(0, TOKEN_BLOCK)
                    valid = idx < length - prompt_len
                    ids = tl.load(tokens + prompt_len + idx, mask=valid, other=0)
                    tl.atomic_add(counts + ids, copies, mask=valid)


def bincount(
    expanded_idx_mapping: torch.Tensor,
    all_token_ids: torch.Tensor,
    prompt_len: torch.Tensor,
    prefill_len: torch.Tensor,
    prompt_bin_mask: torch.Tensor,
    output_bin_counts: torch.Tensor,
    max_prefill_len: int,
) -> None:
    """Update mapped rows in place, counting every occurrence of a repeated request."""
    num_requests = expanded_idx_mapping.shape[0]
    if num_requests == 0:
        return
    num_words = prompt_bin_mask.shape[1]
    init_device_properties_triton()
    vector_cores = get_vectorcore_num()
    # Owner comparisons use signed 32-bit slot IDs. Widen row offsets before
    # multiplying by a stride, even for small batches with sparse slot IDs.
    if (
        0 < max_prefill_len <= 64
        and 8 <= num_requests <= SHORT_MAX_ROWS
        and output_bin_counts.shape[0] <= 2**31
        and get_current_hardware_profile().supports(HardwareCapability.SHORT_HISTORY_BINCOUNT)
    ):
        vocab_size = output_bin_counts.shape[1]
        # Small batches can initialize each row in the same program. For
        # larger batches, distribute the clear across all vector cores.
        single = max_prefill_len == 1
        small = max_prefill_len <= 16
        inline_clear = single or num_requests <= 12 or (small and num_requests <= 16)
        # For small vocabularies and many rows, packing dense flags costs less
        # than comparing all pairs of tokens in a 64-lane prompt block.
        dense = not small and num_requests >= 24 and vocab_size < 65536
        target = prompt_bin_mask
        if not inline_clear:
            if dense:
                # Clear four flag bytes per store, then reuse the general packer.
                target = torch.empty(
                    (num_requests, num_words * (BITS_PER_WORD.value // FLAGS_PER_LOAD.value)),
                    dtype=torch.int32,
                    device=prompt_bin_mask.device,
                )
            _clear_bincount_kernel[(min(vector_cores, num_requests),)](
                expanded_idx_mapping,
                output_bin_counts,
                output_bin_counts.stride(0),
                target,
                target.stride(0),
                num_requests,
                vocab_size,
                target.shape[1],
                MAX_ROWS=SHORT_MAX_ROWS,
                SCRATCH=dense,
                BLOCK=CLEAR_BLOCK_SIZE,
            )
        if not dense:
            if inline_clear:
                programs = num_requests
            elif get_current_hardware_profile().short_bincount_use_full_grid:
                programs = min(num_requests, vector_cores)
            else:
                programs = SHORT_16_PROGRAMS if small else SHORT_64_PROGRAMS
            _short_bincount_kernel[(programs,)](
                expanded_idx_mapping,
                all_token_ids,
                all_token_ids.stride(0),
                prompt_len,
                prefill_len,
                prompt_bin_mask,
                prompt_bin_mask.stride(0),
                output_bin_counts,
                output_bin_counts.stride(0),
                num_requests,
                vocab_size,
                num_words,
                MAX_ROWS=SHORT_MAX_ROWS,
                TOKEN_BLOCK=1 if single else (16 if small else 64),
                CLEAR_BLOCK=CLEAR_BLOCK_SIZE if inline_clear else 0,
            )
            return
        prompt_flag = target.view(torch.int8)
        BLOCK_SIZE = 64
    else:
        BLOCK_SIZE = 1024
        output_bin_counts[expanded_idx_mapping] = 0
        # Rounded rows keep the final word's unused flag bytes zero and aligned.
        prompt_flag = torch.zeros(
            num_requests, num_words * BITS_PER_WORD.value, dtype=torch.int8, device=prompt_bin_mask.device
        )
    num_token_blocks = triton.cdiv(max_prefill_len, BLOCK_SIZE)
    num_word_blocks = triton.cdiv(num_words, WORDS_PER_BLOCK)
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
