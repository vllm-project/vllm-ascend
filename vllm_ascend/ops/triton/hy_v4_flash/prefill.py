# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
from vllm.triton_utils import tl, triton

from vllm_ascend.ops.triton.block_table.compute_slot_mappings import _slots_from_positions
from vllm_ascend.ops.triton.hy_v4_flash.rope import has_prefill_rope_row, prefill_rope_position
from vllm_ascend.ops.triton.hy_v4_flash.vocab import rank_local_vocab_index


@triton.jit
def _prepare_prefill_row(
    input_ids,
    positions,
    seq_lens,
    logits_indices,
    next_tokens,
    history,
    mapping,
    starts,
    all_ids,
    prefill_lens,
    num_computed,
    ALL_STRIDE: tl.constexpr,
    NEXT_STRIDE: tl.constexpr,
    LOOKAHEAD: tl.constexpr,
    LOOKAHEAD_BLOCK: tl.constexpr,
    REQS: tl.constexpr,
    MAX_REQS: tl.constexpr,
    BLOCK: tl.constexpr,
    DEPTH: tl.constexpr,
    HISTORY_BLOCK: tl.constexpr,
    rope_positions=None,
    rope_source=None,
    rope_delta=None,
    rope_linear=None,
    vocab_indices=None,
    VOCAB_START: tl.constexpr = 0,
    VOCAB_END: tl.constexpr = 0,
    ADDED_START: tl.constexpr = 0,
    ADDED_END: tl.constexpr = 0,
    ADDED_LOCAL: tl.constexpr = 0,
    VOCAB_PAD: tl.constexpr = -1,
    ROPE_DIMS: tl.constexpr = 0,
    ROPE_STRIDE: tl.constexpr = 0,
    ROPE_SOURCE_STRIDE: tl.constexpr = 0,
):
    row = tl.program_id(1)
    lanes = tl.arange(0, BLOCK)
    if row == REQS:
        tail = row + lanes
        tl.store(seq_lens + tail, 0, tail < MAX_REQS)
    else:
        req = tl.load(mapping + row)
        start = tl.load(starts + row)
        end = tl.load(starts + row + 1)
        computed = tl.load(num_computed + req)
        prompt_end = tl.load(prefill_lens + req)
        seq_len = computed + end - start
        req_ids = all_ids + req.to(tl.int64) * ALL_STRIDE
        if ROPE_DIMS:
            delta = tl.load(rope_delta + req)
            use_rope_table = has_prefill_rope_row(rope_linear, req, computed < prompt_end)
            rope_row = rope_source + req.to(tl.int64) * ROPE_DIMS * ROPE_SOURCE_STRIDE
        for offset in range(0, end - start, BLOCK):
            lane = offset + lanes
            mask = start + lane < end
            token = tl.load(req_ids + computed + lane, mask=mask)
            tl.store(input_ids + start + lane, token, mask)
            if VOCAB_PAD >= 0:
                rank_index, _ = rank_local_vocab_index(
                    token,
                    VOCAB_START,
                    VOCAB_END,
                    ADDED_START,
                    ADDED_END,
                    ADDED_LOCAL,
                    VOCAB_PAD,
                )
                tl.store(vocab_indices + start + lane, rank_index, mask)
            tl.store(positions + start + lane, computed + lane, mask)
            if ROPE_DIMS:
                for dim in tl.static_range(ROPE_DIMS):
                    pos = prefill_rope_position(
                        rope_row + dim * ROPE_SOURCE_STRIDE, computed + lane, delta, mask, use_rope_table
                    )
                    tl.store(rope_positions + dim * ROPE_STRIDE + start + lane, pos, mask)
        tl.store(seq_lens + row, seq_len)
        tl.store(logits_indices + row, end - 1)
        lookahead = tl.arange(0, LOOKAHEAD_BLOCK)
        token = tl.load(req_ids + seq_len + lookahead, (lookahead < LOOKAHEAD) & (seq_len + lookahead < prompt_end), 0)
        tl.store(next_tokens + lookahead * NEXT_STRIDE + req, token, lookahead < LOOKAHEAD)
        if DEPTH:
            previous = tl.arange(0, HISTORY_BLOCK)
            past = computed - 1 - previous
            token = tl.load(req_ids + tl.maximum(past, 0), (previous < DEPTH) & (past >= 0), -1)
            tl.store(history + row * DEPTH + previous, token, previous < DEPTH)


@triton.jit
def _load_block_table_ptr(pointer):
    address = tl.cast(tl.load(pointer), tl.pointer_type(tl.int32))
    return tl.multiple_of(address, 16)


@triton.jit
def _gather_prefill_block_table(
    group,
    row,
    mapping,
    source_tables,
    batch_tables,
    strides,
    num_blocks,
    window_reach,
    block_sizes,
    num_computed,
    NUM_BLOCKS_STRIDE: tl.constexpr,
    REQS: tl.constexpr,
    MASK_SWA: tl.constexpr,
    BLOCK: tl.constexpr,
):
    # vLLM BlockTables gather, expressed without early returns so Ascend
    # Triton can inline it into the entry kernel.
    stride = tl.load(strides + group)
    target = _load_block_table_ptr(batch_tables + group) + row * stride
    lanes = tl.arange(0, BLOCK)
    if row >= REQS:
        for pad_start in tl.range(0, stride, BLOCK):
            pad_offsets = pad_start + lanes
            tl.store(target + pad_offsets, 0, pad_offsets < stride)
    else:
        req = tl.load(mapping + row)
        count = tl.load(num_blocks + group * NUM_BLOCKS_STRIDE + req)
        source = _load_block_table_ptr(source_tables + group) + req * stride
        masked_blocks = 0
        if MASK_SWA:
            reach = tl.load(window_reach + group)
            first_pos = tl.load(num_computed + req)
            block_size = tl.load(block_sizes + group)
            masked_blocks = tl.where(reach > 0, tl.maximum(first_pos - reach, 0) // block_size, 0)
        for i in tl.range(0, count, BLOCK):
            offsets = i + lanes
            values = tl.load(source + offsets, (offsets >= masked_blocks) & (offsets < count), other=0)
            tl.store(target + offsets, values, offsets < count)


@triton.jit
def _prefill_slot_mappings(
    group,
    row,
    mapping,
    starts,
    num_computed,
    source_tables,
    table_strides,
    block_sizes,
    slot_mappings,
    slot_mapping_enabled,
    REQS: tl.constexpr,
    SLOT_STRIDE: tl.constexpr,
    SLOT_CAPACITY: tl.constexpr,
    PAD_ID: tl.constexpr,
    BLOCK: tl.constexpr,
    SLOT_WINDOW: tl.constexpr,
):
    slots = slot_mappings + group * SLOT_STRIDE
    lanes = tl.arange(0, BLOCK)
    if row == tl.num_programs(1) - 1:
        start = tl.load(starts + REQS)
        for i in range(start, SLOT_CAPACITY, BLOCK):
            tl.store(slots + i + lanes, PAD_ID, i + lanes < SLOT_CAPACITY)
    else:
        start = tl.load(starts + row)
        end = tl.load(starts + row + 1)
        if tl.load(slot_mapping_enabled + group):
            req = tl.load(mapping + row)
            real = req >= 0
            # Positions for this row are produced by a different program in the same launch.
            first = tl.load(num_computed + req, mask=real, other=0).to(tl.int32)
            stride = tl.load(table_strides + group)
            table = _load_block_table_ptr(source_tables + group) + req * stride
            size = tl.load(block_sizes + group)
            window = tl.arange(0, SLOT_WINDOW)
            for i in range(start, end, BLOCK):
                offset = i + lanes
                valid = offset < end
                slot = _slots_from_positions(table, stride, size, first + offset - start, valid, True, real, window)
                tl.store(slots + offset, tl.where(real, slot, PAD_ID), valid)
        else:
            # Circular-buffer groups have state slots rather than token-position block tables.
            for i in range(start, end, BLOCK):
                tl.store(slots + i + lanes, PAD_ID, i + lanes < end)


@triton.jit
def _hy4_prepare_prefill_entry_kernel(
    input_ids,
    positions,
    seq_lens,
    logits_indices,
    next_tokens,
    history,
    mapping,
    starts,
    all_ids,
    prefill_lens,
    num_computed,
    source_tables,
    batch_tables,
    table_strides,
    num_blocks,
    window_reach,
    block_sizes,
    slot_mappings,
    slot_mapping_enabled,
    rope_positions,
    rope_source,
    rope_delta,
    rope_linear,
    vocab_indices,
    VOCAB_START: tl.constexpr,
    VOCAB_END: tl.constexpr,
    ADDED_START: tl.constexpr,
    ADDED_END: tl.constexpr,
    ADDED_LOCAL: tl.constexpr,
    VOCAB_PAD: tl.constexpr,
    ROPE_DIMS: tl.constexpr,
    ROPE_STRIDE: tl.constexpr,
    ROPE_SOURCE_STRIDE: tl.constexpr,
    GATHER_ROWS: tl.constexpr,
    GROUPS: tl.constexpr,
    NUM_BLOCKS_STRIDE: tl.constexpr,
    SLOT_STRIDE: tl.constexpr,
    SLOT_CAPACITY: tl.constexpr,
    SLOT_WINDOW: tl.constexpr,
    MASK_SWA: tl.constexpr,
    PAD_ID: tl.constexpr,
    ALL_STRIDE: tl.constexpr,
    NEXT_STRIDE: tl.constexpr,
    LOOKAHEAD: tl.constexpr,
    LOOKAHEAD_BLOCK: tl.constexpr,
    REQS: tl.constexpr,
    MAX_REQS: tl.constexpr,
    BLOCK: tl.constexpr,
    DEPTH: tl.constexpr,
    HISTORY_BLOCK: tl.constexpr,
):
    # The extra grid group prepares token inputs once. KV groups gather their own tables and slots.
    group = tl.program_id(0)
    row = tl.program_id(1)
    if group == GROUPS:
        if row <= REQS:
            _prepare_prefill_row(
                input_ids,
                positions,
                seq_lens,
                logits_indices,
                next_tokens,
                history,
                mapping,
                starts,
                all_ids,
                prefill_lens,
                num_computed,
                ALL_STRIDE,
                NEXT_STRIDE,
                LOOKAHEAD,
                LOOKAHEAD_BLOCK,
                REQS,
                MAX_REQS,
                BLOCK,
                DEPTH,
                HISTORY_BLOCK,
                rope_positions,
                rope_source,
                rope_delta,
                rope_linear,
                vocab_indices,
                VOCAB_START,
                VOCAB_END,
                ADDED_START,
                ADDED_END,
                ADDED_LOCAL,
                VOCAB_PAD,
                ROPE_DIMS,
                ROPE_STRIDE,
                ROPE_SOURCE_STRIDE,
            )
    else:
        if row < GATHER_ROWS:
            _gather_prefill_block_table(
                group,
                row,
                mapping,
                source_tables,
                batch_tables,
                table_strides,
                num_blocks,
                window_reach,
                block_sizes,
                num_computed,
                NUM_BLOCKS_STRIDE,
                REQS,
                MASK_SWA,
                BLOCK,
            )
        if row < REQS or row == tl.num_programs(1) - 1:
            _prefill_slot_mappings(
                group,
                row,
                mapping,
                starts,
                num_computed,
                source_tables,
                table_strides,
                block_sizes,
                slot_mappings,
                slot_mapping_enabled,
                REQS,
                SLOT_STRIDE,
                SLOT_CAPACITY,
                PAD_ID,
                BLOCK,
                SLOT_WINDOW,
            )
