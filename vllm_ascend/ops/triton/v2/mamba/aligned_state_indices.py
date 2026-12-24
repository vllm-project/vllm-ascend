# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import torch
from vllm.triton_utils import tl, triton


@triton.jit(do_not_specialize=["num_reqs"])
def _prepare_aligned_state_indices_kernel(
    block_table_ptrs,
    seq_lens,
    out,
    table_row_stride: tl.int64,
    num_reqs,
    SEQ_LENS_STRIDE: tl.constexpr,
    OUT_GROUP_STRIDE: tl.constexpr,
    OUT_ROW_STRIDE: tl.constexpr,
    CACHE_BLOCK_SIZE: tl.constexpr,
    STATE_SLOTS: tl.constexpr,
    BLOCK_ROWS: tl.constexpr,
    BLOCK_STATE_SLOTS: tl.constexpr,
):
    # A3 Triton needs a flat gather here. Each program loads one group's
    # table pointer, then gathers the aligned state slots for its request tile.
    group = tl.program_id(0)
    lanes = tl.arange(0, BLOCK_ROWS * BLOCK_STATE_SLOTS)
    requests = tl.program_id(1) * BLOCK_ROWS + lanes // BLOCK_STATE_SLOTS
    slots = lanes % BLOCK_STATE_SLOTS
    live = requests < num_reqs
    valid = live & (slots < STATE_SLOTS)
    lengths = tl.load(seq_lens + requests * SEQ_LENS_STRIDE, live, 0)
    first_slot = tl.maximum((lengths - 1) // CACHE_BLOCK_SIZE, 0)
    table = tl.load(block_table_ptrs + group).to(tl.pointer_type(tl.int32))
    state_indices = tl.load(table + requests * table_row_stride + first_slot + slots, valid, 0)
    tl.store(out + group * OUT_GROUP_STRIDE + requests * OUT_ROW_STRIDE + slots, state_indices, valid)


def prepare_aligned_state_indices(
    block_table_ptrs: torch.Tensor,
    seq_lens: torch.Tensor,
    out: torch.Tensor,
    *,
    num_reqs: int,
    table_row_stride: int,
    cache_block_size: int,
) -> None:
    """Fill the live rows of a persistent, contiguous aligned state table."""
    if num_reqs == 0:
        return

    num_groups, _, state_slots = out.shape
    block_rows = 32
    _prepare_aligned_state_indices_kernel[(num_groups, triton.cdiv(num_reqs, block_rows))](
        block_table_ptrs,
        seq_lens,
        out,
        table_row_stride,
        num_reqs,
        SEQ_LENS_STRIDE=seq_lens.stride(0),
        OUT_GROUP_STRIDE=out.stride(0),
        OUT_ROW_STRIDE=out.stride(1),
        CACHE_BLOCK_SIZE=cache_block_size,
        STATE_SLOTS=state_slots,
        BLOCK_ROWS=block_rows,
        BLOCK_STATE_SLOTS=triton.next_power_of_2(state_slots),
        num_warps=1,
    )


@triton.jit(do_not_specialize=["num_reqs", "graph_num_reqs", "num_live_tokens"])
def _prepare_uniform_spec_decode_kernel(
    block_table_ptrs,
    output_ptrs,
    seq_lens,
    query_start_loc,
    accepted,
    table_row_stride: tl.int64,
    num_reqs,
    graph_num_reqs,
    num_live_tokens,
    SEQ_LENS_STRIDE: tl.constexpr,
    ACCEPTED_STRIDE: tl.constexpr,
    CACHE_BLOCK_SIZE: tl.constexpr,
    SPEC_WIDTH: tl.constexpr,
    PAD_BLOCK_ID: tl.constexpr,
    BLOCK_ROWS: tl.constexpr,
    BLOCK_STATE_SLOTS: tl.constexpr,
):
    group = tl.program_id(0)
    tile = tl.program_id(1)
    output = output_ptrs + group * 6
    states = tl.load(output).to(tl.pointer_type(tl.int32))
    query = tl.load(output + 1).to(tl.pointer_type(tl.int32))
    accepted_out = tl.load(output + 2).to(tl.pointer_type(tl.int32))
    sequence_masks = tl.load(output + 3).to(tl.pointer_type(tl.int8))
    spec_tokens = tl.load(output + 4).to(tl.pointer_type(tl.int32))
    actual_lengths = tl.load(output + 5).to(tl.pointer_type(tl.int32))

    lanes = tl.arange(0, BLOCK_ROWS * BLOCK_STATE_SLOTS)
    requests = tile * BLOCK_ROWS + lanes // BLOCK_STATE_SLOTS
    slots = lanes % BLOCK_STATE_SLOTS
    lengths = tl.load(seq_lens + requests * SEQ_LENS_STRIDE, requests < num_reqs, 0)
    first_slot = tl.maximum((lengths - 1) // CACHE_BLOCK_SIZE, 0)
    table = tl.load(block_table_ptrs + group).to(tl.pointer_type(tl.int32))
    indices = tl.load(
        table + requests * table_row_stride + first_slot + slots,
        (requests < num_reqs) & (slots < SPEC_WIDTH),
        PAD_BLOCK_ID,
    )
    tl.store(states + requests * SPEC_WIDTH + slots, indices, (requests < graph_num_reqs) & (slots < SPEC_WIDTH))

    rows = tile * BLOCK_ROWS + tl.arange(0, BLOCK_ROWS)
    live = rows < num_reqs
    graph_rows = rows < graph_num_reqs
    starts = tl.load(query_start_loc + rows, live, num_live_tokens)
    ends = tl.load(query_start_loc + rows + 1, live, num_live_tokens)
    accepted_counts = tl.load(accepted + rows * ACCEPTED_STRIDE, live, 1)
    tl.store(query + rows + 1, ends, graph_rows)
    tl.store(actual_lengths + rows + 1, ends - starts, graph_rows)
    tl.store(accepted_out + rows, accepted_counts, graph_rows)
    tl.store(sequence_masks + rows, live.to(tl.int8), graph_rows)
    if tile == 0:
        tl.store(query, 0)
        tl.store(actual_lengths, 0)

    tokens = tile * BLOCK_ROWS * BLOCK_STATE_SLOTS + lanes
    tl.store(spec_tokens + tokens, tokens, tokens < num_live_tokens)


def prepare_uniform_spec_decode(
    block_table_ptrs: torch.Tensor,
    output_ptrs: torch.Tensor,
    seq_lens: torch.Tensor,
    query_start_loc: torch.Tensor,
    accepted: torch.Tensor,
    *,
    num_reqs: int,
    graph_num_reqs: int,
    num_live_tokens: int,
    table_row_stride: int,
    cache_block_size: int,
    spec_width: int,
    pad_block_id: int,
) -> None:
    """Stage pure speculative decode into the graph's metadata buffers.

    Each row of the contiguous int64 output pointer table holds the addresses
    of a group's contiguous state indices, query boundaries, accepted counts,
    sequence mask, speculative token indices, and actual query lengths.
    """
    block_rows = 32
    _prepare_uniform_spec_decode_kernel[(block_table_ptrs.numel(), triton.cdiv(graph_num_reqs, block_rows))](
        block_table_ptrs,
        output_ptrs,
        seq_lens,
        query_start_loc,
        accepted,
        table_row_stride,
        num_reqs,
        graph_num_reqs,
        num_live_tokens,
        SEQ_LENS_STRIDE=seq_lens.stride(0),
        ACCEPTED_STRIDE=accepted.stride(0),
        CACHE_BLOCK_SIZE=cache_block_size,
        SPEC_WIDTH=spec_width,
        PAD_BLOCK_ID=pad_block_id,
        BLOCK_ROWS=block_rows,
        BLOCK_STATE_SLOTS=triton.next_power_of_2(spec_width),
        num_warps=1,
    )
