# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project
"""Single-request DSpark input preparation with device-resident rejection counts."""

from __future__ import annotations

import torch
from vllm.v1.attention.backends.utils import PAD_SLOT_ID

_INVALID_REQ_IDX = -1


def prepare_single_request(
    input_buffers,
    query_slot_mapping,
    context_positions,
    context_slot_mapping,
    sample_indices,
    sample_pos,
    sample_idx_mapping,
    temperature,
    seeds,
    input_batch,
    num_sampled,
    num_rejected,
    last_sampled,
    next_prefill_tokens,
    input_temperature,
    input_seeds,
    block_table,
    block_size,
    block_stride,
    cp_rank,
    cp_size,
    cp_interleave,
    parallel_drafting_token_id,
    num_query_per_req,
    num_speculative_steps,
    max_num_reqs,
    max_num_tokens,
    max_model_len,
    sample_from_anchor=False,
    num_reqs_override=None,
) -> None:
    """Prepare draft inputs without host reads of device counters.

    Note: ``cp_interleave`` is retained to match the upstream DFlash ``ModelState.prepare_draft_inputs``
    keyword contract (single-request path enforces ``cp_size == 1``). Trailing buffer slices handle
    arbitrary ``max_num_reqs >= 1`` caller buffers uniformly.
    """
    del cp_interleave
    requests = input_batch.num_reqs if num_reqs_override is None else num_reqs_override
    if requests != 1 or cp_size != 1 or cp_rank != 0 or block_size <= 0:
        raise ValueError("Expected a single request with no context partitioning")
    if num_query_per_req < num_speculative_steps + int(not sample_from_anchor):
        raise ValueError("Draft query does not cover the requested sample positions")
    device = input_batch.positions.device
    stride = block_size if block_stride is None else block_stride

    def slots(pos: torch.Tensor, valid: torch.Tensor) -> torch.Tensor:
        pages = (pos // block_size).clamp(0, block_table.size(1) - 1)
        blocks = block_table[0].index_select(0, pages.long()).long()
        return torch.where(valid & (blocks != 0), blocks * stride + pos % block_size, PAD_SLOT_ID)

    # The scheduler's host length is an upper bound for adaptive verification.
    # Keep the actual end and rejection count on device for graph replay.
    count = int(input_batch.num_scheduled_tokens[0])
    end = input_batch.query_start_loc[1:2]
    valid_count = end - num_rejected[:1]
    if count:
        lane = torch.arange(count, device=device)
        live = lane < valid_count
        positions = input_batch.positions[:count]
        masked_positions = torch.where(live, positions, 0)
        scheduled = lane < end
        context_positions[:count].copy_(torch.where(scheduled, masked_positions, context_positions[:count]))
        context_slot_mapping[:count].copy_(
            torch.where(scheduled, slots(masked_positions, live), context_slot_mapping[:count])
        )
        last = positions.index_select(0, (valid_count - 1).clamp_min(0).long())
        start = torch.where(end > 0, last + (valid_count > 0).long(), 0)
    else:
        start = torch.zeros(1, device=device, dtype=torch.long)

    state = input_batch.idx_mapping[:1].long()
    bonus = torch.where(
        num_sampled[:1] > 0,
        last_sampled.reshape(-1).index_select(0, state),
        next_prefill_tokens.reshape(-1).index_select(0, state).long(),
    )
    width = min(num_query_per_req, max_num_tokens)
    query = start + torch.arange(width, device=device)
    input_buffers.input_ids[:width].fill_(parallel_drafting_token_id)
    if width:
        input_buffers.input_ids[:1].copy_(bonus)
    input_buffers.positions[:width].copy_(query.clamp_max(max_model_len - 1))
    query_slot_mapping[:width].copy_(slots(query, query < max_model_len))
    query_slot_mapping[width:max_num_tokens].fill_(PAD_SLOT_ID)
    input_buffers.query_start_loc[:1].zero_()
    input_buffers.query_start_loc[1 : max_num_reqs + 1].fill_(num_query_per_req)
    input_buffers.seq_lens[:1].copy_((start + num_query_per_req).clamp_max(max_model_len))
    input_buffers.seq_lens[1:max_num_reqs].zero_()

    num_steps = num_speculative_steps
    sample = torch.arange(num_steps, device=device)
    sample_indices[:num_steps].copy_(sample + int(not sample_from_anchor))
    sample_pos[:num_steps].copy_(start + sample + 1)
    sample_idx_mapping[:num_steps].copy_(state.expand(num_steps))
    sample_indices[num_steps : max_num_reqs * num_steps].zero_()
    sample_pos[num_steps : max_num_reqs * num_steps].zero_()
    sample_idx_mapping[num_steps : max_num_reqs * num_steps].fill_(_INVALID_REQ_IDX)
    for dst, src in ((temperature, input_temperature), (seeds, input_seeds)):
        dst.index_copy_(0, state, src.index_select(0, state))
