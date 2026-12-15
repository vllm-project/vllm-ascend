# SPDX-License-Identifier: Apache-2.0
"""Device-tensor DSpark metadata preparation for 310P without Triton."""

import torch


def prepare_dspark_inputs_310(
    *, next_token_ids_ptr, target_positions_ptr, context_slot_mapping_ptr,
    out_input_ids_ptr, out_context_positions_ptr, out_query_positions_ptr,
    out_context_slot_mapping_ptr, out_query_slot_mapping_ptr, out_token_indices_ptr,
    block_table_ptr, block_table_stride, query_start_loc_ptr, seq_lens_ptr,
    num_rejected_tokens_ptr, parallel_drafting_token_id, block_size,
    num_query_per_req, num_speculative_tokens, total_input_tokens, batch_size,
    HAS_NUM_REJECTED=False, SAMPLE_FROM_ANCHOR=False,
):
    """Match the shared input kernel's accepted-context and target-position semantics."""
    # Text-only Qwen targets may expose the three MRoPE position planes.
    if target_positions_ptr.ndim == 2:
        target_positions_ptr = target_positions_ptr[0]
    out_context_positions_ptr[:total_input_tokens].copy_(target_positions_ptr[:total_input_tokens])
    out_context_slot_mapping_ptr[:total_input_tokens].copy_(context_slot_mapping_ptr[:total_input_tokens])
    ends = query_start_loc_ptr[1 : batch_size + 1]
    lengths = seq_lens_ptr[:batch_size]
    if HAS_NUM_REJECTED:
        rejected = num_rejected_tokens_ptr[:batch_size]
        ends = ends - rejected
        lengths = lengths - rejected
    last_positions = target_positions_ptr.index_select(0, (ends - 1).long())
    offsets = torch.arange(num_query_per_req, dtype=lengths.dtype, device=lengths.device)
    positions = last_positions[:, None] + offsets[None, :] + 1
    count = batch_size * num_query_per_req
    out_query_positions_ptr[:count].copy_(positions.flatten())
    cache_positions = lengths[:, None] + offsets[None, :]
    block_indices = torch.div(cache_positions, block_size, rounding_mode="floor").long()
    blocks = block_table_ptr[:batch_size].gather(1, block_indices)
    slots = blocks * block_size + cache_positions.remainder(block_size)
    out_query_slot_mapping_ptr[:count].copy_(slots.flatten())
    input_ids = out_input_ids_ptr[:count].view(batch_size, num_query_per_req)
    input_ids.fill_(parallel_drafting_token_id)
    input_ids[:, 0].copy_(next_token_ids_ptr[:batch_size])
    indices = torch.arange(count, dtype=out_token_indices_ptr.dtype, device=out_token_indices_ptr.device)
    indices = indices.view(batch_size, num_query_per_req)
    sampled = indices[:, :num_speculative_tokens] if SAMPLE_FROM_ANCHOR else indices[:, 1:]
    out_token_indices_ptr[: batch_size * num_speculative_tokens].copy_(sampled.flatten())
