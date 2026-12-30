# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.

"""Greedy verification of draft tokens, as plain PyTorch.

Hardware- and runner-neutral: these are the PyTorch fallbacks for 310P Model
Runner V2. They live under the V2 worker so that shared code does not depend on a
runner implementation.
"""

import torch


def rejection_greedy_sample_spec_len_1_pytorch(
    output_token_ids,  # [batch_size, 2]
    draft_token_ids,  # [num_tokens]
    target_argmax,  # [num_tokens]
    bonus_token_ids,  # [batch_size]
):
    batch_size = output_token_ids.size(0)
    num_tokens = draft_token_ids.size(0)
    assert batch_size == num_tokens
    accept_req_mask = draft_token_ids == target_argmax
    output_token_ids[:, 0] = target_argmax
    bonus_token_ids = bonus_token_ids.squeeze(1)
    output_token_ids[:, 1] = torch.where(accept_req_mask, bonus_token_ids, output_token_ids[:, 1])


def rejection_greedy_sample_pytorch(
    output_token_ids,  # [batch_size, max_spec_len + 1]
    cu_num_draft_tokens,  # [batch_size]
    draft_token_ids,  # [num_tokens]
    target_argmax,  # [num_tokens]
    bonus_token_ids,  # [batch_size]
    draft_tokens_per_req,  # [batch_size], list
    max_spec_len,
    is_greedy=None,  # [batch_size] or None
):
    batch_size = output_token_ids.size(0)
    num_tokens = draft_token_ids.size(0)
    device = output_token_ids.device
    draft_counts_list = list(draft_tokens_per_req)
    if draft_counts_list and min(draft_counts_list) == max(draft_counts_list):
        draft_tokens_per_req = torch.full((batch_size,), draft_counts_list[0], dtype=torch.long, device=device)
    elif batch_size > 0:
        cu_long = cu_num_draft_tokens.to(torch.long)
        prev = torch.nn.functional.pad(cu_long[:-1], (1, 0), value=0)
        draft_tokens_per_req = cu_long - prev
    else:
        draft_tokens_per_req = torch.empty((0,), dtype=torch.long, device=device)
    if is_greedy is None:
        is_greedy = torch.ones(batch_size, dtype=torch.bool, device=device)

    start_indices = cu_num_draft_tokens - draft_tokens_per_req
    copy_indices = torch.arange(max_spec_len + 1, device=device).expand(batch_size, -1)

    if num_tokens == 0 or max_spec_len == 0:
        first_mismatch_pos_per_req = torch.zeros(batch_size, dtype=torch.long, device=device)
    else:
        req_ids = torch.arange(batch_size, device=device)
        if draft_counts_list and min(draft_counts_list) == max(draft_counts_list):
            token_req_ids = req_ids.repeat_interleave(draft_counts_list[0])
        else:
            token_req_ids = torch.repeat_interleave(req_ids, draft_tokens_per_req, output_size=num_tokens)
        token_positions = torch.arange(num_tokens, device=device) - start_indices[token_req_ids]

        # Find the first mismatch position of each request (branchless, zero D2H sync).
        mismatch_global = draft_token_ids != target_argmax
        # [bs, max_spec_len]
        pos_matrix = torch.full((batch_size, max_spec_len), -1, dtype=torch.long, device=device)
        pos_matrix.index_put_((token_req_ids, token_positions), token_positions)
        mismatch_matrix = torch.full((batch_size, max_spec_len), False, dtype=torch.bool, device=device)
        mismatch_matrix.index_put_((token_req_ids, token_positions), mismatch_global)
        mismatch_positions = torch.where(mismatch_matrix, pos_matrix, max_spec_len * 2)
        first_mismatch_pos_per_req, _ = torch.min(mismatch_positions, dim=1)
        no_mismatch_mask = first_mismatch_pos_per_req == max_spec_len * 2
        first_mismatch_pos_per_req = torch.where(no_mismatch_mask, draft_tokens_per_req, first_mismatch_pos_per_req)

        # Copy matched target tokens into output without boolean-mask NonZero syncs.
        copy_len = torch.minimum(first_mismatch_pos_per_req + 1, draft_tokens_per_req)
        copy_mask = copy_indices < copy_len.unsqueeze(1)
        greedy_mask = is_greedy.unsqueeze(1)
        final_copy_mask = copy_mask & greedy_mask
        global_idx = start_indices.unsqueeze(1) + copy_indices
        safe_idx = global_idx.clamp(min=0, max=num_tokens - 1)
        gathered = target_argmax[safe_idx].to(output_token_ids.dtype)
        output_token_ids.copy_(torch.where(final_copy_mask, gathered, output_token_ids))
    # Fill bonus token without `if torch.any(needs_bonus)` host sync.
    needs_bonus = is_greedy & (first_mismatch_pos_per_req >= draft_tokens_per_req)
    bonus_col_mask = (copy_indices == draft_tokens_per_req.unsqueeze(1)) & needs_bonus.unsqueeze(1)
    bonus_vals = bonus_token_ids.reshape(batch_size, 1).to(output_token_ids.dtype)
    output_token_ids.copy_(torch.where(bonus_col_mask, bonus_vals, output_token_ids))
