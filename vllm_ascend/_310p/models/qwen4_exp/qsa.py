# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Ascend project

"""Eager paged GQA for the QSA range where every visible token is selected."""

import torch


def dense_paged_qsa(
    query,
    key,
    value,
    cache,
    output,
    metadata,
    index_metadata,
    scale,
    token_budget,
    *,
    share_request_kv=False,
):
    num_tokens = metadata.num_actual_tokens
    requests = index_metadata.token_to_req[:num_tokens].cpu().tolist()
    positions = index_metadata.logical_positions[:num_tokens].cpu().tolist()
    if any(pos >= token_budget for pos in positions):
        raise ValueError("310P dense QSA requires the sequence to fit the indexer budget")
    key_cache, value_cache = cache
    page_size = key_cache.shape[1]
    slots = metadata.slot_mapping[:num_tokens].long()
    rows = (slots >= 0).nonzero().flatten()
    live_slots = slots.index_select(0, rows)
    pages, offsets = live_slots // page_size, live_slots % page_size
    key_cache[pages, offsets] = key.index_select(0, rows)
    value_cache[pages, offsets] = value.index_select(0, rows)

    output.zero_()
    if share_request_kv:
        first = 0
        while first < num_tokens:
            request = requests[first]
            last = first + 1
            while last < num_tokens and requests[last] == request:
                last += 1
            if request >= 0:
                _dense_request(
                    query,
                    output,
                    key_cache,
                    value_cache,
                    metadata.block_table[request],
                    page_size,
                    positions,
                    first,
                    last,
                    scale,
                )
            first = last

        return

    repeats = query.shape[1] // key_cache.shape[2]
    for row, (request, position) in enumerate(zip(requests, positions, strict=True)):
        if request < 0 or position < 0:
            continue
        indices = torch.arange(position + 1, device=query.device)
        pages = metadata.block_table[request, indices // page_size].long()
        offsets = indices % page_size
        keys = key_cache[pages, offsets].repeat_interleave(repeats, dim=1).transpose(0, 1)
        values = value_cache[pages, offsets].repeat_interleave(repeats, dim=1).transpose(0, 1)
        q = query[row].unsqueeze(1)
        scores = torch.bmm(q * scale, keys.transpose(1, 2)).float()
        probabilities = scores.softmax(dim=-1).to(values.dtype)
        output[row].copy_(torch.bmm(probabilities, values).squeeze(1))


def _dense_request(query, output, key_cache, value_cache, table, page_size, positions, first, last, scale):
    """Share one paged K/V gather across a block of queries from the same request."""
    for start in range(first, last, 64):
        end = min(start + 64, last)
        row_positions = positions[start:end]
        width = max(row_positions) + 1
        if not width:
            continue
        columns = torch.arange(width, device=query.device)
        pages = table[columns // page_size].long()
        offsets = columns % page_size
        keys = key_cache[pages, offsets].transpose(0, 1)
        values = value_cache[pages, offsets].transpose(0, 1)
        row_pos = torch.tensor(row_positions, dtype=torch.int32, device=query.device)
        allowed = columns[None, :] <= row_pos[:, None]
        _shared_key_attention(query[start:end], keys, values, allowed, output[start:end], scale)
        if min(row_positions) < 0:
            output[start:end].masked_fill_(row_pos[:, None, None] < 0, 0)


def _shared_key_attention(query, keys, values, allowed, output, scale):
    rows, _, dim = query.shape
    kv_heads = keys.shape[0]
    queries = query.reshape(rows, kv_heads, -1, dim).transpose(0, 1).flatten(1, 2)
    scores = torch.bmm(queries * scale, keys.transpose(1, 2)).float()
    scores = scores.reshape(kv_heads, rows, -1, keys.shape[1])
    scores.masked_fill_(~allowed[None, :, None, :], torch.finfo(scores.dtype).min)
    weights = scores.softmax(dim=-1).to(values.dtype).flatten(1, 2)
    attended = torch.bmm(weights, values).reshape(kv_heads, rows, -1, dim)
    output.copy_(attended.transpose(0, 1).reshape_as(output))


def graph_paged_qsa(query, key, value, cache, output, inputs, scale):
    """Fixed decode batch with GQA and a causal mask per request."""
    slots, indices, visible = inputs
    key_cache, value_cache = (tensor.flatten(0, 1) for tensor in cache)
    key_cache.index_copy_(0, slots, key)
    value_cache.index_copy_(0, slots, value)
    # The batch dimension is fixed by the captured descriptor. Keep each
    # gather small so scratch memory scales with one context window at a time.
    for row in range(query.shape[0]):
        keys = key_cache.index_select(0, indices[row]).transpose(0, 1)
        values = value_cache.index_select(0, indices[row]).transpose(0, 1)
        q = query[row].reshape(keys.shape[0], -1, keys.shape[-1])
        scores = torch.bmm(q * scale, keys.transpose(1, 2)).float()
        scores = scores.masked_fill(~visible[row], float("-inf"))
        result = torch.bmm(scores.softmax(dim=-1).to(values.dtype), values)
        output[row].copy_(result.reshape_as(output[row]))
