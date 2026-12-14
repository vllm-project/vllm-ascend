# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Ascend project
"""Torch reference for paged Qwen4 QSA on 310P."""

import math

import torch

from vllm_ascend.ascend_config import get_ascend_config

_SPARSE_ROWS_PER_TILE = 8


def _page_major_index_cache(cache):
    """Expose the physical manager page as [blocks, states, 1, dim]."""
    if cache.shape[1] == 1:
        cache = cache.transpose(1, 2)
    if cache.shape[2] != 1:
        raise ValueError(f"Expected a single QSA indexer K head, got {cache.shape}.")
    return cache


def _live_slots(slots):
    live = (slots >= 0).nonzero().flatten()
    return live, slots.index_select(0, live)


def _write_graph_slots(cache, slots, rows):
    """Write through physical pages, including views with gaps between pages."""
    width = cache.shape[1]
    if cache.shape[0] == 1 or cache.stride(0) == width * cache.stride(1):
        cache.view(-1, *cache.shape[2:]).index_copy_(0, slots, rows)
    else:
        cache[slots // width, slots % width] = rows


def _write_slots(cache, mapping, rows):
    live, slots = mapping
    _write_graph_slots(cache, slots, rows.index_select(0, live))


def _update_indexer(indexer, hidden, positions, raw, compressed, starts, logical):
    query, token_key = indexer.project_qk(hidden, positions)
    ratio = indexer.compress_ratio
    raw_cache = _page_major_index_cache(indexer.raw_key_cache.key_cache)
    rope_cache = indexer.raw_key_cache.rope_position_cache
    if rope_cache is not None:
        rope_cache = _page_major_index_cache(rope_cache)
    group_cache = _page_major_index_cache(indexer.compressed_key_cache.kv_cache)
    group_page_size = group_cache.shape[1]
    if positions.ndim == 1:
        position_rows = positions[:, None].expand(-1, 3)
    else:
        position_rows = positions.transpose(0, 1)
    device = hidden.device
    for req, (first, stop) in enumerate(zip(starts[:-1], starts[1:])):
        if first == stop:
            continue
        start_pos = logical[first]
        first_close = first + (-start_pos - 1) % ratio
        raw_page = raw.block_table[req, 0].long()
        if first_close < stop:
            closes = torch.arange(first_close, stop, ratio, device=device)
            begin = (closes - ratio + 1)[:, None]
            rows = begin + torch.arange(ratio, device=device)
            ring_cols = (rows - first + start_pos) % raw_cache.shape[1]
            live = token_key.index_select(0, rows.clamp_min(first).flatten())
            history = raw_cache.index_select(0, raw_page.reshape(1)).squeeze(0)
            history = history.index_select(0, ring_cols.flatten())
            joined = torch.where((rows >= first).flatten()[:, None, None], live, history)
            pooled = joined.reshape(closes.numel(), ratio, 1, indexer.index_head_dim)
            pooled = pooled.float().mean(dim=1).to(token_key.dtype)
            first_rows = begin.flatten()
            first_axis = position_rows.index_select(0, first_rows.clamp_min(first))
            if first_close - ratio + 1 < first:
                if rope_cache is None:
                    group_start = raw.logical_positions.index_select(0, closes) - (ratio - 1)
                    old_axis = group_start[:, None]
                else:
                    rope_rows = rope_cache.index_select(0, raw_page.reshape(1)).squeeze(0)
                    old_axis = rope_rows.index_select(0, ring_cols[:, 0].contiguous()).squeeze(1)
                first_axis = torch.where((first_rows >= first)[:, None], first_axis, old_axis)
            group_key = indexer.normalize_compressed_keys(pooled, first_axis)
            group_ids = raw.logical_positions.index_select(0, closes) // ratio
            group_pages = compressed.block_table[req, group_ids // group_page_size].long()
            group_slots = group_pages * group_page_size + group_ids % group_page_size
            _write_slots(group_cache, _live_slots(group_slots), group_key)
        retained = max(first, stop - raw_cache.shape[1])
        raw_mapping = _live_slots(raw.slot_mapping[retained:stop].long())
        _write_slots(raw_cache, raw_mapping, token_key[retained:stop])
        if rope_cache is not None:
            _write_slots(rope_cache, raw_mapping, position_rows[retained:stop, None, :].contiguous())
    return query, group_cache


def _select_top_groups(scores: torch.Tensor, count: int) -> torch.Tensor:
    """Choose lower logical group IDs at the score cutoff."""
    # Columns are already in logical group order. Stable sorting keeps that
    # order for equal scores even when ACLGraph adds masked columns.
    return scores.argsort(dim=-1, descending=True, stable=True)[..., :count].contiguous()


def _selected_tokens(q, cache, table, query_pos, ratio, budget):
    visible = (query_pos + 1) // ratio
    group_count = int(visible[-1].item())
    if group_count <= budget // ratio:
        columns = torch.arange(int(query_pos[-1].item()) + 1, device=q.device)
        return columns.expand(q.shape[0], -1), columns[None, :] <= query_pos[:, None]
    groups = torch.arange(group_count, device=q.device)
    page_size = cache.shape[1]
    physical = table[groups // page_size].long()
    keys = cache[physical, groups % page_size, 0]
    scaled_query = q.reshape(-1, q.shape[-1]) * (1 / math.sqrt(q.shape[-1]))
    scores = (scaled_query @ keys.transpose(0, 1)).float()
    scores = scores.reshape(q.shape[0], q.shape[1], group_count).relu_().sum(dim=1)
    scores.masked_fill_(groups[None, :] >= visible[:, None], float("-inf"))
    count = budget // ratio
    best = _select_top_groups(scores, count)
    complete = best[..., None] * ratio + torch.arange(ratio, device=q.device)
    complete = complete.flatten(1)
    tail = visible[:, None] * ratio + torch.arange(ratio - 1, device=q.device)
    tokens = torch.cat((complete, tail), dim=1)
    valid_complete = (best < visible[:, None]).repeat_interleave(ratio, dim=1)
    valid_tail = tail <= query_pos[:, None]
    return tokens, torch.cat((valid_complete, valid_tail), dim=1)


def sparse_paged_qsa(
    indexer, hidden, positions, query, key, value, cache, output, main, raw, compressed, scale, budget
):
    """Update the raw and compressed caches, then score each causal sparse row."""
    tokens = raw.num_actual_tokens
    logical = raw.logical_positions[:tokens].cpu().tolist()
    starts = raw.query_start_loc.cpu().tolist()
    index_query, group_cache = _update_indexer(
        indexer, hidden[:tokens], positions[..., :tokens], raw, compressed, starts, logical
    )
    cache_k, cache_v = cache
    slots = _live_slots(main.slot_mapping[:tokens].long())
    _write_slots(cache_k, slots, key[:tokens])
    _write_slots(cache_v, slots, value[:tokens])
    page_size = cache_k.shape[1]
    ratio = indexer.compress_ratio
    output.zero_()
    for req, (first, stop) in enumerate(zip(starts[:-1], starts[1:])):
        last_dense = min(stop, first + max(0, budget - logical[first])) if first < stop else first
        if first < last_dense:
            from .qsa import _dense_request

            _dense_request(
                query, output, cache_k, cache_v, main.block_table[req], page_size, logical, first, last_dense, scale
            )
        if last_dense < stop and get_ascend_config().enable_native_sparse_attention:
            from .qsa_native import native_attention, select_groups

            for start in range(last_dense, stop, 1024):
                end = min(start + 1024, stop)
                visible = raw.logical_positions[start:end] + 1
                length = logical[end - 1] + 1
                selected = select_groups(
                    index_query[start:end], group_cache, compressed.block_table[req], visible, length
                )
                output[start:end].copy_(
                    native_attention(
                        query[start:end], cache_k, cache_v, main.block_table[req], selected, visible, scale, length
                    )
                )
            continue
        for start in range(last_dense, stop, _SPARSE_ROWS_PER_TILE):
            end = min(start + _SPARSE_ROWS_PER_TILE, stop)
            query_positions = raw.logical_positions[start:end].long()
            indices, valid = _selected_tokens(
                index_query[start:end],
                group_cache,
                compressed.block_table[req],
                query_positions,
                ratio,
                budget,
            )
            safe = torch.minimum(indices, query_positions[:, None])
            pages = main.block_table[req, safe // page_size].long()
            offsets = safe % page_size
            q_rows, width = safe.shape
            cache_shape = (q_rows, width, cache_k.shape[2], cache_k.shape[3])
            keys = cache_k[pages.flatten(), offsets.flatten()].reshape(cache_shape).transpose(1, 2)
            values = cache_v[pages.flatten(), offsets.flatten()].reshape(cache_shape).transpose(1, 2)
            rows, kv_heads, width, dim = keys.shape
            q = query[start:end].reshape(rows * kv_heads, -1, dim)
            logits = torch.bmm(q * scale, keys.reshape(-1, width, dim).transpose(1, 2)).float()
            logits = logits.reshape(rows, kv_heads, -1, width)
            logits.masked_fill_(~valid[:, None, None, :], float("-inf"))
            probs = logits.softmax(dim=-1).to(values.dtype).flatten(0, 1)
            result = torch.bmm(probs, values.reshape(-1, width, dim))
            output[start:end].copy_(result.reshape_as(output[start:end]))


def graph_sparse_paged_qsa(indexer, hidden, positions, query, key, value, cache, output, inputs, scale, budget):
    """Single-query decode with fixed cache gathers and a device-side sparse mask."""
    if isinstance(inputs[0], tuple):
        if len(inputs[0]) == 6:
            # Both 310P Metadata operators accept up to 32 independent requests.
            for start in range(0, len(inputs), 32):
                span = slice(start, start + 32)
                chunk = inputs[span]
                schedule = chunk[0][-1]
                if "maps" not in schedule:
                    schedule["maps"] = tuple(torch.cat(parts) for parts in zip(*(row[:5] for row in chunk)))
                graph_sparse_paged_qsa(
                    indexer,
                    hidden[span],
                    positions[..., span].contiguous(),
                    query[span],
                    key[span],
                    value[span],
                    cache,
                    output[span],
                    (*schedule["maps"], schedule),
                    scale,
                    budget,
                )
            return
        # Unroll at capture. Each request owns its physical maps and per-layer schedule.
        for row, buffers in enumerate(inputs):
            span = slice(row, row + 1)
            graph_sparse_paged_qsa(
                indexer,
                hidden[span],
                positions[..., span].contiguous(),
                query[span],
                key[span],
                value[span],
                cache,
                output[span],
                buffers,
                scale,
                budget,
            )
        return
    pos, raw_page, main_slot, kv_rows, group_rows = inputs[:5]
    ratio = indexer.compress_ratio
    raw = _page_major_index_cache(indexer.raw_key_cache.key_cache)
    groups = _page_major_index_cache(indexer.compressed_key_cache.kv_cache)
    ring_width = raw.shape[1]
    raw = raw.flatten(0, 1)
    group_pages = groups
    if len(inputs) == 6:
        from .native_qsa_prepare import native_slots, rope_schedule

        group_start, history_slots, completed, group_slot, raw_slot = native_slots(inputs, ratio, ring_width)
        with rope_schedule(inputs[-1]):
            index_query, token_key = indexer.project_qk(hidden, positions)
    else:
        index_query, token_key = indexer.project_qk(hidden, positions)
        group_start = pos - (ratio - 1)
        offsets = torch.arange(ratio - 1, device=pos.device)
        history_slots = raw_page * ring_width + (group_start + offsets) % ring_width
    history = raw.index_select(0, history_slots)
    batch = pos.numel()
    history = history.view(batch, ratio - 1, *token_key.shape[1:])
    pool = getattr(torch.ops._C_ascend, "qwen4_qsa_pool_310", None)
    if (
        len(inputs) == 6
        and pool is not None
        and history.shape == (1, 3, 1, 128)
        and token_key.shape == (1, 1, 128)
        and token_key.device.type == "npu"
        and token_key.dtype == history.dtype == torch.float16
        and token_key.is_contiguous()
        and history.is_contiguous()
    ):
        pooled = pool(history, token_key)
    else:
        pooled = torch.cat((history, token_key[:, None]), dim=1).float().mean(1).to(token_key.dtype)
    rope_cache = indexer.raw_key_cache.rope_position_cache
    position_row = positions.reshape(-1, 1).expand(-1, 3) if positions.ndim == 1 else positions.T
    if rope_cache is None:
        anchor = group_start[:, None].clamp_min(0)
    else:
        rope_cache = _page_major_index_cache(rope_cache).flatten(0, 1)
        anchor = rope_cache.index_select(0, history_slots[:: ratio - 1].contiguous()).squeeze(1)
    if len(inputs) == 6:
        with rope_schedule(inputs[-1]):
            compressed_key = indexer.normalize_compressed_keys(pooled, anchor)
    else:
        compressed_key = indexer.normalize_compressed_keys(pooled, anchor)
        completed = ((pos + 1) % ratio == 0).view(1, 1, 1)
        group_index = (pos // ratio).clamp_max(group_rows.numel() - 1)
        group_slot = group_rows.index_select(0, group_index)
        raw_slot = raw_page * ring_width + pos % ring_width
    commit = getattr(torch.ops._C_ascend, "qwen4_qsa_commit_310", None)
    committed = (
        len(inputs) == 6
        and commit is not None
        and batch == 1
        and ratio == 4
        and key.device.type == "npu"
        and key.numel() == value.numel() == 256
        and compressed_key.numel() == 128
        and group_pages.shape[2:] == (1, 128)
        and all(t.shape[2:] == (1, 256) for t in cache)
        and all(
            t.dtype == torch.float16 and t.is_contiguous() for t in (key, value, compressed_key, group_pages, *cache)
        )
        and all(t.dtype == torch.int64 and t.is_contiguous() for t in (pos, main_slot, group_slot))
    )
    if committed:
        commit(
            pos,
            main_slot,
            group_slot,
            compressed_key,
            key,
            value,
            group_pages.view(-1, 128),
            cache[0].view(-1, 256),
            cache[1].view(-1, 256),
        )
    else:
        group_width = group_pages.shape[1]
        if group_pages.shape[0] == 1 or group_pages.stride(0) == group_width * group_pages.stride(1):
            previous = group_pages.view(-1, *group_pages.shape[2:]).index_select(0, group_slot)
        else:
            previous = group_pages[group_slot // group_width, group_slot % group_width]
        group_value = torch.where(completed, compressed_key, previous)
        _write_graph_slots(group_pages, group_slot, group_value)
    if len(inputs) == 6:
        from .qsa_native import native_decode

        native_decode(
            indexer,
            inputs,
            index_query,
            token_key,
            position_row,
            raw_slot,
            query,
            key,
            value,
            cache,
            output,
            scale,
            committed=committed,
        )
        return
    groups = group_pages.flatten(0, 1)
    raw.index_copy_(0, raw_slot, token_key)
    if rope_cache is not None:
        rope_cache.index_copy_(0, raw_slot, position_row[:, None, :].to(rope_cache.dtype))

    cols = torch.arange(group_rows.numel(), device=pos.device)
    group_keys = groups.index_select(0, group_rows).squeeze(1)
    scaled_index = index_query.flatten(0, 1) * (1 / math.sqrt(index_query.shape[-1]))
    scores = (scaled_index @ group_keys.T).float().relu().sum(dim=0)
    visible = (pos + 1) // ratio
    scores.masked_fill_(cols >= visible, float("-inf"))
    topk = budget // ratio
    best = _select_top_groups(scores, topk)
    best = torch.where(visible <= topk, cols[:topk], best)
    offsets = torch.arange(ratio, device=pos.device)
    complete = (best[:, None] * ratio + offsets).flatten()
    tail = visible * ratio + offsets[: ratio - 1]
    selected = torch.cat((complete, tail))
    valid = torch.cat(((best[:, None] < visible).expand(-1, ratio).flatten(), tail <= pos))
    slots = kv_rows.index_select(0, torch.minimum(selected, pos))
    from .qsa import graph_paged_qsa

    graph_paged_qsa(query, key, value, cache, output, (main_slot, slots[None], valid[None]), scale)
