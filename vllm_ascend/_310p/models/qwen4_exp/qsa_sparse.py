# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Ascend project
"""Paged Qwen4 sparse QSA and shared attention routines on 310P."""

import math

import torch

from vllm_ascend.quantization.prepared_linear_input import PreparedLinearInput

from .native_decode_schedule import (
    GBSA_PAGE,
    GROUP_SIZE,
    INDEXER_HEAD_DIM,
    INDEXER_Q_HEADS,
    MAIN_HEAD_DIM,
    MAX_NATIVE_BATCH,
    MAX_NATIVE_CONTEXT,
    TOPK,
    supports_native_heads,
)
from .native_ops import transformer_ops, union_op
from .qsa_cache import (
    _live_slots,
    _page_major_index_cache,
    _supports_direct_main_pages,
    _write_graph_slots,
    _write_slots,
)
from .qsa_inputs import QSADecodeBatch, TorchKVSelection

_SPARSE_ROWS_PER_TILE = 8


def _input_rows(hidden, span):
    if isinstance(hidden, PreparedLinearInput):
        assert hidden.scale is not None
        return type(hidden)(hidden.quantized[span], hidden.scale[span], hidden.output_dtype)
    return hidden[span]


def _dense_request(
    query, output, key_cache, value_cache, table, page_size, positions, device_positions, first, last, scale
):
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
        row_pos = device_positions[start:end]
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


def _torch_paged_attention(query, key, value, cache, output, inputs, scale):
    """Fixed decode batch with GQA and a causal mask per request."""
    slots, indices, visible = inputs.slots, inputs.indices, inputs.visible
    _write_graph_slots(cache[0], slots, key)
    _write_graph_slots(cache[1], slots, value)
    key_cache, value_cache = (tensor.flatten(0, 1) for tensor in cache)
    # Bound gather scratch for large captured batches. Each row retains its
    # own visibility mask, including MTP verification and padding rows.
    heads, dim = key_cache.shape[-2:]
    width = indices.shape[1]
    bytes_per_row = 2 * width * heads * dim * key_cache.element_size()
    tile = max(1, (16 * 1024**2) // bytes_per_row)
    for start in range(0, query.shape[0], tile):
        span = slice(start, start + tile)
        selected = indices[span].flatten()
        rows = indices[span].shape[0]
        keys = key_cache.index_select(0, selected).view(rows, width, heads, dim).transpose(1, 2)
        values = value_cache.index_select(0, selected).view(rows, width, heads, dim).transpose(1, 2)
        _batched_attention(query[span], keys, values, visible[span], output[span], scale)


def _rope_cache(indexer):
    cache = indexer.raw_key_cache.rope_position_cache
    if cache is None and getattr(getattr(indexer, "rotary_emb", None), "mrope_section", None):
        raise ValueError("310P QSA MRoPE requires cached three-axis positions for cross-step groups")
    return cache


def _update_indexer(indexer, hidden, positions, raw, compressed, starts, logical):
    query, token_key = indexer.project_qk(hidden, positions)
    ratio = indexer.compress_ratio
    raw_cache = _page_major_index_cache(indexer.raw_key_cache.key_cache)
    rope_cache = _rope_cache(indexer)
    if rope_cache is not None:
        rope_cache = _page_major_index_cache(rope_cache)
    group_cache = _page_major_index_cache(indexer.compressed_key_cache.kv_cache)
    group_page_size = group_cache.shape[1]
    if positions.ndim == 1:
        position_rows = positions[:, None].expand(-1, 3)
    else:
        position_rows = positions.transpose(0, 1)
    device = token_key.device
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


def _group_scores(query, keys, columns, visible):
    """Score in logical group order, preserving FP16 matmul and FP32 head reduction."""
    scaled = query.flatten(0, 1) * (1 / math.sqrt(query.shape[-1]))
    scores = (scaled @ keys.T).float().view(query.shape[0], query.shape[1], -1).relu_().sum(dim=1)
    return scores.masked_fill_(columns[None, :] >= visible[:, None], float("-inf"))


def _selected_tokens(q, cache, table, query_pos, ratio, budget, last_position):
    visible = (query_pos + 1) // ratio
    # The shared host layout already contains this tile boundary.
    group_count = (last_position + 1) // ratio
    if group_count <= budget // ratio:
        columns = torch.arange(last_position + 1, device=q.device)
        return columns.expand(q.shape[0], -1), columns[None, :] <= query_pos[:, None]
    groups = torch.arange(group_count, device=q.device)
    page_size = cache.shape[1]
    physical = table[groups // page_size].long()
    keys = cache[physical, groups % page_size, 0]
    scores = _group_scores(q, keys, groups, visible)
    count = budget // ratio
    best = _select_top_groups(scores, count)
    return _expand_visible_groups(best, query_pos, visible, ratio)


def _expand_visible_groups(best, positions, visible, ratio):
    """Expand complete groups and append the causal tail for each query."""
    visible = visible[:, None]
    offsets = torch.arange(ratio, device=positions.device)
    complete = (best[..., None] * ratio + offsets).flatten(1)
    tail = visible * ratio + offsets[: ratio - 1]
    valid = (best < visible)[..., None].expand(-1, -1, ratio).flatten(1)
    return torch.cat((complete, tail), dim=1), torch.cat((valid, tail <= positions[:, None]), dim=1)


def _host_layout(raw):
    # Use the actual device boundaries, including adaptive verification updates.
    tokens = raw.num_actual_tokens
    positions = raw.logical_positions[:tokens]
    offsets = raw.query_start_loc
    if positions.device.type == "npu" and positions.device == offsets.device:
        packed = torch.cat((positions, offsets)).cpu()
        positions, offsets = packed[:tokens], packed[tokens:]
    logical = positions.cpu().tolist()
    starts = [min(offset, tokens) for offset in offsets.cpu().tolist()]
    return logical, starts


def _native_suffix(
    query, cache, output, main, raw, compressed, index_query, group_cache, req, start, stop, logical, scale, mode
):
    """LI infers causal positions backwards from the final KV length of each tile."""
    from .qsa_native import native_attention, select_groups

    table = compressed.block_table[req]
    if stop - start > 1024:
        from .qsa_native import prepare_index_pages

        # All keys are already written. Each LI call still gets its own
        # causal boundary and sees only the prefix of the prepared table.
        group_cache, table = prepare_index_pages(group_cache, table, logical[stop - 1] + 1)
    for first in range(start, stop, 1024):
        end = min(first + 1024, stop)
        visible = raw.logical_positions[first:end] + 1
        length = logical[end - 1] + 1
        selected = select_groups(index_query[first:end], group_cache, table, visible, length)
        kwargs = {"union": True} if mode == "union" and end - first > 1 else {}
        output[first:end].copy_(
            native_attention(
                query[first:end], *cache, main.block_table[req], selected, visible, scale, length, **kwargs
            )
        )


def supports_native_selection(budget: int, ratio: int) -> bool:
    # Native LI selects a fixed number of groups in both eager and graph mode.
    return budget == TOPK * GROUP_SIZE and ratio == GROUP_SIZE


def _supports_native_layout(query, cache, index_query, scale):
    return (
        query.dtype == index_query.dtype == cache[0].dtype == cache[1].dtype == torch.float16
        and query.shape[-1] == MAIN_HEAD_DIM
        and index_query.shape[1:] == (INDEXER_Q_HEADS, INDEXER_HEAD_DIM)
        and supports_native_heads(query.shape[1], cache[0].shape[2], cache[0].shape[-1], scale)
        and _supports_direct_main_pages(cache, GBSA_PAGE)
    )


def _prefill_mode(indexer, budget, logical, start, stop):
    if (
        supports_native_selection(budget, indexer.compress_ratio)
        and logical[stop - 1] < MAX_NATIVE_CONTEXT
        and transformer_ops()
        and logical[start:stop] == list(range(logical[start], logical[start] + stop - start))
    ):
        return "union" if stop - start > 1 and union_op() is not None else "standard"
    return None


def eager_paged_qsa(indexer, hidden, positions, query, key, value, cache, output, main, raw, compressed, scale, budget):
    """Share paged KV writes and causal attention across short and long contexts."""
    tokens = raw.num_actual_tokens
    if hasattr(raw, "qsa_310_host_layout"):
        # The first layer materializes the shared raw metadata lazily.
        if raw.qsa_310_host_layout is None:
            raw.qsa_310_host_layout = _host_layout(raw)
        logical, starts = raw.qsa_310_host_layout
    else:
        logical, starts = _host_layout(raw)
    # Only configurations that can select groups need to maintain indexer history.
    if compressed is not None:
        index_query, group_cache = _update_indexer(
            indexer, _input_rows(hidden, slice(tokens)), positions[..., :tokens], raw, compressed, starts, logical
        )
    elif any(pos >= budget for pos in logical):
        raise ValueError("310P dense QSA requires the sequence to fit the indexer budget")
    cache_k, cache_v = cache
    slots = _live_slots(main.slot_mapping[:tokens].long())
    _write_slots(cache_k, slots, key[:tokens])
    _write_slots(cache_v, slots, value[:tokens])
    page_size = cache_k.shape[1]
    output.zero_()
    phases = getattr(main, "qsa_310_is_prefilling", None)
    native_layout = (
        compressed is not None and phases is not None and _supports_native_layout(query, cache, index_query, scale)
    )
    for req, (first, stop) in enumerate(zip(starts[:-1], starts[1:])):
        if first >= stop:
            continue
        last_dense = stop if compressed is None else min(stop, first + max(0, budget - logical[first]))
        mode = None
        if native_layout and req < len(phases):
            if phases[req] and last_dense < stop and getattr(main, "qsa_310_allow_prefill", False):
                mode = _prefill_mode(indexer, budget, logical, last_dense, stop)
            elif (
                not phases[req]
                and stop == first + 1
                and req < getattr(raw, "num_decodes", 0)
                and getattr(main, "qsa_310_allow_native_decode", False)
                and supports_native_selection(budget, indexer.compress_ratio)
                and GROUP_SIZE - 1 <= logical[first] < MAX_NATIVE_CONTEXT
            ):
                mode = "standard"
                last_dense = first
        if first < last_dense:
            _dense_request(
                query,
                output,
                cache_k,
                cache_v,
                main.block_table[req],
                page_size,
                logical,
                raw.logical_positions,
                first,
                last_dense,
                scale,
            )
        if mode:
            _native_suffix(
                query,
                cache,
                output,
                main,
                raw,
                compressed,
                index_query,
                group_cache,
                req,
                last_dense,
                stop,
                logical,
                scale,
                mode,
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
                indexer.compress_ratio,
                budget,
                logical[end - 1],
            )
            _attend_selected(
                query[start:end],
                cache,
                output[start:end],
                main.block_table[req],
                torch.minimum(indices, query_positions[:, None]),
                valid,
                scale,
            )


def _attend_selected(query, cache, output, table, safe, valid, scale):
    cache_k, cache_v = cache
    page_size = cache_k.shape[1]
    pages = table[safe // page_size].long()
    offsets = safe % page_size
    q_rows, width = safe.shape
    cache_shape = (q_rows, width, cache_k.shape[2], cache_k.shape[3])
    keys = cache_k[pages.flatten(), offsets.flatten()].reshape(cache_shape).transpose(1, 2)
    values = cache_v[pages.flatten(), offsets.flatten()].reshape(cache_shape).transpose(1, 2)
    _batched_attention(query, keys, values, valid, output, scale)


def _batched_attention(query, keys, values, valid, output, scale):
    rows, kv_heads, width, dim = keys.shape
    q = query.reshape(rows * kv_heads, -1, dim)
    logits = torch.bmm(q * scale, keys.reshape(-1, width, dim).transpose(1, 2)).float()
    logits = logits.reshape(rows, kv_heads, -1, width)
    logits.masked_fill_(~valid[:, None, None, :], float("-inf"))
    probs = logits.softmax(dim=-1).to(values.dtype).flatten(0, 1)
    result = torch.bmm(probs, values.reshape(-1, width, dim))
    output.copy_(result.reshape_as(output))


def graph_paged_qsa(
    indexer, hidden, positions, query, key, value, cache, output, inputs: QSADecodeBatch, scale, budget
):
    """Run a captured batch with either preselected or indexed KV rows."""
    if inputs.selection is not None:
        _torch_paged_attention(query, key, value, cache, output, inputs.selection, scale)
        return
    # Projection is independent of the KV transaction. Keep causal writes in token order.
    projected = None
    if not inputs.use_native and len(inputs.rows) > 1:
        projected = indexer.project_qk(hidden, positions)
    chunk_size = MAX_NATIVE_BATCH if inputs.use_native else 1
    for start in range(0, len(inputs.rows), chunk_size):
        end = min(start + chunk_size, len(inputs.rows))
        span = slice(start, end)
        if inputs.use_native:
            rows, schedule = inputs.native_inputs(start, end)
        else:
            rows, schedule = inputs.rows[start], None
        _graph_sparse_chunk(
            indexer,
            _input_rows(hidden, span),
            positions[..., span].contiguous(),
            query[span],
            key[span],
            value[span],
            cache,
            output[span],
            rows,
            scale,
            budget,
            schedule,
            None if projected is None else (projected[0][span], projected[1][span]),
        )


def _graph_sparse_chunk(
    indexer, hidden, positions, query, key, value, cache, output, inputs, scale, budget, schedule, projected=None
):
    if (inputs.main_page_table or inputs.group_page_size is not None) and schedule is None:
        raise ValueError("Compact QSA page tables require a native schedule")
    pos, raw_page = inputs.positions, inputs.raw_pages
    main_slot, kv_rows, group_rows = inputs.main_slots, inputs.kv_rows, inputs.group_rows
    ratio = indexer.compress_ratio
    if schedule is not None and ratio != GROUP_SIZE:
        raise ValueError("310P native QSA requires four tokens per compressed group")
    if schedule is not None and budget != TOPK * GROUP_SIZE:
        raise ValueError("310P native QSA requires a 2048-token indexer budget")
    raw = _page_major_index_cache(indexer.raw_key_cache.key_cache)
    groups = _page_major_index_cache(indexer.compressed_key_cache.kv_cache)
    if inputs.group_page_size is not None and inputs.group_page_size != groups.shape[1]:
        raise ValueError("Compact QSA group tables require matching index pages")
    ring_width = raw.shape[1]
    raw_pages = raw
    raw = raw_pages.flatten(0, 1)
    group_pages = groups
    if schedule is not None:
        from .native_qsa_prepare import native_slots, rope_schedule

        group_start, history_slots, completed, group_slot, raw_slot = native_slots(inputs, ratio, ring_width, schedule)
        with rope_schedule(schedule):
            index_query, token_key = indexer.project_qk(hidden, positions)
    else:
        index_query, token_key = projected if projected is not None else indexer.project_qk(hidden, positions)
        completed = ((pos + 1) % ratio == 0).view(1, 1, 1)
        group_start = pos - (ratio - 1)
        offsets = torch.arange(ratio - 1, device=pos.device)
        history_slots = raw_page * ring_width + (group_start + offsets) % ring_width
    history = raw.index_select(0, history_slots)
    batch = pos.numel()
    history = history.view(batch, ratio - 1, *token_key.shape[1:])
    # Dummy replay and any partial group can address stale ring rows.
    history = torch.where(completed.view(batch, 1, 1, 1), history, 0)
    pooled = torch.cat((history, token_key[:, None]), dim=1).float().mean(1).to(token_key.dtype)
    rope_cache = _rope_cache(indexer)
    position_row = positions.reshape(-1, 1).expand(-1, 3) if positions.ndim == 1 else positions.T
    if rope_cache is None:
        anchor = group_start[:, None].clamp_min(0)
    else:
        rope_pages = _page_major_index_cache(rope_cache)
        rope_cache = rope_pages.flatten(0, 1)
        anchor = rope_cache.index_select(0, history_slots[:: ratio - 1].contiguous()).squeeze(1)
        # Unfinished groups can still point at a previous request's rotary coordinates.
        anchor = torch.where(completed.reshape(-1, 1), anchor, position_row)
    if schedule is not None:
        with rope_schedule(schedule):
            compressed_key = indexer.normalize_compressed_keys(pooled, anchor)
    else:
        compressed_key = indexer.normalize_compressed_keys(pooled, anchor)
        group_index = (pos // ratio).clamp_max(group_rows.numel() - 1)
        group_slot = group_rows.index_select(0, group_index)
        raw_slot = raw_page * ring_width + pos % ring_width
    group_width = group_pages.shape[1]
    if group_pages.shape[0] == 1 or group_pages.stride(0) == group_width * group_pages.stride(1):
        previous = group_pages.view(-1, *group_pages.shape[2:]).index_select(0, group_slot)
    else:
        previous = group_pages[group_slot // group_width, group_slot % group_width]
    group_value = torch.where(completed, compressed_key, previous)
    if schedule is not None:
        from .qsa_native import native_decode

        native_decode(
            indexer,
            inputs,
            schedule,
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
            group_update=(group_slot, group_value),
        )
        return
    _write_graph_slots(group_pages, group_slot, group_value)
    groups = group_pages.flatten(0, 1)
    _write_graph_slots(raw_pages, raw_slot, token_key)
    if rope_cache is not None:
        _write_graph_slots(rope_pages, raw_slot, position_row[:, None, :].to(rope_cache.dtype))

    cols = torch.arange(group_rows.numel(), device=pos.device)
    group_keys = groups.index_select(0, group_rows).squeeze(1)
    visible = (pos + 1) // ratio
    scores = _group_scores(index_query, group_keys, cols, visible)[0]
    topk = budget // ratio
    best = _select_top_groups(scores, topk)
    best = torch.where(visible <= topk, cols[:topk], best)
    selected, valid = _expand_visible_groups(best[None], pos, visible, ratio)
    slots = kv_rows.index_select(0, torch.minimum(selected[0], pos))
    _torch_paged_attention(query, key, value, cache, output, TorchKVSelection(main_slot, slots[None], valid), scale)
