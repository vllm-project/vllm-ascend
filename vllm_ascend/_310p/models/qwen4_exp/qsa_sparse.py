# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Ascend project
"""Paged Qwen4 sparse QSA and shared attention routines on 310P."""

import math

import torch

from vllm_ascend.quantization.prepared_linear_input import PreparedLinearInput

from . import qsa_native
from .native_decode_schedule import GROUP_SIZE
from .qsa_cache import (
    _live_slots,
    _page_major_index_cache,
    _write_graph_slots,
    _write_slots,
    write_main_kv,
)
from .qsa_inputs import QSADecodeBatch, TorchKVSelection
from .qsa_metadata import build_request_plan, native_batches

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
    write_main_kv(cache, slots, key, value)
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


def _position_rows(positions):
    return positions[:, None].expand(-1, 3) if positions.ndim == 1 else positions.T


def _update_indexer(indexer, hidden, positions, raw, compressed, requests, logical):
    query, token_key = indexer.project_qk(hidden, positions)
    ratio = indexer.compress_ratio
    raw_cache = _page_major_index_cache(indexer.raw_key_cache.key_cache)
    rope_cache = _rope_cache(indexer)
    if rope_cache is not None:
        rope_cache = _page_major_index_cache(rope_cache)
    group_cache = _page_major_index_cache(indexer.compressed_key_cache.kv_cache)
    group_page_size = group_cache.shape[1]
    position_rows = _position_rows(positions)
    device = token_key.device
    for req, first, stop, _ in requests:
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


def _rank_groups(query, keys, columns, visible, count):
    """Score in logical group order, preserving FP16 matmul and FP32 head reduction."""
    scaled = query.flatten(0, 1) * (1 / math.sqrt(query.shape[-1]))
    scores = (scaled @ keys.T).float().view(query.shape[0], query.shape[1], -1).relu_().sum(dim=1)
    scores.masked_fill_(columns[None, :] >= visible[:, None], float("-inf"))
    return _select_top_groups(scores, count)


def _save_draft_rows(compact, positions, ratio):
    """Use the shared MTP format: complete group IDs followed by explicit residual tokens."""
    groups, tail = compact.split((compact.shape[1] - ratio + 1, ratio - 1), dim=1)
    lengths = positions[:, None] + 1
    full = lengths // ratio
    # Dense rows select every complete group. Sparse rows replace these IDs below.
    ids = torch.arange(groups.shape[1], device=positions.device, dtype=torch.int32)
    groups.copy_(torch.where(ids < full, ids, -1))
    tokens = full * ratio + torch.arange(ratio - 1, device=positions.device)
    tail.copy_(torch.where(tokens < lengths, tokens, -1))
    return groups


def _draft_selection(compact, positions, ratio):
    # The proposer compacts the last row of each request after step zero.
    groups, tail = compact.split((compact.shape[1] - ratio + 1, ratio - 1), dim=1)
    end = tail.masked_fill(tail > positions[:, None], -1).amax(dim=1).long() + 1
    lengths = torch.where(end > 0, end, (positions + 1) // ratio * ratio)
    return groups, lengths.clamp_min(1)


def _selected_tokens(q, cache, table, query_pos, ratio, budget, last_position, save=None):
    visible = (query_pos + 1) // ratio
    # The request plan already contains this tile boundary.
    group_count = (last_position + 1) // ratio
    if group_count <= budget // ratio:
        columns = torch.arange(last_position + 1, device=q.device)
        return columns.expand(q.shape[0], -1), columns[None, :] <= query_pos[:, None]
    groups = torch.arange(group_count, device=q.device)
    page_size = cache.shape[1]
    physical = table[groups // page_size].long()
    keys = cache[physical, groups % page_size, 0]
    best = _rank_groups(q, keys, groups, visible, budget // ratio)
    if save is not None:
        save.copy_(best.masked_fill(best >= visible[:, None], -1))
    return _expand_visible_groups(best, query_pos, visible, ratio)


def _expand_visible_groups(best, positions, visible, ratio):
    """Expand complete groups and append the causal tail for each query."""
    visible = visible[:, None]
    offsets = torch.arange(ratio, device=positions.device)
    complete = (best[..., None] * ratio + offsets).flatten(1)
    tail = visible * ratio + offsets[: ratio - 1]
    valid = (best < visible)[..., None].expand(-1, -1, ratio).flatten(1)
    return torch.cat((complete, tail), dim=1), torch.cat((valid, tail <= positions[:, None]), dim=1)


def _expand_saved_groups(groups, lengths, ratio):
    full = lengths // ratio
    groups = torch.where(groups >= 0, groups.long(), full[:, None])
    indices, valid = _expand_visible_groups(groups, lengths - 1, full, ratio)
    return torch.minimum(indices, lengths[:, None] - 1), valid


def supports_native_selection(budget: int, ratio: int) -> bool:
    return ratio == GROUP_SIZE and budget > 0 and budget % ratio == 0


def variable_paged_qsa(
    indexer,
    hidden,
    positions,
    query,
    key,
    value,
    cache,
    output,
    main,
    raw,
    compressed,
    scale,
    budget,
    *,
    speculative=False,
    draft=False,
    compact=None,
):
    """Execute mixed requests, chunked prefill and variable-length verification."""
    tokens = raw.num_actual_tokens
    plan = None if draft else getattr(raw, "qsa_310_request_plan", None)
    # Draft and adaptive verification passes may change boundaries in place.
    if plan is None and speculative:
        phases = getattr(raw, "qsa_310_phases", None)
        shared_plan = getattr(main, "qsa_request_plan", None)
        if phases is None and shared_plan is not None:
            phases = [False] * (raw.query_start_loc.numel() - 1)
            for request in shared_plan.requests:
                if request.request_index < len(phases):
                    phases[request.request_index] = request.is_prefill
        plan = build_request_plan(raw, phases, speculative=True)
    logical, requests = plan if plan is not None else build_request_plan(raw)
    if compressed is not None:
        index_query, group_cache = _update_indexer(
            indexer, _input_rows(hidden, slice(tokens)), positions[..., :tokens], raw, compressed, requests, logical
        )
    elif any(pos >= budget for pos in logical):
        raise ValueError("310P dense QSA requires the sequence to fit the indexer budget")
    write_main_kv(cache, main.slot_mapping[:tokens].long(), key[:tokens], value[:tokens], filter_padding=True)
    output.zero_()
    native_layout = (
        plan is not None
        and compressed is not None
        and qsa_native.supports_layout(query, cache, index_query, scale)
        and supports_native_selection(budget, indexer.compress_ratio)
        and qsa_native.is_available()
    )
    saved = save = None
    if compact is not None:
        if indexer.skip_topk:
            saved = compact
        else:
            save = _save_draft_rows(compact[:tokens], raw.logical_positions[:tokens], indexer.compress_ratio)
    if native_layout:
        batches = None if draft else getattr(raw, "qsa_310_native_batches", None)
        if batches is None:
            batches = tuple(native_batches(plan, query.device))
            if not draft and plan is getattr(raw, "qsa_310_request_plan", None):
                raw.qsa_310_native_batches = batches
        for phase, span, reqs, cu_q, seq_kv, offsets, lengths in batches:
            visible = raw.logical_positions[span] + 1
            if saved is None:
                groups = qsa_native.select_groups(
                    index_query[span], group_cache, compressed.block_table[reqs], cu_q, seq_kv, budget // GROUP_SIZE
                )
                if save is not None:
                    save[span].copy_(groups.masked_fill(groups >= (visible // GROUP_SIZE)[:, None], -1))
            else:
                groups, visible = _draft_selection(saved[span], visible - 1, GROUP_SIZE)
                seq_kv = visible.to(torch.int32)
            output[span].copy_(
                qsa_native.native_attention(
                    query[span],
                    cache,
                    main.block_table[reqs],
                    groups,
                    visible,
                    scale,
                    cu_q,
                    seq_kv,
                    offsets,
                    lengths,
                    prefill=phase == "prefill" and saved is None,
                )
            )

    for req, first, stop, phase in requests:
        if native_layout and phase is not None:
            continue
        if saved is not None:
            ratio = indexer.compress_ratio
            groups, lengths = _draft_selection(saved[first:stop], raw.logical_positions[first:stop], ratio)
            indices, valid = _expand_saved_groups(groups, lengths, ratio)
            _attend_selected(query[first:stop], cache, output[first:stop], main.block_table[req], indices, valid, scale)
            continue

        # Torch can share one KV gather until the selection budget is exceeded.
        last_dense = stop if compressed is None else min(stop, first + max(0, budget - logical[first]))
        if first < last_dense:
            _dense_request(
                query,
                output,
                *cache,
                main.block_table[req],
                cache[0].shape[1],
                logical,
                raw.logical_positions,
                first,
                last_dense,
                scale,
            )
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
                None if save is None else save[start:end],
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


def prepared_paged_qsa(
    indexer, hidden, positions, query, key, value, cache, output, inputs: QSADecodeBatch, scale, budget, *, saved=None
):
    """Use prepared decode rows for both direct execution and graph capture."""
    if inputs.selection is not None:
        _torch_paged_attention(query, key, value, cache, output, inputs.selection, scale)
        return
    if inputs.use_native:
        rows, schedule = inputs.native_inputs()
        _prepared_sparse_chunk(
            indexer,
            hidden,
            positions,
            query,
            key,
            value,
            cache,
            output,
            rows,
            scale,
            budget,
            schedule,
            query_len=inputs.query_len,
            saved=None if saved is None else _draft_selection(saved, rows.positions, indexer.compress_ratio),
        )
        return

    # Torch attention reads the cache after each individual write.
    projected = indexer.project_qk(hidden, positions) if len(inputs.rows) > 1 else None
    for i, row in enumerate(inputs.rows):
        span = slice(i, i + 1)
        _prepared_sparse_chunk(
            indexer,
            _input_rows(hidden, span),
            positions[..., span].contiguous(),
            query[span],
            key[span],
            value[span],
            cache,
            output[span],
            row,
            scale,
            budget,
            None,
            projected=None if projected is None else (projected[0][span], projected[1][span]),
            saved=None if saved is None else _draft_selection(saved[span], row.positions, indexer.compress_ratio),
        )


def _prepared_sparse_chunk(
    indexer,
    hidden,
    positions,
    query,
    key,
    value,
    cache,
    output,
    inputs,
    scale,
    budget,
    schedule,
    projected=None,
    query_len=1,
    saved=None,
):
    if (inputs.group_page_size is not None) != (schedule is not None):
        raise ValueError("Compact QSA page tables require a native schedule")
    pos, raw_page = inputs.positions, inputs.raw_pages
    main_slot, kv_rows, group_rows = inputs.main_slots, inputs.kv_rows, inputs.group_rows
    ratio = indexer.compress_ratio
    if schedule is not None and not supports_native_selection(budget, ratio):
        raise ValueError("310P native QSA requires a positive budget aligned to four tokens")
    raw = _page_major_index_cache(indexer.raw_key_cache.key_cache)
    groups = _page_major_index_cache(indexer.compressed_key_cache.kv_cache)
    ring_width = raw.shape[1]
    raw_pages = raw
    raw = raw_pages.flatten(0, 1)
    group_pages = groups
    if schedule is not None:
        from .native_qsa_prepare import native_slots, rope_schedule

        group_start, history_slots, completed, group_slot, raw_slot = native_slots(inputs, ring_width, schedule)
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
    if query_len > 1:
        # Read earlier keys from this verification span before committing the ring.
        rows = torch.arange(batch, device=pos.device)
        prior = rows[:, None] - torch.arange(ratio - 1, 0, -1, device=pos.device)
        in_span = prior >= (rows - rows % query_len)[:, None]
        source = prior.clamp_min(0).flatten()
        current = token_key.index_select(0, source).view_as(history)
        history = torch.where(in_span[:, :, None, None], current, history)
    # Dummy replay and any partial group can address stale ring rows.
    history = torch.where(completed.view(batch, 1, 1, 1), history, 0)
    pooled = torch.cat((history, token_key[:, None]), dim=1).float().mean(1).to(token_key.dtype)
    rope_cache = _rope_cache(indexer)
    position_row = _position_rows(positions)
    if rope_cache is None:
        anchor = group_start[:, None].clamp_min(0)
    else:
        rope_pages = _page_major_index_cache(rope_cache)
        rope_cache = rope_pages.flatten(0, 1)
        anchor = rope_cache.index_select(0, history_slots[:: ratio - 1].contiguous()).squeeze(1)
        if query_len > 1:
            new_anchor = position_row.index_select(0, source[:: ratio - 1].contiguous())
            anchor = torch.where(in_span[:, :1], new_anchor, anchor)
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
    if query_len > 1:
        # MTP1-3 closes at most one group per request. A partial row must
        # never overwrite that group's new value with stale cache contents.
        last = torch.arange(query_len - 1, batch, query_len, device=pos.device)
        tail = (pos.index_select(0, last) + 1) % ratio
        commit = last - tail.clamp_max(query_len - 1)
        group_slot = group_slot.index_select(0, commit)
        compressed_key = compressed_key.index_select(0, commit)
        completed = completed.index_select(0, commit)
    group_width = group_pages.shape[1]
    if group_pages.shape[0] == 1 or group_pages.stride(0) == group_width * group_pages.stride(1):
        previous = group_pages.view(-1, *group_pages.shape[2:]).index_select(0, group_slot)
    else:
        previous = group_pages[group_slot // group_width, group_slot % group_width]
    group_value = torch.where(completed, compressed_key, previous)
    if schedule is not None:
        qsa_native.native_decode(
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
            query_len=query_len,
            topk=budget // ratio,
            saved=saved,
        )
        return
    _write_graph_slots(group_pages, group_slot, group_value)
    groups = group_pages.flatten(0, 1)
    _write_graph_slots(raw_pages, raw_slot, token_key)
    if rope_cache is not None:
        _write_graph_slots(rope_pages, raw_slot, position_row[:, None, :].to(rope_cache.dtype))

    if saved is None:
        cols = torch.arange(group_rows.numel(), device=pos.device)
        group_keys = groups.index_select(0, group_rows).squeeze(1)
        visible = (pos + 1) // ratio
        topk = budget // ratio
        best = _rank_groups(index_query, group_keys, cols, visible, topk)
        best = torch.where(visible <= topk, cols[:topk], best)
        selected, valid = _expand_visible_groups(best, pos, visible, ratio)
    else:
        selected, valid = _expand_saved_groups(*saved, ratio)
    slots = kv_rows.index_select(0, torch.minimum(selected[0], pos))
    _torch_paged_attention(query, key, value, cache, output, TorchKVSelection(main_slot, slots[None], valid), scale)
