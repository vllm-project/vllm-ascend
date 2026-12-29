# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Ascend project
"""Paged Qwen4 sparse QSA and shared attention routines on 310P."""

import torch

from vllm_ascend.quantization.prepared_linear_input import PreparedLinearInput

from . import qsa_native
from .native_decode_schedule import GROUP_SIZE
from .qsa_cache import (
    _live_slots,
    _page_major_index_cache,
    _write_slots,
    read_slots,
    write_main_kv,
)
from .qsa_inputs import QSADecodeBatch
from .qsa_metadata import LI_MAX_REQUESTS, build_request_plan, native_batches


def _input_rows(hidden, span):
    if isinstance(hidden, PreparedLinearInput):
        assert hidden.scale is not None
        return type(hidden)(hidden.quantized[span], hidden.scale[span], hidden.output_dtype)
    return hidden[span]


def _rope_cache(indexer):
    cache = indexer.raw_key_cache.rope_position_cache
    if cache is None and getattr(getattr(indexer, "rotary_emb", None), "mrope_section", None):
        raise ValueError("310P QSA MRoPE requires cached three-axis positions for cross-step groups")
    return cache


def _position_rows(positions):
    return positions[:, None].expand(-1, 3) if positions.ndim == 1 else positions.T


def _update_indexer(indexer, token_key, positions, raw, compressed, requests, bases, group_cache):
    ratio = indexer.compress_ratio
    raw_cache = _page_major_index_cache(indexer.raw_key_cache.key_cache)
    rope_cache = _rope_cache(indexer)
    if rope_cache is not None:
        rope_cache = _page_major_index_cache(rope_cache)
    group_page_size = group_cache.shape[1]
    position_rows = _position_rows(positions)
    device = token_key.device
    for request in requests:
        req, first, stop = request.request_index, request.query_start, request.query_end
        start_pos = bases[req] + first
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


def _save_draft_rows(compact, positions, ratio):
    """Use the shared MTP format: complete group IDs followed by explicit residual tokens."""
    groups, tail = compact.split((compact.shape[1] - ratio + 1, ratio - 1), dim=1)
    lengths = positions[:, None] + 1
    full = lengths // ratio
    tokens = full * ratio + torch.arange(ratio - 1, device=positions.device)
    tail.copy_(torch.where(tokens < lengths, tokens, -1))
    return groups


def _draft_selection(compact, positions, ratio):
    # The proposer compacts the last row of each request after step zero.
    groups, tail = compact.split((compact.shape[1] - ratio + 1, ratio - 1), dim=1)
    end = tail.masked_fill(tail > positions[:, None], -1).amax(dim=1).long() + 1
    lengths = torch.where(end > 0, end, (positions + 1) // ratio * ratio)
    return groups, lengths.clamp_min(1)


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
    draft=False,
    compact=None,
):
    """Execute mixed requests, chunked prefill and variable-length verification."""
    tokens = raw.num_actual_tokens
    if not tokens:
        output.zero_()
        return
    plan = None if draft else getattr(raw, "qsa_310_request_plan", None)
    # Draft and adaptive verification passes may change boundaries in place.
    if plan is None:
        phases = getattr(raw, "qsa_310_phases", None)
        shared_plan = getattr(main, "qsa_request_plan", None)
        if phases is None and shared_plan is not None:
            phases = [False] * (raw.query_start_loc.numel() - 1)
            for request in shared_plan.requests:
                if request.request_index < len(phases):
                    phases[request.request_index] = request.is_prefill
        plan = build_request_plan(raw, phases)
    bases, requests = plan
    projection = indexer.project_qk(_input_rows(hidden, slice(tokens)), positions[..., :tokens])
    index_query, token_key = projection
    group_cache = _page_major_index_cache(indexer.compressed_key_cache.kv_cache)
    qkv = query[:tokens], key[:tokens], value[:tokens]
    pages = qsa_native.validate_pages(
        qkv, cache, output[:tokens], scale, projection, group_cache, compressed.block_table.shape[1]
    )
    _update_indexer(indexer, token_key, positions[..., :tokens], raw, compressed, requests, bases, group_cache)
    write_main_kv(cache, main.slot_mapping[:tokens].long(), key[:tokens], value[:tokens], filter_padding=True)
    output.zero_()
    pos = raw.logical_positions[:tokens]
    save = saved = None
    if compact is not None and indexer.skip_topk:
        saved, visible = _draft_selection(compact[:tokens], pos, GROUP_SIZE)
    else:
        visible = pos + 1
        if compact is not None:
            save = _save_draft_rows(compact[:tokens], pos, GROUP_SIZE)
    topk = budget // GROUP_SIZE
    if not qsa_native.is_available():
        for request in requests:
            req = request.request_index
            span = slice(request.query_start, request.query_end)
            index = index_query[span], group_cache, compressed.block_table[req : req + 1]
            main_kv = query[span], cache, main.block_table[req : req + 1]
            qsa_native.torch_attention(
                index,
                main_kv,
                visible[span],
                output[span],
                scale,
                topk,
                saved=None if saved is None else saved[span],
                save=None if save is None else save[span],
                limit=bases[req] + span.stop,
            )
        return

    batches = None if draft else getattr(raw, "qsa_310_native_batches", None)
    if batches is None:
        batches = tuple(native_batches(plan, query.device))
        if not draft and plan is getattr(raw, "qsa_310_request_plan", None):
            raw.qsa_310_native_batches = batches
    for batch in batches:
        span, reqs = batch.span, batch.reqs
        if saved is not None:
            groups = saved[span]
            batch = batch._replace(prefill=False, seq_kv=visible[span].to(torch.int32))
        else:
            groups = qsa_native.select_groups(
                index_query[span], group_cache, compressed.block_table[reqs], batch.cu_q, batch.seq_kv, topk
            )
        target = None if save is None else save[span]
        qsa_native.native_attention(
            query[span], pages, main.block_table[reqs], groups, visible[span], scale, batch, output[span], save=target
        )


def prepared_paged_qsa(
    indexer, hidden, positions, query, key, value, cache, output, inputs: QSADecodeBatch, scale, budget, *, saved=None
):
    """Use prepared decode rows for both direct execution and graph capture."""
    # Split on request boundaries so every verification span stays intact.
    limit = LI_MAX_REQUESTS * inputs.query_len
    if inputs.positions.numel() <= limit:
        return _prepared_sparse_chunk(
            indexer, hidden, positions, query, key, value, cache, output, inputs, scale, budget, saved
        )
    for start in range(0, inputs.positions.numel(), limit):
        span = slice(start, start + limit)
        if start not in inputs.schedules:
            inputs.schedules[start] = inputs.select(span, inputs.query_len)
        batch = inputs.schedules[start]
        _prepared_sparse_chunk(
            indexer,
            _input_rows(hidden, span),
            positions[..., span],
            query[span],
            key[span],
            value[span],
            cache,
            output[span],
            batch,
            scale,
            budget,
            None if saved is None else saved[span],
        )


def _prepared_sparse_chunk(indexer, hidden, positions, query, key, value, cache, output, inputs, scale, budget, saved):
    query_len = inputs.query_len
    pos = inputs.positions
    if saved is not None:
        saved = _draft_selection(saved, pos, indexer.compress_ratio)
    ratio = indexer.compress_ratio
    raw_pages = _page_major_index_cache(indexer.raw_key_cache.key_cache)
    group_pages = _page_major_index_cache(indexer.compressed_key_cache.kv_cache)
    group_start, history_slots, completed, group_slot, raw_slot = inputs.native_slots(raw_pages.shape[1])
    index_query, token_key = indexer.project_qk(hidden, positions)
    history = read_slots(raw_pages, history_slots)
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
        anchor = read_slots(rope_pages, history_slots[:: ratio - 1].contiguous()).squeeze(1)
        if query_len > 1:
            new_anchor = position_row.index_select(0, source[:: ratio - 1].contiguous())
            anchor = torch.where(in_span[:, :1], new_anchor, anchor)
        # Unfinished groups can still point at a previous request's rotary coordinates.
        anchor = torch.where(completed.reshape(-1, 1), anchor, position_row)
    compressed_key = indexer.normalize_compressed_keys(pooled, anchor)
    if query_len > 1:
        # MTP1-3 closes at most one group per request. A partial row must
        # never overwrite that group's new value with stale cache contents.
        last = torch.arange(query_len - 1, batch, query_len, device=pos.device)
        tail = (pos.index_select(0, last) + 1) % ratio
        commit = last - tail.clamp_max(query_len - 1)
        group_slot = group_slot.index_select(0, commit)
        compressed_key = compressed_key.index_select(0, commit)
        completed = completed.index_select(0, commit)
    previous = read_slots(group_pages, group_slot)
    group_value = torch.where(completed, compressed_key, previous)
    qkv = query, key, value
    projection = index_query, token_key
    update = group_slot, group_value
    qsa_native.native_decode(
        indexer, inputs, projection, position_row, raw_slot, qkv, cache, output, scale, update, budget // ratio, saved
    )
