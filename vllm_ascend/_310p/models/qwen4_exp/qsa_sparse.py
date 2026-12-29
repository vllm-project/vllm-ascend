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
    for request in requests:
        req, first, stop = request.request_index, request.query_start, request.query_end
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
    logical, requests = plan
    index_query, group_cache = _update_indexer(
        indexer, _input_rows(hidden, slice(tokens)), positions[..., :tokens], raw, compressed, requests, logical
    )
    write_main_kv(cache, main.slot_mapping[:tokens].long(), key[:tokens], value[:tokens], filter_padding=True)
    output.zero_()
    saved = save = None
    if compact is not None:
        if indexer.skip_topk:
            saved = compact
        else:
            save = _save_draft_rows(compact[:tokens], raw.logical_positions[:tokens], indexer.compress_ratio)
    batches = None if draft else getattr(raw, "qsa_310_native_batches", None)
    if batches is None:
        batches = tuple(native_batches(plan, query.device))
        if not draft and plan is getattr(raw, "qsa_310_request_plan", None):
            raw.qsa_310_native_batches = batches
    for prefill, span, reqs, cu_q, seq_kv, offsets, lengths in batches:
        visible = raw.logical_positions[span] + 1
        if saved is None:
            groups = qsa_native.select_groups(
                index_query[span], group_cache, compressed.block_table[reqs], cu_q, seq_kv, budget // GROUP_SIZE
            )
            if save is not None:
                save[span].copy_(groups.masked_fill(groups >= (visible // GROUP_SIZE)[:, None], -1))
        else:
            groups, visible = _draft_selection(saved[span], visible - 1, GROUP_SIZE)
            # Reused indices describe one draft row per request.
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
                prefill=prefill and saved is None,
            )
        )


def prepared_paged_qsa(
    indexer, hidden, positions, query, key, value, cache, output, inputs: QSADecodeBatch, scale, budget, *, saved=None
):
    """Use prepared decode rows for both direct execution and graph capture."""
    # Split on request boundaries so every verification span stays intact.
    limit = LI_MAX_REQUESTS * inputs.query_len
    if len(inputs.rows) <= limit:
        return _prepared_sparse_chunk(
            indexer, hidden, positions, query, key, value, cache, output, inputs, scale, budget, saved
        )
    for start in range(0, len(inputs.rows), limit):
        span = slice(start, start + limit)
        batch = QSADecodeBatch(inputs.rows[span], inputs.query_len, inputs.schedules.setdefault(start, {}))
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


def _prepared_sparse_chunk(
    indexer, hidden, positions, query, key, value, cache, output, batch_inputs, scale, budget, saved
):
    from .native_qsa_prepare import native_slots, rope_schedule

    inputs, schedule = batch_inputs.native_inputs()
    query_len = batch_inputs.query_len
    pos = inputs.positions
    if saved is not None:
        saved = _draft_selection(saved, pos, indexer.compress_ratio)
    ratio = indexer.compress_ratio
    raw_pages = _page_major_index_cache(indexer.raw_key_cache.key_cache)
    raw = raw_pages.flatten(0, 1)
    group_pages = _page_major_index_cache(indexer.compressed_key_cache.kv_cache)
    group_start, history_slots, completed, group_slot, raw_slot = native_slots(inputs, raw_pages.shape[1], schedule)
    with rope_schedule(schedule):
        index_query, token_key = indexer.project_qk(hidden, positions)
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
    with rope_schedule(schedule):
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
    group_width = group_pages.shape[1]
    if group_pages.shape[0] == 1 or group_pages.stride(0) == group_width * group_pages.stride(1):
        previous = group_pages.view(-1, *group_pages.shape[2:]).index_select(0, group_slot)
    else:
        previous = group_pages[group_slot // group_width, group_slot % group_width]
    group_value = torch.where(completed, compressed_key, previous)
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
