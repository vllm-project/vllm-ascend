# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Ascend project
"""Torch reference for paged Qwen4 QSA on 310P (eager path).

Ported from vllm-ascend PR #25587 (``_310p/models/qwen4_exp/qsa.py`` and
``qsa_long.py``). The runner allocates every QSA cache kernel-page major, so
the block tables handed to the QSA metadata builders are already expressed in
kernel pages and the page arithmetic below needs no manager-page remapping:

* main K/V: ``[pages, page, kv_heads, head_dim]`` per tensor;
* raw index ring: ``[pages, ring, 1, head]`` (optionally followed by the
  int64 MRoPE positions of the ring rows);
* compressed index keys: ``[pages, page // ratio, 1, head]``.
"""

from __future__ import annotations

import math
import os

import torch

_SPARSE_ROWS_PER_TILE = 8
_DENSE_ROWS_PER_GATHER = 64

# Diagnostics (enabled with QSA_TORCH_DEBUG=1): KV round trips through the
# page tables are checked across steps; mismatches are appended to the log.
_DEBUG = os.environ.get("QSA_TORCH_DEBUG", "0") == "1"
_DEBUG_PATH = "/logs/qsa_debug_%s.txt" % os.environ.get("QSA_PROBE_TAG", "x")
_DEBUG_STATE: dict = {"lines": 0, "calls": 0, "checks": 0, "bad": 0}
_LAST_ROWS: dict = {}  # layer key -> {logical position: (k row, v row)}


def _debug_log(line: str) -> None:
    if _DEBUG_STATE["lines"] >= 400:
        return
    _DEBUG_STATE["lines"] += 1
    try:
        with open(_DEBUG_PATH, "a") as f:
            f.write(line + "\n")
    except OSError:
        pass


def _debug_check_cache(layer_key, cache_k, cache_v, table_rows, starts, logical, slots, key, value):
    """Verify that rows written through ``slot_mapping`` read back through the
    block table at the same logical position, across steps and page bounds.

    ``starts``/``logical``/``slots``/``key``/``value`` describe one forward
    call; ``table_rows`` maps the request ordinal used by ``starts`` to its
    (kernel-granular) block table row.
    """
    if not _DEBUG:
        return
    state = _DEBUG_STATE
    state["calls"] += 1
    page_size = cache_k.shape[1]
    flat_k = cache_k.reshape(-1, *cache_k.shape[2:])
    prev = _LAST_ROWS.get(layer_key, {})
    current = {}
    notes = []
    for req, (first, stop) in enumerate(zip(starts[:-1], starts[1:])):
        if first >= stop:
            continue
        last = stop - 1
        pos = int(logical[last])
        first_pos = int(logical[first])
        if pos < 0:
            continue
        # 1) the row just written for this request's last token reads back.
        slot = int(slots[last])
        if slot >= 0:
            got_k = flat_k[slot].float()
            ref_k = key[last].float()
            diff = float((got_k - ref_k).abs().max())
            state["checks"] += 1
            if diff > 0.25 * max(1.0, float(ref_k.abs().max())):
                state["bad"] += 1
                notes.append(f"WRITE-READBACK MISMATCH req={req} pos={pos} slot={slot} diff={diff:.3f}")
        # 2) the row before this chunk is still reachable through the table.
        want = prev.get(first_pos - 1) if first_pos >= 1 else None
        if want is not None:
            page = int(table_rows[req][(first_pos - 1) // page_size])
            off = (first_pos - 1) % page_size
            got_k = cache_k[page, off].float()
            got_v = cache_v[page, off].float()
            dk = float((got_k.cpu() - want[0]).abs().max())
            dv = float((got_v.cpu() - want[1]).abs().max())
            state["checks"] += 1
            bad = dk > 0.25 * max(1.0, float(want[0].abs().max())) or dv > 0.25 * max(1.0, float(want[1].abs().max()))
            if bad:
                state["bad"] += 1
                notes.append(
                    f"CROSS-STEP MISMATCH req={req} pos={first_pos - 1} page={page} off={off} "
                    f"dk={dk:.3f} dv={dv:.3f} ref_absmax={float(want[0].abs().max()):.3f}"
                )
            elif state["checks"] <= 24 or off == page_size - 1:
                notes.append(f"cross-step ok pos={first_pos - 1} page={page} off={off} dk={dk:.4f}")
        current[pos] = (key[last].float().cpu(), value[last].float().cpu())
    _LAST_ROWS[layer_key] = current
    for note in notes:
        _debug_log(f"call={state['calls']} {layer_key} page_size={page_size} pages={cache_k.shape[0]} {note}")
    if state["calls"] in (1, 40, 160, 400, 1000, 2000, 4000, 8000):
        _debug_log(f"summary call={state['calls']} checks={state['checks']} bad={state['bad']}")


def _page_major_index_cache(cache):
    """Expose the physical page as [pages, states, 1, dim]."""
    if cache.shape[1] == 1:
        cache = cache.transpose(1, 2)
    if cache.shape[2] != 1:
        raise ValueError(f"Expected a single QSA indexer K head, got {cache.shape}.")
    return cache


def _live_slots(slots):
    # aclnnNonzero (dynamic shape) cannot run under ACLGraph capture. Decode
    # writes always have live slots for real requests, and capture-time warmups
    # may include padding slots with -1; clamp them to slot 0 and mask the
    # written row instead, which keeps every shape static.
    live = (slots >= 0).to(torch.int64)
    slots_static = torch.where(slots >= 0, slots, torch.zeros_like(slots)).to(torch.int64)
    return slots_static, live


def _write_graph_slots(cache, slots, rows):
    """Write through physical pages, including views with gaps between pages."""
    width = cache.shape[1]
    if cache.shape[0] == 1 or cache.stride(0) == width * cache.stride(1):
        cache.view(-1, *cache.shape[2:]).index_copy_(0, slots, rows)
    else:
        cache[slots // width, slots % width] = rows


def _write_slots(cache, mapping, rows):
    slots, live = mapping
    if live.numel() == slots.numel() and live.shape[0] == slots.shape[0]:
        # Capture-safe fixed-shape write: dead slots land at 0 with rows zeroed.
        shape = [-1] + [1] * (rows.ndim - 1)
        rows = rows * live.to(rows.dtype).reshape(shape)
    else:
        rows = rows.index_select(0, live)
    _write_graph_slots(cache, slots, rows)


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
    try:
        return scores.argsort(dim=-1, descending=True, stable=True)[..., :count].contiguous()
    except (RuntimeError, TypeError):
        return scores.argsort(dim=-1, descending=True)[..., :count].contiguous()


def _selected_tokens(q, cache, table, query_pos, ratio, budget, group_count=None, dense_width=None):
    visible = (query_pos + 1) // ratio
    if group_count is None:
        group_count = int(visible[-1].item())
    if group_count <= budget // ratio:
        # Dense selection: every visible token is attended. The width comes
        # from the host-side logical positions (no device sync) whenever the
        # caller can provide it, keeping decode capture-compatible.
        if dense_width is None:
            dense_width = int(query_pos[-1].item()) + 1
        columns = torch.arange(dense_width, device=q.device)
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
    layer_key=None,
):
    """Update the raw and compressed caches, then score each causal sparse row."""
    tokens = raw.num_actual_tokens
    logical = None
    starts = None
    if (
        raw.num_prefills == 0
        and raw.num_decode_tokens == tokens
        and getattr(raw, "seq_lens_cpu", None) is not None
        and raw.seq_lens_cpu.numel() >= raw.num_decodes
    ):
        # Uniform decode: one query per request in schedule order. Host-side
        # seq_lens gives logical positions without a D2H copy, which keeps the
        # step free of device syncs (required for ACLGraph capture).
        host = raw.seq_lens_cpu[: raw.num_decodes].tolist()
        logical = [pos - 1 for pos in host[:tokens]] + [0] * (tokens - len(host))
        logical = logical[:tokens]
        starts = list(range(tokens + 1))
    if logical is None:
        logical = raw.logical_positions[:tokens].cpu().tolist()
        starts = raw.query_start_loc.cpu().tolist()
    index_query, group_cache = _update_indexer(
        indexer, hidden[:tokens], positions[..., :tokens], raw, compressed, starts, logical
    )
    cache_k, cache_v = cache
    slots = main.slot_mapping[:tokens].long()
    _write_slots(cache_k, _live_slots(slots), key[:tokens])
    _write_slots(cache_v, _live_slots(slots), value[:tokens])
    page_size = cache_k.shape[1]
    ratio = indexer.compress_ratio
    output.zero_()
    for req, (first, stop) in enumerate(zip(starts[:-1], starts[1:])):
        if first >= stop:
            continue
        table = main.block_table[req]
        if _DEBUG:
            _debug_check_cache(
                layer_key, cache_k, cache_v, {0: table}, [0, stop - first], logical[first:stop],
                slots[first:stop].cpu(), key[first:stop], value[first:stop],
            )
        last_dense = min(stop, first + max(0, budget - logical[first]))
        if first < last_dense:
            _dense_request(query, output, cache_k, cache_v, table, page_size,
                           logical, first, last_dense, scale,
                           device_positions=raw.logical_positions)
        for start in range(last_dense, stop, _SPARSE_ROWS_PER_TILE):
            end = min(start + _SPARSE_ROWS_PER_TILE, stop)
            query_positions = raw.logical_positions[start:end].long()
            # group_count/dense_width from the host-side logical list: the
            # sparse branch (group_count > budget//ratio) is computed on host
            # from the same data the device would derive, keeping decode steps
            # free of .item() syncs (ACLGraph capture requirement).
            tail_logical = logical[start:end]
            first_pos = tail_logical[0]
            group_count_req = (first_pos // ratio) + 1
            dense_width_req = min(first_pos + 1, budget)
            use_dense = (first_pos + 1) <= budget
            indices, valid = _selected_tokens(
                index_query[start:end],
                group_cache,
                compressed.block_table[req],
                query_positions,
                ratio,
                budget,
                group_count=None if use_dense else group_count_req,
                dense_width=(first_pos + 1) if use_dense else None,
            )
            safe = torch.minimum(indices, query_positions[:, None])
            pages = table[safe // page_size].long()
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
    layer_key=None,
):
    """Eager paged GQA for the QSA range where every visible token is selected."""
    num_tokens = metadata.num_actual_tokens
    requests = index_metadata.token_to_req[:num_tokens].cpu().tolist()
    positions = index_metadata.logical_positions[:num_tokens].cpu().tolist()
    if any(pos >= token_budget for pos in positions):
        raise ValueError("310P dense QSA requires the sequence to fit the indexer budget")
    key_cache, value_cache = cache
    page_size = key_cache.shape[1]
    slots = metadata.slot_mapping[:num_tokens].long()
    # Prefill-only path stays on nonzero (dynamic shape fine outside capture):
    # pass (slots_masked, live) in the new _write_slots contract.
    live_rows = (slots >= 0).nonzero().flatten()
    live_slots = slots.index_select(0, live_rows)
    live = torch.ones_like(live_slots, dtype=torch.int64)
    _write_slots(key_cache, (live_slots, live), key)
    _write_slots(value_cache, (live_slots, live), value)
    output.zero_()
    if _DEBUG:
        starts = [0]
        for i in range(1, num_tokens):
            if requests[i] != requests[i - 1]:
                starts.append(i)
        starts.append(num_tokens)
        _debug_check_cache(
            layer_key, key_cache, value_cache,
            {r: metadata.block_table[requests[s]] for r, s in enumerate(starts[:-1])},
            starts, positions, slots.cpu(), key, value,
        )
    first = 0
    while first < num_tokens:
        request = requests[first]
        last = first + 1
        while last < num_tokens and requests[last] == request:
            last += 1
        if request >= 0:
            _dense_request(
                query, output, key_cache, value_cache, metadata.block_table[request], page_size,
                positions, first, last, scale, share_request_kv=share_request_kv,
            )
        first = last
    return output


def _dense_request(
    query, output, key_cache, value_cache, table, page_size, positions, first, last, scale,
    share_request_kv=True, device_positions=None,
):
    """Share one paged K/V gather across a block of queries from the same request."""
    if not share_request_kv:
        repeats = query.shape[1] // key_cache.shape[2]
        for row in range(first, last):
            position = positions[row]
            if position < 0:
                continue
            indices = torch.arange(position + 1, device=query.device)
            keys = key_cache[table[indices // page_size].long(), indices % page_size]
            keys = keys.repeat_interleave(repeats, dim=1).transpose(0, 1)
            values = value_cache[table[indices // page_size].long(), indices % page_size]
            values = values.repeat_interleave(repeats, dim=1).transpose(0, 1)
            q = query[row].unsqueeze(1)
            scores = torch.bmm(q * scale, keys.transpose(1, 2)).float()
            probabilities = scores.softmax(dim=-1).to(values.dtype)
            output[row].copy_(torch.bmm(probabilities, values).squeeze(1))
        return
    for start in range(first, last, _DENSE_ROWS_PER_GATHER):
        end = min(start + _DENSE_ROWS_PER_GATHER, last)
        row_positions = positions[start:end]
        width = max(row_positions) + 1
        if not width:
            continue
        columns = torch.arange(width, device=query.device)
        pages = table[columns // page_size].long()
        offsets = columns % page_size
        keys = key_cache[pages, offsets].transpose(0, 1)
        values = value_cache[pages, offsets].transpose(0, 1)
        if device_positions is not None:
            # Capture-safe: build the per-row mask from the on-device logical
            # positions instead of uploading a host list (H2D + sync).
            row_pos = device_positions[start:end].to(torch.int32)
        else:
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
