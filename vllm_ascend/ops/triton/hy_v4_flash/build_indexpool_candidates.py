# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""HY4 Flash build indexpool candidates."""

from __future__ import annotations

import torch
from vllm.triton_utils import tl, triton


def sparse_candidates(query, weights, keys, positions, ratio, history_budget):
    """Recall complete groups and the causally visible part of the current group."""
    offsets = torch.arange(ratio, device=positions.device)
    group_at_query = positions // ratio
    num_groups = keys.shape[-2]
    if num_groups:
        if keys.ndim == 3:
            per_head = torch.bmm(query, keys.transpose(1, 2))
            scores = (per_head.relu() * weights.unsqueeze(-1)).sum(1)
        else:
            per_head = torch.matmul(query.transpose(0, 1), keys.T)
            scores = (per_head.relu() * weights.T.unsqueeze(-1)).sum(0)
        groups = torch.arange(num_groups, device=keys.device)
        scores = scores.masked_fill(groups >= group_at_query[:, None], -torch.inf)
        count = min(history_budget, num_groups)
        scores, selected = scores.topk(count, dim=-1)
        selected = selected.masked_fill(scores == -torch.inf, num_groups)
        selected = selected.sort(dim=-1).values
        history = selected.unsqueeze(-1) * ratio + offsets
        history = history.masked_fill(selected.unsqueeze(-1) >= group_at_query[:, None, None], -1)
        history = history.flatten(1)
    else:
        history = positions.new_empty((positions.shape[0], 0))
    tail = group_at_query[:, None] * ratio + offsets
    return torch.cat((history, tail.masked_fill(tail > positions[:, None], -1)), dim=-1)


@triton.jit(do_not_specialize=["rows"])
def _build_li_tail(positions, output, rows, TILE: tl.constexpr):
    row = tl.program_id(0) * TILE + tl.arange(0, TILE)
    pos = tl.load(positions + row, row < rows, other=0).to(tl.int32)
    lane = tl.arange(0, 4)
    group_start = pos & -4
    candidates = group_start[:, None] + lane[None, :]
    tail = tl.where(candidates <= pos[:, None], candidates, -1)
    tl.store(output + row[:, None] * 4 + lane[None, :], tail, row[:, None] < rows)


def build_li_tail(positions):
    rows = positions.shape[0]
    output = torch.empty((rows, 4), dtype=torch.int32, device=positions.device)
    tile = 128
    _build_li_tail[(triton.cdiv(rows, tile),)](positions, output, rows, tile)
    return output


@triton.jit(do_not_specialize=["count", "sentinel"])
def _mask_group_ids(groups, output, count, sentinel, TILE: tl.constexpr):
    index = tl.program_id(0) * TILE + tl.arange(0, TILE)
    valid = index < count
    group = tl.load(groups + index, valid, other=-1)
    sortable = tl.where(group >= 0, group, sentinel)
    tl.store(output + index, sortable, valid)


def mask_group_ids(groups, sentinel, dtype):
    count = groups.numel()
    result = torch.empty_like(groups, dtype=dtype)
    tile = 4096
    _mask_group_ids[(triton.cdiv(count, tile),)](groups, result, count, sentinel, tile)
    return result


@triton.jit(do_not_specialize=["rows", "sentinel"])
def _expand_group_tile(groups, tail, output, rows, sentinel, ROW_TILE: tl.constexpr):
    row = tl.program_id(0) * ROW_TILE + tl.arange(0, ROW_TILE)
    column = tl.arange(0, 512)
    lane = tl.arange(0, 4)
    group = tl.load(
        groups + row[:, None] * 511 + column[None, :], (row[:, None] < rows) & (column[None, :] < 511), other=sentinel
    ).to(tl.int32)
    current = tl.load(tail + row[:, None] * 4 + lane[None, :], row[:, None] < rows, other=-1)
    history = tl.where(group[:, :, None] == sentinel, -1, group[:, :, None] * 4 + lane[None, None, :])
    index = tl.where(column[None, :, None] < 511, history, current[:, None, :])
    out = row[:, None, None] * 2048 + column[None, :, None] * 4 + lane[None, None, :]
    tl.store(output + out, index, row[:, None, None] < rows)


@triton.jit(do_not_specialize=["rows", "sentinel"])
def _expand_group_rows(groups, tail, output, rows, sentinel, TILE: tl.constexpr):
    row = tl.program_id(0) * TILE + tl.arange(0, TILE)
    col = tl.arange(0, 512)
    valid_row = row < rows
    history = col < 511
    valid = valid_row[:, None] & history[None, :]
    group = tl.load(groups + row[:, None] * 511 + col[None, :], valid, other=sentinel).to(tl.int32)
    start = group * 4
    has_group = group != sentinel
    tail0 = tl.load(tail + row * 4, valid_row, other=-1)
    tail1 = tl.load(tail + row * 4 + 1, valid_row, other=-1)
    tail2 = tl.load(tail + row * 4 + 2, valid_row, other=-1)
    tail3 = tl.load(tail + row * 4 + 3, valid_row, other=-1)
    p0 = tl.where(history[None, :], tl.where(has_group, start, -1), tail0[:, None])
    p1 = tl.where(history[None, :], tl.where(has_group, start + 1, -1), tail1[:, None])
    p2 = tl.where(history[None, :], tl.where(has_group, start + 2, -1), tail2[:, None])
    p3 = tl.where(history[None, :], tl.where(has_group, start + 3, -1), tail3[:, None])
    packed = tl.join(tl.join(p0, p2), tl.join(p1, p3)).reshape(TILE, 2048)
    lane = tl.arange(0, 2048)
    tl.store(output + row[:, None] * 2048 + lane[None, :], packed, valid_row[:, None])


def expand_sorted_group_ids(groups, sentinel, tail):
    rows = groups.shape[0]
    output = torch.empty((rows, 2048), dtype=torch.int32, device=groups.device)
    row_tile = 8
    kernel = _expand_group_rows if rows >= 768 else _expand_group_tile
    kernel[(triton.cdiv(rows, row_tile),)](groups, tail, output, rows, sentinel, row_tile)
    return output


@triton.jit(do_not_specialize=["first", "rows"])
def _build_full_recall_rows(output, first, rows, BUDGET: tl.constexpr, RATIO: tl.constexpr, TILE: tl.constexpr):
    width = (BUDGET + 1) * RATIO
    index = tl.program_id(0) * TILE + tl.arange(0, TILE)
    row, column = index // width, index % width
    position = first + row
    cutoff = position // RATIO * RATIO
    tail = cutoff + column - BUDGET * RATIO
    candidate = tl.where(
        column < BUDGET * RATIO, tl.where(column < cutoff, column, -1), tl.where(tail <= position, tail, -1)
    )
    tl.store(output + index, candidate, row < rows)


def build_full_recall_rows(first, rows, budget, ratio, device, dtype):
    """Emit the same sorted history, padding and current tail as TopK."""
    output = torch.empty((rows, (budget + 1) * ratio), device=device, dtype=dtype)
    tile = 512
    _build_full_recall_rows[(triton.cdiv(output.numel(), tile),)](
        output,
        first,
        rows,
        budget,
        ratio,
        tile,
    )
    return output


_POOL_RATIO = 4

_POOL_BUDGET = 511

_CANDIDATES = (_POOL_BUDGET + 1) * _POOL_RATIO

_EXPAND_TILE = 512


@triton.jit(do_not_specialize=["rows"])
def _expand_decode_candidates(
    groups,
    visible,
    output,
    rows,
    TILE: tl.constexpr,
    RATIO: tl.constexpr,
    BUDGET: tl.constexpr,
    CANDIDATES: tl.constexpr,
):
    index = tl.program_id(0) * TILE + tl.arange(0, TILE)
    row = index // CANDIDATES
    column = index % CANDIDATES
    group = column // RATIO
    lane = column % RATIO
    live = row < rows
    position = tl.load(visible + row, live, other=-1).to(tl.int64)
    cutoff = position >> 2
    selected = tl.load(groups + row * BUDGET + group, live & (group < BUDGET), other=-1).to(tl.int64)
    history = tl.where((selected >= 0) & (selected < cutoff), selected * RATIO + lane, -1)
    tail = cutoff * RATIO + lane
    candidate = tl.where(group < BUDGET, history, tl.where(tail <= position, tail, -1))
    tl.store(output + index, candidate, live)


def expand_decode_candidates(groups, visible):
    """Keep the sorted LI order and return the original INT64 candidate contract."""
    rows = groups.shape[0]
    output = torch.empty((rows, _CANDIDATES), dtype=torch.int64, device=groups.device)
    if rows:
        _expand_decode_candidates[(triton.cdiv(rows * _CANDIDATES, _EXPAND_TILE),)](
            groups.contiguous(),
            visible.contiguous(),
            output,
            rows,
            _EXPAND_TILE,
            _POOL_RATIO,
            _POOL_BUDGET,
            _CANDIDATES,
        )
    return output
