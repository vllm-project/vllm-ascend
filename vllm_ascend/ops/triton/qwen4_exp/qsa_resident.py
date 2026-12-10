# SPDX-License-Identifier: Apache-2.0
"""Gather QSA rows from resident pages for full decode graphs."""

import torch
from vllm.triton_utils import tl, triton


@triton.jit
def _gather_resident_qsa(
    packed,
    compact,
    block_table,
    state_ids,
    request_ids,
    valid_rows,
    keys,
    values,
    mask,
    COMPACT_STRIDE: tl.constexpr,
    STATE_CAPACITY: tl.constexpr,
    REQUEST_CAPACITY: tl.constexpr,
    PAGE_COLUMNS: tl.constexpr,
    TABLE_STRIDE: tl.constexpr,
    PAGE_COUNT: tl.constexpr,
    PAGE_ROWS: tl.constexpr,
    PAGE_STRIDE: tl.constexpr,
    ROW_STRIDE: tl.constexpr,
    HEADS: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    GROUPS: tl.constexpr,
    RATIO: tl.constexpr,
    TILE_ROWS: tl.constexpr,
):
    query = tl.program_id(0)
    head = tl.program_id(1)
    lane = tl.program_id(2) * TILE_ROWS + tl.arange(0, TILE_ROWS)
    dim = tl.arange(0, HEAD_DIM)
    width: tl.constexpr = GROUPS * RATIO + RATIO - 1
    active = query < tl.load(valid_rows)
    request = tl.load(request_ids + query, mask=active, other=-1)
    # The connector resets state IDs for outside-batch requests to -1 on replay.
    state = tl.load(state_ids + request, mask=(request >= 0) & (request < REQUEST_CAPACITY), other=-1)
    is_group = lane < GROUPS * RATIO
    column = tl.where(is_group, lane // RATIO, GROUPS + lane - GROUPS * RATIO)
    selected = tl.load(compact + query * COMPACT_STRIDE + column, mask=lane < width, other=-1)
    logical = tl.where(is_group, selected * RATIO + lane % RATIO, selected)
    page_index = logical // PAGE_ROWS
    valid_state = (state >= 0) & (state < STATE_CAPACITY)
    valid_page = (selected >= 0) & (page_index >= 0) & (page_index < PAGE_COLUMNS)
    page = tl.load(block_table + state * TABLE_STRIDE + page_index, mask=valid_state & valid_page, other=0)
    valid = (page > 0) & (page < PAGE_COUNT)
    src = page.to(tl.int64) * PAGE_STRIDE + logical.to(tl.int64) % PAGE_ROWS * ROW_STRIDE + head * 2 * HEAD_DIM
    dst = ((query * HEADS + head) * width + lane) * HEAD_DIM
    key = tl.load(packed + src[:, None] + dim[None, :], mask=valid[:, None], other=0)
    value = tl.load(packed + src[:, None] + HEAD_DIM + dim[None, :], mask=valid[:, None], other=0)
    tl.store(keys + dst[:, None] + dim[None, :], key, mask=(lane < width)[:, None])
    tl.store(values + dst[:, None] + dim[None, :], value, mask=(lane < width)[:, None])
    tl.store(mask + query * width + lane, ~valid, mask=(head == 0) & (lane < width))


def gather_resident_qsa(
    packed: torch.Tensor,
    compact: torch.Tensor,
    block_table: torch.Tensor,
    state_ids: torch.Tensor,
    request_ids: torch.Tensor,
    valid_rows: torch.Tensor,
    head_dim: int,
    ratio: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Expand groups and write FIA-ready KV by reading only resident pages."""
    queries = compact.size(0)
    num_heads = packed.size(-1) // (2 * head_dim)
    groups = compact.size(1) - (ratio - 1)
    width = groups * ratio + (ratio - 1)
    keys = packed.new_empty((queries, num_heads, width, head_dim))
    values = torch.empty_like(keys)
    mask = torch.empty((queries, width), device=packed.device, dtype=torch.bool)
    tile_rows = 8
    _gather_resident_qsa[(queries, num_heads, triton.cdiv(width, tile_rows))](
        packed,
        compact,
        block_table,
        state_ids,
        request_ids,
        valid_rows,
        keys,
        values,
        mask,
        compact.stride(0),
        block_table.size(0),
        state_ids.numel(),
        block_table.size(1),
        block_table.stride(0),
        packed.size(0),
        packed.size(1),
        packed.stride(0),
        packed.stride(1),
        num_heads,
        head_dim,
        groups,
        ratio,
        tile_rows,
        multibuffer=False,
    )
    return keys, values, mask
