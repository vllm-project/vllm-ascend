# SPDX-License-Identifier: Apache-2.0
"""Gather QSA rows from resident pages for full decode graphs."""

import torch
from vllm.triton_utils import tl, triton


@triton.jit
def _gather_resident_qsa(
    packed,
    compact,
    block_table,
    request_state_indices,
    query_request_indices,
    query_end,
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
    in_selection = lane < width
    active = query < tl.load(query_end)
    request = tl.load(query_request_indices + query, mask=active, other=-1)
    # The connector resets state IDs for outside-batch requests to -1 on replay.
    state = tl.load(request_state_indices + request, mask=(request >= 0) & (request < REQUEST_CAPACITY), other=-1)
    is_group = lane < GROUPS * RATIO
    column = tl.where(is_group, lane // RATIO, GROUPS + lane - GROUPS * RATIO)
    selected = tl.load(compact + query * COMPACT_STRIDE + column, mask=in_selection, other=-1)
    logical = tl.where(is_group, selected * RATIO + lane % RATIO, selected)
    page_index = logical // PAGE_ROWS
    valid_state = (state >= 0) & (state < STATE_CAPACITY)
    valid_page = (selected >= 0) & (page_index >= 0) & (page_index < PAGE_COLUMNS)
    page = tl.load(block_table + state * TABLE_STRIDE + page_index, mask=valid_state & valid_page, other=0)
    valid = (page > 0) & (page < PAGE_COUNT)
    row_in_page = logical.to(tl.int64) % PAGE_ROWS
    src_offset = page.to(tl.int64) * PAGE_STRIDE + row_in_page * ROW_STRIDE + head * 2 * HEAD_DIM
    dst_offset = ((query.to(tl.int64) * HEADS + head) * width + lane) * HEAD_DIM
    key = tl.load(packed + src_offset[:, None] + dim[None, :], mask=valid[:, None], other=0)
    value = tl.load(packed + src_offset[:, None] + HEAD_DIM + dim[None, :], mask=valid[:, None], other=0)
    tl.store(keys + dst_offset[:, None] + dim[None, :], key, mask=in_selection[:, None])
    tl.store(values + dst_offset[:, None] + dim[None, :], value, mask=in_selection[:, None])
    tl.store(mask + query * width + lane, ~valid, mask=(head == 0) & in_selection)


def gather_resident_qsa(
    packed: torch.Tensor,
    compact: torch.Tensor,
    block_table: torch.Tensor,
    request_state_indices: torch.Tensor,
    query_request_indices: torch.Tensor,
    query_end: torch.Tensor,
    head_dim: int,
    ratio: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Expand groups and write FIA-ready KV by reading only resident pages."""
    # The kernel takes page and row strides, but uses direct offsets within each row.
    if any(t.stride(-1) != 1 for t in (packed, compact, block_table, request_state_indices, query_request_indices)):
        raise ValueError("QSA resident gather requires unit inner stride for KV, selections, page table and IDs")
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
        request_state_indices,
        query_request_indices,
        query_end,
        keys,
        values,
        mask,
        compact.stride(0),
        block_table.size(0),
        request_state_indices.numel(),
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
