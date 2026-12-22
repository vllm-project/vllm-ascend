# SPDX-License-Identifier: Apache-2.0
"""Pack selected QSA KV blocks in logical order for batch-invariant GBSA."""

import torch
from vllm.triton_utils import tl, triton


@triton.jit
def _pack_selected_blocks(
    key,
    value,
    source_table,
    indices,
    counts,
    visible_lens,
    packed_key,
    packed_value,
    packed_indices,
    packed_lens,
    key_page_stride,
    key_token_stride,
    key_head_stride,
    key_dim_stride,
    value_page_stride,
    value_token_stride,
    value_head_stride,
    value_dim_stride,
    idx_head_stride,
    idx_row_stride,
    idx_group_stride,
    count_head_stride,
    count_row_stride,
    table_row_stride,
    table_col_stride,
    ROWS: tl.constexpr,
    GROUPS: tl.constexpr,
    CAPACITY: tl.constexpr,
    HEADS: tl.constexpr,
    DIM: tl.constexpr,
    DIM_TILE: tl.constexpr,
    GROUP_TILE: tl.constexpr,
):
    tile = tl.program_id(0)
    row = tl.program_id(1)
    head = tl.program_id(2)
    count = tl.load(counts + head * count_head_stride + row * count_row_stride)
    visible = tl.load(visible_lens + row)
    # CANN takes complete groups explicitly and reads the residual from the end of KV.
    tail = visible % 4
    if tile == 0 and head == 0:
        tl.store(packed_lens + row, count * 4 + tail)

    groups = tile * GROUP_TILE + tl.arange(0, GROUP_TILE)
    safe_groups = tl.where(groups < GROUPS, groups, 0)
    tl.store(
        packed_indices + (head * ROWS + row) * GROUPS + safe_groups,
        tl.where(groups < count, groups, -1),
        mask=groups < GROUPS,
    )

    tokens = tile * (4 * GROUP_TILE) + tl.arange(0, 4 * GROUP_TILE)
    slot = tokens // 4
    # Padded slots can exceed GROUPS. Keep the logical slot for the tail.
    safe_slot = tl.where(slot < GROUPS, slot, 0)
    group = tl.load(
        indices + head * idx_head_stride + row * idx_row_stride + safe_slot * idx_group_stride,
        mask=(slot < count) & (slot < GROUPS),
        other=-1,
    )
    group = tl.where((slot == count) & (tokens % 4 < tail), visible // 4, group)
    # Keep masked lanes within the source allocation as Triton may form pointer
    # offsets before applying the load mask.
    safe_group = tl.where(group >= 0, group, 0)
    logical = safe_group * 4 + tokens % 4
    valid = (group >= 0) & (logical < visible)
    logical = tl.where(valid, logical, 0)
    page = tl.load(source_table + row * table_row_stride + (logical // 128) * table_col_stride, mask=valid, other=0).to(
        tl.int64
    )
    channel = tl.arange(0, DIM_TILE)
    safe_channel = tl.where(channel < DIM, channel, 0)
    key_row = page * key_page_stride + (logical % 128) * key_token_stride + head * key_head_stride
    value_row = page * value_page_stride + (logical % 128) * value_token_stride + head * value_head_stride
    mask = valid[:, None] & (channel[None, :] < DIM)
    k = tl.load(key + key_row[:, None] + safe_channel[None, :] * key_dim_stride, mask=mask, other=0.0)
    v = tl.load(value + value_row[:, None] + safe_channel[None, :] * value_dim_stride, mask=mask, other=0.0)
    safe_token = tl.where(tokens < CAPACITY, tokens, 0)
    dest = ((row * CAPACITY + safe_token) * HEADS + head) * DIM
    dest_mask = (tokens[:, None] < CAPACITY) & (channel[None, :] < DIM)
    tl.store(packed_key + dest[:, None] + safe_channel[None, :], k, mask=dest_mask)
    tl.store(packed_value + dest[:, None] + safe_channel[None, :], v, mask=dest_mask)


def pack_selected_kv(key, value, source_table, indices, counts, visible_lens):
    """Give every query the same physical layout for its selected KV blocks.

    Each QSA group contains four tokens. All KV heads share the selected groups
    and their visibility, as established by prepare_qsa_gbsa_inputs.
    """
    heads, rows, groups = indices.shape
    dim = key.shape[-1]
    pages = triton.cdiv(groups * 4 + 3, 128)
    capacity = pages * 128
    shape = (rows * pages, 128, heads, dim)
    packed_key = torch.empty(shape, dtype=key.dtype, device=key.device)
    packed_value = torch.empty_like(packed_key)
    packed_indices = torch.empty(indices.shape, dtype=indices.dtype, device=indices.device)
    packed_lens = torch.empty((rows,), dtype=visible_lens.dtype, device=key.device)
    table = torch.arange(rows * pages, dtype=source_table.dtype, device=key.device).reshape(rows, pages)
    # Each group gathers four vectors. Bound both K and V tiles to 4096
    # elements each so the 256-wide head fits the Ascend 950 unified buffer.
    dim_tile = triton.next_power_of_2(dim)
    group_tile = min(8, max(1, 1024 // dim_tile))
    _pack_selected_blocks[(triton.cdiv(capacity, group_tile * 4), rows, heads)](
        key,
        value,
        source_table,
        indices,
        counts,
        visible_lens,
        packed_key,
        packed_value,
        packed_indices,
        packed_lens,
        *key.stride(),
        *value.stride(),
        *indices.stride(),
        *counts.stride(),
        *source_table.stride(),
        ROWS=rows,
        GROUPS=groups,
        CAPACITY=capacity,
        HEADS=heads,
        DIM=dim,
        DIM_TILE=dim_tile,
        GROUP_TILE=group_tile,
        num_warps=1,
    )
    return packed_key, packed_value, packed_indices, packed_lens, table
