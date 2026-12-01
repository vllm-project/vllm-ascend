# SPDX-License-Identifier: Apache-2.0
"""Pack logical groups or resolved physical QSA rows into dense GBSA pages."""

import torch
from vllm.triton_utils import tl, triton


@triton.jit(do_not_specialize=["rows"])
def _pack_gbsa_rows(
    cache,
    indices,
    counts,
    visible_lens,
    source_table,
    key_out,
    value_out,
    packed_groups,
    packed_lens,
    dest_table,
    rows,
    TOPK: tl.constexpr,
    INDEX_STRIDE: tl.constexpr,
    SOURCE_PAGES: tl.constexpr,
    RESOLVED: tl.constexpr,
    DEST_PAGES: tl.constexpr,
    PAGE_STRIDE: tl.constexpr,
    ROW_STRIDE: tl.constexpr,
    HEADS: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    CHANNEL_BLOCK: tl.constexpr,
    GROUP_BLOCK: tl.constexpr,
    PAGE_BLOCK: tl.constexpr,
    TILE: tl.constexpr,
    COMPRESS_RATIO: tl.constexpr,
    PAGE_SIZE: tl.constexpr,
):
    row = tl.program_id(0)
    tile = tl.program_id(1)
    token = tile * TILE + tl.arange(0, TILE)
    count = tl.load(counts + row)
    visible = tl.load(visible_lens + row)
    length = count * COMPRESS_RATIO + visible % COMPRESS_RATIO
    live = token < length
    if RESOLVED:
        physical = tl.load(indices + row * INDEX_STRIDE + token, live, other=0)
        source = physical.to(tl.int64) * ROW_STRIDE
    else:
        group_offset = token // COMPRESS_RATIO
        full = group_offset < count
        group = tl.load(indices + row * INDEX_STRIDE + group_offset, full, other=0)
        logical = tl.where(full, group, visible // COMPRESS_RATIO) * COMPRESS_RATIO + token % COMPRESS_RATIO
        page = tl.load(source_table + row * SOURCE_PAGES + logical // PAGE_SIZE, live, other=0)
        source = page.to(tl.int64) * PAGE_STRIDE + (logical % PAGE_SIZE) * ROW_STRIDE

    channel = tl.arange(0, CHANNEL_BLOCK)
    channel_valid = channel < HEADS * HEAD_DIM
    channel_offset = channel // HEAD_DIM * (2 * HEAD_DIM) + channel % HEAD_DIM
    mask = live[:, None] & channel_valid[None, :]
    keys = tl.load(cache + source[:, None] + channel_offset[None, :], mask, other=0)
    values = tl.load(cache + source[:, None] + channel_offset[None, :] + HEAD_DIM, mask, other=0)
    dest = ((row * DEST_PAGES * PAGE_SIZE + token) * (HEADS * HEAD_DIM))[:, None] + channel[None, :]
    tl.store(key_out + dest, keys, channel_valid[None, :])
    tl.store(value_out + dest, values, channel_valid[None, :])

    if tile == 0:
        lane = tl.arange(0, GROUP_BLOCK)
        for head in tl.static_range(HEADS):
            tl.store(packed_groups + (head * rows + row) * TOPK + lane, lane, lane < TOPK)
        pages = tl.arange(0, PAGE_BLOCK)
        tl.store(dest_table + row * DEST_PAGES + pages, row * DEST_PAGES + pages, pages < DEST_PAGES)
        tl.store(packed_lens + row, length)


def pack_qsa_gbsa_rows(
    cache: torch.Tensor,
    indices: torch.Tensor,
    counts: torch.Tensor,
    visible: torch.Tensor,
    source_table: torch.Tensor | None,
    head_dim: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    from vllm_ascend.models.qwen4_exp.gbsa import GBSA_COMPRESS_RATIO, GBSA_PAGE_SIZE, GBSA_RESIDUAL_TOKENS

    # Resolved IDs include the cache's inter-block gaps. Logical indices contain
    # one selection per complete group and use the resident block table.
    heads, rows = counts.shape
    resolved = source_table is None
    topk = indices.shape[-1] // GBSA_COMPRESS_RATIO if resolved else indices.shape[-1]
    pages = triton.cdiv(topk * GBSA_COMPRESS_RATIO + GBSA_RESIDUAL_TOKENS, GBSA_PAGE_SIZE)
    keys = cache.new_empty((rows * pages, GBSA_PAGE_SIZE, heads, head_dim))
    values = torch.empty_like(keys)
    packed_groups = counts.new_empty((heads, rows, topk))
    lengths = torch.empty_like(visible)
    table = counts.new_empty((rows, pages))
    tile = 16
    _pack_gbsa_rows[(rows, pages * GBSA_PAGE_SIZE // tile)](
        cache,
        indices,
        counts,
        visible,
        source_table if source_table is not None else indices,
        keys,
        values,
        packed_groups,
        lengths,
        table,
        rows,
        topk,
        indices.stride(-2),
        0 if source_table is None else source_table.shape[1],
        resolved,
        pages,
        cache.stride(0),
        cache.stride(1),
        heads,
        head_dim,
        triton.next_power_of_2(heads * head_dim),
        triton.next_power_of_2(topk),
        triton.next_power_of_2(pages),
        tile,
        COMPRESS_RATIO=GBSA_COMPRESS_RATIO,
        PAGE_SIZE=GBSA_PAGE_SIZE,
        num_warps=1,
        multibuffer=False,
    )
    return keys, values, packed_groups, lengths, table
