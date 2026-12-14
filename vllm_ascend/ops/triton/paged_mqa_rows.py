# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Build per-token row metadata for paged MQA."""

import torch
from vllm.triton_utils import tl, triton

_MQA_MAX_ROW_PROGRAMS = 32
_MQA_MAX_PAGES_PER_TILE = 1024


@triton.jit(do_not_specialize=["row_offset"])
def _paged_mqa_rows_kernel(
    ends,
    positions,
    slots,
    used,
    request_pages,
    owners,
    visible,
    row_pages,
    lengths,
    row_offset,
    Tokens: tl.constexpr,
    Requests: tl.constexpr,
    ReqBlock: tl.constexpr,
    Pages: tl.constexpr,
    PageBlock: tl.constexpr,
    PageStride: tl.constexpr,
    TopK: tl.constexpr,
    HasSlots: tl.constexpr,
    HasLengths: tl.constexpr,
    Ratio: tl.constexpr,
    PageRows: tl.constexpr,
):
    tl.static_assert(Requests > 0, "Paged MQA requires at least one request")
    req = tl.arange(0, ReqBlock)
    limits = tl.load(ends + req, req < Requests, 0).to(tl.int32)
    last = tl.load(ends + Requests - 1).to(tl.int32)
    columns = tl.arange(0, PageBlock)
    for row in range(tl.program_id(0), Tokens, tl.num_programs(0)):
        batch_row = row_offset + row
        owner = tl.minimum(tl.sum(((req < Requests) & (batch_row >= limits)).to(tl.int32), 0), Requests - 1)
        pos = tl.load(positions + row).to(tl.int32)
        end = tl.load(used + owner).to(tl.int32)
        live = batch_row < last
        if HasSlots:
            live &= tl.load(slots + row) >= 0
        bound = tl.where(live, tl.maximum(0, tl.minimum((pos + 1) // Ratio, end)), 0)
        # DeepGEMM uses the first row's table and the last row's bound for each group.
        # Copy all pages of the request, and keep padding from shortening a live group.
        page_count = tl.where(bound > 0, tl.minimum(Pages, (end + PageRows - 1) // PageRows), 0)
        for tile in range((page_count + PageBlock - 1) // PageBlock):
            col = tile * PageBlock + columns
            page = tl.load(request_pages + owner * PageStride + col, col < page_count, 0)
            tl.store(row_pages + row * Pages + col, page, col < page_count)
        tl.store(owners + row, tl.where(bound > 0, owner, Requests + batch_row))
        tl.store(visible + row, bound)
        if HasLengths:
            tl.store(lengths + row, tl.minimum(bound, TopK))


def build_mqa_rows(positions, slots, metadata, topk, lengths, ratio, page_rows, *, row_offset=0):
    tokens = positions.numel()
    pages = metadata.block_table.shape[1]
    ends = metadata.query_start_loc[1 : metadata.num_reqs + 1]
    owners = ends.new_empty(tokens, dtype=torch.int32)
    visible = ends.new_empty(tokens, dtype=torch.int32)
    table = metadata.block_table.new_empty((tokens, pages))
    _paged_mqa_rows_kernel[(min(tokens, _MQA_MAX_ROW_PROGRAMS),)](
        ends,
        positions,
        positions if slots is None else slots,
        metadata.cache_seq_lens,
        metadata.block_table,
        owners,
        visible,
        table,
        visible if lengths is None else lengths,
        row_offset,
        tokens,
        ends.numel(),
        triton.next_power_of_2(ends.numel()),
        pages,
        min(_MQA_MAX_PAGES_PER_TILE, triton.next_power_of_2(pages)),
        metadata.block_table.stride(0),
        topk,
        slots is not None,
        lengths is not None,
        ratio,
        page_rows,
    )
    return visible, owners, table


@triton.jit(do_not_specialize=["pages_per_req", "num_pages"])
def _gather_c2_kernel(
    cache,
    table,
    used,
    keys,
    scales,
    pages_per_req,
    num_pages,
    PAGE_ROWS: tl.constexpr,
    PAGE_STRIDE: tl.constexpr,
    TABLE_STRIDE: tl.constexpr,
):
    # Each physical page stores all FP4 keys, followed by all E8M0 pairs.
    cols = tl.arange(0, PAGE_ROWS * 16)
    rows = tl.arange(0, PAGE_ROWS)
    for page in range(tl.program_id(0), num_pages, tl.num_programs(0)):
        req = page // pages_per_req
        col = page % pages_per_req
        length = tl.load(used + req)
        if col * PAGE_ROWS < length:
            block = tl.load(table + req * TABLE_STRIDE + col).to(tl.int64)
            src = cache + block * PAGE_STRIDE
            key = tl.load(src + cols)
            tl.store(keys + page * PAGE_ROWS * 16 + cols, key)
            sf = tl.load(src + PAGE_ROWS * 16 + rows)
            tl.store(scales + page * PAGE_ROWS + rows, sf)


@triton.jit(do_not_specialize=["tokens", "requests", "pitch"])
def _c2_bounds_kernel(
    ends,
    used,
    positions,
    starts,
    stops,
    visible,
    lengths,
    tokens,
    requests,
    pitch,
    TOPK: tl.constexpr,
    HAS_LENGTHS: tl.constexpr,
    BLOCK: tl.constexpr,
):
    for base in range(tl.program_id(0) * BLOCK, tokens, tl.num_programs(0) * BLOCK):
        row = base + tl.arange(0, BLOCK)
        mask = row < tokens
        pos = tl.load(positions + row, mask, 0).to(tl.int32)
        start = tl.full((BLOCK,), 0, tl.int32)
        size = tl.full((BLOCK,), 0, tl.int32)
        for req in range(requests):
            left = tl.load(ends + req)
            right = tl.load(ends + req + 1)
            length = tl.load(used + req)
            live = (row >= left) & (row < right)
            start = tl.where(live, req * pitch, start)
            size = tl.where(live, tl.minimum((pos + 1) // 2, length), size)
        size = tl.maximum(0, size)
        tl.store(starts + row, start, mask)
        tl.store(stops + row, start + size, mask)
        tl.store(visible + row, size, mask)
        if HAS_LENGTHS:
            tl.store(lengths + row, tl.minimum(size, TOPK), mask)


def gather_c2_prefill(cache, positions, metadata, pitch, topk, lengths):
    """Gather padded request segments and global half-open ranges for non-paged C2 MQA."""
    rows = cache.shape[1]
    requests = metadata.num_reqs
    total = requests * pitch
    keys = cache.new_empty((total, 16), dtype=torch.int32)
    scales = cache.new_empty((total, 1), dtype=torch.int32)
    table = metadata.block_table
    _gather_c2_kernel[(32,)](
        cache.view(torch.int32),
        table,
        metadata.cache_seq_lens,
        keys,
        scales,
        pitch // rows,
        total // rows,
        rows,
        cache.stride(0) // 4,
        table.stride(0),
    )
    tokens = positions.numel()
    starts, stops, visible = positions.new_empty((3, tokens), dtype=torch.int32).unbind()
    _c2_bounds_kernel[(32,)](
        metadata.query_start_loc,
        metadata.cache_seq_lens,
        positions,
        starts,
        stops,
        visible,
        lengths if lengths is not None else visible,
        tokens,
        requests,
        pitch,
        topk,
        lengths is not None,
        256,
    )
    return (keys.view(torch.int8), scales.view(torch.int16).t().contiguous().t()), starts, stops, visible
