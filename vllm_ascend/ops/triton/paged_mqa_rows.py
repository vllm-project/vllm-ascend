# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Build per-token row metadata for paged MQA."""

from functools import cache as memoize

import torch
from vllm.logger import logger
from vllm.triton_utils import tl, triton

_MQA_MAX_ROW_PROGRAMS = 32
_MQA_MAX_PAGES_PER_TILE = 1024
_PREFILL_MIN_REQ_BLOCK = 16


@triton.jit(do_not_specialize=["row_offset", "Tokens", "Requests"])
def _paged_mqa_rows_kernel(
    query_start_loc,
    positions,
    slots,
    used,
    request_pages,
    owners,
    visible,
    row_pages,
    lengths,
    row_offset,
    Tokens,
    Requests,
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
    req = tl.arange(0, ReqBlock)
    limits = tl.load(query_start_loc + 1 + req, req < Requests, 0).to(tl.int32)
    last = tl.load(query_start_loc + Requests).to(tl.int32)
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
    # Pass the unsliced cumulative lengths to avoid creating a view on
    # every chunk and to keep the pointer aligned for compile-only warmup.
    starts = metadata.query_start_loc
    requests = metadata.num_reqs
    if not 0 < requests < starts.numel():
        raise ValueError("Paged MQA requires a nonempty batch with a terminal query offset")
    # Skip power-of-two rounding for small prefill batches. Decode keeps its smaller blocks.
    req_block = _PREFILL_MIN_REQ_BLOCK
    if slots is not None or requests > req_block:
        req_block = triton.next_power_of_2(requests)
    owners = starts.new_empty(tokens, dtype=torch.int32)
    visible = starts.new_empty(tokens, dtype=torch.int32)
    table = metadata.block_table.new_empty((tokens, pages))
    _paged_mqa_rows_kernel[(min(tokens, _MQA_MAX_ROW_PROGRAMS),)](
        starts,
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
        requests,
        req_block,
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


@triton.jit(do_not_specialize=["tokens", "requests", "pitch", "pages_per_req"])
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
    table,
    segments,
    pages_per_req,
    PAGE_ROWS: tl.constexpr,
    TABLE_STRIDE: tl.constexpr,
    TOPK: tl.constexpr,
    HAS_LENGTHS: tl.constexpr,
    BLOCK: tl.constexpr,
):
    # Emit DeepInfer load segments alongside query bounds, without reading lengths on the host.
    tiles = tl.cdiv(pages_per_req, BLOCK)
    for tile in range(tl.program_id(0), requests * tiles, tl.num_programs(0)):
        request = tile // tiles
        first = tile % tiles * BLOCK
        col = first + tl.arange(0, BLOCK)
        offset = col * PAGE_ROWS
        end = tl.minimum(PAGE_ROWS, tl.maximum(0, tl.load(used + request) - offset))
        block = tl.load(table + request * TABLE_STRIDE + col, (col < pages_per_req) & (end > 0), -1)
        dst = request * pitch + offset
        # [physical page, first row, exclusive end, destination row]
        record = tl.join(tl.join(block, end), tl.join(tl.full((BLOCK,), 0, tl.int32), dst))
        field = first * 4 + tl.arange(0, BLOCK * 4)
        tl.store(
            segments + request * pages_per_req * 4 + field, tl.reshape(record, (BLOCK * 4,)), field < pages_per_req * 4
        )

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


@memoize
def _index_gather():
    # Resolve the optional FlashMLA assets only once per worker, including failed imports.
    try:
        from vllm_ascend.models.deepseek_v41.flashmla_kv.cache import gather_index
    except (ImportError, OSError) as exc:
        logger.warning("C2 Prefill falling back to paged MQA because the FlashMLA KV loader is unavailable: %s", exc)
        return None
    return gather_index


def gather_c2_prefill(cache, positions, metadata, pitch, topk, lengths):
    """Gather padded request segments and causal bounds, or return None without a KV loader."""
    gather_index = _index_gather()
    if gather_index is None:
        return None
    rows = cache.shape[1]
    requests = metadata.num_reqs
    table = metadata.block_table
    pages_per_req = min(table.shape[1], pitch // rows)
    segments = table.new_empty((requests * pages_per_req, 4))
    tokens = positions.numel()
    starts, stops, visible = positions.new_empty((3, tokens), dtype=torch.int32).unbind()
    _c2_bounds_kernel[(_MQA_MAX_ROW_PROGRAMS,)](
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
        table,
        segments,
        pages_per_req,
        rows,
        table.stride(0),
        topk,
        lengths is not None,
        256,
    )
    return gather_index(cache, segments, requests * pitch), starts, stops, visible
