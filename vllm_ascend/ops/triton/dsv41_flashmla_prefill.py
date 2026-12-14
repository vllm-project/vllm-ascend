# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from collections.abc import Sequence
from typing import NamedTuple

import torch
from vllm.triton_utils import tl, triton

_PLAN_COLUMNS = 4
_SEGMENT_COLUMNS = 4
_PAGES_PER_TILE = 128
_DEFAULT_QUERY_TILE = 4
_DEFAULT_INDEX_TILE = 128
_WIDE_INDEX_TILE = 256
_MIN_ROWS_FOR_WIDE_TILE = 2048
_MAX_REQUESTS_FOR_WIDE_TILE = 8
_MAX_REQUESTS_FOR_ROW_TILE = 16
_SWA_WIDTH = 128
_LONG_WIDTH = 512


class PrefillRequestRange(NamedTuple):
    request_id: int
    query_start: int
    query_end: int
    swa_start: int
    swa_end: int
    compressed_rows: int


class PrefillPlan(NamedTuple):
    geometry: torch.Tensor
    swa_segments: torch.Tensor
    long_segments: torch.Tensor | None
    # The per-step cache key uses data pointers; keep those buffers alive.
    inputs: tuple[torch.Tensor, ...]


@triton.jit
def _write_page_segments(
    pages_ptr,
    segments_ptr,
    request_id,
    page_tile,
    range_start,
    range_end,
    kv_base,
    first_segment,
    PAGE_ROWS: tl.constexpr,
    STRIDE_REQ: tl.constexpr,
    STRIDE_PAGE: tl.constexpr,
    BLOCK: tl.constexpr,
    SEGMENT_COLUMNS: tl.constexpr = _SEGMENT_COLUMNS,
):
    col = range_start // PAGE_ROWS + page_tile * BLOCK + tl.arange(0, BLOCK)
    page_start = col * PAGE_ROWS
    valid = (range_end > range_start) & (page_start < range_end)
    physical = tl.load(pages_ptr + request_id * STRIDE_REQ + col * STRIDE_PAGE, valid, other=0)
    left = tl.maximum(range_start - page_start, 0)
    right = tl.minimum(range_end - page_start, PAGE_ROWS)
    # A gather segment stores (physical page, start row, end row, destination row).
    dest = (first_segment + col - range_start // PAGE_ROWS) * SEGMENT_COLUMNS
    tl.store(segments_ptr + dest, physical, valid)
    tl.store(segments_ptr + dest + 1, left, valid)
    tl.store(segments_ptr + dest + 2, right, valid)
    tl.store(segments_ptr + dest + 3, kv_base + page_start + left - range_start, valid)


@triton.jit(do_not_specialize=["first_req", "num_reqs", "swa_tiles"])
def _build_prefill_plan_kernel(
    query_starts_ptr,
    seq_lens_ptr,
    swa_pages_ptr,
    long_pages_ptr,
    geometry_ptr,
    swa_segments_ptr,
    long_segments_ptr,
    first_req,
    num_reqs,
    swa_tiles,
    WINDOW: tl.constexpr,
    RATIO: tl.constexpr,
    SWA_PAGE_ROWS: tl.constexpr,
    LONG_PAGE_ROWS: tl.constexpr,
    SWA_STRIDE_REQ: tl.constexpr,
    SWA_STRIDE_PAGE: tl.constexpr,
    LONG_STRIDE_REQ: tl.constexpr,
    LONG_STRIDE_PAGE: tl.constexpr,
    BLOCK_REQS: tl.constexpr,
    BLOCK_PAGES: tl.constexpr,
    PLAN_COLUMNS: tl.constexpr = _PLAN_COLUMNS,
):
    request = tl.program_id(0)
    tile = tl.program_id(1)
    req = first_req + request
    peers = tl.arange(0, BLOCK_REQS)
    active = peers < num_reqs
    earlier = peers < request
    q_start = tl.load(query_starts_ptr + first_req + peers, active, other=0).to(tl.int32)
    q_end = tl.load(query_starts_ptr + first_req + peers + 1, active, other=0).to(tl.int32)
    ends = tl.load(seq_lens_ptr + first_req + peers, active, other=0).to(tl.int32)
    starts = tl.maximum(ends - (q_end - q_start) - WINDOW + 1, 0)
    nonempty = active & (q_end > q_start)
    swa_rows = tl.where(nonempty, ends - starts, 0)
    if RATIO > 0:
        long_rows = tl.where(nonempty, ends // RATIO, 0)
    else:
        long_rows = tl.full((BLOCK_REQS,), 0, tl.int32)
    kv_base = tl.sum(tl.where(earlier, swa_rows + long_rows, 0), axis=0)

    q_len = (tl.load(query_starts_ptr + req + 1) - tl.load(query_starts_ptr + req)).to(tl.int32)
    end = tl.load(seq_lens_ptr + req).to(tl.int32)
    first = tl.maximum(end - q_len - WINDOW + 1, 0)
    end = tl.where(q_len > 0, end, first)
    if RATIO > 0:
        long_end = tl.where(q_len > 0, end // RATIO, 0)
    else:
        long_end = 0

    if tile == 0:
        # Per-request geometry stores (SWA start, SWA end, gather offset, long end).
        tl.store(geometry_ptr + request * PLAN_COLUMNS, first)
        tl.store(geometry_ptr + request * PLAN_COLUMNS + 1, end)
        tl.store(geometry_ptr + request * PLAN_COLUMNS + 2, kv_base)
        tl.store(geometry_ptr + request * PLAN_COLUMNS + 3, long_end)

    if tile < swa_tiles:
        pages_per_req = tl.where(nonempty, tl.cdiv(ends, SWA_PAGE_ROWS) - starts // SWA_PAGE_ROWS, 0)
        segment_base = tl.sum(tl.where(earlier, pages_per_req, 0), axis=0)
        _write_page_segments(
            swa_pages_ptr,
            swa_segments_ptr,
            req,
            tile,
            first,
            end,
            kv_base,
            segment_base,
            SWA_PAGE_ROWS,
            SWA_STRIDE_REQ,
            SWA_STRIDE_PAGE,
            BLOCK_PAGES,
        )
    elif RATIO > 0:
        segment_base = tl.sum(tl.where(earlier, tl.cdiv(long_rows, LONG_PAGE_ROWS), 0), axis=0)
        _write_page_segments(
            long_pages_ptr,
            long_segments_ptr,
            req,
            tile - swa_tiles,
            0,
            long_end,
            kv_base + end - first,
            segment_base,
            LONG_PAGE_ROWS,
            LONG_STRIDE_REQ,
            LONG_STRIDE_PAGE,
            BLOCK_PAGES,
        )


@triton.jit(do_not_specialize=["first_req", "num_reqs", "first_row", "num_rows"])
def _combine_prefill_indices_kernel(
    query_starts_ptr,
    geometry_ptr,
    swa_ptr,
    swa_lens_ptr,
    long_ptr,
    long_lens_ptr,
    output_ptr,
    first_req,
    num_reqs,
    first_row,
    num_rows,
    SWA_WIDTH: tl.constexpr,
    LONG_WIDTH: tl.constexpr,
    OUT_WIDTH: tl.constexpr,
    SWA_ROW_STRIDE: tl.constexpr,
    SWA_COL_STRIDE: tl.constexpr,
    SWA_LENS_STRIDE: tl.constexpr,
    LONG_ROW_STRIDE: tl.constexpr,
    LONG_COL_STRIDE: tl.constexpr,
    LONG_LENS_STRIDE: tl.constexpr,
    OUT_ROW_STRIDE: tl.constexpr,
    HAS_SWA_LENS: tl.constexpr,
    HAS_LONG_LENS: tl.constexpr,
    BLOCK_REQS: tl.constexpr,
    BLOCK_Q: tl.constexpr,
    BLOCK_K: tl.constexpr,
    WHOLE_ROWS: tl.constexpr,
    PLAN_COLUMNS: tl.constexpr = _PLAN_COLUMNS,
):
    rows = tl.program_id(0) * BLOCK_Q + tl.arange(0, BLOCK_Q)
    valid_rows = rows < num_rows
    peers = tl.arange(0, BLOCK_REQS)
    q_end = tl.load(query_starts_ptr + first_req + peers + 1, peers < num_reqs, other=0).to(tl.int32)
    # Counting query ends also skips requests with no rows inside the group.
    owner = tl.sum(((rows[:, None] + first_row >= q_end[None, :]) & (peers[None, :] < num_reqs)).to(tl.int32), axis=1)
    valid_owner = valid_rows & (owner < num_reqs)
    first = tl.load(geometry_ptr + owner * PLAN_COLUMNS, valid_owner, other=0)
    end = tl.load(geometry_ptr + owner * PLAN_COLUMNS + 1, valid_owner, other=0)
    base = tl.load(geometry_ptr + owner * PLAN_COLUMNS + 2, valid_owner, other=0)

    if WHOLE_ROWS:
        # Share the request lookup across the SWA tile and any compressed tiles.
        cols = tl.arange(0, BLOCK_K)
        out = output_ptr + rows[:, None] * OUT_ROW_STRIDE
        ptr = swa_ptr + rows[:, None] * SWA_ROW_STRIDE + cols[None, :] * SWA_COL_STRIDE
        idx = tl.load(ptr, valid_rows[:, None], other=-1)
        valid = (idx >= first[:, None]) & (idx < end[:, None])
        if HAS_SWA_LENS:
            length = tl.load(swa_lens_ptr + rows * SWA_LENS_STRIDE, valid_rows, other=0)
            valid &= cols[None, :] < length[:, None]
        tl.store(out + cols[None, :], tl.where(valid, idx + (base - first)[:, None], -1), valid_rows[:, None])

        if LONG_WIDTH == 0:
            return

        long_end = tl.load(geometry_ptr + owner * PLAN_COLUMNS + 3, valid_owner, other=0)
        long_base = base + end - first
        if HAS_LONG_LENS:
            long_length = tl.load(long_lens_ptr + rows * LONG_LENS_STRIDE, valid_rows, other=0)
        for tile in tl.static_range(LONG_WIDTH // BLOCK_K):
            k = tile * BLOCK_K + cols
            ptr = long_ptr + rows[:, None] * LONG_ROW_STRIDE + k[None, :] * LONG_COL_STRIDE
            idx = tl.load(ptr, valid_rows[:, None], other=-1)
            valid = (idx >= 0) & (idx < long_end[:, None])
            if HAS_LONG_LENS:
                valid &= k[None, :] < long_length[:, None]
            tl.store(out + SWA_WIDTH + k[None, :], tl.where(valid, idx + long_base[:, None], -1), valid_rows[:, None])
        return

    cols = tl.program_id(1) * BLOCK_K + tl.arange(0, BLOCK_K)
    swa_valid = valid_owner[:, None] & (cols[None, :] < SWA_WIDTH)
    if HAS_SWA_LENS:
        swa_length = tl.load(swa_lens_ptr + rows * SWA_LENS_STRIDE, valid_rows, other=0)
        swa_valid = swa_valid & (cols[None, :] < swa_length[:, None])
    idx = tl.load(swa_ptr + rows[:, None] * SWA_ROW_STRIDE + cols[None, :] * SWA_COL_STRIDE, swa_valid, other=-1)
    value = tl.where(
        swa_valid & (idx >= first[:, None]) & (idx < end[:, None]),
        idx.to(tl.int32) - first[:, None] + base[:, None],
        -1,
    )

    if LONG_WIDTH > 0:
        long_cols = cols - SWA_WIDTH
        long_valid = valid_owner[:, None] & (long_cols[None, :] >= 0) & (long_cols[None, :] < LONG_WIDTH)
        if HAS_LONG_LENS:
            long_length = tl.load(long_lens_ptr + rows * LONG_LENS_STRIDE, valid_rows, other=0)
            long_valid = long_valid & (long_cols[None, :] < long_length[:, None])
        idx = tl.load(
            long_ptr + rows[:, None] * LONG_ROW_STRIDE + long_cols[None, :] * LONG_COL_STRIDE, long_valid, other=-1
        )
        long_end = tl.load(geometry_ptr + owner * PLAN_COLUMNS + 3, valid_owner, other=0)
        long_base = base + end - first
        value = tl.where(
            long_valid & (idx >= 0) & (idx < long_end[:, None]), idx.to(tl.int32) + long_base[:, None], value
        )

    tl.store(
        output_ptr + rows[:, None] * OUT_ROW_STRIDE + cols[None, :],
        value,
        valid_rows[:, None] & (cols[None, :] < OUT_WIDTH),
    )


def build_prefill_plan(
    query_starts: torch.Tensor,
    seq_lens: torch.Tensor,
    swa_pages: torch.Tensor,
    long_pages: torch.Tensor | None,
    group: Sequence[PrefillRequestRange],
    window: int,
    ratio: int,
    swa_page_rows: int,
    long_page_rows: int,
) -> PrefillPlan:
    """Build packed-KV gather descriptors for one prefill workspace group."""
    first_req = group[0].request_id
    num_reqs = group[-1].request_id - first_req + 1
    swa_counts = [triton.cdiv(r.swa_end, swa_page_rows) - r.swa_start // swa_page_rows for r in group]
    long_counts = [triton.cdiv(r.compressed_rows, long_page_rows) for r in group] if ratio else [0]
    swa_tiles = triton.cdiv(max(swa_counts), _PAGES_PER_TILE)
    long_tiles = triton.cdiv(max(long_counts), _PAGES_PER_TILE)
    geometry = torch.empty((num_reqs, _PLAN_COLUMNS), dtype=torch.int32, device=swa_pages.device)
    swa_segments = torch.empty((sum(swa_counts), _SEGMENT_COLUMNS), dtype=torch.int32, device=swa_pages.device)
    long_segments = None
    inputs: tuple[torch.Tensor, ...] = (query_starts, seq_lens, swa_pages)
    if long_pages is not None:
        long_segments = torch.empty((sum(long_counts), _SEGMENT_COLUMNS), dtype=torch.int32, device=swa_pages.device)
        inputs = (*inputs, long_pages)
    _build_prefill_plan_kernel[(num_reqs, swa_tiles + long_tiles)](
        query_starts,
        seq_lens,
        swa_pages,
        long_pages if long_pages is not None else swa_pages,
        geometry,
        swa_segments,
        long_segments if long_segments is not None else swa_segments,
        first_req,
        num_reqs,
        swa_tiles,
        window,
        ratio,
        swa_page_rows,
        long_page_rows,
        *swa_pages.stride(),
        *(long_pages.stride() if long_pages is not None else swa_pages.stride()),
        triton.next_power_of_2(num_reqs),
        _PAGES_PER_TILE,
    )
    return PrefillPlan(geometry, swa_segments, long_segments, inputs)


def combine_prefill_indices(
    swa: torch.Tensor,
    swa_lens: torch.Tensor | None,
    long: torch.Tensor | None,
    long_lens: torch.Tensor | None,
    query_starts: torch.Tensor,
    plan: PrefillPlan,
    first_req: int,
    first_row: int,
    output: torch.Tensor,
) -> None:
    """Write gather-buffer row indices into the caller's preallocated output."""
    num_reqs = plan.geometry.shape[0]
    rows, width = output.shape
    block_q, block_k = _DEFAULT_QUERY_TILE, _DEFAULT_INDEX_TILE
    whole_rows = (
        num_reqs <= _MAX_REQUESTS_FOR_ROW_TILE
        and swa.dtype == torch.int32
        and swa.shape[1] == _SWA_WIDTH
        and (long is None or (long.dtype == torch.int32 and long.shape[1] == _LONG_WIDTH))
        and width == (_SWA_WIDTH if long is None else _SWA_WIDTH + _LONG_WIDTH)
    )
    # Wider tiles amortize the owner lookup for large chunks with a small
    # number of requests. INT64 inputs use fewer query rows per tile.
    if whole_rows:
        block_q, block_k = (64 if long is None else 16), _SWA_WIDTH
    elif long is not None and rows >= _MIN_ROWS_FOR_WIDE_TILE and 2 <= num_reqs <= _MAX_REQUESTS_FOR_WIDE_TILE:
        block_q = 8 if swa.dtype == torch.int64 or long.dtype == torch.int64 else 16
        block_k = _WIDE_INDEX_TILE
    grid = (triton.cdiv(rows, block_q), 1 if whole_rows else triton.cdiv(width, block_k))
    _combine_prefill_indices_kernel[grid](
        query_starts,
        plan.geometry,
        swa,
        swa_lens if swa_lens is not None else swa,
        long if long is not None else swa,
        long_lens if long_lens is not None else swa,
        output,
        first_req,
        num_reqs,
        first_row,
        rows,
        swa.shape[1],
        long.shape[1] if long is not None else 0,
        width,
        *swa.stride(),
        swa_lens.stride(0) if swa_lens is not None else 0,
        *(long.stride() if long is not None else swa.stride()),
        long_lens.stride(0) if long_lens is not None else 0,
        output.stride(0),
        swa_lens is not None,
        long_lens is not None,
        triton.next_power_of_2(num_reqs),
        block_q,
        block_k,
        whole_rows,
    )
