# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from typing import NamedTuple

import torch
from vllm.triton_utils import tl, triton


class PrefillPlan(NamedTuple):
    geometry: torch.Tensor
    swa_segments: torch.Tensor
    long_segments: torch.Tensor | None
    # The per-step cache key uses data pointers; keep those buffers alive.
    inputs: tuple[torch.Tensor, ...]


@triton.jit
def _write_segments(
    pages,
    segments,
    req,
    tile,
    first,
    end,
    base,
    segment_base,
    PAGE_ROWS: tl.constexpr,
    STRIDE_REQ: tl.constexpr,
    STRIDE_PAGE: tl.constexpr,
    BLOCK: tl.constexpr,
):
    col = first // PAGE_ROWS + tile * BLOCK + tl.arange(0, BLOCK)
    page_start = col * PAGE_ROWS
    valid = (end > first) & (page_start < end)
    physical = tl.load(pages + req * STRIDE_REQ + col * STRIDE_PAGE, valid, other=0)
    left = tl.maximum(first - page_start, 0)
    right = tl.minimum(end - page_start, PAGE_ROWS)
    dest = (segment_base + col - first // PAGE_ROWS) * 4
    tl.store(segments + dest, physical, valid)
    tl.store(segments + dest + 1, left, valid)
    tl.store(segments + dest + 2, right, valid)
    tl.store(segments + dest + 3, base + page_start + left - first, valid)


@triton.jit(do_not_specialize=["first_req", "num_reqs", "swa_tiles"])
def _build_prefill_plan(
    query_starts,
    seq_lens,
    swa_pages,
    long_pages,
    geometry,
    swa_segments,
    long_segments,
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
):
    request = tl.program_id(0)
    tile = tl.program_id(1)
    req = first_req + request
    peers = tl.arange(0, BLOCK_REQS)
    active = peers < num_reqs
    earlier = peers < request
    q_start = tl.load(query_starts + first_req + peers, active, other=0).to(tl.int32)
    q_end = tl.load(query_starts + first_req + peers + 1, active, other=0).to(tl.int32)
    ends = tl.load(seq_lens + first_req + peers, active, other=0).to(tl.int32)
    starts = tl.maximum(ends - (q_end - q_start) - WINDOW + 1, 0)
    nonempty = active & (q_end > q_start)
    swa_rows = tl.where(nonempty, ends - starts, 0)
    if RATIO > 0:
        long_rows = tl.where(nonempty, ends // RATIO, 0)
    else:
        long_rows = tl.full((BLOCK_REQS,), 0, tl.int32)
    kv_base = tl.sum(tl.where(earlier, swa_rows + long_rows, 0), axis=0)

    q_len = (tl.load(query_starts + req + 1) - tl.load(query_starts + req)).to(tl.int32)
    end = tl.load(seq_lens + req).to(tl.int32)
    first = tl.maximum(end - q_len - WINDOW + 1, 0)
    end = tl.where(q_len > 0, end, first)
    if RATIO > 0:
        long_end = tl.where(q_len > 0, end // RATIO, 0)
    else:
        long_end = 0

    if tile == 0:
        tl.store(geometry + request * 4, first)
        tl.store(geometry + request * 4 + 1, end)
        tl.store(geometry + request * 4 + 2, kv_base)
        tl.store(geometry + request * 4 + 3, long_end)

    if tile < swa_tiles:
        pages_per_req = tl.where(nonempty, tl.cdiv(ends, SWA_PAGE_ROWS) - starts // SWA_PAGE_ROWS, 0)
        segment_base = tl.sum(tl.where(earlier, pages_per_req, 0), axis=0)
        _write_segments(
            swa_pages,
            swa_segments,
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
        _write_segments(
            long_pages,
            long_segments,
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
def _pack_prefill_indices(
    query_starts,
    geometry,
    swa,
    swa_lens,
    long,
    long_lens,
    output,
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
):
    rows = tl.program_id(0) * BLOCK_Q + tl.arange(0, BLOCK_Q)
    cols = tl.program_id(1) * BLOCK_K + tl.arange(0, BLOCK_K)
    valid_rows = rows < num_rows
    peers = tl.arange(0, BLOCK_REQS)
    q_end = tl.load(query_starts + first_req + peers + 1, peers < num_reqs, other=0).to(tl.int32)
    owner = tl.sum(((rows[:, None] + first_row >= q_end[None, :]) & (peers[None, :] < num_reqs)).to(tl.int32), axis=1)
    valid_owner = valid_rows & (owner < num_reqs)
    first = tl.load(geometry + owner * 4, valid_owner, other=0)
    end = tl.load(geometry + owner * 4 + 1, valid_owner, other=0)
    base = tl.load(geometry + owner * 4 + 2, valid_owner, other=0)

    swa_valid = valid_owner[:, None] & (cols[None, :] < SWA_WIDTH)
    if HAS_SWA_LENS:
        swa_length = tl.load(swa_lens + rows * SWA_LENS_STRIDE, valid_rows, other=0)
        swa_valid = swa_valid & (cols[None, :] < swa_length[:, None])
    idx = tl.load(swa + rows[:, None] * SWA_ROW_STRIDE + cols[None, :] * SWA_COL_STRIDE, swa_valid, other=-1).to(
        tl.int32
    )
    value = tl.where(
        swa_valid & (idx >= first[:, None]) & (idx < end[:, None]), idx - first[:, None] + base[:, None], -1
    )

    if LONG_WIDTH > 0:
        long_cols = cols - SWA_WIDTH
        long_valid = valid_owner[:, None] & (long_cols[None, :] >= 0) & (long_cols[None, :] < LONG_WIDTH)
        if HAS_LONG_LENS:
            long_length = tl.load(long_lens + rows * LONG_LENS_STRIDE, valid_rows, other=0)
            long_valid = long_valid & (long_cols[None, :] < long_length[:, None])
        idx = tl.load(
            long + rows[:, None] * LONG_ROW_STRIDE + long_cols[None, :] * LONG_COL_STRIDE, long_valid, other=-1
        ).to(tl.int32)
        long_end = tl.load(geometry + owner * 4 + 3, valid_owner, other=0)
        long_base = base + end - first
        value = tl.where(long_valid & (idx >= 0) & (idx < long_end[:, None]), idx + long_base[:, None], value)

    tl.store(
        output + rows[:, None] * OUT_ROW_STRIDE + cols[None, :],
        value,
        valid_rows[:, None] & (cols[None, :] < OUT_WIDTH),
    )


def build_plan(query_starts, seq_lens, swa_pages, long_pages, group, window, ratio, swa_page_rows, long_page_rows):
    """Make exact-size descriptor views using the host's existing workspace grouping."""
    first_req = group[0][0]
    num_reqs = group[-1][0] - first_req + 1
    swa_counts = [triton.cdiv(end, swa_page_rows) - first // swa_page_rows for _, _, _, first, end, _ in group]
    long_counts = [triton.cdiv(long_rows, long_page_rows) for _, _, _, _, _, long_rows in group] if ratio else [0]
    block_pages = 128
    swa_tiles = triton.cdiv(max(swa_counts), block_pages)
    long_tiles = triton.cdiv(max(long_counts), block_pages)
    geometry = torch.empty((num_reqs, 4), dtype=torch.int32, device=swa_pages.device)
    swa_segments = torch.empty((sum(swa_counts), 4), dtype=torch.int32, device=swa_pages.device)
    long_segments = None
    inputs = (query_starts, seq_lens, swa_pages)
    if long_pages is not None:
        long_segments = torch.empty((sum(long_counts), 4), dtype=torch.int32, device=swa_pages.device)
        inputs = (*inputs, long_pages)
    _build_prefill_plan[(num_reqs, swa_tiles + long_tiles)](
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
        block_pages,
    )
    return PrefillPlan(geometry, swa_segments, long_segments, inputs)


def pack_indices(swa, swa_lens, long, long_lens, query_starts, plan, first_req, first_row, output):
    num_reqs = plan.geometry.shape[0]
    rows, width = output.shape
    block_q, block_k = 4, 128
    if long is not None and rows >= 2048 and 2 <= num_reqs <= 8:
        block_q = 8 if swa.dtype == torch.int64 or long.dtype == torch.int64 else 16
        block_k = 256
    _pack_prefill_indices[(triton.cdiv(rows, block_q), triton.cdiv(width, block_k))](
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
    )
