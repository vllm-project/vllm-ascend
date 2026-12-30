# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Build private logical SFA hit maps and merge their physical pages."""

import torch
from vllm.triton_utils import HAS_TRITON, tl, triton

from vllm_ascend.ops.triton.triton_utils import _resolve_triton_ascend_op, extract_slice, get_element

try:
    from triton.language.extra import tla
except ImportError:
    # TODO: Drop the ordinary Triton fallback when all supported versions
    # provide TLA's scalar UB loads and stores.
    tla = None


_sort = _resolve_triton_ascend_op("sort") if HAS_TRITON else None
_PAGE = 128
_WORDS_PER_PAGE = _PAGE // 32
_PAGES_PER_TILE = 16
_MAX_COLS = 6144
_MAX_ROWS = 4096
# A 32 KiB lookup covers 256K tokens, leaving UB space for sorting a full
# row of 2048 candidates. Wider tables use the same filter for their prefix.
_LOOKUP_WORDS = 8192
_SAMPLE_STEP = 8


if tla is not None:

    @tla.jit(do_not_specialize=["rows", "pitch", "num_requests", "limit", "stripes"])
    def _logical_hits_kernel(
        topk_ptr,
        requests_ptr,
        lengths_ptr,
        maps_ptr,
        rows,
        pitch,
        num_requests,
        limit,
        stripes,
        WIDTH: tla.constexpr,
        WORDS: tla.constexpr,
        META: tla.constexpr,
        STEP: tla.constexpr,
        RESIDUAL: tla.constexpr,
    ):
        with tla.scope.vector():
            pid = tla.program_id(0)
            request = pid // stripes
            stripe = pid % stripes
            tokens = tla.alloc((WIDTH,), tla.int32)
            bitmap = tla.alloc((WORDS,), tla.int32)
            ids = tla.alloc((META,), tla.int32)
            lengths = tla.alloc((META,), tla.int32)
            tla.load_gm_to_ub(tla.view(requests_ptr, (rows,)), tla.subview(ids, (0,), (rows,)))
            tla.load_gm_to_ub(tla.view(lengths_ptr, (rows,)), tla.subview(lengths, (0,), (rows,)))
            output = tla.view(maps_ptr, (WORDS,), offsets=(pid * WORDS,))
            if RESIDUAL:
                # The final merge needs the original sample on every stripe.
                tla.load_gm_to_ub(output, bitmap)
            else:
                tla.fill(bitmap, 0)
            invalid = pid * 0
            # Interleaved rows distribute consecutive queries of a request
            # across cores. No ordering of the request IDs is required.
            for row in range(stripe * STEP, rows, stripes * STEP):
                req = tla.load_scalar(tla.subview(ids, (row,), (1,)))
                if (req < 0) | (req >= num_requests):
                    invalid = 1
                count = tla.load_scalar(tla.subview(lengths, (row,), (1,)))
                if (req == request) & ((count > 0) | (not RESIDUAL)):
                    offset = tla.cast(row, tla.int64) * pitch
                    tla.load_gm_to_ub(tla.view(topk_ptr, (WIDTH,), offsets=(offset,)), tokens)
                    if not RESIDUAL:
                        count = tla.minimum(tla.maximum(count, 0), WIDTH)
                        if (count < WIDTH) & ((count & 1) != 0):
                            # The odd partner alone has a logical-token bound.
                            partner = tla.load_scalar(tla.subview(tokens, (count,), (1,)))
                            count += tla.select(partner < count, 1, 0)
                        if count != WIDTH:
                            invalid = 1
                    for j in range(count):
                        token = tla.load_scalar(tla.subview(tokens, (j,), (1,)))
                        if not RESIDUAL:
                            # Filtered rows already use the spare word for invalid lanes.
                            token = tla.select((token < 0) | (token >= limit), limit, token)
                        word = tla.subview(bitmap, (token >> 5,), (1,))
                        old = tla.load_scalar(word)
                        tla.store_scalar(word, old | (1 << (token & 31)))
            sentinel = tla.subview(bitmap, (limit >> 5,), (1,))
            tla.store_scalar(sentinel, tla.load_scalar(sentinel) | invalid)
            tla.store_ub_to_gm(bitmap, output)


@triton.jit
def _union_words(base_ptr, offsets, stripes, words):
    union = tl.zeros_like(offsets)
    for s in range(stripes):
        union |= tl.load(base_ptr + s * words + offsets)
    return union


@triton.jit(do_not_specialize=["rows", "pitch", "num_requests", "limit", "words", "stripes"])
def _filter_hits_kernel(
    topk_ptr,
    requests_ptr,
    visible_ptr,
    maps_ptr,
    residual_ptr,
    counts_ptr,
    rows,
    pitch,
    num_requests,
    limit,
    words,
    stripes,
    LOOKUP: tl.constexpr,
    WIDTH: tl.constexpr,
):
    col = tl.arange(0, WIDTH)
    masks = (1 << tl.arange(0, 32)).to(tl.float32, bitcast=True)
    # Contiguous, evenly balanced row ranges let each program reuse its
    # sample across adjacent queries without assuming sorted request IDs.
    pid = tl.program_id(0)
    programs = tl.num_programs(0)
    cached_request = tl.full((), -1, tl.int32)
    lookup = tl.zeros((LOOKUP,), tl.int32)
    for row in range(pid * rows // programs, (pid + 1) * rows // programs):
        request = tl.load(requests_ptr + row)
        # Invalid requests are ignored and set the sentinel in the residual pass.
        request = tl.where((request >= 0) & (request < num_requests), request, 0)
        if request != cached_request:
            base = maps_ptr + request * stripes * words
            lookup = _union_words(base, tl.arange(0, LOOKUP), stripes, words)
        cached_request = request
        visible = tl.load(visible_ptr + row)
        # Triton lowers the range variable to a scalar tensor.
        logical = tl.load(topk_ptr + row.to(tl.int64) * pitch + col)  # type: ignore[attr-defined]
        paired = (col == visible) & ((visible & 1) != 0) & (logical < visible)
        valid = ((col < visible) | paired) & (logical >= 0) & (logical < limit)
        token = tl.where(valid, logical, limit)
        # Gather bitcast words to preserve all 32 bits on Ascend. A masked
        # offset keeps the gather in bounds even for tokens beyond the prefix.
        word = tl.gather(lookup.to(tl.float32, bitcast=True), (token >> 5) & (LOOKUP - 1), 0)
        bit = tl.gather(masks, token & 31, 0)
        seen = (word.to(tl.int32, bitcast=True) & bit.to(tl.int32, bitcast=True)) != 0
        keep = (token >= LOOKUP * 32) | (seen == 0)
        count = tl.sum(keep.to(tl.int32), 0)
        if count > 0:
            # Logical tokens and both sentinels fit exactly in FP32.
            keys = tl.where(keep, token, limit + 1).to(tl.float32)
            compact = _sort(keys, descending=False)
            tl.store(residual_ptr + row * WIDTH + col, compact.to(tl.int32), col < count)
        tl.store(counts_ptr + row, count)


@triton.jit(do_not_specialize=["cols", "table_stride", "pages", "stripes", "words", "tiles", "tasks"])
def _merge_hits_kernel(
    maps_ptr,
    table_ptr,
    scratch_ptr,
    cols,
    table_stride,
    pages,
    stripes,
    words,
    tiles,
    tasks,
    TILE: tl.constexpr,
):
    lane = tl.arange(0, TILE * 128)
    bits = 1 << (lane & 31)
    rows = tl.arange(0, 128)
    for task in range(tl.program_id(0), tasks, tl.num_programs(0)):
        request = task // tiles
        first = (task % tiles) * TILE
        page_cols = first + tl.arange(0, TILE)
        ids = tl.load(table_ptr + request.to(tl.int64) * table_stride + page_cols, page_cols < cols, other=-1)
        base = maps_ptr + request * stripes * words
        offsets = first * 4 + tl.arange(0, TILE * 4)
        union = _union_words(base, offsets, stripes, words)
        expanded = tl.gather(union.to(tl.float32, bitcast=True), lane >> 5, 0).to(tl.int32, bitcast=True)
        marked = ((expanded & bits) != 0).to(tl.int32)
        for p in range(TILE):
            if first + p < cols:
                page = get_element(ids, (p,))
                values = extract_slice(marked, (p * 128,), (128,), (1,))
                if (page >= 0) & (page < pages):
                    # Different requests or logical columns can alias a page.
                    tl.atomic_max(scratch_ptr + page * 128 + rows, values, sem="relaxed")
                elif tl.sum(values, 0) != 0:
                    tl.atomic_max(scratch_ptr + pages * 128, 1, sem="relaxed")
        if first == 0:
            bad = 0
            for s in range(stripes):
                bad |= tl.load(base + s * words + cols * 4)
            if bad != 0:
                tl.atomic_max(scratch_ptr + pages * 128, 1, sem="relaxed")


def try_mark_hits(
    topk: torch.Tensor,
    requests: torch.Tensor,
    visible: torch.Tensor,
    table: torch.Tensor,
    scratch: torch.Tensor,
    cores: int,
) -> bool:
    """Union validated 128-row pages, or decline before touching scratch."""
    rows, width = topk.shape[0], topk.shape[-1]
    num_requests, cols = table.shape
    # The largest private map, two metadata vectors and the widest TopK row
    # use 144 KiB of the 192 KiB A3 UB, with one extra DMA block for misses.
    if (
        tla is None
        or width not in (1024, 2048, 4096)
        or not cores <= rows <= _MAX_ROWS
        or num_requests > cores
        or cols > _MAX_COLS
    ):
        return False
    stripes = cores // num_requests
    programs = num_requests * stripes
    words = triton.cdiv(cols * _WORDS_PER_PAGE, _LOOKUP_WORDS) * _LOOKUP_WORDS + 8
    maps = scratch.new_empty((programs, words))
    limit = cols * _PAGE
    # Sampling amortizes the filter only once each core can process at
    # least a full group of rows. All rows still take part in the union.
    sample = width == 2048 and rows >= cores * _SAMPLE_STEP

    def mark(tokens: torch.Tensor, lengths: torch.Tensor, step: int, residual: bool) -> None:
        _logical_hits_kernel[(programs,)](
            tokens,
            requests,
            lengths,
            maps,
            rows,
            tokens.stride(0),
            num_requests,
            limit,
            stripes,
            width,
            words,
            _MAX_ROWS,
            step,
            residual,
        )

    mark(topk, visible, _SAMPLE_STEP if sample else 1, False)
    if sample:
        residual = scratch.new_empty((rows, width))
        counts = scratch.new_empty((rows,))
        # Every filter program reads the complete sample. Keep the updates
        # in a subsequent launch so they cannot race those reads.
        _filter_hits_kernel[(cores,)](
            topk,
            requests,
            visible,
            maps,
            residual,
            counts,
            rows,
            topk.stride(0),
            num_requests,
            limit,
            words,
            stripes,
            _LOOKUP_WORDS,
            width,
            multibuffer=False,  # The 32 KiB lookup stays live across row sorts.
        )
        mark(residual, counts, 1, True)
    tiles = triton.cdiv(cols, _PAGES_PER_TILE)
    tasks = num_requests * tiles
    _merge_hits_kernel[(min(cores, tasks),)](
        maps,
        table,
        scratch,
        cols,
        table.stride(0),
        (scratch.numel() - 1) // _PAGE,
        stripes,
        words,
        tiles,
        tasks,
        _PAGES_PER_TILE,
    )
    return True
