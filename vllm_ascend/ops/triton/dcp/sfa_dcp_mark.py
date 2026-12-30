# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Build private logical SFA hit maps and merge their physical pages."""

import torch
from vllm.triton_utils import tl, triton

from vllm_ascend.ops.triton.triton_utils import extract_slice, get_element

try:
    from triton.language.extra import tla
except ImportError:
    # TODO: Drop the ordinary Triton fallback when all supported versions
    # provide TLA's scalar UB loads and stores.
    tla = None


_PAGE = 128
_WORDS_PER_PAGE = _PAGE // 32
_PAGES_PER_TILE = 16
_MAX_COLS = 6144
_MAX_ROWS = 4096


if tla is not None:

    @tla.jit
    def _insert_token(tokens, bitmap, index, limit):
        value = tla.load_scalar(tla.subview(tokens, (index,), (1,)))
        # A single unsigned comparison sends negative and out-of-table
        # tokens to the spare word after the last logical page.
        token = tla.select(tla.cast(value, tla.uint32) < tla.cast(limit, tla.uint32), value, limit)
        word = tla.subview(bitmap, (token >> 5,), (1,))
        old = tla.load_scalar(word)
        tla.store_scalar(word, old | (1 << (token & 31)))

    @tla.jit(do_not_specialize=["rows", "pitch", "num_requests", "limit", "stripes"])
    def _logical_hits_kernel(
        topk_ptr,
        requests_ptr,
        visible_ptr,
        maps_ptr,
        rows,
        pitch,
        num_requests,
        limit,
        stripes,
        WIDTH: tla.constexpr,
        WORDS: tla.constexpr,
        META: tla.constexpr,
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
            tla.load_gm_to_ub(tla.view(visible_ptr, (rows,)), tla.subview(lengths, (0,), (rows,)))
            tla.fill(bitmap, 0)
            invalid = pid * 0
            # Interleaved rows distribute consecutive queries of a request
            # across cores. No ordering of the request IDs is required.
            for row in range(stripe, rows, stripes):
                req = tla.load_scalar(tla.subview(ids, (row,), (1,)))
                if (req < 0) | (req >= num_requests):
                    invalid = 1
                if req == request:
                    visible = tla.load_scalar(tla.subview(lengths, (row,), (1,)))
                    offset = tla.cast(row, tla.int64) * pitch
                    tla.load_gm_to_ub(tla.view(topk_ptr, (WIDTH,), offsets=(offset,)), tokens)
                    count = tla.minimum(tla.maximum(visible, 0), WIDTH)
                    if (count < WIDTH) & ((count & 1) != 0):
                        # The odd partner alone has a logical-token bound.
                        partner = tla.load_scalar(tla.subview(tokens, (count,), (1,)))
                        count += tla.select(partner < visible, 1, 0)
                    if count != WIDTH:
                        invalid = 1
                    # Interleave independent token loads without separating a
                    # word's read from its write. Neighboring bits may alias.
                    stop = count & -8
                    for j in range(0, stop, 8):
                        for k in tla.static_range(8):
                            _insert_token(tokens, bitmap, j + k, limit)
                    for j in range(stop, count):
                        _insert_token(tokens, bitmap, j, limit)
            sentinel = tla.subview(bitmap, (limit >> 5,), (1,))
            tla.store_scalar(sentinel, tla.load_scalar(sentinel) | invalid)
            tla.store_ub_to_gm(bitmap, tla.view(maps_ptr, (WORDS,), offsets=(pid * WORDS,)))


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
        union = tl.full((TILE * 4,), 0, tl.int32)
        for s in range(stripes):
            union |= tl.load(base + s * words + offsets)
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
    words = (2048 if cols <= 2048 else 4096 if cols <= 4096 else _MAX_COLS) * _WORDS_PER_PAGE + 8
    maps = scratch.new_empty((programs, words))
    _logical_hits_kernel[(programs,)](
        topk, requests, visible, maps, rows, topk.stride(0), num_requests, cols * _PAGE, stripes, width, words, _MAX_ROWS
    )
    tiles = triton.cdiv(cols, _PAGES_PER_TILE)
    tasks = num_requests * tiles
    _merge_hits_kernel[(min(cores, tasks),)](
        maps, table, scratch, cols, table.stride(0), (scratch.numel() - 1) // _PAGE, stripes, words, tiles, tasks,
        _PAGES_PER_TILE,
    )
    return True
