# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Copy selected A5 PA_BBND pages without materializing their padded backing allocation."""

import torch
from vllm.triton_utils import tl, triton


@triton.jit
def _gather_pages(
    src, pages, dst, page_stride, row_stride, col_stride, ROWS: tl.constexpr, COLS: tl.constexpr, TILE: tl.constexpr
):
    page = tl.program_id(0)
    offsets = tl.program_id(1) * TILE + tl.arange(0, TILE)
    src_page = tl.load(pages + page).to(tl.int64)
    valid = offsets < ROWS * COLS
    safe = tl.where(valid, offsets, 0)
    src_offsets = src_page * page_stride + (safe // COLS) * row_stride + (safe % COLS) * col_stride
    values = tl.load(src + src_offsets)
    tl.store(dst + page.to(tl.int64) * ROWS * COLS + offsets, values, mask=valid)


def gather_packed_pages(cache: torch.Tensor, pages: torch.Tensor) -> torch.Tensor:
    _, rows, heads, cols = cache.shape
    assert heads == 1
    out = cache.new_empty((pages.numel(), rows, heads, cols))
    if pages.numel():
        tile = min(4096, triton.next_power_of_2(rows * cols))
        _gather_pages[(pages.numel(), triton.cdiv(rows * cols, tile))](
            cache, pages, out, cache.stride(0), cache.stride(1), cache.stride(3), rows, cols, tile
        )
    return out
