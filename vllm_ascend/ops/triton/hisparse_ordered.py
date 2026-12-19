# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Emit ordered causal indices when no TopK cutoff is possible."""

from vllm.triton_utils import tl, triton


@triton.jit(do_not_specialize=["requests"])
def _short_indices(ends, lengths, output, requests, REQUEST_TILE: tl.constexpr, K: tl.constexpr):
    row = tl.program_id(0)
    req = tl.arange(0, REQUEST_TILE)
    boundaries = tl.load(ends + req, req < requests, other=2147483647)
    owner = tl.sum((boundaries <= row).to(tl.int32), axis=0)
    end = tl.load(ends + owner, owner < requests, other=0)
    length = tl.load(lengths + owner, owner < requests, other=0)
    visible = tl.where(owner < requests, length - (end - row - 1), 0)
    col = tl.arange(0, K)
    tl.store(output + row * K + col, tl.where(col < visible, col, -1))


def short_ordered_indices(ends, lengths, output):
    """Emit all visible indices when the entire page table has fewer than K tokens."""
    _short_indices[(output.size(0),)](
        ends, lengths, output, lengths.numel(), REQUEST_TILE=triton.next_power_of_2(lengths.numel()), K=2048
    )
    return output


@triton.jit(do_not_specialize=["num_slots"])
def _map_strided_pages(
    pages,
    logical_slots,
    mapped_pages,
    mapped_slots,
    num_slots,
    SRC_ROW: tl.constexpr,
    DST_ROW: tl.constexpr,
    COLUMNS: tl.constexpr,
    TILES: tl.constexpr,
    BLOCK_STRIDE: tl.constexpr,
    PAGE_SIZE: tl.constexpr,
    TILE: tl.constexpr,
):
    tile = tl.program_id(0)
    lane = tl.arange(0, TILE)
    if tile == 0:
        valid = lane < num_slots
        slot = tl.load(logical_slots + lane, valid, other=-1)
        # Account for the padding between consecutive physical pages. Preserve
        # the row offset, and map every negative sentinel to the padding slot.
        page = tl.maximum(slot, 0) // PAGE_SIZE
        address = slot + page * ((BLOCK_STRIDE - 1) * PAGE_SIZE)
        tl.store(mapped_slots + lane, tl.where(slot >= 0, address, -1), valid)
    else:
        row = (tile - 1) // TILES
        col = ((tile - 1) % TILES) * TILE + lane
        valid = col < COLUMNS
        block = tl.load(pages + row * SRC_ROW + col, valid, other=0)
        tl.store(mapped_pages + row * DST_ROW + col, block * BLOCK_STRIDE, valid)


def map_strided_pages(pages, slots, mapped_pages, mapped_slots, stride, page_size):
    """Map decode slots and page IDs directly into the two graph-stable views."""
    rows, columns = pages.shape
    tiles = triton.cdiv(columns, 512)
    _map_strided_pages[(1 + rows * tiles,)](
        pages,
        slots,
        mapped_pages,
        mapped_slots,
        slots.numel(),
        pages.stride(0),
        mapped_pages.stride(0),
        columns,
        tiles,
        stride,
        page_size,
        512,
    )
