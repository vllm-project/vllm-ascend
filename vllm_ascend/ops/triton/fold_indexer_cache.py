# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Maintain the 8-token fused K+scale view required by A5 QSLI."""

import torch
from vllm.triton_utils import tl, triton

FOLDED_GROUP_ROWS = 8
INDEX_KEY_BYTES = 64
INDEX_SCALE_BYTES = 4
FOLDED_ROW_BYTES = FOLDED_GROUP_ROWS * (INDEX_KEY_BYTES + INDEX_SCALE_BYTES)


@triton.jit
def _fold_indexer_rows(
    slots_ptr,
    key_ptr,
    scale_ptr,
    folded_ptr,
    key_page_stride,
    key_row_stride,
    scale_page_stride,
    scale_row_stride,
    folded_page_stride,
    folded_row_stride,
    FOLDED_GROUP_ROWS: tl.constexpr,
    INDEX_KEY_BYTES: tl.constexpr,
    INDEX_SCALE_BYTES: tl.constexpr,
):
    token = tl.program_id(0)
    page = tl.load(slots_ptr + token * 2).to(tl.int64)
    row = tl.load(slots_ptr + token * 2 + 1).to(tl.int64)
    valid = (page >= 0) & (row >= 0)
    group = row // FOLDED_GROUP_ROWS
    within = row % FOLDED_GROUP_ROWS
    key_offset = tl.arange(0, INDEX_KEY_BYTES)
    scale_offset = tl.arange(0, INDEX_SCALE_BYTES)
    key = tl.load(
        key_ptr + page * key_page_stride + row * key_row_stride + key_offset,
        mask=valid,
        other=0,
    )
    scale = tl.load(
        scale_ptr + page * scale_page_stride + row * scale_row_stride + scale_offset,
        mask=valid,
        other=0,
    )
    destination = folded_ptr + page * folded_page_stride + group * folded_row_stride
    tl.store(destination + within * INDEX_KEY_BYTES + key_offset, key, mask=valid)
    tl.store(
        destination + FOLDED_GROUP_ROWS * INDEX_KEY_BYTES + within * INDEX_SCALE_BYTES + scale_offset,
        scale,
        mask=valid,
    )


def validate_folded_index_cache(folded: torch.Tensor, key: torch.Tensor) -> None:
    if key.shape[1] % FOLDED_GROUP_ROWS:
        raise ValueError("A5 index page size must be divisible by eight")
    expected = (key.shape[0], key.shape[1] // FOLDED_GROUP_ROWS, 1, FOLDED_ROW_BYTES)
    if folded.shape != expected or folded.stride(-1) != 1 or folded.dtype != torch.uint8 or folded.device != key.device:
        raise ValueError("A5 folded index cache requires a byte plane with eight K/scale pairs per group")


def fold_indexer_cache_rows(
    cache: tuple[torch.Tensor, torch.Tensor],
    folded: torch.Tensor,
    slots: torch.Tensor,
) -> None:
    """Copy freshly written token rows into their candidate-block group."""
    key, scale = cache
    if slots.ndim != 2 or slots.shape[1] != 2 or slots.dtype != torch.int32:
        raise ValueError("folded A5 index cache requires int32 [T,2] page/row slots")
    if not slots.is_contiguous():
        raise ValueError("folded A5 index cache requires contiguous slots")
    if key.shape[-1] != INDEX_KEY_BYTES or scale.shape[-1] != INDEX_SCALE_BYTES:
        raise ValueError("A5 index cache must contain 64 key and 4 scale bytes per token")
    validate_folded_index_cache(folded, key)
    if slots.shape[0] == 0:
        return
    _fold_indexer_rows[(slots.shape[0],)](
        slots,
        key,
        scale,
        folded,
        key.stride(0),
        key.stride(1),
        scale.stride(0),
        scale.stride(1),
        folded.stride(0),
        folded.stride(1),
        FOLDED_GROUP_ROWS,
        INDEX_KEY_BYTES,
        INDEX_SCALE_BYTES,
    )


@triton.jit
def _fold_visible_pages(
    key,
    scale,
    folded,
    table,
    lengths,
    requests,
    capacity,
    columns,
    TableRow: tl.constexpr,
    TableCol: tl.constexpr,
    LenStride: tl.constexpr,
    PageRows: tl.constexpr,
    KeyPage: tl.constexpr,
    KeyRow: tl.constexpr,
    KeyCol: tl.constexpr,
    ScalePage: tl.constexpr,
    ScaleRow: tl.constexpr,
    ScaleCol: tl.constexpr,
    FoldPage: tl.constexpr,
    FoldGroup: tl.constexpr,
    GroupRows: tl.constexpr,
    KeyBytes: tl.constexpr,
    ScaleBytes: tl.constexpr,
    TableTile: tl.constexpr,
    RowTile: tl.constexpr,
):
    worker = tl.program_id(0)
    workers = tl.num_programs(0)
    lane = tl.arange(0, TableTile)
    k = tl.arange(0, RowTile * KeyBytes)
    s = tl.arange(0, RowTile * ScaleBytes)
    for req in range(requests):
        length = tl.minimum(tl.maximum(tl.load(lengths + req * LenStride), 0), columns * PageRows)
        visible_pages = tl.cdiv(length, PageRows)
        for start in range(0, visible_pages, TableTile):
            logical_pages = start + lane
            physical = tl.load(table + req * TableRow + logical_pages * TableCol, logical_pages < visible_pages, 0)
            # All uses of one physical page run on the same worker, including shared prefix pages.
            keep = (physical > 0) & (physical < capacity) & (physical % workers == worker)
            hits = tl.sum(keep.to(tl.int32), 0)
            for _ in range(hits):
                idx = tl.min(tl.where(keep, lane, TableTile), 0)
                page = tl.sum(tl.where(lane == idx, physical, 0), 0).to(tl.int64)
                keep = keep & (lane != idx)
                valid_rows = tl.minimum(PageRows, length - (start + idx) * PageRows)
                rounded_rows = tl.cdiv(valid_rows, GroupRows) * GroupRows
                for first in range(0, rounded_rows, RowTile):
                    kr = first + k // KeyBytes
                    sr = first + s // ScaleBytes
                    key_bytes = tl.load(
                        key + page * KeyPage + kr * KeyRow + (k % KeyBytes) * KeyCol, kr < rounded_rows, 0
                    )
                    scale_bytes = tl.load(
                        scale + page * ScalePage + sr * ScaleRow + (s % ScaleBytes) * ScaleCol, sr < rounded_rows, 0
                    )
                    dst = folded + page * FoldPage
                    key_dst = dst + (kr // GroupRows) * FoldGroup + (kr % GroupRows) * KeyBytes
                    scale_dst = (
                        dst + (sr // GroupRows) * FoldGroup + GroupRows * KeyBytes + (sr % GroupRows) * ScaleBytes
                    )
                    tl.store(key_dst + k % KeyBytes, key_bytes, kr < rounded_rows)
                    tl.store(scale_dst + s % ScaleBytes, scale_bytes, sr < rounded_rows)


def fold_visible_index_pages(
    cache: tuple[torch.Tensor, torch.Tensor],
    folded: torch.Tensor,
    block_table: torch.Tensor,
    cache_seq_lens: torch.Tensor,
) -> None:
    """Refresh all visible 8-token QSLI groups from the current physical index pages."""
    from vllm_ascend.ops.triton.triton_utils import get_vectorcore_num, init_device_properties_triton

    key, scale = cache
    if key.ndim != 4 or key.shape[2:] != (1, INDEX_KEY_BYTES) or scale.shape != (*key.shape[:3], INDEX_SCALE_BYTES):
        raise ValueError("A5 split index pages require 64 key bytes and 4 scale bytes per row")
    validate_folded_index_cache(folded, key)
    if block_table.ndim != 2 or cache_seq_lens.shape != (block_table.shape[0],):
        raise ValueError("A5 folded index refresh requires one cache length per request table row")
    if block_table.numel() == 0:
        return
    init_device_properties_triton()
    workers = min(key.shape[0], get_vectorcore_num())
    if workers == 0:
        return
    _fold_visible_pages[(workers,)](
        key,
        scale,
        folded,
        block_table,
        cache_seq_lens,
        block_table.shape[0],
        key.shape[0],
        block_table.shape[1],
        *block_table.stride(),
        cache_seq_lens.stride(0),
        key.shape[1],
        key.stride(0),
        key.stride(1),
        key.stride(-1),
        scale.stride(0),
        scale.stride(1),
        scale.stride(-1),
        folded.stride(0),
        folded.stride(1),
        FOLDED_GROUP_ROWS,
        INDEX_KEY_BYTES,
        INDEX_SCALE_BYTES,
        64,
        32,
    )
