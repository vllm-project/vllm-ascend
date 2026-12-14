# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""HY4 Flash gather paged field."""

from __future__ import annotations

import torch
from vllm.triton_utils import HAS_TRITON, tl, triton

from vllm_ascend.device.device_config import is_950
from vllm_ascend.hisparse.c8 import C8_ROW_BYTES

_WORD_BYTES = torch.int32.itemsize
_MAX_FIELD_BYTES = 1024

_PAGE_ROWS = 64
_CACHE_ROW_BYTES = 1000


@triton.jit(do_not_specialize=["count"])
def _gather_paged_field(
    cache,
    table,
    positions,
    out,
    count,
    per_batch,
    table_stride,
    table_column_stride: tl.constexpr,
    cache_row_stride: tl.constexpr,
    cache_column_stride: tl.constexpr,
    position_row_stride: tl.constexpr,
    position_column_stride: tl.constexpr,
    page_size: tl.constexpr,
    first: tl.constexpr,
    width: tl.constexpr,
    rows: tl.constexpr,
    cols: tl.constexpr,
    clamp_negative: tl.constexpr = False,
    flat_positions: tl.constexpr = True,
):
    i = tl.program_id(0) * rows + tl.arange(0, rows)
    j = tl.arange(0, cols)
    if positions is None:
        # The contiguous range path keeps its one page-table load per program.
        page = tl.load(table + tl.program_id(0)).to(tl.int64)
        slot = page * page_size + tl.arange(0, rows)
    else:
        request = i // per_batch
        if flat_positions:
            pos = tl.load(positions + i, mask=i < count, other=0)
        else:
            offset = i % per_batch
            pos = tl.load(
                positions + request * position_row_stride + offset * position_column_stride,
                mask=i < count,
                other=0,
            )
        if clamp_negative:
            pos = tl.maximum(pos, 0).to(tl.int64)
        page = tl.load(
            table + request * table_stride + (pos // page_size) * table_column_stride,
            mask=i < count,
            other=0,
        )
        slot = page.to(tl.int64) * page_size + pos % page_size
    mask = (i[:, None] < count) & (j[None, :] < width)
    values = tl.load(
        cache + slot[:, None] * cache_row_stride + (first + j[None, :]) * cache_column_stride,
        mask=mask,
        other=0,
    )
    tl.store(out + i[:, None] * width + j[None, :], values, mask=mask)


def _gather_fields(
    cache,
    table,
    positions,
    output,
    page_size,
    first,
    tile_rows,
    *,
    clamp_negative=False,
    flat_positions=True,
    num_warps=4,
):
    selected = None if positions is None else positions.reshape(1 if table.ndim == 1 else positions.shape[0], -1)
    count = output.shape[0] if selected is None else selected.numel()
    if count:
        width = output.shape[-1]
        flat = flat_positions and (selected is None or selected.is_contiguous())
        _gather_paged_field[(triton.cdiv(count, tile_rows),)](
            cache,
            table,
            selected,
            output,
            count,
            1 if selected is None else selected.shape[1],
            0 if table.ndim == 1 else table.stride(0),
            table.stride(-1),
            *cache.stride(),
            *((0, 1) if selected is None or flat else selected.stride()),
            page_size,
            first,
            width,
            tile_rows,
            triton.next_power_of_2(width),
            clamp_negative,
            flat,
            num_warps=num_warps,
        )


def gather_paged_field(cache, table, positions, page_size, start, end):
    width = (end - start) // _WORD_BYTES
    output = torch.empty((*positions.shape, width), dtype=torch.int32, device=cache.device)
    # This dense field entry is shared by target and draft. Launch directly
    # to retain the draft's eager dispatch cost; other layouts use _gather_fields.
    if positions.numel():
        _gather_paged_field[(triton.cdiv(positions.numel(), 16),)](
            cache.view(torch.int32),
            table,
            positions,
            output,
            positions.numel(),
            positions.numel() if table.ndim == 1 else positions.shape[1],
            0 if table.ndim == 1 else table.stride(0),
            table.stride(-1),
            cache.shape[-1] // _WORD_BYTES,
            1,
            0,
            1,
            page_size,
            start // _WORD_BYTES,
            width,
            16,
            triton.next_power_of_2(width),
            num_warps=4,
        )
    return output.view(torch.uint8)


def supports_paged_field_gather(
    cache: torch.Tensor,
    table: torch.Tensor,
    positions: torch.Tensor,
    start: int,
    end: int,
    step: int = 1,
) -> bool:
    return (
        HAS_TRITON
        and cache.device.type == "npu"
        and cache.dtype == torch.uint8
        and cache.ndim == 2
        and cache.is_contiguous()
        and cache.storage_offset() % _WORD_BYTES == 0
        and cache.shape[-1] % _WORD_BYTES == 0
        and step == 1
        and 0 < end - start <= _MAX_FIELD_BYTES
        and start % _WORD_BYTES == end % _WORD_BYTES == 0
        and positions.device == table.device == cache.device
        and positions.dtype in (torch.int32, torch.int64)
        and table.dtype in (torch.int32, torch.int64)
        and positions.is_contiguous()
        and table.ndim in (1, 2)
        and table.stride(-1) == 1
        and (table.ndim == 1 or (positions.ndim == 2 and positions.shape[0] <= table.shape[0]))
    )


def supports_paged_cache_copy(cache, table, block_size):
    return (
        HAS_TRITON
        and cache.device.type == "npu"
        and is_950()
        and cache.dtype == torch.uint8
        and cache.ndim == 2
        and cache.is_contiguous()
        and cache.size(-1) == _CACHE_ROW_BYTES
        and cache.storage_offset() % _WORD_BYTES == 0
        and block_size == _PAGE_ROWS
        and table.dtype in (torch.int32, torch.int64)
        and table.ndim == 1
        and table.is_contiguous()
        and table.device == cache.device
    )


def copy_paged_cache_lanes(cache, table, rows, first_byte, row_bytes):
    """Copy a contiguous logical range using the same field-gather operation."""
    output = torch.empty((rows, row_bytes), device=cache.device, dtype=torch.uint8)
    _gather_fields(
        cache.view(torch.int32),
        table,
        None,
        output.view(torch.int32),
        _PAGE_ROWS,
        first_byte // _WORD_BYTES,
        _PAGE_ROWS,
        num_warps=1,
    )
    return output


def gather_packed_c8_rows(cache, table, block_size, positions):
    """Copy raw C8 fields, retaining strides and the original padding clamp."""
    output = torch.empty((*positions.shape, C8_ROW_BYTES), device=cache.device, dtype=cache.dtype)
    _gather_fields(cache, table, positions, output, block_size, 0, 64, clamp_negative=True, flat_positions=False)
    return output
