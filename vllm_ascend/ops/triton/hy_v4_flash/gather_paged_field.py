# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project
"""HY4 DFly gather paged field."""

import torch
from vllm.triton_utils import tl, triton

# Aligned 32-bit field copies, 16 rows per program.
_WORD_BYTES = torch.int32.itemsize
_GATHER_BLOCK_ROWS = 16


@triton.jit
def _gather_paged_field_kernel(
    cache_ptr,
    table_ptr,
    positions_ptr,
    output_ptr,
    num_elements,
    positions_per_request,
    table_row_stride,
    PAGE_SIZE: tl.constexpr,
    ROW_WORDS: tl.constexpr,
    FIRST_WORD: tl.constexpr,
    FIELD_WORDS: tl.constexpr,
    BLOCK_ROWS: tl.constexpr,
    BLOCK_COLS: tl.constexpr,
):
    i = tl.program_id(0) * BLOCK_ROWS + tl.arange(0, BLOCK_ROWS)
    j = tl.arange(0, BLOCK_COLS)
    pos = tl.load(positions_ptr + i, mask=i < num_elements, other=0)
    page = tl.load(
        table_ptr + (i // positions_per_request) * table_row_stride + pos // PAGE_SIZE, mask=i < num_elements, other=0
    )
    slot = page.to(tl.int64) * PAGE_SIZE + pos % PAGE_SIZE
    mask = (i[:, None] < num_elements) & (j[None, :] < FIELD_WORDS)
    values = tl.load(cache_ptr + slot[:, None] * ROW_WORDS + FIRST_WORD + j[None, :], mask=mask, other=0)
    tl.store(output_ptr + i[:, None] * FIELD_WORDS + j[None, :], values, mask=mask)


def gather_paged_field(
    cache: torch.Tensor, table: torch.Tensor, positions: torch.Tensor, page_size: int, start: int, end: int
) -> torch.Tensor:
    """Copy aligned byte fields from paged rows into new uint8 output storage.

    Cache is a dense byte matrix; table is [pages] or [B, pages] with dense
    columns. Positions are contiguous logical row IDs, valid for that table.
    Invalid IDs must be masked by the caller before this read-only operation.
    """
    # DFlyAttention._gather owns layout/alignment eligibility and its fallback.
    width = (end - start) // _WORD_BYTES
    output = torch.empty((*positions.shape, width), dtype=torch.int32, device=cache.device)
    if positions.numel():
        _gather_paged_field_kernel[(triton.cdiv(positions.numel(), _GATHER_BLOCK_ROWS),)](
            cache.view(torch.int32),
            table,
            positions,
            output,
            positions.numel(),
            positions.numel() if table.ndim == 1 else positions.shape[1],
            0 if table.ndim == 1 else table.stride(0),
            page_size,
            cache.shape[-1] // _WORD_BYTES,
            start // _WORD_BYTES,
            width,
            _GATHER_BLOCK_ROWS,
            triton.next_power_of_2(width),
        )
    return output.view(torch.uint8)
