# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import torch
from vllm.triton_utils import tl, triton


@triton.jit(do_not_specialize=["num_tokens", "width", "table_width", "table_stride"])
def _expand_vision_swa_indices_kernel(
    block_table_ptr,
    request_ids_ptr,
    starts_ptr,
    lengths_ptr,
    output_ptr,
    num_tokens,
    width,
    table_width,
    table_stride,
    PAGE_SHIFT: tl.constexpr,
    TILE_ROWS: tl.constexpr,
    TILE_PAGES: tl.constexpr,
):
    page_size: tl.constexpr = 1 << PAGE_SHIFT
    row = tl.program_id(0) * TILE_ROWS + tl.arange(0, TILE_ROWS)
    group = tl.program_id(1) * TILE_PAGES + tl.arange(0, TILE_PAGES)
    lane = tl.arange(0, page_size)
    live_row = row < num_tokens
    request = tl.load(request_ids_ptr + row, live_row, other=0)
    start = tl.load(starts_ptr + row, live_row, other=0)
    length = tl.load(lengths_ptr + row, live_row, other=0)

    # A page-sized group of output columns can cross at most one KV page
    # boundary. Load those two page IDs once and broadcast them to the lanes.
    first_col = group * page_size
    first_page = (start[:, None] >> PAGE_SHIFT) + group[None, :]
    left_page = tl.minimum(tl.maximum(first_page, 0), table_width - 1)
    right_page = tl.minimum(tl.maximum(first_page + 1, 0), table_width - 1)
    table_row = block_table_ptr + request[:, None] * table_stride
    live_group = live_row[:, None] & (first_col[None, :] < tl.minimum(width, length[:, None]))
    left = tl.load(table_row + left_page, live_group, other=0)
    right = tl.load(table_row + right_page, live_group, other=0)

    offset = (start & (page_size - 1)).to(tl.int32)
    shifted = offset[:, None, None] + lane[None, None, :]
    block = tl.where(shifted < page_size, left[:, :, None], right[:, :, None])
    slot = block * page_size + (shifted & (page_size - 1))
    col = first_col[:, None] + lane[None, :]
    visible = col[None, :, :] < length[:, None, None]
    output_mask = live_row[:, None, None] & (col[None, :, :] < width)
    tl.store(output_ptr + row[:, None, None] * width + col[None, :, :], tl.where(visible, slot, -1), output_mask)


def expand_vision_swa_indices(
    block_table: torch.Tensor,
    request_ids: torch.Tensor,
    starts: torch.Tensor,
    lengths: torch.Tensor,
    block_size: int,
    width: int,
) -> torch.Tensor:
    """Expand contiguous int64 token metadata into int32 paged KV indices.

    The int32 block table must have contiguous columns. The caller supplies
    valid request IDs and a power-of-two page size. The output is [tokens, 1,
    width] and columns outside each token's visible length are filled with -1.
    """
    num_tokens = request_ids.numel()
    output = torch.empty((num_tokens, 1, width), dtype=torch.int32, device=block_table.device)
    # Tiling both axes bounds the working set as image resolution varies.
    tile_rows, tile_cols = 8, 256
    _expand_vision_swa_indices_kernel[(triton.cdiv(num_tokens, tile_rows), triton.cdiv(width, tile_cols))](
        block_table,
        request_ids,
        starts,
        lengths,
        output,
        num_tokens,
        width,
        block_table.shape[1],
        block_table.stride(0),
        PAGE_SHIFT=block_size.bit_length() - 1,
        TILE_ROWS=tile_rows,
        TILE_PAGES=tile_cols // block_size,
    )
    return output
