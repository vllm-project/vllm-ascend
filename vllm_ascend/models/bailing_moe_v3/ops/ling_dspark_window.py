# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import torch
from vllm.triton_utils import tl, triton

_INDEX_ALIGNMENT = 32
_COLUMN_TILE = 512


@triton.jit
def _ling_dspark_compact_window_kernel(
    seq_lens_ptr,
    block_table_ptr,
    slots_ptr,
    kv_lengths_ptr,
    indices_ptr,
    QUERY_WIDTH: tl.constexpr,
    WINDOW_SIZE: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
    TABLE_ROW_STRIDE: tl.constexpr,
    TABLE_WIDTH: tl.constexpr,
    SLOT_WIDTH: tl.constexpr,
    INDEX_WIDTH: tl.constexpr,
    COLUMN_TILE: tl.constexpr,
):
    query = tl.program_id(0)
    request = query // QUERY_WIDTH
    tile = tl.program_id(1)
    columns = tile * COLUMN_TILE + tl.arange(0, COLUMN_TILE)
    seq_len = tl.maximum(tl.load(seq_lens_ptr + request), 0)
    visible = tl.minimum(seq_len, WINDOW_SIZE)
    indices = tl.where(columns < visible, columns, -1)
    tl.store(indices_ptr + query * INDEX_WIDTH + columns, indices, mask=columns < INDEX_WIDTH)

    # Each request has a single compact cache shared by all its draft queries.
    if query % QUERY_WIDTH == 0:
        full_positions = seq_len - visible + columns
        pages = full_positions // BLOCK_SIZE
        valid = (columns < visible) & (pages < TABLE_WIDTH)
        page_ids = tl.load(block_table_ptr + request * TABLE_ROW_STRIDE + pages, mask=valid, other=-1)
        physical_slots = tl.where(page_ids >= 0, page_ids * BLOCK_SIZE + full_positions % BLOCK_SIZE, -1)
        tl.store(slots_ptr + request * SLOT_WIDTH + columns, physical_slots, mask=columns < SLOT_WIDTH)
        tl.store(kv_lengths_ptr + request, visible, mask=tile == 0)


def build_ling_dspark_compact_window(
    seq_lens: torch.Tensor,
    block_table: torch.Tensor,
    query_width: int,
    window_size: int,
    block_size: int,
    *,
    slots: torch.Tensor,
    kv_lengths: torch.Tensor,
    indices: torch.Tensor,
) -> None:
    """Refresh all index and length inputs for the draft's compact KV cache."""
    if seq_lens.ndim != 1 or seq_lens.dtype != torch.int32 or not seq_lens.is_contiguous():
        raise ValueError("Ling DSpark requires contiguous int32 sequence lengths")
    if query_width <= 0 or window_size < query_width or block_size <= 0:
        raise ValueError("Ling DSpark requires a positive page size and a window covering every query")

    batch = seq_lens.numel()
    slot_width = triton.cdiv(window_size, block_size) * block_size
    index_width = triton.cdiv(window_size, _INDEX_ALIGNMENT) * _INDEX_ALIGNMENT
    queries = batch * query_width
    if (
        block_table.ndim != 2
        or block_table.shape[0] != batch
        or block_table.shape[1] == 0
        or block_table.dtype != torch.int32
        or block_table.stride(1) != 1
        or block_table.device != seq_lens.device
    ):
        raise ValueError("Ling DSpark requires an int32 block table with contiguous rows")
    for output, shape, dtype in (
        (slots, (batch, slot_width), torch.int64),
        (kv_lengths, (batch,), torch.int32),
        (indices, (queries, 1, index_width), torch.int32),
    ):
        if output.shape != shape or output.dtype != dtype or not output.is_contiguous():
            raise ValueError("Ling DSpark compact windows require contiguous outputs with their expected layout")
        if output.device != seq_lens.device:
            raise ValueError("Ling DSpark compact window inputs and outputs must share one device")

    if queries:
        _ling_dspark_compact_window_kernel[(queries, triton.cdiv(max(slot_width, index_width), _COLUMN_TILE))](
            seq_lens,
            block_table,
            slots,
            kv_lengths,
            indices,
            query_width,
            window_size,
            block_size,
            block_table.stride(0),
            block_table.shape[1],
            slot_width,
            index_width,
            _COLUMN_TILE,
        )
