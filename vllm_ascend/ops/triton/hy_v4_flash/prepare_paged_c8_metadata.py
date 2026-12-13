# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project
"""HY4 DFly prepare paged c8 metadata."""

import torch
from vllm.triton_utils import tl, triton

# Bound page-table UB use independently of QSFA index alignment.
_BLOCK_TABLE_TILE = 128


@triton.jit
def _stable_partition(valid, cols):
    rank = tl.cumsum(valid.to(tl.int32), axis=0)
    size = tl.sum(valid.to(tl.int32), axis=0)
    # Valid columns count upward in [0, size). Invalid columns count upward
    # from size using the number of invalid columns before them (cols - rank).
    return tl.where(valid, rank - 1, size + cols - rank), size


@triton.jit
def _store_partitioned_block_tables(tables_ptr, row, num_queries, table_width, cols, live, history_page, scratch_page):
    tl.store(tables_ptr + row * table_width + cols, history_page, live)
    tl.store(tables_ptr + (num_queries + row) * table_width + cols, scratch_page, live)


@triton.jit(
    do_not_specialize=["scratch_first_page", "position_stride", "table_stride", "table_width", "num_candidates"]
)
def _prepare_partitioned_c8_metadata_kernel(
    selected_ptr,
    positions_ptr,
    block_table_ptr,
    indices_ptr,
    tables_ptr,
    lengths_ptr,
    partition_live_ptr,
    slots_ptr,
    scratch_first_page,
    block_size,
    position_stride,
    table_stride,
    table_width,
    num_candidates,
    index_width,
    QUERIES_PER_REQUEST: tl.constexpr,
    INDEX_TILE: tl.constexpr,
    LOCAL_TILE: tl.constexpr,
    TABLE_TILE: tl.constexpr,
    TABLE_COLUMN_STRIDE: tl.constexpr,
):
    # Recalled history is shared across a request, followed by its causal draft slots.
    request = tl.program_id(0)
    cols = tl.arange(0, INDEX_TILE)
    local_cols = tl.arange(0, LOCAL_TILE)
    first_query = request * QUERIES_PER_REQUEST
    num_queries = tl.num_programs(0) * QUERIES_PER_REQUEST
    anchor = tl.load(positions_ptr + request * position_stride).to(tl.int32)
    history_width = num_candidates - QUERIES_PER_REQUEST
    position = tl.load(selected_ptr + first_query * num_candidates + cols, cols < history_width, -1).to(tl.int32)
    valid = (position >= 0) & (position < anchor)
    order, size = _stable_partition(valid, cols)
    if TABLE_TILE:
        table_cols = tl.arange(0, TABLE_TILE)
        history_page = tl.load(
            block_table_ptr + request * table_stride + table_cols * TABLE_COLUMN_STRIDE,
            table_cols < table_width,
            0,
        )
    scratch_page = scratch_first_page + request
    for offset in tl.static_range(QUERIES_PER_REQUEST):
        row = first_query + offset
        local_row = num_queries + row
        local_ptr = selected_ptr + row * num_candidates + history_width
        local_position = tl.load(local_ptr + local_cols, local_cols < QUERIES_PER_REQUEST, -1)
        local_valid = local_position >= 0
        local_order, local_size = _stable_partition(local_valid, local_cols)
        tl.store(indices_ptr + row * index_width + order, tl.where(valid, position, -1), cols < index_width)
        tl.store(indices_ptr + local_row * index_width + cols, -1, (cols >= LOCAL_TILE) & (cols < index_width))
        tl.store(
            indices_ptr + local_row * index_width + local_order,
            tl.where(local_valid, local_cols, -1),
            local_order < index_width,
        )
        if TABLE_TILE:
            _store_partitioned_block_tables(
                tables_ptr,
                row,
                num_queries,
                table_width,
                table_cols,
                table_cols < table_width,
                history_page,
                scratch_page,
            )
        tl.store(lengths_ptr + row, tl.maximum(tl.maximum(anchor, size), 1))
        tl.store(lengths_ptr + local_row, QUERIES_PER_REQUEST)
        tl.store(partition_live_ptr + row, size > 0)
        tl.store(partition_live_ptr + local_row, local_size > 0)
        tl.store(slots_ptr + row, scratch_page.to(tl.int64) * block_size + offset)


@triton.jit(do_not_specialize=["scratch_first_page", "table_stride", "table_width"])
def _copy_partitioned_c8_block_tables_kernel(
    block_table_ptr,
    tables_ptr,
    scratch_first_page,
    table_stride,
    table_width,
    QUERIES_PER_REQUEST: tl.constexpr,
    BLOCK_COLS: tl.constexpr,
    TABLE_COLUMN_STRIDE: tl.constexpr,
):
    request = tl.program_id(0)
    cols = tl.program_id(1) * BLOCK_COLS + tl.arange(0, BLOCK_COLS)
    live = cols < table_width
    history_page = tl.load(block_table_ptr + request * table_stride + cols * TABLE_COLUMN_STRIDE, live, 0)
    scratch_page = scratch_first_page + request
    num_queries = tl.num_programs(0) * QUERIES_PER_REQUEST
    for offset in tl.static_range(QUERIES_PER_REQUEST):
        row = request * QUERIES_PER_REQUEST + offset
        _store_partitioned_block_tables(
            tables_ptr, row, num_queries, table_width, cols, live, history_page, scratch_page
        )


def prepare_paged_c8_metadata(
    selected: torch.Tensor,
    positions: torch.Tensor,
    block_table: torch.Tensor,
    block_size: int,
    scratch_first_page: int,
    *,
    index_alignment: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Build QSFA indices, tables, lengths, valid rows, and scratch slots.

    The integer inputs are selected positions [batch, queries, candidates],
    query positions [batch, queries], and a possibly strided page table
    [batch, pages], on one device. The candidate tail holds one position per
    draft slot; preceding history candidates are shared across a request's
    queries. Positions have dense query columns. Inputs are read-only;
    returned metadata owns fresh storage.
    """
    batch, queries, candidates = selected.shape
    if batch <= 0 or not 0 < queries <= block_size or candidates <= queries or index_alignment <= 0:
        raise ValueError("Paged C8 metadata requires history candidates and draft queries that fit in one page")
    # Positions/tables are views of speculator-owned buffers; their dtype,
    # device and dense query columns follow the allocation contract.
    num_queries = batch * queries
    device = selected.device
    table_width = block_table.shape[1]
    if table_width == 0:
        raise ValueError("Paged C8 requires at least one block table column")
    table_stride, table_column_stride = block_table.stride()
    index_width = triton.cdiv(max(candidates - queries, queries), index_alignment) * index_alignment
    indices = torch.empty((2 * num_queries, 1, 1, index_width), dtype=torch.int32, device=device)
    tables = torch.empty((2 * num_queries, table_width), dtype=torch.int32, device=device)
    lengths = torch.empty(2 * num_queries, dtype=torch.int32, device=device)
    partition_live = torch.empty(2 * num_queries, dtype=torch.bool, device=device)
    slots = torch.empty(num_queries, dtype=torch.int64, device=device)
    table_tile = triton.next_power_of_2(table_width)
    if table_tile > _BLOCK_TABLE_TILE:
        _copy_partitioned_c8_block_tables_kernel[(batch, triton.cdiv(table_width, _BLOCK_TABLE_TILE))](
            block_table,
            tables,
            scratch_first_page,
            table_stride,
            table_width,
            QUERIES_PER_REQUEST=queries,
            BLOCK_COLS=_BLOCK_TABLE_TILE,
            TABLE_COLUMN_STRIDE=table_column_stride,
        )
        table_tile = 0
    _prepare_partitioned_c8_metadata_kernel[(batch,)](
        selected.contiguous(),
        positions,
        block_table,
        indices,
        tables,
        lengths,
        partition_live,
        slots,
        scratch_first_page,
        block_size,
        positions.stride(0),
        table_stride,
        table_width,
        candidates,
        index_width,
        QUERIES_PER_REQUEST=queries,
        INDEX_TILE=triton.next_power_of_2(index_width),
        LOCAL_TILE=triton.next_power_of_2(queries),
        TABLE_TILE=table_tile,
        TABLE_COLUMN_STRIDE=table_column_stride,
    )
    return indices, tables, lengths, partition_live, slots
