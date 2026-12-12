# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project

from collections.abc import Callable

import torch
from vllm.triton_utils import tl, triton

from vllm_ascend.attention.utils import SFA_QSFA_TILE_SIZE

# Bound the page table workspace in UB independently of QSFA's index alignment.
_BLOCK_TABLE_TILE = 128
# Eight query heads at MLA's 512-wide latent give 4096 values per merge program.
_MERGE_ROWS_PER_PROGRAM = 8


@triton.jit(do_not_specialize=["num_queries"])
def _merge_attention_partitions_kernel(
    context_ptr,
    maximum_ptr,
    sums_ptr,
    partition_live_ptr,
    sinks_ptr,
    output_ptr,
    num_queries,
    NUM_HEADS: tl.constexpr,
    VALUE_DIM: tl.constexpr,
    BLOCK_ROWS: tl.constexpr,
):
    row = tl.program_id(0) * BLOCK_ROWS + tl.arange(0, BLOCK_ROWS)
    col = tl.arange(0, VALUE_DIM)
    num_rows = num_queries * NUM_HEADS
    valid = row < num_rows
    # QSFA returns all history queries followed by all local queries.
    query = row // NUM_HEADS
    h_live = tl.load(partition_live_ptr + query, valid, 0).to(tl.int1)
    l_live = tl.load(partition_live_ptr + num_queries + query, valid, 0).to(tl.int1)
    h_max = tl.load(maximum_ptr + row, h_live, -float("inf"))
    l_max = tl.load(maximum_ptr + num_rows + row, l_live, -float("inf"))
    h_sum = tl.load(sums_ptr + row, h_live, 0.0)
    l_sum = tl.load(sums_ptr + num_rows + row, l_live, 0.0)
    inf = float("inf")
    # QSFA can report empty statistics even when metadata marks a partition live.
    h_live = h_live & (h_sum > 0.0) & (h_sum < inf) & (h_max > -inf) & (h_max < inf)
    l_live = l_live & (l_sum > 0.0) & (l_sum < inf) & (l_max > -inf) & (l_max < inf)
    h_max = tl.where(h_live, h_max, -inf)
    l_max = tl.where(l_live, l_max, -inf)
    sink = tl.load(sinks_ptr + row % NUM_HEADS, valid, -inf)
    peak = tl.maximum(tl.maximum(h_max, l_max), sink)
    finite_peak = (peak > -inf) & (peak < inf)
    safe_peak = tl.where(finite_peak, peak, 0.0)
    h_live = h_live & finite_peak
    l_live = l_live & finite_peak
    h_weight = tl.where(h_live, h_sum, 0.0) * tl.exp(tl.where(h_live, h_max, -inf) - safe_peak)
    l_weight = tl.where(l_live, l_sum, 0.0) * tl.exp(tl.where(l_live, l_max, -inf) - safe_peak)
    total = h_weight + l_weight + tl.exp(tl.where(finite_peak, sink, -inf) - safe_peak)
    safe_total = tl.where(total > 0.0, total, 1.0)
    index = row[:, None] * VALUE_DIM + col[None, :]
    history_values = tl.load(context_ptr + index, h_live[:, None], 0.0).to(tl.float32)
    local_values = tl.load(context_ptr + num_rows * VALUE_DIM + index, l_live[:, None], 0.0).to(tl.float32)
    value = (history_values * h_weight[:, None] + local_values * l_weight[:, None]) / safe_total[:, None]
    tl.store(output_ptr + index, value, valid[:, None])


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
    [batch, pages]. The candidate tail holds one position per draft slot.
    """
    batch, queries, candidates = selected.shape
    if (
        batch <= 0
        or not 0 < queries <= block_size
        or candidates <= queries
        or index_alignment <= 0
        or scratch_first_page < 0
    ):
        raise ValueError("Paged C8 metadata requires history candidates and draft queries that fit in one page")
    if positions.shape != (batch, queries) or block_table.ndim != 2 or block_table.shape[0] != batch:
        raise ValueError("Paged C8 positions and block tables must match the selected request batch")
    if positions.stride(-1) != 1:
        raise ValueError("Paged C8 query positions must be contiguous within each request")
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


def merge_paged_c8_partitions(
    context: torch.Tensor,
    maximum: torch.Tensor,
    sums: torch.Tensor,
    partition_live: torch.Tensor,
    sinks: torch.Tensor,
) -> torch.Tensor:
    """Merge contiguous QSFA history and local outputs and apply the sink once.

    Context has shape [2 * queries, heads, value_dim] with an optional singleton
    query axis after the leading dimension. Max/sum contain FP32 statistics
    with the same query/head order. Return [queries, heads, value_dim] in the
    context dtype, with zeros for queries where both partitions are empty.
    """
    if context.ndim not in (3, 4) or (context.ndim == 4 and context.shape[1] != 1):
        raise ValueError("Paged C8 merge requires QSFA context with a singleton query axis if present")
    partition_rows, heads, value_dim = context.shape[0], context.shape[-2], context.shape[-1]
    stats_size = partition_rows * heads
    if (
        not partition_rows
        or partition_rows % 2
        or not heads
        or not value_dim
        or (value_dim & (value_dim - 1))
        or maximum.numel() != stats_size
        or sums.numel() != stats_size
        or partition_live.numel() != partition_rows
        or sinks.numel() != heads
        or not all(tensor.is_contiguous() for tensor in (context, maximum, sums, partition_live, sinks))
    ):
        raise ValueError("Paged C8 merge requires matching contiguous QSFA partitions, statistics and sinks")
    num_queries = partition_rows // 2
    out = context.new_empty((num_queries, heads, value_dim))
    _merge_attention_partitions_kernel[(triton.cdiv(num_queries * heads, _MERGE_ROWS_PER_PROGRAM),)](
        context,
        maximum,
        sums,
        partition_live,
        sinks,
        out,
        num_queries,
        NUM_HEADS=heads,
        VALUE_DIM=value_dim,
        BLOCK_ROWS=_MERGE_ROWS_PER_PROGRAM,
    )
    return out


def draft_paged_c8_attention(
    query: torch.Tensor,
    cache: torch.Tensor,
    block_table: torch.Tensor,
    block_size: int,
    scratch_first_page: int,
    payload: torch.Tensor,
    rope: torch.Tensor,
    scales: torch.Tensor,
    positions: torch.Tensor,
    selected: torch.Tensor,
    sink: torch.Tensor,
    scale: float,
    *,
    write_cache: Callable[..., None],
) -> torch.Tensor:
    """Read target pages and temporary draft rows with one partitioned QSFA.

    The target supplies its existing C8 writer; only the reserved scratch pages
    are writable. Historical pages retain the target's quantization bytes.
    """
    if cache.ndim != 2 or not cache.is_contiguous() or cache.element_size() != payload.element_size():
        raise ValueError("Paged C8 requires a contiguous cache with the same element size as the payload")
    batch = selected.shape[0]
    end_row = (scratch_first_page + batch) * block_size
    if scratch_first_page < 0 or end_row > cache.shape[0]:
        raise ValueError("HY4 DFly C8 scratch pages exceed the cache allocation")
    indices, tables, lengths, partition_live, slots = prepare_paged_c8_metadata(
        selected, positions, block_table, block_size, scratch_first_page, index_alignment=SFA_QSFA_TILE_SIZE
    )
    write_cache(slots, payload, rope, scales)
    packed = cache[:end_row].view(-1, block_size, 1, cache.shape[-1]).view(payload.dtype)
    context, maximum, sums = torch.ops._C_ascend.npu_kv_quant_sparse_flash_attention_vllm(
        query=torch.cat((query, query))[:, None],
        key=packed,
        value=packed,
        sparse_indices=indices,
        scale_value=scale,
        key_quant_mode=2,
        value_quant_mode=2,
        sparse_mode=0,
        attention_mode=2,
        quant_scale_repo_mode=1,
        return_softmax_lse=True,
        layout_query="BSND",
        layout_kv="PA_BSND",
        block_table=tables,
        actual_seq_lengths_kv=lengths,
    )
    return merge_paged_c8_partitions(context, maximum, sums, partition_live, sink)
