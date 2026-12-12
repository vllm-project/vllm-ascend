# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project
"""DFly C8 metadata and attention; only declared output/scratch buffers mutate."""

from collections.abc import Callable

import torch
from vllm.triton_utils import HAS_TRITON, tl, triton

from vllm_ascend.attention.utils import SFA_QSFA_TILE_SIZE

# Bound the page table workspace in UB independently of QSFA's index alignment.
_BLOCK_TABLE_TILE = 128
# Eight query heads at MLA's 512-wide latent give 4096 values per merge program.
_MERGE_ROWS_PER_PROGRAM = 8
# QSFA ABI modes for per-tile quantization, index-only sparsity and absorbed MLA.
_QUANT_PER_TILE = 2
_SPARSE_INDICES_ONLY = 0
_MLA_ABSORB = 2
_COMBINED_SCALE = 1


# Keep the existing 256-column vector loop for target Top-K/table preparation.
_METADATA_BLOCK_SIZE = 256


@triton.jit(do_not_specialize=["num_reqs"])
def _prepare_c8_metadata_kernel(
    output_ptr,
    table_out_ptr,
    snapshot_ptr,
    table_in_ptr,
    active_ptr,
    sources_ptr,
    anchors_ptr,
    num_reqs,
    WIDTH: tl.constexpr,
    TOPK: tl.constexpr,
    WINDOW: tl.constexpr,
    SNAPSHOT_STRIDE: tl.constexpr,
    SNAPSHOT_COL_STRIDE: tl.constexpr,
    TABLE_IN_STRIDE: tl.constexpr,
    TABLE_IN_COL_STRIDE: tl.constexpr,
    TABLE_OUT_STRIDE: tl.constexpr,
    TABLE_COLS: tl.constexpr,
    OUT_WIDTH: tl.constexpr,
    BLOCK: tl.constexpr,
):
    req = tl.program_id(0)
    query_offset = tl.program_id(1)
    real = req < num_reqs
    active = tl.load(active_ptr + req).to(tl.int1)
    source = tl.load(sources_ptr + req).to(tl.int64)
    anchor = tl.load(anchors_ptr + req)
    start = anchor - WINDOW
    # Each query writes its own complete index row. No fill/cat/copy staging.
    for first in range(0, OUT_WIDTH, BLOCK):
        col = first + tl.arange(0, BLOCK)
        history = tl.load(
            snapshot_ptr + source * SNAPSHOT_STRIDE + col * SNAPSHOT_COL_STRIDE,
            active & (col < TOPK),
            -1,
        )
        history = tl.where((history >= 0) & (history < start), history, -1)
        local_col = col - TOPK
        local = tl.maximum(start + local_col, -1)
        causal_col = local_col - WINDOW
        value = tl.where(
            col < TOPK,
            history,
            tl.where(local_col < WINDOW, local, tl.where(causal_col <= query_offset, anchor + causal_col, -1)),
        )
        value = tl.where(active, value, -1)
        tl.store(output_ptr + (req * WIDTH + query_offset) * OUT_WIDTH + col, value, col < OUT_WIDTH)
    if query_offset == 0:
        for first in range(0, TABLE_COLS, BLOCK):
            col = first + tl.arange(0, BLOCK)
            value = tl.load(
                table_in_ptr + req * TABLE_IN_STRIDE + col * TABLE_IN_COL_STRIDE,
                real & (col < TABLE_COLS),
                0,
            )
            tl.store(table_out_ptr + req * TABLE_OUT_STRIDE + col, value, col < TABLE_COLS)


def try_prepare_draft_c8_metadata(
    snapshot: torch.Tensor,
    current: torch.Tensor,
    table: torch.Tensor,
    indices: torch.Tensor,
    active: torch.Tensor,
    sources: torch.Tensor,
    anchors: torch.Tensor,
    num_reqs: int,
    batch: int,
    window: int,
) -> bool:
    """Write draft indices [B, Q, K+W+Q] and table [B, P] in place.

    Snapshot [target_rows, K] and current page table [requests, P] may be
    strided. Active flags, source row IDs and anchors describe request slots.
    Only the first batch output rows are written, including graph padding;
    all other inputs remain read-only. Owned buffers follow the speculator's
    allocation contract. Return False without writing when Triton, target
    device compatibility or buffer capacity is unavailable, preserving the
    existing tensor fallback. Production dispatch selects this on NPU.
    """
    if not HAS_TRITON:
        return False
    # The speculator owns typed contiguous output/control buffers. Only target
    # metadata is external; retain its device gate and dynamic capacity checks.
    capacity = min(indices.shape[0], table.shape[0], active.numel(), sources.numel(), anchors.numel())
    if (
        not 0 < num_reqs <= batch <= capacity
        or current.shape[0] < num_reqs
        or current.shape[1] < table.shape[1]
        or current.device != indices.device
        or snapshot.device != indices.device
        or indices.shape[-1] != snapshot.shape[1] + window + indices.shape[1]
    ):
        return False
    _prepare_c8_metadata_kernel[(batch, indices.shape[1])](
        indices,
        table,
        snapshot,
        current,
        active,
        sources,
        anchors,
        num_reqs,
        indices.shape[1],
        snapshot.shape[1],
        window,
        snapshot.stride(0),
        snapshot.stride(1),
        current.stride(0),
        current.stride(1),
        table.stride(0),
        table.shape[1],
        indices.shape[-1],
        _METADATA_BLOCK_SIZE,
        num_warps=1,
    )
    return True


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
    context dtype (FP16/BF16/FP32), with zeros where both partitions are empty.
    Statistics/sinks are FP32 and partition_live is bool; all inputs must be
    contiguous on one device and remain read-only.
    """
    partition_rows, heads, value_dim = context.shape[0], context.shape[-2], context.shape[-1]
    # The QSFA ABI supplies contiguous FP32 statistics on the context device.
    if not partition_rows or partition_rows % 2 or not heads or not value_dim or (value_dim & (value_dim - 1)):
        raise ValueError("Paged C8 merge requires complete partition pairs and a power-of-two value dimension")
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
    write_cache: Callable[[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor], None],
) -> torch.Tensor:
    """Read target pages and temporary draft rows with one partitioned QSFA.

    The target supplies its existing C8 writer; only the reserved scratch pages
    are writable through write_cache(slots, payload, rope, scales). Historical
    pages and every other input stay read-only. Query is [B*Q, H, 576], the
    cache has byte rows [capacity, 656], and the return is [B*Q, H, 512].
    """
    # Geometry/dtypes come from the DFly constructor, quantizer and compact
    # mirror allocator. Retain the dynamic scratch bound before any writes.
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
        key_quant_mode=_QUANT_PER_TILE,
        value_quant_mode=_QUANT_PER_TILE,
        sparse_mode=_SPARSE_INDICES_ONLY,
        attention_mode=_MLA_ABSORB,
        quant_scale_repo_mode=_COMBINED_SCALE,
        return_softmax_lse=True,
        layout_query="BSND",
        layout_kv="PA_BSND",
        block_table=tables,
        actual_seq_lengths_kv=lengths,
    )
    return merge_paged_c8_partitions(context, maximum, sums, partition_live, sink)
