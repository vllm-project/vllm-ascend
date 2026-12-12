# SPDX-License-Identifier: Apache-2.0
"""Integer-only preparation for the Qwen4Exp GBSA input contract."""

import torch
from vllm.triton_utils import tl, triton

from vllm_ascend.ops.triton.qwen4_exp.qsa_layout import GBSA_COMPRESS_RATIO, GBSA_RESIDUAL_TOKENS


@triton.jit
def _prepare_qsa_gbsa_rows_kernel(
    indices,
    positions,
    lengths,
    requests,
    table,
    packed_indices,
    counts,
    visible_lengths,
    cu_query,
    row_table,
    indices_row_stride,
    indices_column_stride,
    table_row_stride,
    table_column_stride,
    position_stride,
    length_stride,
    request_stride,
    requests_count,
    rows,
    table_columns,
    COMPRESS_RATIO: tl.constexpr,
    GROUPS: tl.constexpr,
    GROUP_BLOCK: tl.constexpr,
    KV_HEADS: tl.constexpr,
    TABLE_BLOCK: tl.constexpr,
    REQUEST_LAYOUT: tl.constexpr,
    SAVED_ROW_LENGTHS: tl.constexpr,
    EXPLICIT_RESIDUALS: tl.constexpr,
    OUTPUT_GROUPS: tl.constexpr,
):
    row = tl.program_id(0)
    columns = tl.arange(0, GROUP_BLOCK)
    request = tl.load(requests + row * request_stride).to(tl.int64)
    # Match torch indexing for negative request IDs. Callers must provide in-range IDs.
    request = tl.where(request < 0, request + requests_count, request)
    position = tl.load(positions + row * position_stride).to(tl.int32)
    length = tl.load(lengths + request * length_stride).to(tl.int32)
    current_visible = tl.minimum(tl.maximum(position + 1, 0), length)
    if EXPLICIT_RESIDUALS:
        visible = current_visible
    else:
        RESIDUAL_TOKENS: tl.constexpr = COMPRESS_RATIO - 1
        tail_offsets = tl.arange(0, COMPRESS_RATIO)
        tail_tokens = tl.load(
            indices + row * indices_row_stride + (GROUPS + tail_offsets) * indices_column_stride,
            tail_offsets < RESIDUAL_TOKENS,
            other=-1,
        ).to(tl.int32)
        valid_tail = (tail_offsets < RESIDUAL_TOKENS) & (tail_tokens >= 0) & (tail_tokens < length)
        tail_end = tl.max(tl.where(valid_tail, tail_tokens + 1, 0), 0)
        # The compact LI-v2 buffer is the selection contract. In MTP skip-topk
        # steps its three tail slots still describe step 0, while positions and
        # sequence lengths advance. Keep that saved tail; when it is empty, keep
        # only the complete-group boundary rather than synthesizing a new tail.
        visible = tl.where(
            tl.sum(valid_tail.to(tl.int32), 0) > 0, tail_end, current_visible // COMPRESS_RATIO * COMPRESS_RATIO
        )
    group = tl.load(
        indices + row * indices_row_stride + columns * indices_column_stride, columns < GROUPS, other=-1
    ).to(tl.int32)
    valid = (columns < GROUPS) & (group >= 0) & (group < visible // COMPRESS_RATIO)
    count = tl.sum(valid.to(tl.int32), 0)
    # LI-v2 normally provides a valid prefix. Only scan rows with holes.
    if tl.sum(((columns < count) & (~valid)).to(tl.int32), 0) == 0:
        destination = columns
    else:
        prefix = tl.cumsum(valid.to(tl.int32), 0)
        destination = tl.where(valid, prefix - 1, count + columns - prefix)

    if EXPLICIT_RESIDUALS:
        # Mode 4 needs the current incomplete group in the selection itself.
        # At capacity it replaces the last full group instead of spilling into the next row.
        has_tail = visible % COMPRESS_RATIO != 0
        tail_slot = tl.minimum(count, OUTPUT_GROUPS - has_tail.to(tl.int32))
        group = tl.where(has_tail & (destination == tail_slot), visible // COMPRESS_RATIO, group)
        count = tail_slot + has_tail.to(tl.int32)
    for head in tl.static_range(KV_HEADS):
        base = (head * rows + row) * OUTPUT_GROUPS
        tl.store(packed_indices + base + destination, group, columns < GROUPS)
        if OUTPUT_GROUPS > GROUPS:
            extra = tl.where(has_tail & (tail_slot == GROUPS), visible // COMPRESS_RATIO, -1)
            tl.store(packed_indices + base + GROUPS, extra)
        tl.store(counts + head * rows + row, count)
    if not REQUEST_LAYOUT or SAVED_ROW_LENGTHS:
        tl.store(visible_lengths + row, visible)
    if not REQUEST_LAYOUT:
        tl.store(cu_query + row, row.to(tl.int64))
        if row == 0:
            tl.store(cu_query + rows, rows)
        page_columns = tl.arange(0, TABLE_BLOCK)
        stored_page = tl.load(
            table + request * table_row_stride + page_columns * table_column_stride,
            page_columns < table_columns,
            other=-1,
        )
        tl.store(row_table + row * table_columns + page_columns, stored_page, page_columns < table_columns)


def prepare_qsa_gbsa_inputs(
    compact_indices: torch.Tensor,
    logical_positions: torch.Tensor,
    seq_lens: torch.Tensor,
    token_to_req: torch.Tensor,
    block_table: torch.Tensor,
    num_kv_heads: int,
    query_start_loc: torch.Tensor | None = None,
    *,
    saved_row_lengths: bool = False,
    explicit_residuals: bool = False,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Prepare GBSA selections for 128-token kernel pages.

    C4 appends the current residual group explicitly. Implicit modes use the
    packed tail slots so MTP can reuse the complete step-zero selection.
    """
    rows = compact_indices.shape[0]
    if saved_row_lengths and (query_start_loc is None or rows != seq_lens.shape[0]):
        raise ValueError("saved GBSA row lengths require one packed query per request")
    groups = compact_indices.shape[1] - GBSA_RESIDUAL_TOKENS
    columns = block_table.shape[1]
    output_groups = groups + int(explicit_residuals and groups < 512)
    sparse_idx = torch.empty((num_kv_heads, rows, output_groups), dtype=torch.int32, device=compact_indices.device)
    sparse_count = torch.empty((num_kv_heads, rows), dtype=torch.int32, device=compact_indices.device)
    if query_start_loc is None:
        visible = torch.empty((rows,), dtype=torch.int32, device=compact_indices.device)
        cu_query = torch.empty((rows + 1,), dtype=torch.int64, device=compact_indices.device)
        row_table = torch.empty((rows, columns), dtype=block_table.dtype, device=block_table.device)
    else:
        visible = torch.empty_like(seq_lens) if saved_row_lengths else seq_lens
        cu_query = query_start_loc
        row_table = block_table
    if rows == 0:
        if query_start_loc is None:
            cu_query.zero_()
        return sparse_idx, sparse_count, visible, cu_query, row_table
    group_block = triton.next_power_of_2(groups)
    _prepare_qsa_gbsa_rows_kernel[(rows,)](
        compact_indices,
        logical_positions,
        seq_lens,
        token_to_req,
        block_table,
        sparse_idx,
        sparse_count,
        visible,
        cu_query,
        row_table,
        compact_indices.stride(0),
        compact_indices.stride(1),
        block_table.stride(0),
        block_table.stride(1),
        logical_positions.stride(0),
        seq_lens.stride(0),
        token_to_req.stride(0),
        block_table.shape[0],
        rows,
        columns,
        COMPRESS_RATIO=GBSA_COMPRESS_RATIO,
        GROUPS=groups,
        GROUP_BLOCK=group_block,
        KV_HEADS=num_kv_heads,
        TABLE_BLOCK=triton.next_power_of_2(columns),
        REQUEST_LAYOUT=query_start_loc is not None,
        SAVED_ROW_LENGTHS=saved_row_lengths,
        EXPLICIT_RESIDUALS=explicit_residuals,
        OUTPUT_GROUPS=output_groups,
        num_warps=1,
    )
    return sparse_idx, sparse_count, visible, cu_query, row_table
