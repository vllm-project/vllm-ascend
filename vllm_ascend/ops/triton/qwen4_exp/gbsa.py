# SPDX-License-Identifier: Apache-2.0
"""Integer-only preparation for the Qwen4Exp GBSA input contract."""

import torch
from vllm.triton_utils import tl, triton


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
    GROUPS: tl.constexpr,
    OUTPUT_GROUPS: tl.constexpr,
    GROUP_BLOCK: tl.constexpr,
    KV_HEADS: tl.constexpr,
    TABLE_BLOCK: tl.constexpr,
    SORT_COMPLETE_GROUPS: tl.constexpr,
):
    row = tl.program_id(0)
    columns = tl.arange(0, GROUP_BLOCK)
    request = tl.load(requests + row * request_stride).to(tl.int64)
    # Match torch indexing for negative request IDs. Callers must provide in-range IDs.
    request = tl.where(request < 0, request + requests_count, request)
    position = tl.load(positions + row * position_stride).to(tl.int32)
    length = tl.load(lengths + request * length_stride).to(tl.int32)
    visible = tl.minimum(tl.maximum(position + 1, 0), length)
    group = tl.load(
        indices + row * indices_row_stride + columns * indices_column_stride, columns < GROUPS, other=-1
    ).to(tl.int32)
    valid = (columns < GROUPS) & (group >= 0) & (group < visible // 4)
    count = tl.sum(valid.to(tl.int32), 0)
    has_tail = visible % 4 != 0
    tail_slot = tl.minimum(count, OUTPUT_GROUPS - has_tail.to(tl.int32))
    if SORT_COMPLETE_GROUPS:
        # When a full row needs a tail slot, the original preparation drops
        # the last selected group. Drop it in selection order, before sorting.
        keep = valid & ((count == tail_slot) | (columns != GROUPS - 1))
        # Valid groups are below INT32_MAX // 4. Encode them as ordered,
        # normal FP32 bit patterns so the native sorter loses no integer bits.
        key_bits = tl.where(keep, group + 0x00800000, 0x7F000000)
        keys = key_bits.to(tl.float32, bitcast=True)
        ordered = tl.extra.cann.extension.sort(keys[None, :], dim=1, descending=False)
        ordered = ordered.reshape((GROUP_BLOCK,)).to(tl.int32, bitcast=True) - 0x00800000
        packed = tl.where(columns < tail_slot, ordered, -1)
        packed = tl.where(has_tail & (columns == tail_slot), visible // 4, packed)
        for head in tl.static_range(KV_HEADS):
            tl.store(packed_indices + (head * rows + row) * OUTPUT_GROUPS + columns, packed)
    elif tl.sum(((columns < count) & (~valid)).to(tl.int32), 0) == 0:
        # LI-v2 packing normally already has a valid prefix. Preserve its
        # selected-group order directly, without sorting or a prefix scan.
        packed = tl.where(has_tail & (columns == tail_slot), visible // 4, group)
        for head in tl.static_range(KV_HEADS):
            tl.store(packed_indices + (head * rows + row) * OUTPUT_GROUPS + columns, packed, columns < GROUPS)
    else:
        # Use the native scan: gather-based scans can miscompile on Triton-Ascend 3.6.
        prefix = tl.cumsum(valid.to(tl.int32), 0)
        destination = tl.where(valid, prefix - 1, count + columns - prefix)
        packed = tl.where(has_tail & (destination == tail_slot), visible // 4, group)
        for head in tl.static_range(KV_HEADS):
            tl.store(packed_indices + (head * rows + row) * OUTPUT_GROUPS + destination, packed, columns < GROUPS)
    for head in tl.static_range(KV_HEADS):
        # Append the residual slot when capacity allows, otherwise replace the
        # final selection exactly as the PR adapter does at the 512-entry limit.
        if not SORT_COMPLETE_GROUPS and OUTPUT_GROUPS > GROUPS:
            extra = tl.where(has_tail & (tail_slot == GROUPS), visible // 4, -1)
            tl.store(packed_indices + (head * rows + row) * OUTPUT_GROUPS + GROUPS, extra)
        tl.store(counts + head * rows + row, tail_slot + has_tail.to(tl.int32))
    tl.store(visible_lengths + row, visible)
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
    *,
    sort_complete_groups: bool = True,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Produce the same integer tensors as the original GBSA torch pipeline.

    The block table already addresses 128-token kernel pages. Residual blocks
    remain explicit (residual_block_mode=0), including the 512-entry limit.
    Every output element is written before use. No device-to-host reads or
    process-global tensor cache are introduced; inputs can change every call.
    """
    rows = compact_indices.shape[0]
    groups = compact_indices.shape[1] - 3
    columns = block_table.shape[1]
    output_groups = groups + (groups < 512)
    sparse_idx = torch.empty((num_kv_heads, rows, output_groups), dtype=torch.int32, device=compact_indices.device)
    sparse_count = torch.empty((num_kv_heads, rows), dtype=torch.int32, device=compact_indices.device)
    visible = torch.empty((rows,), dtype=torch.int32, device=compact_indices.device)
    cu_query = torch.empty((rows + 1,), dtype=torch.int64, device=compact_indices.device)
    row_table = torch.empty((rows, columns), dtype=block_table.dtype, device=block_table.device)
    if rows == 0:
        cu_query.zero_()
        return sparse_idx, sparse_count, visible, cu_query, row_table
    # The native sorter uses an aligned tile with one contiguous value vector
    # per row. Keep the existing path for widths requiring a partial output
    # tile.
    sort_complete_groups = (
        sort_complete_groups and output_groups >= 32 and output_groups == triton.next_power_of_2(output_groups)
    )
    group_block = triton.next_power_of_2(output_groups if sort_complete_groups else groups)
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
        GROUPS=groups,
        OUTPUT_GROUPS=output_groups,
        GROUP_BLOCK=group_block,
        KV_HEADS=num_kv_heads,
        TABLE_BLOCK=triton.next_power_of_2(columns),
        SORT_COMPLETE_GROUPS=sort_complete_groups,
        num_warps=1,
    )
    return sparse_idx, sparse_count, visible, cu_query, row_table
