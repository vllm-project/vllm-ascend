# SPDX-License-Identifier: Apache-2.0
"""Integer-only preparation for the Qwen4Exp GBSA input contract."""

import torch
from vllm.triton_utils import tl, triton

from vllm_ascend.ops.triton.qwen4_exp.qsa_layout import GBSA_COMPRESS_RATIO, GBSA_MIN_SORT_BLOCK, GBSA_RESIDUAL_TOKENS


@triton.jit
def _copy_qsa_compact_rows_kernel(source, target, row_stride, column_stride, WIDTH: tl.constexpr, BLOCK: tl.constexpr):
    row = tl.program_id(0).to(tl.int64)
    columns = tl.arange(0, BLOCK)
    safe_columns = tl.minimum(columns, WIDTH - 1)
    values = tl.load(source + row * row_stride + safe_columns * column_stride, columns < WIDTH, other=0)
    tl.store(target + row * WIDTH + safe_columns, values, columns < WIDTH)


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
    used_q,
    row_table,
    group_map,
    cold_start,
    cold_width,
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
    SORT_COMPLETE_GROUPS: tl.constexpr,
    SAVED_ROW_LENGTHS: tl.constexpr,
    WRITE_USED_Q: tl.constexpr,
    REMAP: tl.constexpr,
):
    row = tl.program_id(0)
    columns = tl.arange(0, GROUP_BLOCK)
    request = tl.load(requests + row * request_stride).to(tl.int64)
    # Match torch indexing for negative request IDs. Callers must provide in-range IDs.
    request = tl.where(request < 0, request + requests_count, request)
    position = tl.load(positions + row * position_stride).to(tl.int32)
    length = tl.load(lengths + request * length_stride).to(tl.int32)
    current_visible = tl.minimum(tl.maximum(position + 1, 0), length)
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
    if SORT_COMPLETE_GROUPS:
        # Restore the locality contract from PR #23760. GBSA consumes the
        # same selected set in either order, but monotonically increasing
        # logical groups make its KV reads substantially more cache-friendly.
        SORT_NORMAL_BIAS = 0x00800000  # Smallest normal FP32 bit pattern; avoids subnormal keys.
        SORT_INVALID_BITS = 0x7F000000  # Large finite FP32 key; places invalid lanes last.
        key_bits = tl.where(valid, group + SORT_NORMAL_BIAS, SORT_INVALID_BITS)
        keys = key_bits.to(tl.float32, bitcast=True)
        ordered = tl.extra.cann.extension.sort(keys[None, :], dim=1, descending=False)
        ordered = ordered.reshape((GROUP_BLOCK,)).to(tl.int32, bitcast=True) - SORT_NORMAL_BIAS
        packed = tl.where(columns < count, ordered, -1)
        if REMAP:
            # Sort and filter LOGICAL groups first. Reordering the physical
            # slots would change the accumulation order on every eviction.
            offset = packed - cold_start
            cold = (offset >= 0) & (offset < cold_width)
            slot = tl.load(group_map + request * cold_width + tl.where(cold, offset, 0), cold, 0)
            packed = tl.where(cold & (slot < 0), cold_start - slot - 1, packed)
            # A failed refill invalidates this query, including its implicit
            # tail. The worker reports the error before returning any tokens.
            failed = tl.max(slot, 0) > 0
            packed = tl.where(failed, -1, packed)
            count = tl.where(failed, 0, count)
            visible = tl.where(failed, 0, visible)
        for head in tl.static_range(KV_HEADS):
            tl.store(packed_indices + (head * rows + row) * GROUPS + columns, packed, columns < GROUPS)
    elif tl.sum(((columns < count) & (~valid)).to(tl.int32), 0) == 0:
        # LI-v2 packing normally already has a valid prefix. Preserve its
        # selected-group order when sorting is explicitly disabled.
        packed = group
        for head in tl.static_range(KV_HEADS):
            tl.store(packed_indices + (head * rows + row) * GROUPS + columns, packed, columns < GROUPS)
    else:
        # Use the native scan: gather-based scans can miscompile on Triton-Ascend 3.6.
        prefix = tl.cumsum(valid.to(tl.int32), 0)
        destination = tl.where(valid, prefix - 1, count + columns - prefix)
        packed = group
        for head in tl.static_range(KV_HEADS):
            tl.store(packed_indices + (head * rows + row) * GROUPS + destination, packed, columns < GROUPS)
    # The operator adds the incomplete visible group implicitly. Counts and
    # indices describe complete groups only, including all 512 selections.
    for head in tl.static_range(KV_HEADS):
        tl.store(counts + head * rows + row, count)
    if WRITE_USED_Q:
        # One writer per request, including requests with no query rows.
        # Program IDs index physical rows, independent of token_to_req.
        if row < requests_count:
            span = (tl.load(cu_query + row + 1) - tl.load(cu_query + row)).to(tl.int32)
            limit = tl.load(lengths + row * length_stride).to(tl.int32)
            tl.store(used_q + row, tl.minimum(span, limit))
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
        if REMAP:
            stored_page = tl.where(failed, 0, stored_page)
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
    sort_complete_groups: bool = True,
    saved_row_lengths: bool = False,
    used_q_out: torch.Tensor | None = None,
    group_map: tuple[int, torch.Tensor] | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Prepare full-group indices for GBSA implicit residual mode.

    The block table already addresses 128-token kernel pages. Residual blocks
    are implicit (residual_block_mode=1); explicit indices contain full groups only.
    The packed tail slots define the residual visibility so MTP skip-topk steps
    reuse both parts of the step-0 selection.
    Optional group_map gives the first logical cold group and a contiguous
    [requests, cold_groups] map of negative one-based slots, zero for
    identity and positive for failed refills. Sort before remapping so
    cache evictions never change the accumulation order.
    Every output element is written before use. No device-to-host reads or
    process-global tensor cache are introduced; inputs can change every call.
    """
    rows = compact_indices.shape[0]
    if used_q_out is not None and (
        query_start_loc is None
        or not query_start_loc.is_contiguous()
        or query_start_loc.shape != (block_table.shape[0] + 1,)
        or saved_row_lengths
        or rows < block_table.shape[0]
        or used_q_out.shape != (block_table.shape[0],)
        or used_q_out.dtype != torch.int32
        or used_q_out.device != seq_lens.device
        or not used_q_out.is_contiguous()
    ):
        raise ValueError("Invalid packed query length output")
    if saved_row_lengths and (query_start_loc is None or rows != seq_lens.shape[0]):
        raise ValueError("saved GBSA row lengths require one packed query per request")
    groups = compact_indices.shape[1] - GBSA_RESIDUAL_TOKENS
    columns = block_table.shape[1]
    sparse_idx = torch.empty((num_kv_heads, rows, groups), dtype=torch.int32, device=compact_indices.device)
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
    # The native sorter operates on the padded tile; masked stores let partial
    # logical widths share it. Tiny widths retain the compacting fallback.
    sort_complete_groups = sort_complete_groups and group_block >= GBSA_MIN_SORT_BLOCK
    if group_map is not None and not sort_complete_groups:
        raise ValueError("QSA LRU remapping requires sorted logical groups")
    if sort_complete_groups and compact_indices.stride(1) != 1:
        # Ascend sort misreads a strided load's buffer. Materialize only this
        # uncommon layout; the standard contiguous decode path stays unchanged.
        contiguous = torch.empty(compact_indices.shape, dtype=compact_indices.dtype, device=compact_indices.device)
        _copy_qsa_compact_rows_kernel[(rows,)](
            compact_indices,
            contiguous,
            *compact_indices.stride(),
            WIDTH=compact_indices.shape[1],
            BLOCK=triton.next_power_of_2(compact_indices.shape[1]),
            num_warps=1,
        )
        compact_indices = contiguous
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
        used_q_out if used_q_out is not None else visible,
        row_table,
        group_map[1] if group_map is not None else None,
        group_map[0] if group_map is not None else 0,
        group_map[1].size(1) if group_map is not None else 0,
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
        SORT_COMPLETE_GROUPS=sort_complete_groups,
        SAVED_ROW_LENGTHS=saved_row_lengths,
        WRITE_USED_Q=used_q_out is not None,
        REMAP=group_map is not None,
        num_warps=1,
    )
    return sparse_idx, sparse_count, visible, cu_query, row_table
