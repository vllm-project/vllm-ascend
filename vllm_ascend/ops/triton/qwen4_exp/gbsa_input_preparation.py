# SPDX-License-Identifier: Apache-2.0
"""Integer-only preparation for the Qwen4Exp GBSA input contract."""

import torch
from vllm.triton_utils import tl, triton

from vllm_ascend.ops.triton.qwen4_exp.qsa_layout import GBSA_COMPRESS_RATIO, GBSA_RESIDUAL_TOKENS

_GBSA_PREP_2D_ROWS_PER_BLOCK = 8
_GBSA_PREP_2D_MIN_ROWS = 32


def _supports_persistent_triton() -> bool:
    from vllm_ascend.device.hardware_profile import HardwareCapability, get_current_hardware_profile

    return get_current_hardware_profile().supports(HardwareCapability.QWEN4EXP_PERSISTENT_TRITON)


def _get_vectorcore_grid(num_tasks: int) -> int:
    from vllm_ascend.ops.triton.triton_utils import get_vectorcore_num, init_device_properties_triton

    init_device_properties_triton()
    return min(num_tasks, get_vectorcore_num())


@triton.jit(do_not_specialize=("requests_count", "rows"))
def _prepare_qsa_gbsa_rows_2d_kernel(
    indices,
    positions,
    lengths,
    requests,
    packed_indices,
    counts,
    indices_row_stride,
    indices_column_stride,
    position_stride,
    length_stride,
    request_stride,
    requests_count,
    rows,
    COMPRESS_RATIO: tl.constexpr,
    GROUPS: tl.constexpr,
    GROUP_BLOCK: tl.constexpr,
    KV_HEADS: tl.constexpr,
    ROWS_PER_BLOCK: tl.constexpr,
    SORT_COMPLETE_GROUPS: tl.constexpr,
):
    """2D-tiled persistent GBSA input preparation for request-layout batches."""
    pid = tl.program_id(0).to(tl.int64)
    stride = tl.num_programs(0).to(tl.int64)
    cols = tl.arange(0, GROUP_BLOCK)
    col_mask = cols < GROUPS
    RESIDUAL_TOKENS: tl.constexpr = COMPRESS_RATIO - 1
    tail_offs = tl.arange(0, COMPRESS_RATIO)
    tail_mask = tail_offs < RESIDUAL_TOKENS
    num_blocks = tl.cdiv(rows, ROWS_PER_BLOCK)

    rb = pid
    while rb < num_blocks:
        r_offs = rb * ROWS_PER_BLOCK + tl.arange(0, ROWS_PER_BLOCK)
        r_mask = r_offs < rows
        req = tl.load(requests + r_offs * request_stride, mask=r_mask, other=0).to(tl.int64)
        req = tl.where(req < 0, req + requests_count, req)
        pos = tl.load(positions + r_offs * position_stride, mask=r_mask, other=0).to(tl.int32)
        length = tl.load(lengths + req * length_stride, mask=r_mask, other=0).to(tl.int32)
        cur_vis = tl.minimum(tl.maximum(pos + 1, 0), length)
        tail_toks = tl.load(
            indices + r_offs[:, None] * indices_row_stride + (GROUPS + tail_offs[None, :]) * indices_column_stride,
            mask=r_mask[:, None] & tail_mask[None, :],
            other=-1,
        ).to(tl.int32)
        v_tail = tail_mask[None, :] & (tail_toks >= 0) & (tail_toks < length[:, None])
        tail_end = tl.max(tl.where(v_tail, tail_toks + 1, 0), axis=1)
        vis = tl.where(tl.sum(v_tail.to(tl.int32), axis=1) > 0, tail_end, cur_vis // COMPRESS_RATIO * COMPRESS_RATIO)

        group = tl.load(
            indices + r_offs[:, None] * indices_row_stride + cols[None, :] * indices_column_stride,
            mask=r_mask[:, None] & col_mask[None, :],
            other=-1,
        ).to(tl.int32)
        valid = col_mask[None, :] & (group >= 0) & (group < (vis // COMPRESS_RATIO)[:, None])
        count = tl.sum(valid.to(tl.int32), axis=1)
        if SORT_COMPLETE_GROUPS:
            SORT_NORMAL_BIAS = 0x00800000
            SORT_INVALID_BITS = 0x7F000000
            key_bits = tl.where(valid, group + SORT_NORMAL_BIAS, SORT_INVALID_BITS)
            keys = key_bits.to(tl.float32, bitcast=True)
            ordered = tl.extra.cann.extension.sort(keys, dim=1, descending=False)
            ordered = ordered.to(tl.int32, bitcast=True) - SORT_NORMAL_BIAS
            packed = tl.where(cols[None, :] < count[:, None], ordered, -1)
            for head in tl.static_range(KV_HEADS):
                tl.store(
                    packed_indices + (head * rows + r_offs[:, None]) * GROUPS + cols[None, :],
                    packed,
                    mask=r_mask[:, None] & col_mask[None, :],
                )
        else:
            has_gap = tl.sum((r_mask[:, None] & (cols[None, :] < count[:, None]) & (~valid)).to(tl.int32))
            if has_gap == 0:
                for head in tl.static_range(KV_HEADS):
                    tl.store(
                        packed_indices + (head * rows + r_offs[:, None]) * GROUPS + cols[None, :],
                        group,
                        mask=r_mask[:, None] & col_mask[None, :],
                    )
            else:
                prefix = tl.cumsum(valid.to(tl.int32), axis=1)
                dest = tl.where(valid, prefix - 1, count[:, None] + cols[None, :] - prefix)
                for head in tl.static_range(KV_HEADS):
                    tl.store(
                        packed_indices + (head * rows + r_offs[:, None]) * GROUPS + dest,
                        group,
                        mask=r_mask[:, None] & col_mask[None, :],
                    )
        for head in tl.static_range(KV_HEADS):
            tl.store(counts + head * rows + r_offs, count, mask=r_mask)
        rb += stride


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
    SORT_COMPLETE_GROUPS: tl.constexpr,
    SAVED_ROW_LENGTHS: tl.constexpr,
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
    sort_complete_groups: bool = True,
    saved_row_lengths: bool = False,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Prepare full-group indices for GBSA implicit residual mode.

    The block table already addresses 128-token kernel pages. Residual blocks
    are implicit (residual_block_mode=1); explicit indices contain full groups only.
    The packed tail slots define the residual visibility so MTP skip-topk steps
    reuse both parts of the step-0 selection.
    Every output element is written before use. No device-to-host reads or
    process-global tensor cache are introduced; inputs can change every call.
    """
    rows = compact_indices.shape[0]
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
    sort_complete_groups = sort_complete_groups and group_block >= 32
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
    if (
        query_start_loc is not None
        and not saved_row_lengths
        and rows >= _GBSA_PREP_2D_MIN_ROWS
        and group_block <= 512
        and GBSA_COMPRESS_RATIO == triton.next_power_of_2(GBSA_COMPRESS_RATIO)
        and _supports_persistent_triton()
    ):
        num_row_blocks = (rows + _GBSA_PREP_2D_ROWS_PER_BLOCK - 1) // _GBSA_PREP_2D_ROWS_PER_BLOCK
        grid = (_get_vectorcore_grid(num_row_blocks),)
        _prepare_qsa_gbsa_rows_2d_kernel[grid](
            compact_indices,
            logical_positions,
            seq_lens,
            token_to_req,
            sparse_idx,
            sparse_count,
            compact_indices.stride(0),
            compact_indices.stride(1),
            logical_positions.stride(0),
            seq_lens.stride(0),
            token_to_req.stride(0),
            block_table.shape[0],
            rows,
            COMPRESS_RATIO=GBSA_COMPRESS_RATIO,
            GROUPS=groups,
            GROUP_BLOCK=group_block,
            KV_HEADS=num_kv_heads,
            ROWS_PER_BLOCK=_GBSA_PREP_2D_ROWS_PER_BLOCK,
            SORT_COMPLETE_GROUPS=sort_complete_groups,
        )
        return sparse_idx, sparse_count, visible, cu_query, row_table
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
        SORT_COMPLETE_GROUPS=sort_complete_groups,
        SAVED_ROW_LENGTHS=saved_row_lengths,
        num_warps=1,
    )
    return sparse_idx, sparse_count, visible, cu_query, row_table
