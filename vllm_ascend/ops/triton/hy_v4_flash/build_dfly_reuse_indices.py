# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Upstream DFly index kernel with the Ascend boolean-load correction.

Keep the upstream wrapper, layout, grid and index arithmetic. Remove this
one-line compatibility override once Triton-Ascend preserves i1 loads in masks.
"""

from vllm.triton_utils import tl, triton


@triton.jit
def build_dfly_reuse_indices_kernel(
    out_ptr,
    out_layer_stride,
    out_row_stride,
    snapshot_ptr,
    snapshot_slot_stride,
    snapshot_row_stride,
    layer_snapshot_slots_ptr,
    active_ptr,
    source_rows_ptr,
    anchors_ptr,
    TARGET_TOPK: tl.constexpr,
    LOCAL_WINDOW: tl.constexpr,
    QUERY_WIDTH: tl.constexpr,
    OUT_WIDTH: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
):
    """Per query row: target top-k history, local window, then causal block."""
    req_idx = tl.program_id(0)
    query_offset = tl.program_id(1)
    layer = tl.program_id(2)

    active = tl.load(active_ptr + req_idx).to(tl.int1)
    anchor = tl.load(anchors_ptr + req_idx)
    source_row = tl.load(source_rows_ptr + req_idx).to(tl.int64)
    slot = tl.load(layer_snapshot_slots_ptr + layer).to(tl.int64)
    history_ptr = snapshot_ptr + slot * snapshot_slot_stride + source_row * snapshot_row_stride
    out_row = out_ptr + layer * out_layer_stride + (req_idx * QUERY_WIDTH + query_offset).to(tl.int64) * out_row_stride
    window_start = anchor - LOCAL_WINDOW
    for i in range(0, OUT_WIDTH, BLOCK_SIZE):
        cols = i + tl.arange(0, BLOCK_SIZE)
        is_history = cols < TARGET_TOPK
        history = tl.load(history_ptr + cols, mask=is_history & active, other=-1)
        history = tl.where((history >= 0) & (history < window_start), history, -1)
        window_col = cols - TARGET_TOPK
        is_window = (window_col >= 0) & (window_col < LOCAL_WINDOW)
        window = tl.maximum(window_start + window_col, -1)
        block_col = window_col - LOCAL_WINDOW
        is_causal = (block_col >= 0) & (block_col <= query_offset)
        value = tl.where(
            is_history,
            history,
            tl.where(is_window, window, tl.where(is_causal, anchor + block_col, -1)),
        )
        value = tl.where(active, value, -1)
        tl.store(out_row + cols, value.to(tl.int32), mask=cols < OUT_WIDTH)
