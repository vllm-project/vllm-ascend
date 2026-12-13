# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project
"""HY4 DFly prepare draft c8 metadata."""

import torch
from vllm.triton_utils import HAS_TRITON, tl, triton

# Target Top-K/page-table loop width.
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
