# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# Adapted from vllm/models/deepseek_v41/nvidia/model_state.py
"""Engram lookback kernels; model code owns buffers and launch scheduling."""

import torch
from vllm.triton_utils import tl, triton

from vllm_ascend.device.hardware_profile import HardwareCapability, get_current_hardware_profile


@triton.jit
def _gather_lookback_kernel(
    lookback_ptr,
    idx_mapping_ptr,
    num_computed_tokens_ptr,
    all_token_ids_ptr,
    all_token_ids_stride,
    num_reqs,
    DEPTH: tl.constexpr,
    BLOCK_DEPTH: tl.constexpr,
):
    # One program per lookback row; rows past the batch are filled with -1.
    batch_idx = tl.program_id(0)
    in_batch = batch_idx < num_reqs
    req_state_idx = tl.load(idx_mapping_ptr + batch_idx, mask=in_batch, other=0)
    num_computed = tl.load(
        num_computed_tokens_ptr + req_state_idx,
        mask=in_batch,
        other=0,
    )

    offs = tl.arange(0, BLOCK_DEPTH)
    pos = num_computed - 1 - offs
    valid = in_batch & (offs < DEPTH) & (pos >= 0)
    # Ascend must not form an out-of-bounds GM address even for masked lanes.
    # Fresh requests have num_computed == 0, so clamp their negative history
    # positions before pointer arithmetic; the mask still yields -1 padding.
    safe_pos = tl.maximum(pos, 0)
    ids = tl.load(
        all_token_ids_ptr + req_state_idx * all_token_ids_stride + safe_pos,
        mask=valid,
        other=-1,
    )
    tl.store(lookback_ptr + batch_idx * DEPTH + offs, ids, mask=offs < DEPTH)


@triton.jit(do_not_specialize=["num_reqs", "capacity", "valid_tokens"])
def _stage_graph_inputs_kernel(
    lookback_ptr,
    idx_mapping_ptr,
    num_computed_tokens_ptr,
    all_token_ids_ptr,
    all_token_ids_stride,
    num_reqs,
    capacity,
    query_start_loc_ptr,
    graph_query_ptr,
    graph_valid_count_ptr,
    valid_tokens,
    DEPTH: tl.constexpr,
    BLOCK_DEPTH: tl.constexpr,
    ROW_TILE: tl.constexpr,
):
    rows = tl.program_id(0) * ROW_TILE + tl.arange(0, ROW_TILE)
    within = rows < capacity
    live = within & (rows < num_reqs)
    req = tl.load(idx_mapping_ptr + tl.where(live, rows, 0), mask=live, other=0)
    length = tl.load(num_computed_tokens_ptr + req, mask=live, other=0)
    offsets = tl.arange(0, BLOCK_DEPTH)
    pos = length[:, None] - 1 - offsets[None, :]
    valid = live[:, None] & (offsets[None, :] < DEPTH) & (pos >= 0)
    # Masked lanes must still address valid GM. Widen row offsets before multiplication.
    ids = tl.load(
        all_token_ids_ptr + req[:, None].to(tl.int64) * all_token_ids_stride + tl.maximum(pos, 0),
        mask=valid,
        other=-1,
    )
    out_rows = tl.minimum(rows, capacity - 1)
    tl.store(
        lookback_ptr + out_rows[:, None] * DEPTH + offsets[None, :],
        ids,
        mask=within[:, None] & (offsets[None, :] < DEPTH),
    )
    # Each request owns its end boundary. Padded rows retain the final live coordinate.
    query_end = tl.load(query_start_loc_ptr + tl.where(live, rows + 1, 0), mask=live, other=0)
    tl.store(graph_query_ptr + out_rows + 1, tl.where(live, query_end, valid_tokens), within)
    if tl.program_id(0) == 0:
        tl.store(graph_query_ptr, tl.load(query_start_loc_ptr))
        tl.store(graph_valid_count_ptr, valid_tokens)


def try_stage_graph_inputs(
    lookback: torch.Tensor,
    idx_mapping: torch.Tensor,
    num_computed_tokens: torch.Tensor,
    all_token_ids: torch.Tensor,
    num_reqs: int,
    query_start_loc: torch.Tensor,
    graph_query: torch.Tensor,
    graph_valid_count: torch.Tensor,
    valid_tokens: int,
) -> bool:
    """Refresh the caller-owned graph buffers in a single current-stream launch."""
    if lookback.ndim != 2 or all_token_ids.ndim != 2:
        return False
    capacity, depth = lookback.shape
    if (
        lookback.device.type != "npu"
        or not get_current_hardware_profile().supports(HardwareCapability.ENGRAM_GRAPH_INPUT_STAGING)
        or not 32 <= capacity <= 1024
        or depth not in (2, 3)
        or not 0 < num_reqs <= capacity
        or graph_query.shape != (capacity + 1,)
        or graph_valid_count.shape != (1,)
        or query_start_loc.numel() < num_reqs + 1
        or idx_mapping.numel() < num_reqs
        or all_token_ids.stride(1) != 1
        or idx_mapping.dtype not in (torch.int32, torch.int64)
        or any(
            tensor.device != lookback.device or tensor.dtype != torch.int32 or not tensor.is_contiguous()
            for tensor in (lookback, num_computed_tokens, graph_query, graph_valid_count, query_start_loc)
        )
        or all_token_ids.device != lookback.device
        or all_token_ids.dtype != torch.int32
        or idx_mapping.device != lookback.device
        or not idx_mapping.is_contiguous()
    ):
        return False
    row_tile = 16
    _stage_graph_inputs_kernel[(triton.cdiv(capacity, row_tile),)](
        lookback,
        idx_mapping,
        num_computed_tokens,
        all_token_ids,
        all_token_ids.stride(0),
        num_reqs,
        capacity,
        query_start_loc,
        graph_query,
        graph_valid_count,
        valid_tokens,
        DEPTH=depth,
        BLOCK_DEPTH=triton.next_power_of_2(depth),
        ROW_TILE=row_tile,
    )
    return True
