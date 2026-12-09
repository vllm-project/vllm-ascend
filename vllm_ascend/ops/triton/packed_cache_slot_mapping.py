# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Build packed cache slot metadata in one NPU launch."""

from __future__ import annotations

import torch
from vllm.triton_utils import tl, triton

_BLOCK_SIZE = 256
_INT32_LIMIT = 1 << 31


@triton.jit(
    do_not_specialize=[
        "num_tokens",
        "num_actual_reqs",
        "num_actual_tokens",
        "skip_update",
        "num_src_groups",
        "slots_row_stride",
        "slot_stride",
        "position_stride",
        "query_start_stride",
        "coords_row_stride",
        "flat_row_stride",
    ]
)
def _build_packed_cache_slot_mapping_kernel(
    slots_ptr,
    row_src_group_ids_ptr,
    positions_ptr,
    query_start_loc_ptr,
    coordinates_ptr,
    flat_slots_ptr,
    num_tokens,
    num_actual_reqs,
    num_actual_tokens,
    skip_update,
    num_src_groups,
    slots_row_stride,
    slot_stride,
    position_stride,
    query_start_stride,
    coords_row_stride,
    flat_row_stride,
    PAGE_SIZE: tl.constexpr,
    COMPRESS_RATIO: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
    IS_BATCHED: tl.constexpr = False,
):
    tokens = tl.program_id(0) * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    row = tl.program_id(1)
    mask = tokens < num_tokens
    if IS_BATCHED:
        src_group = tl.load(row_src_group_ids_ptr + row).to(tl.int64)
        valid_row = (src_group >= 0) & (src_group < tl.cast(num_src_groups, tl.int64))
        safe_src_group = tl.where(valid_row, src_group, 0).to(tl.int64)
        slots = tl.load(
            slots_ptr + safe_src_group * tl.cast(slots_row_stride, tl.int64) + tokens * slot_stride,
            mask=mask & valid_row,
            other=-1,
        ).to(tl.int64)
    else:
        slots = tl.load(slots_ptr + tokens * slot_stride, mask=mask, other=-1).to(tl.int64)

    request_end = tl.load(query_start_loc_ptr + num_actual_reqs * query_start_stride).to(tl.int64)
    valid_end = tl.minimum(request_end, num_actual_tokens)
    # Full graphs keep a fixed token carrier whose padded tail may still hold
    # slot IDs from an earlier replay.  Never let those rows write any packed cache
    # plane, including the uncompressed SWA/C1 planes.
    valid = mask & (tokens < valid_end) & (slots >= 0)
    if IS_BATCHED:
        valid &= valid_row

    if COMPRESS_RATIO == 2:
        valid &= ((slots + 1) % 2) == 0
        positions = tl.load(positions_ptr + tokens * position_stride, mask=mask, other=0).to(tl.int64)
        valid &= ((positions % 2) == 1) & (skip_update == 0)
        physical = slots // 2
    else:
        physical = slots

    safe_physical = tl.maximum(physical, 0)
    flat_slots = tl.where(valid, physical, -1)
    pages = tl.where(valid, safe_physical // PAGE_SIZE, -1)
    rows = tl.where(valid, safe_physical % PAGE_SIZE, -1)
    if IS_BATCHED:
        flat_offset = row * flat_row_stride + tokens
        coords_offset = row * coords_row_stride + tokens * 2
    else:
        flat_offset = tokens
        coords_offset = tokens * 2
    tl.store(flat_slots_ptr + flat_offset, flat_slots, mask=mask)
    tl.store(coordinates_ptr + coords_offset, pages, mask=mask)
    tl.store(coordinates_ptr + coords_offset + 1, rows, mask=mask)


def build_packed_cache_slot_mapping(
    slots: torch.Tensor,
    positions: torch.Tensor,
    query_start_loc: torch.Tensor,
    num_tokens: int,
    num_actual_reqs: int,
    num_actual_tokens: int,
    page_size: int,
    compress_ratio: int,
    *,
    skip_update: bool = False,
    coordinates_output: torch.Tensor,
    flat_output: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Publish coordinate and flat packed cache addresses together."""
    if compress_ratio not in (1, 2):
        raise ValueError("compress_ratio must be 1 or 2")
    if num_tokens:
        grid = ((num_tokens + _BLOCK_SIZE - 1) // _BLOCK_SIZE, 1)
        # Pass ``slots`` as the unused ``row_src_group_ids_ptr`` placeholder
        # (never dereferenced when IS_BATCHED=False) to avoid a per-call dummy
        # tensor allocation while matching ``slots_ptr`` alignment.
        _build_packed_cache_slot_mapping_kernel[grid](
            slots,
            slots,
            positions,
            query_start_loc,
            coordinates_output,
            flat_output,
            num_tokens,
            num_actual_reqs,
            num_actual_tokens,
            int(skip_update),
            1,
            0,
            slots.stride(0),
            positions.stride(0),
            query_start_loc.stride(0),
            0,
            0,
            PAGE_SIZE=page_size,
            COMPRESS_RATIO=compress_ratio,
            BLOCK_SIZE=_BLOCK_SIZE,
            IS_BATCHED=False,
        )
    return coordinates_output, flat_output


def build_packed_cache_slot_mapping_batched(
    slots: torch.Tensor,
    row_src_group_ids: torch.Tensor,
    positions: torch.Tensor,
    query_start_loc: torch.Tensor,
    num_tokens: int,
    num_actual_reqs: int,
    num_actual_tokens: int,
    page_size: int,
    compress_ratio: int,
    *,
    skip_update: bool = False,
    coordinates_output: torch.Tensor,
    flat_output: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Publish coordinate and flat packed cache addresses across ``K`` KV groups in one launch."""
    if compress_ratio not in (1, 2):
        raise ValueError("compress_ratio must be 1 or 2")
    if page_size <= 0 or num_tokens < 0 or slots.ndim != 2:
        raise ValueError(f"Invalid inputs: page_size={page_size}, num_tokens={num_tokens}, slots={tuple(slots.shape)}")
    if (
        row_src_group_ids.ndim != 1
        or not row_src_group_ids.is_contiguous()
        or row_src_group_ids.dtype not in (torch.int32, torch.int64)
    ):
        raise ValueError(f"row_src_group_ids must be contiguous 1D int32/int64, got {row_src_group_ids.dtype}")

    num_groups = int(row_src_group_ids.shape[0])
    if (
        coordinates_output.dtype != torch.int32
        or coordinates_output.ndim != 3
        or coordinates_output.shape[0] != num_groups
        or coordinates_output.shape[2] != 2
        or coordinates_output.stride(1) != 2
        or coordinates_output.stride(2) != 1
        or coordinates_output.stride(0) < (num_tokens * 2 if num_groups > 1 and num_tokens > 0 else 0)
    ):
        raise ValueError(
            f"Invalid coordinates_output layout: {coordinates_output.dtype} {tuple(coordinates_output.shape)}"
        )
    if (
        flat_output.dtype != torch.int64
        or flat_output.ndim != 2
        or flat_output.shape[0] != num_groups
        or flat_output.stride(1) != 1
        or flat_output.stride(0) < (num_tokens if num_groups > 1 and num_tokens > 0 else 0)
    ):
        raise ValueError(f"Invalid flat_output layout: {flat_output.dtype} {tuple(flat_output.shape)}")
    if num_groups == 0 or num_tokens == 0:
        return coordinates_output, flat_output

    num_src_groups = int(slots.shape[0])
    if (
        num_src_groups == 0
        or slots.shape[1] < num_tokens
        or coordinates_output.shape[1] < num_tokens
        or flat_output.shape[1] < num_tokens
        or positions.ndim != 1
        or positions.shape[0] < num_tokens
        or query_start_loc.ndim != 1
        or not (0 <= num_actual_reqs < query_start_loc.shape[0])
    ):
        raise ValueError("Packed slot mapping tensor extents do not cover the active batch")

    s_row, s_col = int(slots.stride(0)), int(slots.stride(1))
    p_stride, q_stride = int(positions.stride(0)), int(query_start_loc.stride(0))
    c_row, f_row = int(coordinates_output.stride(0)), int(flat_output.stride(0))
    if min(s_row, s_col, p_stride, q_stride) < 0:
        raise ValueError("Packed slot mapping strides must be non-negative")
    if (
        max(
            num_src_groups * s_row,
            (num_src_groups - 1) * s_row + (num_tokens - 1) * s_col,
            s_col,
            num_groups * c_row,
            num_groups * f_row,
            (num_tokens - 1) * p_stride,
            p_stride,
            int(num_actual_reqs) * q_stride,
            q_stride,
        )
        >= _INT32_LIMIT
    ):
        raise ValueError("Packed slot mapping int32 index offset exceeds 2^31 - 1")

    if num_groups == 1 and row_src_group_ids.device.type == "cpu":
        src_group_id = int(row_src_group_ids[0].item())
        if 0 <= src_group_id < num_src_groups:
            build_packed_cache_slot_mapping(
                slots[src_group_id],
                positions,
                query_start_loc,
                num_tokens,
                num_actual_reqs,
                num_actual_tokens,
                page_size,
                compress_ratio,
                skip_update=skip_update,
                coordinates_output=coordinates_output[0],
                flat_output=flat_output[0],
            )
        else:
            coordinates_output[0, :num_tokens].fill_(-1)
            flat_output[0, :num_tokens].fill_(-1)
        return coordinates_output, flat_output

    if row_src_group_ids.device != slots.device:
        raise ValueError(f"row_src_group_ids device ({row_src_group_ids.device}) != slots device ({slots.device})")

    grid = ((num_tokens + _BLOCK_SIZE - 1) // _BLOCK_SIZE, num_groups)
    _build_packed_cache_slot_mapping_kernel[grid](
        slots,
        row_src_group_ids,
        positions,
        query_start_loc,
        coordinates_output,
        flat_output,
        int(num_tokens),
        int(num_actual_reqs),
        int(num_actual_tokens),
        int(bool(skip_update)),
        num_src_groups,
        s_row,
        s_col,
        p_stride,
        q_stride,
        c_row,
        f_row,
        PAGE_SIZE=int(page_size),
        COMPRESS_RATIO=int(compress_ratio),
        BLOCK_SIZE=_BLOCK_SIZE,
        IS_BATCHED=True,
    )
    return coordinates_output, flat_output
