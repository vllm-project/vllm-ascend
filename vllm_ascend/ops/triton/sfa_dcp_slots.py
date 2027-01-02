# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Device-side replicated SFA DCP slot planning."""

import torch
from vllm.triton_utils import HAS_TRITON, tl, triton

from vllm_ascend.device.hardware_profile import HardwareCapability, get_current_hardware_profile


@triton.jit(do_not_specialize=["num_reqs", "num_actual_tokens", "capacity", "table_stride"])
def _replicated_slots_kernel(
    starts_ptr,
    positions_ptr,
    table_ptr,
    output_ptr,
    num_reqs,
    num_actual_tokens,
    capacity,
    table_stride,
    PAGE_SIZE: tl.constexpr,
    SEARCH_STEPS: tl.constexpr,
    TILE: tl.constexpr,
):
    tokens = tl.program_id(0) * TILE + tl.arange(0, TILE)
    # Keep pointer offsets in bounds even for masked lanes in the last tile.
    # A right-sided binary search over cumulative ends skips empty requests.
    low = tl.full((TILE,), 0, tl.int32)
    high = tl.full((TILE,), num_reqs, tl.int32)
    for _ in range(SEARCH_STEPS):
        middle = (low + high) // 2
        search_idx = tl.minimum(middle + 1, num_reqs)
        end = tl.load(starts_ptr + search_idx, middle < num_reqs, other=0)
        advance = (middle < num_reqs) & (end <= tokens)
        low = tl.where(advance, middle + 1, low)
        high = tl.where(advance, high, middle)
    valid = (tokens < num_actual_tokens) & (low < num_reqs)
    positions_idx = tl.where(valid, tokens, 0)
    position = tl.load(positions_ptr + positions_idx, valid, other=0).to(tl.int32)
    table_idx = tl.where(valid, low * table_stride + position // PAGE_SIZE, 0)
    page = tl.load(table_ptr + table_idx, valid, other=0)
    slot = page * PAGE_SIZE + position % PAGE_SIZE
    in_bounds = tokens < capacity
    output_idx = tl.where(in_bounds, tokens, 0)
    tl.store(output_ptr + output_idx, tl.where(valid, slot, -1), in_bounds)


def try_build_replicated_slots(
    query_start_loc: torch.Tensor,
    positions: torch.Tensor,
    block_table: torch.Tensor,
    output: torch.Tensor,
    num_reqs: int,
    num_input_tokens: int,
    num_actual_tokens: int,
    page_size: int,
    device: torch.device,
) -> bool:
    """Fill the existing slot buffer, including its invalid padded tail."""
    if (
        not HAS_TRITON
        or output.device.type != "npu"
        or not get_current_hardware_profile().supports(HardwareCapability.SFA_DCP_REPLICATED_SLOTS)
        or not 0 < num_reqs <= 1024
        or output.ndim != 1
        or not 0 < num_actual_tokens <= num_input_tokens <= output.numel() <= 32768
        or not 0 < page_size <= 512
        or page_size & (page_size - 1)
        or query_start_loc.ndim != 1
        or query_start_loc.numel() < num_reqs + 1
        or positions.ndim != 1
        or positions.numel() < num_input_tokens
        or block_table.ndim != 2
        or block_table.shape[0] < num_reqs
        or block_table.shape[1] == 0
        or block_table.stride(1) != 1
        or block_table.stride(0) * num_reqs >= 2**31
        or block_table.dtype != torch.int32
        or output.dtype != torch.int32
        or query_start_loc.dtype not in (torch.int32, torch.int64)
        or positions.dtype not in (torch.int32, torch.int64)
        or not query_start_loc.is_contiguous()
        or not positions.is_contiguous()
        or not output.is_contiguous()
        or any(t.device != output.device for t in (query_start_loc, positions, block_table))
        or torch.device(device).type != output.device.type
        or torch.device(device).index not in (None, output.device.index)
    ):
        return False

    tile = 32
    _replicated_slots_kernel[(triton.cdiv(output.numel(), tile),)](
        query_start_loc,
        positions,
        block_table,
        output,
        num_reqs,
        num_actual_tokens,
        output.numel(),
        block_table.stride(0),
        PAGE_SIZE=page_size,
        SEARCH_STEPS=num_reqs.bit_length(),
        TILE=tile,
    )
    return True
