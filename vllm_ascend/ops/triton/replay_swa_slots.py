# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import torch
from vllm.triton_utils import HAS_TRITON, tl, triton


@triton.jit(do_not_specialize=["table_stride", "capacity"])
def _replay_swa_slots_kernel(
    table_ptr,
    start_ptr,
    length_ptr,
    slots_ptr,
    table_stride,
    capacity,
    PAGE_SIZE: tl.constexpr,
    TILE: tl.constexpr,
):
    request = tl.program_id(0)
    row = tl.program_id(1) * TILE + tl.arange(0, TILE)
    start = tl.load(start_ptr + request)
    last = tl.load(length_ptr + request) - 1
    position = tl.maximum(0, tl.minimum(start + row, last))
    page = tl.load(table_ptr + request * table_stride + position // PAGE_SIZE, row < capacity, other=0)
    slot = page.to(tl.int64) * PAGE_SIZE + position % PAGE_SIZE
    tl.store(slots_ptr + request * capacity + row, slot, row < capacity)


def build_replay_swa_slots(
    block_table: torch.Tensor,
    replay_start: torch.Tensor,
    original_seq_lens: torch.Tensor,
    block_size: int,
    blocks_per_req: int,
) -> torch.Tensor:
    """Map replay rows to physical slots, repeating the last source row for padding."""
    capacity = blocks_per_req * block_size
    if (
        HAS_TRITON
        and block_table.device.type == "npu"
        and replay_start.device == original_seq_lens.device == block_table.device
        and block_table.dtype == replay_start.dtype == original_seq_lens.dtype == torch.int32
        and block_table.stride(1) == 1
        and replay_start.is_contiguous()
        and original_seq_lens.is_contiguous()
        and block_size in (32, 64, 128)
    ):
        num_reqs = replay_start.numel()
        slots = replay_start.new_empty(num_reqs * capacity, dtype=torch.int64)
        if slots.numel():
            _replay_swa_slots_kernel[(num_reqs, triton.cdiv(capacity, 128))](
                block_table, replay_start, original_seq_lens, slots, block_table.stride(0), capacity, block_size, 128
            )
        return slots

    positions = replay_start[:, None] + torch.arange(capacity, device=replay_start.device)
    positions = torch.minimum(positions, original_seq_lens[:, None] - 1).clamp_min(0)
    blocks = block_table.gather(1, positions.div(block_size, rounding_mode="floor"))
    # Scheduler block IDs are nonnegative, including the null block at ID zero.
    return torch.add(positions.remainder(block_size), blocks, alpha=block_size).flatten()
