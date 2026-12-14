# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import torch
from vllm.triton_utils import tl, triton


@triton.jit(do_not_specialize=["num_slots"])
def _format_dsa_slots_kernel(slots_ptr, pairs_ptr, num_slots, BLOCK_SHIFT: tl.constexpr, TILE_SIZE: tl.constexpr):
    tile = tl.program_id(0)
    offsets = tile * TILE_SIZE + tl.arange(0, TILE_SIZE)
    slots = tl.load(slots_ptr + offsets, offsets < num_slots, other=-1)

    block_ids = (slots >> BLOCK_SHIFT).to(tl.int32)
    block_offsets = slots.to(tl.int32) & ((1 << BLOCK_SHIFT) - 1)
    if slots_ptr.dtype.element_ty == tl.int64:
        # Compare the high word so the int64 path uses a vector int32 predicate.
        valid_slots = (slots >> 32).to(tl.int32) >= 0
    else:
        valid_slots = slots >= 0
    pairs = tl.interleave(tl.where(valid_slots, block_ids, -1), tl.where(valid_slots, block_offsets, -1))

    output_offsets = tile * (2 * TILE_SIZE) + tl.arange(0, 2 * TILE_SIZE)
    tl.store(pairs_ptr + output_offsets, pairs, output_offsets < 2 * num_slots)


def format_dsa_slots(slots: torch.Tensor, block_size: int) -> torch.Tensor:
    """Pack contiguous NPU int32/int64 slots using a power-of-two block size."""
    num_slots = slots.numel()
    pairs = slots.new_empty((num_slots, 2), dtype=torch.int32)
    if num_slots:
        tile_size = 64
        _format_dsa_slots_kernel[(triton.cdiv(num_slots, tile_size),)](
            slots, pairs, num_slots, block_size.bit_length() - 1, tile_size
        )
    return pairs
