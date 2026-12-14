# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Remap Index K token slots to their owner-local cache."""

import torch
from vllm.triton_utils import tl, triton

# MSA Index K uses 128-token physical pages, even for larger scheduling spans.
_PAGE_SIZE = 128
# A conservative power-of-two tile bounds live slot/page/owner vectors per
# program; it is independent of the cache page size and is not device-tuned.
_SLOT_TILE = 256


@triton.jit(do_not_specialize=["num_slots", "rank"])
def _remap_index_slots_kernel(
    source_ptr, output_ptr, num_slots, rank, SHARDS: tl.constexpr, PAGE_SIZE: tl.constexpr, TILE: tl.constexpr
):
    offset = tl.program_id(0) * TILE + tl.arange(0, TILE)
    slot = tl.load(source_ptr + offset, offset < num_slots, other=-1).to(tl.int64)
    if SHARDS == 4 and PAGE_SIZE == 128:
        # Bits 7 and 8 select the owner. Keep the high bits of the local slot in INT64.
        owned = (slot >= 0) & (((slot.to(tl.int32) >> 7) & 3) == rank)
        local = ((slot >> 9) << 7) | (slot & 127)
    else:
        page = slot // PAGE_SIZE
        owned = (slot >= 0) & (page % SHARDS == rank)
        local = page // SHARDS * PAGE_SIZE + slot % PAGE_SIZE
    tl.store(output_ptr + offset, tl.where(owned, local, -1), offset < num_slots)


def remap_index_slots(source: torch.Tensor, output: torch.Tensor, shards: int, rank: int) -> torch.Tensor:
    """Write owner-local slots into ``output``; preserve padding/nonowner ``-1``.

    Inputs are equal-length, disjoint contiguous 1-D int32/int64 NPU tensors
    on one device, with positive ``shards`` and ``0 <= rank < shards``.
    Source contains unsharded token-slot IDs derived from the Index K group's
    allocated scheduling blocks, or negative padding; all negative slots
    map to ``-1``.

    AscendMiniMaxM3IndexerMetadataBuilder validates the 128-token page/TP
    geometry, uses the runner's group slot mapping as source and slices its
    separate persistent output buffer to the same length. These guarantees
    avoid repeated validation here. Source is read-only; output is updated
    in place and returned without allocation, including for empty inputs,
    so its address remains stable through graph replay.
    """
    if source.numel():
        _remap_index_slots_kernel[(triton.cdiv(source.numel(), _SLOT_TILE),)](
            source, output, source.numel(), rank, shards, _PAGE_SIZE, _SLOT_TILE
        )
    return output
