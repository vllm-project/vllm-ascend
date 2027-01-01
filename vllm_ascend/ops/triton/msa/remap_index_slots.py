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


@triton.jit
def _write_index_slots(
    source_ptr, output_ptr, num_slots, rank, SHARDS: tl.constexpr, PAGE_SIZE: tl.constexpr, TILE: tl.constexpr
):
    offset = tl.program_id(0) * TILE + tl.arange(0, TILE)
    # For valid slots, 0 <= local <= slot. Keep the source width until the store.
    slot = tl.load(source_ptr + offset, offset < num_slots, other=-1)
    page = slot // PAGE_SIZE
    owned = (slot >= 0) & (page % SHARDS == rank)
    local = page // SHARDS * PAGE_SIZE + slot % PAGE_SIZE
    tl.store(output_ptr + offset, tl.where(owned, local, -1), offset < num_slots)


@triton.jit(do_not_specialize=["num_slots", "rank"])
def _remap_index_slots_kernel(
    source_ptr, output_ptr, num_slots, rank, SHARDS: tl.constexpr, PAGE_SIZE: tl.constexpr, TILE: tl.constexpr
):
    _write_index_slots(source_ptr, output_ptr, num_slots, rank, SHARDS, PAGE_SIZE, TILE)


@triton.jit(do_not_specialize=["num_slots", "num_reqs", "capacity", "rank", "query_len", "local_blocks"])
def _prepare_index_decode_kernel(
    source_ptr,
    output_ptr,
    seq_lens_ptr,
    context_ptr,
    local_ptr,
    limits_ptr,
    num_slots,
    num_reqs,
    capacity,
    rank,
    query_len,
    local_blocks,
    SHARDS: tl.constexpr,
    PAGE_SIZE: tl.constexpr,
    TILE: tl.constexpr,
):
    _write_index_slots(source_ptr, output_ptr, num_slots, rank, SHARDS, PAGE_SIZE, TILE)
    i = tl.program_id(0) * TILE + tl.arange(0, TILE)
    length = tl.load(seq_lens_ptr + i, i < num_reqs, other=0).to(tl.int32)
    tl.store(context_ptr + i, length - query_len, i < num_reqs)

    # Forced recent pages do not participate in scoring. Without forcing,
    # include the visible part of the last page on its owner.
    complete = tl.maximum(length - 1, 0) // PAGE_SIZE * PAGE_SIZE
    scored = tl.where(local_blocks > 0, complete, length)
    cycle: tl.constexpr = SHARDS * PAGE_SIZE
    tail = tl.maximum(scored % cycle - rank * PAGE_SIZE, 0)
    local = scored // cycle * PAGE_SIZE + tl.minimum(tail, PAGE_SIZE)
    tl.store(local_ptr + i, local, i < num_reqs)

    # Each speculative token has a different causal boundary. Clear the
    # entire padding tail on every call, including after a shrinking batch.
    req = i // query_len
    seq = tl.load(seq_lens_ptr + req, req < num_reqs, other=0).to(tl.int32)
    visible = tl.maximum(seq - query_len + i % query_len + PAGE_SIZE, 0)
    recent = tl.maximum(visible // PAGE_SIZE - local_blocks, 0)
    limit = (recent + SHARDS - 1 - rank) // SHARDS
    tl.store(limits_ptr + i, tl.where(req < num_reqs, limit, 0), i < capacity)


def prepare_index_decode(
    source: torch.Tensor,
    output: torch.Tensor,
    seq_lens: torch.Tensor,
    context: torch.Tensor,
    local: torch.Tensor,
    limits: torch.Tensor,
    shards: int,
    rank: int,
    query_len: int,
    local_blocks: int,
) -> None:
    """Write local slots, context lengths, scored lengths and per-query page limits.

    The builder supplies disjoint contiguous buffers on one NPU. Slot IDs
    follow remap_index_slots. The three length outputs are int32. Only the
    page-limit buffer includes inactive capacity, which must be zeroed.
    """
    n = seq_lens.numel()
    grid = (triton.cdiv(max(source.numel(), limits.numel(), n), _SLOT_TILE),)
    _prepare_index_decode_kernel[grid](
        source,
        output,
        seq_lens,
        context,
        local,
        limits,
        source.numel(),
        n,
        limits.numel(),
        rank,
        query_len,
        local_blocks,
        shards,
        _PAGE_SIZE,
        _SLOT_TILE,
    )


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
