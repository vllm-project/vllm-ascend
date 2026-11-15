# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Identity-route metadata for GS32 prefill/decode and its shared integer primitive."""

import torch
from vllm.triton_utils import tl, triton

PREFILL_ROW_BLOCK = 256
# static_range needs constexpr objects, not annotation-only Python integers.
INT64_GATHER_BITS = tl.constexpr(16)
INT64_SUM_BITS = tl.constexpr(32)


@triton.jit
def _gather_int64_exact(values, indices):
    # Ascend register gather accepts FP32 but not int64. Every 16-bit piece
    # is exactly representable, including counts/prefixes beyond 2**24.
    result = tl.full(indices.shape, 0, tl.int64)
    for shift in tl.static_range(0, 64, INT64_GATHER_BITS):
        piece = ((values >> shift) & ((1 << INT64_GATHER_BITS) - 1)).to(tl.float32)
        result = result | (tl.gather(piece, indices, axis=0).to(tl.int64) << shift)
    return result


@triton.jit
def _sum_int64_counts(values):
    # Nonnegative int64 inputs and at most 256 experts: each partial sum
    # fits int64 even when their mathematical total does not.
    mask = (1 << INT64_SUM_BITS) - 1
    high_max = (1 << (63 - INT64_SUM_BITS)) - 1
    low = tl.sum(values & mask, axis=0)
    high = tl.sum(values >> INT64_SUM_BITS, axis=0) + (low >> INT64_SUM_BITS)
    total = (tl.minimum(high, high_max) << INT64_SUM_BITS) | (low & mask)
    return total, high <= high_max


@triton.jit(do_not_specialize=["ROWS", "EXPERTS"])
def _prefill_metadata_kernel(
    group_ptr,
    expert_ptr,
    logical_slot_ptr,
    counts_ptr,
    source_starts_ptr,
    physical_starts_ptr,
    tile_ends_ptr,
    restore_metadata_ptr,
    flags_ptr,
    ROWS,
    EXPERTS,
    LOGICAL: tl.constexpr,
    GROUP_TYPE: tl.constexpr,
    LOGICAL_BLOCK: tl.constexpr,
    EXPERT_BLOCK: tl.constexpr,
    ROW_BLOCK: tl.constexpr,
    ALLOW_PADDING: tl.constexpr,
    SUBSET: tl.constexpr,
    IDENTITY: tl.constexpr = False,
):
    logical = tl.arange(0, LOGICAL_BLOCK)
    logical_active = logical < LOGICAL
    raw = tl.load(group_ptr + logical, mask=logical_active, other=0).to(tl.int64)
    bounded = tl.minimum(tl.maximum(raw, 0), ROWS)
    value_valid = (raw >= 0) & (raw <= ROWS)
    if GROUP_TYPE == 0:
        previous = tl.load(group_ptr + logical - 1, mask=logical_active & (logical > 0), other=0).to(tl.int64)
        # Bound before subtraction, so malicious INT64_MIN/MAX never overflow.
        logical_counts = bounded - tl.minimum(tl.maximum(previous, 0), ROWS)
    else:
        logical_counts = bounded
    value_valid = value_valid & (logical_counts >= 0)
    logical_counts = tl.where(logical_active, tl.maximum(logical_counts, 0), 0).to(tl.int64)
    slots = tl.load(logical_slot_ptr + logical, mask=logical_active, other=-1)
    slot_valid = (slots >= 0) & (slots < EXPERTS)
    physical = tl.arange(0, EXPERT_BLOCK)
    physical_active = physical < EXPERTS
    expert = tl.load(expert_ptr + physical, mask=physical_active, other=0)
    expert_valid = (expert >= 0) & (expert < LOGICAL)
    safe_slot = tl.where(slot_valid, slots, 0).to(tl.int32)
    safe_expert = tl.where(expert_valid, expert, 0).to(tl.int32)
    back_id = tl.gather(tl.where(expert_valid, expert, -1).to(tl.float32), safe_slot, axis=0).to(tl.int32)
    back_slot = tl.gather(tl.where(slot_valid, slots, -1).to(tl.float32), safe_expert, axis=0).to(tl.int32)
    mapping_valid = ((slots == -1) & ((logical_counts == 0) | SUBSET)) | (slot_valid & (back_id == logical))
    valid = tl.min(tl.where(logical_active, value_valid & mapping_valid, True).to(tl.int32), axis=0) == 1
    total, total_valid = _sum_int64_counts(logical_counts)
    valid = valid & total_valid & ((total <= ROWS) if ALLOW_PADDING else (total == ROWS))
    valid = valid & (
        tl.min(tl.where(physical_active, expert_valid & (back_slot == physical), True).to(tl.int32), axis=0) == 1
    )
    if IDENTITY:
        previous_expert = tl.load(expert_ptr + physical - 1, mask=physical_active & (physical > 0), other=-1)
        ordered = expert > previous_expert
        valid = valid & (tl.min(tl.where(physical_active, ordered, True).to(tl.int32), axis=0) == 1)
    physical_counts = tl.where(physical_active, _gather_int64_exact(logical_counts, safe_expert), 0)
    if not SUBSET:
        valid = valid & (tl.sum(physical_counts, axis=0) == total)
    safe_counts = tl.where(valid, physical_counts, 0)
    tl.store(counts_ptr + physical, safe_counts, mask=physical_active)
    if not IDENTITY:
        source_starts = _gather_int64_exact(tl.cumsum(logical_counts, axis=0) - logical_counts, safe_expert)
        physical_starts = tl.cumsum(physical_counts, axis=0) - physical_counts
        # Division before addition preserves INT64_MAX without a count+block overflow.
        tile_counts = safe_counts // ROW_BLOCK + (safe_counts % ROW_BLOCK != 0).to(tl.int64)
        tile_ends = tl.cumsum(tile_counts, axis=0)
        tl.store(source_starts_ptr + physical, tl.where(valid, source_starts, 0), mask=physical_active)
        tl.store(physical_starts_ptr + physical, tl.where(valid, physical_starts, 0), mask=physical_active)
        tl.store(tile_ends_ptr + physical, tile_ends, mask=physical_active)
    tl.store(restore_metadata_ptr, tl.sum(safe_counts, axis=0))
    tl.store(restore_metadata_ptr + 1, valid.to(tl.int64))
    tl.store(flags_ptr, valid.to(tl.int32))


def prepare_identity_metadata(hidden, group_list, group_type, expert_ids, logical_slots, *, allow_padding=False):
    counts = torch.empty_like(expert_ids)
    metadata = torch.empty((2,), device=hidden.device, dtype=torch.int64)
    flags = torch.empty((1,), device=hidden.device, dtype=torch.int32)
    _prefill_metadata_kernel[(1,)](
        group_list,
        expert_ids,
        logical_slots,
        counts,
        # IDENTITY specializes away these unused offset pointers.
        counts,
        counts,
        counts,
        metadata,
        flags,
        ROWS=hidden.shape[0],
        EXPERTS=expert_ids.numel(),
        LOGICAL=group_list.numel(),
        GROUP_TYPE=group_type,
        LOGICAL_BLOCK=triton.next_power_of_2(group_list.numel()),
        EXPERT_BLOCK=triton.next_power_of_2(expert_ids.numel()),
        ROW_BLOCK=PREFILL_ROW_BLOCK,
        ALLOW_PADDING=allow_padding,
        SUBSET=False,
        IDENTITY=True,
        enable_auto_vectorize_v2=False,
    )
    return counts, flags, metadata
