# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Safe counts and validity for complete EP-local W2A8 expert banks."""

import torch
from vllm.triton_utils import tl, triton

# Keep the split-word width constant during Triton compilation.
INT64_SUM_BITS = tl.constexpr(32)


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


@triton.jit(do_not_specialize=["ROWS"])
def _prefill_metadata_kernel(
    group_ptr,
    counts_ptr,
    restore_metadata_ptr,
    flags_ptr,
    ROWS,
    LOGICAL: tl.constexpr,
    GROUP_TYPE: tl.constexpr,
    LOGICAL_BLOCK: tl.constexpr,
    ALLOW_PADDING: tl.constexpr,
    CHECK_OVERFLOW: tl.constexpr,
):
    logical = tl.arange(0, LOGICAL_BLOCK)
    logical_active = logical < LOGICAL
    raw = tl.load(group_ptr + logical, mask=logical_active, other=0).to(tl.int64)
    bounded = tl.minimum(tl.maximum(raw, 0), ROWS)
    value_valid = (raw >= 0) & (raw <= ROWS)
    if GROUP_TYPE == 0:
        previous = tl.load(group_ptr + logical - 1, mask=logical_active & (logical > 0), other=0).to(tl.int64)
        # Bound before subtraction, so corrupted INT64_MIN/MAX never overflow.
        logical_counts = bounded - tl.minimum(tl.maximum(previous, 0), ROWS)
    else:
        logical_counts = bounded
    value_valid = value_valid & (logical_counts >= 0)
    logical_counts = tl.where(logical_active, tl.maximum(logical_counts, 0), 0).to(tl.int64)
    valid = tl.min(tl.where(logical_active, value_valid, True).to(tl.int32), axis=0) == 1
    if CHECK_OVERFLOW:
        total, total_valid = _sum_int64_counts(logical_counts)
    else:
        # Values are bounded by ROWS; the launcher proves ROWS * LOGICAL
        # fits int64, so split-word overflow diagnostics are unnecessary.
        total = tl.sum(logical_counts, axis=0)
        total_valid = True
    valid = valid & total_valid & ((total <= ROWS) if ALLOW_PADDING else (total == ROWS))
    safe_counts = tl.where(valid, logical_counts, 0)
    tl.store(counts_ptr + logical, safe_counts, mask=logical_active)
    live_rows = tl.where(valid, total, 0)
    # The capacity-aware native entry only computes these logical counts.
    # Invalid metadata schedules zero expert rows.
    tl.store(restore_metadata_ptr, live_rows)
    tl.store(restore_metadata_ptr + 1, valid.to(tl.int64))
    tl.store(flags_ptr, valid.to(tl.int32))


def prepare_identity_metadata(hidden, group_list, group_type, *, allow_padding=False):
    counts = torch.empty_like(group_list, dtype=torch.int64)
    metadata = torch.empty((2,), device=hidden.device, dtype=torch.int64)
    flags = torch.empty((1,), device=hidden.device, dtype=torch.int32)
    _prefill_metadata_kernel[(1,)](
        group_list,
        counts,
        metadata,
        flags,
        ROWS=hidden.shape[0],
        LOGICAL=group_list.numel(),
        GROUP_TYPE=group_type,
        LOGICAL_BLOCK=triton.next_power_of_2(group_list.numel()),
        ALLOW_PADDING=allow_padding,
        CHECK_OVERFLOW=hidden.shape[0] > ((1 << 63) - 1) // group_list.numel(),
        enable_auto_vectorize_v2=False,
    )
    return counts, flags, metadata


@triton.jit
def _prepare_quantized_identity_kernel(
    data_ptr,
    scales_ptr,
    group_ptr,
    counts_ptr,
    metadata_ptr,
    route_flags_ptr,
    output_ptr,
    output_scales_ptr,
    input_valid_ptr,
    ROWS: tl.constexpr,
    K: tl.constexpr,
    LOGICAL: tl.constexpr,
    GROUP_TYPE: tl.constexpr,
    LOGICAL_BLOCK: tl.constexpr,
    ALLOW_PADDING: tl.constexpr,
    BLOCK_K: tl.constexpr,
    IN_PLACE: tl.constexpr = False,
):
    # One program owns counts, preparation and the scalar input status. No
    # inter-program barrier, atomic initialization or host count read is needed.
    tl.static_assert(ROWS > 0 and LOGICAL > 0 and LOGICAL_BLOCK >= LOGICAL, "Invalid fused counts dimensions")
    tl.static_assert(ROWS * LOGICAL_BLOCK < (1 << 31), "Fused counts require a bounded int32 sum")
    logical = tl.arange(0, LOGICAL_BLOCK)
    active = logical < LOGICAL
    raw = tl.load(group_ptr + logical, mask=active, other=0).to(tl.int64)
    bounded = tl.minimum(tl.maximum(raw, 0), ROWS)
    value_valid = (raw >= 0) & (raw <= ROWS)
    if GROUP_TYPE == 0:
        previous = tl.load(group_ptr + logical - 1, mask=active & (logical > 0), other=0).to(tl.int64)
        counts = bounded - tl.minimum(tl.maximum(previous, 0), ROWS)
    else:
        counts = bounded
    value_valid = value_valid & (counts >= 0)
    counts = tl.where(active, tl.maximum(counts, 0), 0).to(tl.int64)
    route_valid = tl.min(tl.where(active, value_valid, True).to(tl.int32), axis=0) == 1
    # Raw int64 values were checked before narrowing; each sanitized count is
    # in [0, ROWS]. The static bound makes a single int32 sum exact, even for
    # corrupt inputs, instead of two split-word int64 reductions per decode.
    total = tl.sum(counts.to(tl.int32), axis=0).to(tl.int64)
    route_valid = route_valid & ((total <= ROWS) if ALLOW_PADDING else (total == ROWS))
    tl.store(counts_ptr + logical, tl.where(route_valid, counts, 0), mask=active)
    live = tl.where(route_valid, total, 0)
    tl.store(metadata_ptr, live)
    tl.store(metadata_ptr + 1, route_valid.to(tl.int64))
    if not IN_PLACE:
        tl.store(route_flags_ptr, route_valid.to(tl.int32))
    valid = route_valid.to(tl.int32)
    columns = tl.arange(0, BLOCK_K)
    groups = tl.arange(0, BLOCK_K // 32)
    for row in range(0, live):
        # One bounded full-row vector: model K=4096 writes all 128 E8M0
        # bytes contiguously, with no indirect row gather, row-tail mask or
        # repeated column loop. Never allocate capacity*K values in registers.
        if K == BLOCK_K:
            values = tl.load(data_ptr + row * K + columns)
            scales = tl.load(scales_ptr + row * (K // 32) + groups)
        else:
            values = tl.load(data_ptr + row * K + columns, mask=columns < K, other=0)
            scales = tl.load(scales_ptr + row * (K // 32) + groups, mask=groups < K // 32, other=127)
        finite = (values & 127) != 127
        scale_finite = scales != 255
        row_data_valid = tl.min(finite.to(tl.int32), axis=0)
        row_scale_valid = tl.min(scale_finite.to(tl.int32), axis=0)
        if (not IN_PLACE) or (row_data_valid == 0):
            safe_values = tl.where(finite, values, 0)
            if K == BLOCK_K:
                tl.store(output_ptr + row * K + columns, safe_values)
            else:
                tl.store(output_ptr + row * K + columns, safe_values, mask=columns < K)
        if (not IN_PLACE) or (row_scale_valid == 0):
            safe_scales = tl.where(scale_finite, scales, 127)
            if K == BLOCK_K:
                tl.store(output_scales_ptr + row * (K // 32) + groups, safe_scales)
            else:
                tl.store(output_scales_ptr + row * (K // 32) + groups, safe_scales, mask=groups < K // 32)
        if not IN_PLACE:
            valid = valid & row_data_valid & row_scale_valid
    # Padding is intentionally unspecified: the capacity-aware native entry
    # consumes only safe counts; finish always initializes the output suffix.
    if not IN_PLACE:
        tl.store(input_valid_ptr, valid)


def prepare_quantized_identity(hidden, scales, group_list, group_type, *, allow_padding, in_place=False):
    rows, width = hidden.shape
    hidden_bytes = hidden.view(torch.uint8)
    scale_bytes = scales.view(torch.uint8)
    if in_place:
        data_out = hidden_bytes
        scales_out = scale_bytes.reshape(rows, width // 32)
    else:
        data_out = torch.empty((rows, width), device=hidden.device, dtype=torch.uint8)
        scales_out = torch.empty((rows, width // 32), device=hidden.device, dtype=torch.uint8)
    counts = torch.empty_like(group_list, dtype=torch.int64)
    metadata = torch.empty((2,), device=hidden.device, dtype=torch.int64)
    route_flags = None if in_place else torch.empty((1,), device=hidden.device, dtype=torch.int32)
    input_valid = None if in_place else torch.empty((1,), device=hidden.device, dtype=torch.int32)
    _prepare_quantized_identity_kernel[(1,)](
        hidden_bytes,
        scale_bytes,
        group_list,
        counts,
        metadata,
        route_flags,
        data_out,
        scales_out,
        input_valid,
        ROWS=rows,
        K=width,
        LOGICAL=group_list.numel(),
        GROUP_TYPE=group_type,
        LOGICAL_BLOCK=triton.next_power_of_2(group_list.numel()),
        ALLOW_PADDING=allow_padding,
        BLOCK_K=triton.next_power_of_2(width),
        IN_PLACE=in_place,
        enable_auto_vectorize_v2=False,
    )
    return data_out, scales_out, input_valid, counts, route_flags, metadata
