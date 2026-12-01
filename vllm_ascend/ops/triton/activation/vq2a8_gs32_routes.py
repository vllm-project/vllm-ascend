# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Safe counts and validity for complete EP-local GS32 expert banks."""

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
    launch_counts_ptr,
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
    # Padding is a suffix of the complete, ordered expert bank. Assigning it
    # to the last expert leaves every live row in its original expert segment.
    # On invalid routes all data is sanitized and the last expert consumes
    # the full capacity, satisfying the native contract without a host check.
    padding_rows = ROWS - live_rows
    launch_counts = safe_counts + tl.where(logical == LOGICAL - 1, padding_rows, 0)
    tl.store(launch_counts_ptr + logical, launch_counts, mask=logical_active)
    tl.store(restore_metadata_ptr, live_rows)
    tl.store(restore_metadata_ptr + 1, valid.to(tl.int64))
    tl.store(flags_ptr, valid.to(tl.int32))


def prepare_identity_metadata(hidden, group_list, group_type, *, allow_padding=False, enable_quantization_checks):
    counts = torch.empty_like(group_list, dtype=torch.int64)
    launch_counts = torch.empty_like(group_list, dtype=torch.int64)
    metadata = torch.empty((2,), device=hidden.device, dtype=torch.int64)
    flags = torch.empty((1,), device=hidden.device, dtype=torch.int32)
    _prefill_metadata_kernel[(1,)](
        group_list,
        counts,
        launch_counts,
        metadata,
        flags,
        ROWS=hidden.shape[0],
        LOGICAL=group_list.numel(),
        GROUP_TYPE=group_type,
        LOGICAL_BLOCK=triton.next_power_of_2(group_list.numel()),
        ALLOW_PADDING=allow_padding,
        CHECK_OVERFLOW=enable_quantization_checks or hidden.shape[0] > ((1 << 63) - 1) // group_list.numel(),
        enable_auto_vectorize_v2=False,
    )
    return counts, launch_counts, flags, metadata
