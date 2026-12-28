# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Experimental C8 split. Only for the dense compact output of the overlap resolver."""

from vllm.triton_utils import tl, triton


@triton.jit(do_not_specialize=["hr", "dr", "limit"])
def _partition_kernel(
    src,
    dst,
    counts,
    capped,
    owner,
    hr,
    dr,
    limit,
    ROWS: tl.constexpr,
    R: tl.constexpr,
    LANES: tl.constexpr,
    BLOCK: tl.constexpr,
):
    pid = tl.program_id(0)
    row = pid // LANES
    lane = pid % LANES
    ids = tl.arange(0, R)
    counts_v = tl.load(counts + ids, mask=ids < ROWS, other=0)
    counts_v = tl.maximum(0, tl.minimum(counts_v, 2048))
    start = tl.sum(tl.where(ids < row, counts_v, 0), 0)
    count = tl.maximum(0, tl.minimum(tl.load(counts + row), 2048))
    take = tl.minimum(count, tl.maximum(0, limit - start))
    if lane == 0:
        tl.store(capped + row, take)
    # Each destination has one writer. Mark both sides on every replay,
    # including the C8 tail that is absent from the capped packet.
    for base in range(lane * BLOCK, count, LANES * BLOCK):
        j = base + tl.arange(0, BLOCK)
        off = row * 2048 + j
        d = tl.load(dst + off, mask=j < count, other=-1)
        h = tl.load(src + off, mask=j < count, other=-1)
        valid = (j < count) & (d >= 0) & (d < dr)
        safe_d = tl.where(valid, d, 0)
        tag = tl.where((j < take) & (h >= 0) & (h < hr), h, -1)
        tl.store(owner + safe_d, tag, mask=valid)


@triton.jit(do_not_specialize=["dr"])
def _residual_kernel(
    original,
    mapped,
    owner,
    residual,
    dr,
    STRIDE: tl.constexpr,
    PAGE: tl.constexpr,
):
    # Each program owns exactly one bitmap word and its 1024 positions.
    pid = tl.program_id(0)
    row = pid // 2
    word = pid % 2
    col = word * 1024 + tl.arange(0, 1024)
    base = row * 2056
    ref = tl.load(original + base + col)
    key = tl.load(mapped + row * 2048 + col)
    positive = tl.maximum(0, key)
    offset = positive % STRIDE
    raw = (positive // STRIDE) * PAGE + offset
    miss = (ref != -1) & (key >= 0)
    valid = miss & (offset < PAGE) & (raw < dr)
    tag = tl.load(owner + tl.where(valid, raw, 0), mask=valid, other=-1)
    host = tl.where(ref >= 0, ref, -2 - ref)
    # Both the original writer and all duplicate readers switch to Hot
    # together. A C8-owned row keeps its original signed references.
    tail = tl.where(miss & ((tag != host) | (tag < 0)), ref, -1)
    tl.store(residual + base + col, tail)
    flags = tl.reshape((tail != -1).to(tl.int32), (32, 32))
    groups = tl.max(flags, axis=1)
    bits = tl.sum(groups.to(tl.uint32) << tl.arange(0, 32).to(tl.uint32), axis=0)
    tl.store(residual + base + 2048 + word, bits.to(tl.int32))
    if word == 0:
        extra = tl.arange(0, 8)
        tl.store(residual + base + 2048 + extra, 0, mask=extra >= 2)


def partition(source, destination, counts, capped, owner, hr, dr, limit):
    """Return the contiguous per-row counts for the unchanged packet builder."""
    rows, topk = source.shape
    if not (0 < rows <= 1024 and topk == 2048 and 0 < dr <= owner.numel() and 0 <= limit < 2**31):
        raise ValueError("Unsupported hybrid partition")
    from vllm_ascend.ops.triton.hisparse import _default_urma_descriptor_lanes

    lanes = _default_urma_descriptor_lanes(rows, topk, 128)
    _partition_kernel[(rows * lanes,)](
        source,
        destination,
        counts,
        capped,
        owner,
        hr,
        dr,
        limit,
        rows,
        max(8, triton.next_power_of_2(rows)),
        lanes,
        128,
    )
    return capped[:rows]


def build_residual(original, mapped, owner, residual, dr, stride, page):
    rows, topk = mapped.shape
    if not (topk == 2048 and 0 < dr <= owner.numel() and stride >= page > 0):
        raise ValueError("Unsupported C8 layout")
    _residual_kernel[(rows * 2,)](original, mapped, owner, residual, dr, stride, page)
    return residual[:rows]
