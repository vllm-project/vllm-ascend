# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Experimental C8 split. Only for the dense compact output of the overlap resolver."""

from vllm.triton_utils import tl, triton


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


def build_residual(original, mapped, owner, residual, dr, stride, page):
    rows, topk = mapped.shape
    if not (topk == 2048 and 0 < dr <= owner.numel() and stride >= page > 0):
        raise ValueError("Unsupported C8 layout")
    _residual_kernel[(rows * 2,)](original, mapped, owner, residual, dr, stride, page)
    return residual[:rows]
