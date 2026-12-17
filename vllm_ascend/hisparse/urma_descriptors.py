# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project
"""Compact device packets for three followers. Only form addresses; do not read KV."""

import torch
from vllm.triton_utils import tl, triton


@triton.jit
def _packet(
    out64,
    out32,
    pos,
    mask,
    s,
    d,
    host,
    hot,
    zero,
    HOST_ROWS: tl.constexpr,
    HOT_ROWS: tl.constexpr,
    WIDTH: tl.constexpr,
    PAGE: tl.constexpr,
    STRIDE: tl.constexpr,
    SLOTS: tl.constexpr,
):
    valid = (s >= 0) & (d >= 0) & (d < HOT_ROWS)
    # Keep zero-length holes in the packet; an out-of-range positive source means zero fill.
    safe_s = tl.where(valid & (s < HOST_ROWS), s, 0)
    safe_d = tl.where(valid, d, 0)
    src = tl.where(valid & (s < HOST_ROWS), host + safe_s.to(tl.int64) * WIDTH, zero)
    dst = hot + (safe_d // PAGE).to(tl.int64) * STRIDE + (safe_d % PAGE).to(tl.int64) * WIDTH
    tl.store(out64 + pos, src, mask=mask)
    tl.store(out64 + SLOTS + pos, dst, mask=mask)
    tl.store(out32 + 4 * SLOTS + pos, tl.where(valid, WIDTH, 0), mask=mask)


@triton.jit(do_not_specialize=["h0", "d0", "h1", "d1", "h2", "d2", "zero"])
def _build_three(
    source,
    destination,
    counts,
    out64,
    out32,
    h0,
    d0,
    h1,
    d1,
    h2,
    d2,
    zero,
    HR0: tl.constexpr,
    DR0: tl.constexpr,
    W0: tl.constexpr,
    P0: tl.constexpr,
    S0: tl.constexpr,
    HR1: tl.constexpr,
    DR1: tl.constexpr,
    W1: tl.constexpr,
    P1: tl.constexpr,
    S1: tl.constexpr,
    HR2: tl.constexpr,
    DR2: tl.constexpr,
    W2: tl.constexpr,
    P2: tl.constexpr,
    S2: tl.constexpr,
    ROWS: tl.constexpr,
    TOPK: tl.constexpr,
    STRIDE64: tl.constexpr,
    R: tl.constexpr,
    BLOCK: tl.constexpr,
    LANES: tl.constexpr,
    BINS: tl.constexpr,
    B: tl.constexpr,
):
    pid = tl.program_id(0)
    row = pid // LANES
    lane = pid % LANES
    slots: tl.constexpr = ROWS * TOPK
    # No global prefix workspace or cross-program barrier. Each program owns disjoint tuples.
    ids = tl.arange(0, R)
    raw = tl.load(counts + ids, mask=ids < ROWS, other=0)
    clamped = tl.minimum(tl.maximum(raw, 0), TOPK)
    start = tl.sum(tl.where(ids < row, clamped, 0), axis=0)
    count = tl.minimum(tl.maximum(tl.load(counts + row), 0), TOPK)
    if pid == 0:
        total = tl.sum(clamped, axis=0)
        b = tl.arange(0, B)
        used = tl.minimum(tl.maximum(total - b * 65536, 0), 65536)
        for layer in tl.static_range(3):
            tl.store(out32 + layer * (2 * STRIDE64) + 5 * slots + b, used, mask=b < BINS)
    for base in range(lane * BLOCK, count, LANES * BLOCK):
        col = base + tl.arange(0, BLOCK)
        mask = col < count
        idx = row * TOPK + col
        s = tl.load(source + idx, mask=mask, other=-1)
        d = tl.load(destination + idx, mask=mask, other=-1)
        pos = start + col
        _packet(out64, out32, pos, mask, s, d, h0, d0, zero, HR0, DR0, W0, P0, S0, slots)
        _packet(out64 + STRIDE64, out32 + 2 * STRIDE64, pos, mask, s, d, h1, d1, zero, HR1, DR1, W1, P1, S1, slots)
        _packet(out64 + 2 * STRIDE64, out32 + 4 * STRIDE64, pos, mask, s, d, h2, d2, zero, HR2, DR2, W2, P2, S2, slots)


def build(source, destination, counts, bank, bindings, layouts, *, block=128, lanes=None):
    """Caller already validates contiguous int32 plans, placement, registration and stream.

    Layout order matches _cache_layout caller: (host_rows, hot_rows, width, page, stride_bytes).
    Bank is the profiled uint8 storage. Column offsets use actual shape, never max capacity.
    """
    rows, topk = source.shape
    slots = rows * topk
    bins = (slots + 65535) // 65536
    if not (0 < rows <= 1024 and topk > 0 and slots < 2**31 and len(bindings) == len(layouts) == 3):
        raise ValueError("Invalid URMA plan")
    if (
        bank.dtype != torch.uint8
        or bank.ndim != 2
        or bank.shape[0] != 3
        or not bank.is_contiguous()
        or bank.shape[1] % 64
        or bank.shape[1] < 20 * slots + 4 * bins
    ):
        raise ValueError("Invalid URMA descriptor bank")
    if any(min(layout) <= 0 for layout in layouts):
        raise ValueError("Invalid URMA layout")
    if lanes is None:
        lanes = min(max(1, 32 // rows), (topk + block - 1) // block)
    if block not in (64, 128, 256, 512) or not 1 <= lanes <= 64:
        raise ValueError("Invalid launch geometry")
    addresses = tuple(value for _, h, d, _ in bindings for value in (h, d))
    zero = bindings[0][3]
    if not zero or any(not addr for addr in addresses) or any(b[3] != zero for b in bindings):
        raise ValueError("Invalid host/Hot bases or zero row")
    geometry = tuple(n for item in layouts for n in item)
    # These are views only. No tensor allocation, CPU prefix scan or item() during replay.
    _build_three[(rows * lanes,)](
        source,
        destination,
        counts,
        bank.view(torch.int64),
        bank.view(torch.int32),
        *addresses,
        zero,
        *geometry,
        rows,
        topk,
        bank.shape[1] // 8,
        max(8, triton.next_power_of_2(rows)),
        block,
        lanes,
        bins,
        max(8, triton.next_power_of_2(bins)),
    )
