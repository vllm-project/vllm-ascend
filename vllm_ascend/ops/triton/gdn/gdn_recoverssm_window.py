# SPDX-License-Identifier: Apache-2.0
"""Six-token GDN state projections for A3 (8 key heads, 32 value heads per rank).

Use only for the paged RecoverSSM verify path. The checkpoint is read-only.
For X = [K; Q] on one key head, the matrix products P = X S0^T and
G = X X^T let us advance S x without ever forming an intermediate S.

The two groups of six rows in X are padded to eight for a 16-row FP32 dot.
No subtraction of prefix logarithms or division by small decays is needed.
"""

import torch
from vllm.triton_utils import tl, triton

from vllm_ascend.device.hardware_profile import HardwareCapability, get_current_hardware_profile


def supports_window6(rows: int) -> bool:
    """Dispatch nonempty A3 batches. Verify and commit validate their own layouts."""
    return rows > 0 and get_current_hardware_profile().supports(HardwareCapability.GDN_RECOVERSSM_WINDOW6)


@triton.jit
def _gdn6_pack(
    Q,
    K,
    A,
    X,
    Y,
    D,
    Starts,
    Z,
    G,
    scale,
    ROWS: tl.constexpr,
    SQ: tl.constexpr,
    SK: tl.constexpr,
    SA: tl.constexpr,
    SB: tl.constexpr,
):
    # One grid for both Q/K normalization and the pointwise gate operations.
    i = tl.program_id(0)
    if i < ROWS * 8:
        b = i // 8
        h = i % 8
        first = tl.load(Starts + b)
        n = tl.load(Starts + b + 1) - first
        t = tl.arange(0, 8)
        k = tl.arange(0, 128)
        pos = first + t
        q = tl.load(Q + pos[:, None] * SQ + h * 128 + k[None, :], t[:, None] < n, other=0.0).to(tl.float32)
        key = tl.load(K + pos[:, None] * SK + h * 128 + k[None, :], t[:, None] < n, other=0.0).to(tl.float32)
        q = q * tl.rsqrt(tl.sum(q * q, axis=1) + 1e-6)[:, None]
        key = key * tl.rsqrt(tl.sum(key * key, axis=1) + 1e-6)[:, None]
        tile = Z + i * 2048 + t[:, None] * 128 + k[None, :]
        tl.store(tile, key)
        tl.store(tile + 1024, q * scale)
    else:
        j = i - ROWS * 8
        vv = tl.arange(0, 32)
        x = tl.load(X + j * SA + vv).to(tl.float32) + tl.load(D + vv).to(tl.float32)
        a = -tl.exp(tl.load(A + vv).to(tl.float32))
        beta = tl.sigmoid(tl.load(Y + j * SB + vv).to(tl.float32))
        sp = tl.where(x <= 20.0, tl.log(1.0 + tl.exp(x)), x)
        tl.store(G + j * 64 + vv, tl.exp(a * sp))
        tl.store(G + j * 64 + 32 + vv, beta)


@triton.jit
def _gdn6_project(
    X,
    S,
    Pages,
    Starts,
    P,
    G,
    ROWS: tl.constexpr,
    SS: tl.constexpr,
    SH: tl.constexpr,
    SI: tl.constexpr,
):
    # Four value heads share each Gram matrix. Respect the physical page stride.
    i = tl.program_id(0)
    t = tl.arange(0, 16)
    r = tl.arange(0, 128)
    if i < ROWS * 32:
        b = i // 32
        first = tl.load(Starts + b)
        last = tl.load(Starts + b + 1)
        page = tl.load(Pages + b * SI)
        if (first < last) & (page > 0):
            h = i % 32
            x = tl.load(X + (i // 4) * 2048 + t[:, None] * 128 + r[None, :])
            s = tl.load(S + page.to(tl.int64) * SS + h * SH + r[:, None] * 128 + r[None, :])
            p = tl.dot(x, tl.trans(s), input_precision="ieee")
            tl.store(P + i * 2048 + t[:, None] * 128 + r[None, :], p)
    else:
        j = i - ROWS * 32
        z = tl.load(X + j * 2048 + t[:, None] * 128 + r[None, :])
        u = tl.dot(z, tl.trans(z), input_precision="ieee")
        tl.store(G + j * 256 + t[:, None] * 16 + t[None, :], u)


@triton.jit
def _gdn6_solve(
    X,
    P,
    Gram,
    Gate,
    V,
    Starts,
    Pages,
    Out,
    Record,
    SV: tl.constexpr,
    SO: tl.constexpr,
    SI: tl.constexpr,
    SR: tl.constexpr,
    SH: tl.constexpr,
    ST: tl.constexpr,
):
    # The window recurrence retains only the preceding 128-vector corrections.
    i = tl.program_id(0)
    h = i % 32
    b = i // 32
    bos = tl.load(Starts + b)
    n = tl.load(Starts + b + 1) - bos
    v = tl.arange(0, 128)
    if n == 0:
        return
    page = tl.load(Pages + b * SI).to(tl.int64)
    if page <= 0:
        for tok in range(n):
            tl.store(Out + (bos + tok) * SO + h * 128 + v, 0.0)
        return
    g = Gate + bos * 64 + h
    p = P + i * 2048
    gram = Gram + (i // 4) * 256
    x = X + (i // 4) * 2048
    src = V + bos * SV + h * 128
    dst = Out + bos * SO + h * 128
    rec = Record + page * SR + h * SH
    # A full DFlash window needs no per-position length checks.
    if n == 6:
        ds = ()
        cs = ()
        for t in tl.static_range(6):
            decay = tl.load(g + t * 64)
            beta = tl.load(g + t * 64 + 32)
            value = tl.load(src + t * SV + v).to(tl.float32)
            # u = S0 k_t, y = S0 q_t. Advance both through tokens strictly before t.
            u = tl.load(p + t * 128 + v)
            y = tl.load(p + (t + 8) * 128 + v)
            key = tl.load(x + t * 128 + v)
            tl.store(rec + t * ST + 128 + v, key)
            tl.store(rec + t * ST + 256, decay)
            for j in tl.static_range(t):
                u = u * ds[j] + cs[j] * tl.load(gram + 16 * t + j)
                y = y * ds[j] + cs[j] * tl.load(gram + 16 * (8 + t) + j)
            c = (value - u * decay) * beta
            y = y * decay + c * tl.load(gram + 16 * (8 + t) + t)
            tl.store(dst + t * SO + v, y)
            tl.store(rec + t * ST + v, c)

            ds += (decay,)
            cs += (c,)
        return
    ds = ()
    cs = ()
    for t in tl.static_range(6):
        if t < n:
            decay = tl.load(g + t * 64)
            beta = tl.load(g + t * 64 + 32)
            value = tl.load(src + t * SV + v).to(tl.float32)
            # u = S0 k_t, y = S0 q_t. Advance both through tokens strictly before t.
            u = tl.load(p + t * 128 + v)
            y = tl.load(p + (t + 8) * 128 + v)
            for j in tl.static_range(t):
                u = u * ds[j] + cs[j] * tl.load(gram + 16 * t + j)
                y = y * ds[j] + cs[j] * tl.load(gram + 16 * (8 + t) + j)
            c = (value - u * decay) * beta
            y = y * decay + c * tl.load(gram + 16 * (8 + t) + t)
            tl.store(dst + t * SO + v, y)
            tl.store(rec + t * ST + v, c)
            tl.store(rec + t * ST + 128 + v, tl.load(x + t * 128 + v))
            tl.store(rec + t * ST + 256, decay)
        else:
            c = tl.full([128], 0.0, tl.float32)
            decay = tl.full((), 0.0, tl.float32)
        ds += (decay,)
        cs += (c,)


def verify_window6(A_log, a, b, dt_bias, q, k, v, checkpoint, replay, starts, pages, scale, out):
    """Called after the public verify wrapper has checked dimensions, strides and types."""
    rows = pages.numel()
    tokens = q.shape[1]
    # A single stream-ordered scratch allocation can be reused between layers in the graph.
    sizes = (rows * 8 * 2048, rows * 32 * 2048, rows * 8 * 256, tokens * 64)
    scratch = torch.empty(sum(sizes), device=q.device, dtype=torch.float32)
    packed, projections, gram, gates = scratch.split(sizes)
    _gdn6_pack[(rows * 8 + tokens,)](
        q,
        k,
        A_log,
        a,
        b,
        dt_bias,
        starts,
        packed,
        gates,
        scale,
        rows,
        q.stride(1),
        k.stride(1),
        a.stride(0),
        b.stride(0),
        num_warps=4,
        enable_fp_fusion=False,
    )
    _gdn6_project[(rows * 40,)](
        packed,
        checkpoint,
        pages,
        starts,
        projections,
        gram,
        rows,
        checkpoint.stride(0),
        checkpoint.stride(1),
        pages.stride(0),
        num_warps=4,
    )
    _gdn6_solve[(rows * 32,)](
        packed,
        projections,
        gram,
        gates,
        v,
        starts,
        pages,
        out,
        replay,
        v.stride(1),
        out.stride(1),
        pages.stride(0),
        replay.stride(0),
        replay.stride(1),
        replay.stride(2),
        num_warps=4,
        enable_fp_fusion=False,
    )
    return out
