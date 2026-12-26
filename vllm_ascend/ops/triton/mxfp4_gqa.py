# SPDX-License-Identifier: Apache-2.0
"""Ascend 950 PA_NZ writes for GQA with two KV heads of width 256."""

from vllm.triton_utils import tl, triton


@triton.jit
def _encode(x):
    a = tl.abs(x)
    return (
        (x < 0).to(tl.int32) * 8
        + (a >= 0.25).to(tl.int32)
        + (a >= 0.75).to(tl.int32)
        + (a >= 1.25).to(tl.int32)
        + (a >= 1.75).to(tl.int32)
        + (a >= 2.5).to(tl.int32)
        + (a >= 3.5).to(tl.int32)
        + (a >= 5.0).to(tl.int32)
    )


@triton.jit
def _half(X, S, idx, so, old, fresh, valid, used):
    b = tl.where(used, tl.load(S + so).to(tl.int32), 127)
    scale = (tl.maximum(b, 1) << 23).to(tl.float32, bitcast=True)
    m = old % 8
    v = tl.where(m < 4, m.to(tl.float32) * 0.5, tl.where(m < 6, (m - 2).to(tl.float32), ((m - 4) * 2).to(tl.float32)))
    y = tl.where(old >= 8, -v, v) * scale[None, :]
    x = tl.load(X + idx).to(tl.float32)
    z = tl.where(valid, tl.where(fresh, x, y), 0.0)
    peak = tl.max(tl.abs(z), axis=0)
    e = tl.maximum((peak.to(tl.int32, bitcast=True) >> 23) - 2, 1)
    e = tl.where(used, tl.maximum(e, b), e)
    tl.store(S + so, e.to(tl.uint8))
    return _encode(z / (e << 23).to(tl.float32, bitcast=True)[None, :])


@triton.jit(do_not_specialize=["n"])
def _write(X, Slots, V, S, n, B: tl.constexpr, P: tl.constexpr, SP: tl.constexpr, NMAX: tl.constexpr):
    pid = tl.program_id(0)
    t = pid // 8
    h = pid % 8
    last = tl.load(Slots + t).to(tl.int32)
    nxt = tl.where(t + 1 < n, tl.load(Slots + tl.minimum(t + 1, n - 1)).to(tl.int32), -1)
    if (last >= 0) & (last < NMAX) & ((last % 32 == 31) | (nxt != last + 1)):
        r = tl.arange(0, 32)
        c = tl.arange(0, 32)
        base = last - last % 32
        ii = t - last % 32 + r
        safe = tl.maximum(0, tl.minimum(ii, t))
        a = tl.load(Slots + safe).to(tl.int32)
        use = (ii >= 0) & (ii <= t) & (a == base + r)
        prior = tl.sum(((r <= last % 32) & (~use)).to(tl.int32), axis=0) > 0
        page = (base // B).to(tl.int64) * P
        vo = page + (h * B + base % B + r[:, None]) * 32 + c[None, :]
        so = (
            (base // B).to(tl.int64) * SP
            + (h * 4 + c // 8) * (B // 64) * 32
            + (base % B // 64) * 32
            + c % 8 * 4
            + (base // 32) % 2
        )
        old = tl.load(V + vo).to(tl.int32)
        ix = safe[:, None] * 512 + h * 64 + c[None, :] * 2
        lo = _half(X, S, ix, so, old % 16, use[:, None], r[:, None] <= last % 32, prior)
        hi = _half(X, S, ix + 1, so + 2, old // 16, use[:, None], r[:, None] <= last % 32, prior)
        tl.store(V + vo, (lo + hi * 16).to(tl.uint8), mask=r[:, None] <= last % 32)


def write_dynamic_v(x, slots, v, s):
    """Update each touched 32-token group once, including its cached prefix."""
    n = x.shape[0]
    if x.shape[1:] != (2, 256) or v.shape[3] != 128:
        raise ValueError("C4 dynamic V expects two 256-wide heads and 128-token pages.")
    if n:
        _write[(n * 8,)](
            x.contiguous(),
            slots[:n].contiguous(),
            v,
            s,
            n,
            v.shape[3],
            v.stride(0),
            s.stride(0),
            v.shape[0] * v.shape[3],
        )


@triton.jit(do_not_specialize=["n"])
def _put(X, Y, S, K, V, n, P: tl.constexpr, NUM: tl.constexpr):
    pid = tl.program_id(0)
    t = pid // 2
    h = pid % 2
    slot = tl.load(S + t).to(tl.int32)
    if (slot >= 0) & (slot < NUM):
        d = tl.arange(0, 256)
        src = pid * 256 + d
        dst = (slot // 128).to(tl.int64) * P + (h * 128 + slot % 128) * 256 + d
        tl.store(K + dst, tl.load(X + src))
        tl.store(V + dst, tl.load(Y + src))


def write_high(k, v, slots, caches):
    """Write the BF16 shadow through the same slot mapping as the FP4 packet."""
    a, b = caches[4:]
    n = k.shape[0]
    if n:
        _put[(n * 2,)](k.contiguous(), v.contiguous(), slots[:n].contiguous(), a, b, n, a.stride(0), len(a) * 128)
