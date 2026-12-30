# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project

"""MiniMax M3.1 Flash TP1 BF16 draft Q/K normalization, RoPE and paged KV writes."""

import torch
from vllm.triton_utils import tl, triton

from vllm_ascend.ops.triton.triton_utils import extract_slice, insert_slice


@triton.jit
def _gemma_neox(x, gamma, c, s, EPS: tl.constexpr, H: tl.constexpr):
    # Same boundary as npu_rms_norm -> BF16 -> Triton partial RoPE.
    f = x.to(tl.float32)
    # Compensated reciprocal square root. The two residuals preserve the
    # low bits of the FP32 reciprocal and of its square-root approximation.
    var = tl.sum(f * f, 1) * (1.0 / 128.0) + EPS
    r = 1.0 / var
    y = tl.sqrt(r)
    u = y * tl.fma((var * -0.5) * y, y, tl.full((H,), 1.5, tl.float32))
    s0 = tl.fma(-var, r, tl.full((H,), 1.0, tl.float32))
    s1 = tl.fma(-u, u, r)
    inv = u + tl.fma(var, s1, s0) * u * 0.5
    inv = tl.where(var == float("inf"), 0.0, inv)
    z = (f * inv[:, None] * gamma[None, :]).to(tl.bfloat16).to(tl.float32)
    a = extract_slice(z, (0, 0), (H, 32), (1, 1))
    b = extract_slice(z, (0, 32), (H, 32), (1, 1))
    z = insert_slice(z, a * c[None, :] - b * s[None, :], (0, 0), (H, 32), (1, 1))
    z = insert_slice(z, b * c[None, :] + a * s[None, :], (0, 32), (H, 32), (1, 1))
    return z.to(tl.bfloat16)


@triton.jit
def _draft_qkv(
    x,
    qg,
    kg,
    table,
    pos,
    slots,
    kc,
    vc,
    out,
    rows,
    maxpos,
    maxslot,
    xs,
    ps,
    ss,
    kb,
    kt,
    vb,
    vt,
    PAGE: tl.constexpr,
    EPS: tl.constexpr,
    WITH_Q: tl.constexpr,
    TILE: tl.constexpr,
):
    pid = tl.program_id(0)
    row = pid % rows
    group = pid // rows
    r = row.to(tl.int64)
    p = tl.load(pos + r * ps).to(tl.int64)
    ok = (p >= 0) & (p < maxpos)
    p = tl.where(ok, p, 0)
    cs = table + p * 64 + tl.arange(0, 32)
    c = tl.load(cs).to(tl.float32)
    s = tl.load(cs + 32).to(tl.float32)
    src = x + r * xs
    d = tl.arange(0, 128)
    if group == 0:
        slot = tl.load(slots + r * ss).to(tl.int64)
        if (slot >= 0) & (slot < maxslot) & ok:
            page, tok = slot // PAGE, slot % PAGE
            j = tl.arange(0, 4)[:, None] * 128 + d[None, :]
            k = tl.load(src + 8192 + j)
            v = tl.load(src + 8704 + j)
            gamma = tl.load(kg + d).to(tl.float32)
            y = _gemma_neox(k, gamma, c, s, EPS, 4)
            tl.store(kc + page * kb + tok * kt + j, y)
            tl.store(vc + page * vb + tok * vt + j, v)
    else:
        if WITH_Q:
            j = ((group - 1) * TILE + tl.arange(0, TILE))[:, None] * 128 + d[None, :]
            q = tl.load(src + j)
            gamma = tl.load(qg + d).to(tl.float32)
            y = _gemma_neox(q, gamma, c, s, EPS, TILE)
            tl.store(out + r * 8192 + j, y)


def supports_dspark_qkv(x, kw, table, pos, slots, kc, vc, qw=None):
    if x.ndim != 2 or x.shape[1] != 9216 or x.stride(1) != 1 or x.stride(0) < 9216:
        return False
    n = x.size(0)
    if x.device.type != "npu" or not n or slots is None or kc is None or vc is None:
        return False
    if any(
        not isinstance(t, torch.Tensor) or t.dtype != torch.bfloat16 or t.device != x.device for t in (x, kw, kc, vc)
    ):
        return False
    if kc.shape != vc.shape or kc.ndim != 4 or kc.shape[2:] != (4, 128):
        return False
    if not kc.size(1) or not kc.size(0) or kc.data_ptr() == vc.data_ptr():
        return False
    for t in (kc, vc):
        if t.stride()[2:] != (128, 1) or t.stride(1) < 512 or t.stride(0) < t.size(1) * t.stride(1):
            return False
    if (
        not isinstance(table, torch.Tensor)
        or table.device != x.device
        or table.ndim != 2
        or table.size(1) != 64
        or not table.is_contiguous()
    ):
        return False
    if not table.size(0) or table.dtype not in (torch.bfloat16, torch.float32):
        return False
    if any(
        not isinstance(t, torch.Tensor)
        or t.device != x.device
        or t.dtype not in (torch.int32, torch.int64)
        or t.ndim != 1
        or t.size(0) < n
        or t.stride(0) <= 0
        for t in (pos, slots)
    ):
        return False
    return all(
        w is None or (w.device == x.device and w.dtype == x.dtype and w.shape == (128,) and w.is_contiguous())
        for w in (kw, qw)
    )


def dspark_qkv(x, kg, table, pos, slots, kc, vc, qg=None, *, eps=1e-6, tile=32):
    """Pass gamma already computed as 1+weight. Caller checks supports_dspark_qkv() and valid slots."""
    n = x.size(0)
    q = None
    if qg is not None:
        if tile not in (4, 8, 16, 32):
            raise ValueError("invalid Q tile")
        q = torch.empty((n, 8192), device=x.device, dtype=x.dtype)
    _draft_qkv[(n * (1 + 64 // tile) if q is not None else n,)](
        x,
        qg if q is not None else kg,
        kg,
        table,
        pos,
        slots,
        kc,
        vc,
        q if q is not None else kc,
        n,
        table.size(0),
        kc.size(0) * kc.size(1),
        x.stride(0),
        pos.stride(0),
        slots.stride(0),
        kc.stride(0),
        kc.stride(1),
        vc.stride(0),
        vc.stride(1),
        kc.size(1),
        eps,
        q is not None,
        tile,
    )
    return q
