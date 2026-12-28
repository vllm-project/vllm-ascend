# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Paged GDN decode. Each FP32 head holds a cursor and L (key, residual, log decay) records."""

import torch
from vllm.triton_utils import tl, triton


@triton.jit
def _project(
    Q,
    K,
    V,
    G,
    Beta,
    State,
    History,
    Slots,
    Out,
    VS: tl.constexpr,
    SS: tl.constexpr,
    HS: tl.constexpr,
    H: tl.constexpr,
    GROUP: tl.constexpr,
    L: tl.constexpr,
    BV: tl.constexpr,
):
    pid = tl.program_id(0)
    head = pid // (128 // BV)
    slot = tl.load(Slots + head // H).to(tl.int64)
    rows = pid % (128 // BV) * BV + tl.arange(0, BV)
    cols = tl.arange(0, 128)
    if slot > 0:
        base = History + slot * HS + head % H * (40 + L * 256)
        count = tl.load(base).to(tl.int32) & (L - 1)
        q = tl.load(Q + head // GROUP * 128 + cols).to(tl.float32)
        k = tl.load(K + head // GROUP * 128 + cols).to(tl.float32)
        v = tl.load(V + head // H * VS + head % H * 128 + rows).to(tl.float32)
        addr = State + slot * SS + head % H * 16384 + rows[:, None] * 128 + cols[None, :]
        state = tl.load(addr).to(tl.float32)
        log_weight = tl.load(G + head).to(tl.float32)
        # Compute all projections together. The strict upper triangle selects
        # only gates *after* a record, avoiding inverse decays and overflow.
        times = tl.arange(0, L)
        valid = times < count
        logs = tl.load(base + 8 + times, mask=valid, other=0.0)
        after = tl.sum(tl.where(times[None, :] > times[:, None], logs[None, :], 0.0), 1)
        weights = tl.exp(log_weight + after)
        weight = tl.exp(log_weight + tl.sum(logs, 0))
        records = base + 40 + times * 256
        keys = tl.load(records[:, None] + cols[None, :], mask=valid[:, None], other=0.0)
        deltas = tl.load(records[:, None] + 128 + rows[None, :], mask=valid[:, None], other=0.0)
        scaled = deltas * weights[:, None]
        pred = weight * tl.sum(state * k[None, :], 1) + tl.sum(scaled * tl.sum(keys * k[None, :], 1)[:, None], 0)
        out = weight * tl.sum(state * q[None, :], 1) + tl.sum(scaled * tl.sum(keys * q[None, :], 1)[:, None], 0)
        residual = (v - pred) * tl.load(Beta + head).to(tl.float32)
        out += residual * tl.sum(k * q, 0)
        tl.store(Out + head * 128 + rows, out * 0.08838834764831845)
        if count == L - 1:
            updated = state * weight + residual[:, None] * k[None, :]
            decay = tl.load(G + head).to(tl.float32)
            for j in range(0, L - 1):
                prev = base + 40 + (L - 2 - j) * 256
                pk = tl.load(prev + cols)
                pd = tl.load(prev + 128 + rows) * tl.exp(decay)
                updated += pd[:, None] * pk[None, :]
                decay += tl.load(base + 8 + L - 2 - j)
            tl.store(addr, updated)
        else:
            tl.store(base + 40 + count * 256 + 128 + rows, residual)
    else:
        tl.store(Out + head * 128 + rows, tl.full((BV,), 0.0, tl.float32))


@triton.jit
def _advance(K, G, History, Slots, HS: tl.constexpr, H: tl.constexpr, GROUP: tl.constexpr, L: tl.constexpr):
    head = tl.program_id(0)
    slot = tl.load(Slots + head // H).to(tl.int64)
    if slot > 0:
        base = History + slot * HS + head % H * (40 + L * 256)
        count = tl.load(base).to(tl.int32) & (L - 1)
        if count < L - 1:
            cols = tl.arange(0, 128)
            record = base + 40 + count * 256
            tl.store(record + cols, tl.load(K + head // GROUP * 128 + cols).to(tl.float32))
            tl.store(base + 8 + count, tl.load(G + head).to(tl.float32))
        tl.store(base, (count + 1) % L)


def replay_decode(q, k, v, state, *, g, beta, ssm_state_indices, history, **kwargs):
    """Consume normalized Q/K, natural-log gates and sigmoid beta. Slot zero is padding.

    State [pages,H,128,128] and history [pages,H,40+256*L] may have padded page strides.
    Update history in place, writing state only on flush. Publish cursors after all row tiles finish.
    """
    q, k, g, beta = prepare_replay(q, k, g, beta, kwargs)
    tokens, heads, _ = v.shape
    length = (history.shape[-1] - 40) // 256
    group = heads // k.shape[1]
    slots = ssm_state_indices.contiguous()
    k, g = k.contiguous(), g.contiguous()
    out = torch.empty_like(v, memory_format=torch.contiguous_format)
    if v.stride()[1:] != (128, 1):
        v = v.contiguous()
    tile = 32
    _project[(tokens * heads * (128 // tile),)](
        q.contiguous(),
        k,
        v,
        g,
        beta.contiguous(),
        state,
        history,
        slots,
        out,
        v.stride(0),
        state.stride(0),
        history.stride(0),
        heads,
        group,
        length,
        tile,
    )
    _advance[(tokens * heads,)](k, g, history, slots, history.stride(0), heads, group, length)
    return out


@triton.jit
def _reset(History, Slots, HS: tl.constexpr, HEAD_STRIDE: tl.constexpr, H: tl.constexpr):
    head = tl.program_id(0)
    slot = tl.load(Slots + head // H).to(tl.int64)
    if slot > 0:
        tl.store(History + slot * HS + head % H * HEAD_STRIDE, 0.0)


def reset_replay(history, indices):
    """Invalidate only prefilled rows, preserving active decode records and padding."""
    heads = history.shape[1]
    _reset[(indices.numel() * heads,)](history, indices.contiguous(), history.stride(0), history.stride(1), heads)


@triton.jit
def _prepare(
    Q,
    K,
    A,
    B,
    Log,
    Bias,
    Qn,
    Kn,
    G,
    Beta,
    QS: tl.constexpr,
    KS: tl.constexpr,
    AS: tl.constexpr,
    BS: tl.constexpr,
    H: tl.constexpr,
    GROUP: tl.constexpr,
):
    row = tl.program_id(0)
    h = tl.arange(0, H)
    pid = row * H + h
    cols = tl.arange(0, 128)
    offsets = tl.arange(0, H // GROUP)[:, None] * 128 + cols[None, :]
    dst = row * (H // GROUP) * 128 + offsets
    q = tl.load(Q + row * QS + offsets).to(tl.float32)
    k = tl.load(K + row * KS + offsets).to(tl.float32)
    tl.store(Qn + dst, q * tl.rsqrt(tl.sum(q * q, 1) + 1e-6)[:, None])
    tl.store(Kn + dst, k * tl.rsqrt(tl.sum(k * k, 1) + 1e-6)[:, None])
    a = tl.load(A + row * AS + h).to(tl.float32) + tl.load(Bias + h).to(tl.float32)
    b = tl.load(B + row * BS + h).to(tl.float32)
    softplus = tl.where(a > 20.0, a, tl.log(1.0 + tl.exp(a)))
    tl.store(G + pid, -tl.exp(tl.load(Log + h).to(tl.float32)) * softplus)
    tl.store(Beta + pid, tl.sigmoid(b))


def prepare_replay(q, k, g, beta, opts):
    """Match fused recurrence precision without rounding normalized Q/K or sigmoid to BF16."""
    if not opts.get("use_gate_in_kernel", False):
        return q, k, g, beta
    heads = beta.shape[-1]
    qn, kn, decay, rate = [torch.empty(t.shape, device=t.device, dtype=torch.float32) for t in (q, k, g, beta)]
    _prepare[(q.shape[0],)](
        q,
        k,
        g,
        beta,
        opts["A_log"],
        opts["dt_bias"],
        qn,
        kn,
        decay,
        rate,
        q.stride(0),
        k.stride(0),
        g.stride(0),
        beta.stride(0),
        heads,
        heads // k.shape[1],
    )
    return qn, kn, decay, rate
