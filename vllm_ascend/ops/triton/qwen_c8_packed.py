# SPDX-License-Identifier: Apache-2.0
"""Packed QKV to QFA TND and paged PA_NZ, retaining BF16 rounding boundaries."""

import torch
from vllm.triton_utils import tl, triton

from vllm_ascend.ops.triton.linearnorm.tiled_mrope import _rotate_part
from vllm_ascend.ops.triton.qwen_c8 import _mx_groups
from vllm_ascend.ops.triton.triton_utils import extract_slice, get_vectorcore_num


@triton.jit(do_not_specialize=["n", "pages"])
def _qfa_prepare_packed_kernel(
    X,
    QW,
    KW,
    Table,
    Inv,
    Slots,
    Runs,
    Q,
    QS,
    G,
    KC,
    VC,
    KS,
    n,
    pages,
    PITCH: tl.constexpr,
    EPS: tl.constexpr,
    HQ: tl.constexpr,
    HK: tl.constexpr,
    D: tl.constexpr,
    R: tl.constexpr,
    B: tl.constexpr,
    T: tl.constexpr,
):
    width: tl.constexpr = (HQ + HK) * 2 * D
    qw = tl.load(QW + tl.arange(0, D))
    kw = tl.load(KW + tl.arange(0, D))
    qw = (qw.to(tl.float32) + 1.0).to(qw.dtype)
    kw = (kw.to(tl.float32) + 1.0).to(kw.dtype)
    for i in range(tl.program_id(0), tl.cdiv(n, B), tl.num_programs(0)):
        t = i * B + tl.arange(0, B)
        table = tl.load(Table + t[:, None] * R + tl.arange(0, R)[None, :], t[:, None] < n, other=0).to(tl.float32)
        c = extract_slice(table, offsets=(0, 0), sizes=(B, R // 2), strides=(1, 1))
        s = extract_slice(table, offsets=(0, R // 2), sizes=(B, R // 2), strides=(1, 1))
        qg = tl.load(X + t[:, None] * width + tl.arange(0, HQ * 2 * D)[None, :], t[:, None] < n, other=0).reshape(
            B * HQ, 2 * D
        )
        q = extract_slice(qg, offsets=(0, 0), sizes=(B * HQ, D), strides=(1, 1))
        gate = extract_slice(qg, offsets=(0, D), sizes=(B * HQ, D), strides=(1, 1))
        tl.store(G + t[:, None] * (HQ * D) + tl.arange(0, HQ * D)[None, :], gate.reshape(B, HQ * D), t[:, None] < n)
        cq = tl.broadcast_to(c[:, None, :], (B, HQ, R // 2)).reshape(B * HQ, R // 2)
        sq = tl.broadcast_to(s[:, None, :], (B, HQ, R // 2)).reshape(B * HQ, R // 2)
        y = _rotate_part(q, qw, cq, sq, EPS, B * HQ, D, R)
        q8, qs = _mx_groups(y.to(tl.bfloat16).to(tl.float32).reshape(B * HQ * 8, 32))
        tl.store(Q + t[:, None] * (HQ * D) + tl.arange(0, HQ * D)[None, :], q8.reshape(B, HQ * D), t[:, None] < n)
        tl.store(QS + t[:, None] * (HQ * 8) + tl.arange(0, HQ * 8)[None, :], qs.reshape(B, HQ * 8), t[:, None] < n)
    for j in range(tl.program_id(0), tl.cdiv(n, T) * HK, tl.num_programs(0)):
        h = j % HK
        u = (j // HK) * T + tl.arange(0, T)
        d = tl.arange(0, D)
        cs = tl.load(Table + u[:, None] * R + tl.arange(0, R)[None, :], u[:, None] < n, other=0).to(tl.float32)
        ck = extract_slice(cs, offsets=(0, 0), sizes=(T, R // 2), strides=(1, 1))
        sk = extract_slice(cs, offsets=(0, R // 2), sizes=(T, R // 2), strides=(1, 1))
        k = tl.load(X + u[:, None] * width + (2 * HQ + h) * D + d[None, :], u[:, None] < n, other=0)
        v = tl.load(X + u[:, None] * width + (2 * HQ + HK + h) * D + d[None, :], u[:, None] < n, other=0)
        inv = tl.load(Inv + h * D + d).to(tl.float32)
        z = _rotate_part(k, kw, ck, sk, EPS, T, D, R)
        k8, ks = _mx_groups(z.to(tl.bfloat16).to(tl.float32).reshape(T * 8, 32))
        val = v.to(tl.float32) * inv[None, :]
        v8 = tl.minimum(tl.maximum(val, -448.0), 448.0).to(tl.float8e4nv).to(tl.uint8, bitcast=True)
        first = tl.load(Runs + j // HK)
        if first >= 0 and first % 16 == 0:
            page_start = (first // 512).to(tl.int64) * PITCH
            group_idx = tl.arange(0, 8)
            offsets = group_idx[:, None] * 16384 + tl.arange(0, T * 32)[None, :]
            head_start = page_start + h * 131072 + (first % 512) * 32
            kt = tl.permute(k8.reshape(T, 8, 32), (1, 0, 2)).reshape(8, T * 32)
            vt = tl.permute(v8.reshape(T, 8, 32), (1, 0, 2)).reshape(8, T * 32)
            tl.store(KC + head_start + offsets, kt)
            tl.store(VC + head_start + offsets, vt)
            kt_scale = tl.permute(ks.reshape(T // 16, 16, 4, 2), (0, 2, 1, 3))
            scale_start = page_start + h * 4096 + (first % 512 // 16) * 128
            tl.store(KS + scale_start + tl.arange(0, T * 8), kt_scale.reshape(T * 8))
        else:
            slot = tl.load(Slots + u, mask=u < n, other=-1).to(tl.int32)
            page = tl.maximum(slot, 0) // 512
            pos = tl.maximum(slot, 0) % 512
            valid = (slot >= 0) & (page < pages)
            base = page.to(tl.int64) * PITCH
            dst = (base + pos * 32)[:, None] + ((h * 8 + d // 32) * (512 * 32) + d % 32)[None, :]
            tl.store(KC + dst, k8.reshape(T, D), valid[:, None])
            tl.store(VC + dst, v8, valid[:, None])
            group = tl.arange(0, 8)
            sd = (base + (h * 32 + pos // 16) * 128 + (pos % 16) * 2)[:, None] + (group // 2 * 32 + group % 2)[None, :]
            tl.store(KS + sd, ks.reshape(T, 8), valid[:, None])


def packed(x, qw, kw, table, inv, slots, cache, hq, hk, eps, runs):
    n = x.shape[0]
    kc, ks, vc, _ = cache
    q = torch.empty((n, hq, 256), device=x.device, dtype=torch.float8_e4m3fn)
    qs = torch.empty((n, hq, 4, 2), device=x.device, dtype=torch.uint8)
    gate = x.new_empty((n, hq * 256))
    _qfa_prepare_packed_kernel[(get_vectorcore_num(),)](
        x,
        qw,
        kw,
        table,
        inv,
        slots,
        runs,
        q.view(torch.uint8),
        qs,
        gate,
        kc.view(torch.uint8),
        vc.view(torch.uint8),
        ks,
        n,
        kc.shape[0],
        kc.stride(0),
        eps,
        hq,
        hk,
        256,
        64,
        32 // hq,
        16,
    )
    return q, qs, gate


def prepare_packed_prefill(x, qw, kw, table, inv, slots, cache, hq, hk, eps, step_cache):
    """Accept only TND prefill and verified PA_NZ packet strides."""
    from vllm_ascend.ops.triton.qwen_c8_large import build_qfa_slot_runs

    kc, ks, vc, _ = cache
    n, pages = x.shape[0], kc.shape[0]
    if not (
        hq in (4, 8, 16)
        and hk in (1, 2)
        and ((hq == 16 and hk == 1) or (hq != 16 and hq // hk in (4, 8)))
        and n >= 1024
        and 0 < pages <= 4194303
        and slots.shape == (n,)
        and slots.dtype in (torch.int32, torch.int64)
        and inv.shape == (hk * 256,)
        and inv.dtype in (torch.bfloat16, torch.float16, torch.float32)
        and inv.is_contiguous()
        and slots.is_contiguous()
        and all(t.device == x.device for t in (inv, slots, kc, vc, ks))
        and kc.shape == vc.shape == (pages, hk, 8, 512, 32)
        and ks.shape == (pages, hk, 32, 4, 16, 2)
        and kc.dtype == vc.dtype == torch.float8_e4m3fn
        and ks.dtype == torch.uint8
        and kc.stride() == vc.stride()
        and kc.stride(0) == ks.stride(0)
        and kc.stride()[1:] == (131072, 16384, 32, 1)
        and ks.stride()[1:] == (4096, 128, 32, 2, 1)
    ):
        return None
    key = ("qwen_c8_slot_runs", n, pages, 16)
    runs = step_cache.get(key)
    if runs is None:
        runs = build_qfa_slot_runs(slots, pages, 16)
        step_cache[key] = runs
    return packed(x, qw, kw, table, inv, slots, cache, hq, hk, eps, runs)
