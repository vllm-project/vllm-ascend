# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Qwen3.5 packed prefill on Ascend 950. One launch on each side of QFA."""

import torch
from vllm.triton_utils import tl, triton

from vllm_ascend.ops.triton.triton_utils import extract_slice, get_vectorcore_num, insert_slice

# Local (Q, KV) head counts with verified tiling. This is independent of PP size.
_HEAD_LAYOUTS = frozenset({(4, 1), (8, 1), (8, 2), (16, 1)})


@triton.jit
def _rotary_rows(P, C, tokens, n, stride, limit, R: tl.constexpr, H: tl.constexpr, W: tl.constexpr):
    col = tl.arange(0, R)
    lane = col % (R // 2)
    axis = tl.where(((lane % 3) == 1) & (lane <= 3 * H), 1, tl.where(((lane % 3) == 2) & (lane <= 3 * W), 2, 0))
    valid = tokens[:, None] < n
    pos = tl.load(P + tokens[:, None] + axis[None, :] * stride, valid, other=0)
    return tl.load(C + tl.minimum(tl.maximum(pos, 0), limit - 1).to(tl.int32) * R + col[None, :], valid, other=0).to(
        tl.float32
    )


@triton.jit
def _rotate_part(X, W, C, S, EPS: tl.constexpr, M: tl.constexpr, D: tl.constexpr, R: tl.constexpr):
    x = X.to(tl.float32)
    inv = 1 / tl.sqrt(tl.sum(x * x, axis=1) / D + EPS)
    y = (x * inv[:, None]) * W[None, :]
    a = extract_slice(y, offsets=(0, 0), sizes=(M, R // 2), strides=(1, 1))
    b = extract_slice(y, offsets=(0, R // 2), sizes=(M, R // 2), strides=(1, 1))
    left = (-b) * S + a * C
    right = a * S + b * C
    y = insert_slice(y, left, offsets=(0, 0), sizes=(M, R // 2), strides=(1, 1))
    return insert_slice(y, right, offsets=(0, R // 2), sizes=(M, R // 2), strides=(1, 1))


@triton.jit
def _mx_groups(x):
    # Default DynamicMxQuant scale_alg=0. Extract floor(log2(amax))
    # directly from FP32, then subtract E4M3's maximum exponent.
    peak = tl.max(tl.abs(x), axis=1)
    exponent = tl.maximum((peak.to(tl.int32, bitcast=True) >> 23) - 8, 1)
    inverse_scale = ((254 - exponent) << 23).to(tl.float32, bitcast=True)
    normalized = x * inverse_scale[:, None]
    data = tl.minimum(tl.maximum(normalized, -448.0), 448.0).to(tl.float8e4nv)
    return data.to(tl.uint8, bitcast=True), tl.where(peak == 0, 0, exponent).to(tl.uint8)


@triton.jit(do_not_specialize=["n", "pages", "stride", "limit", "pitch"])
def _split_qkv_rmsnorm_mrope_mxfp8_kernel(
    X,
    QW,
    KW,
    Table,
    Inv,
    Slots,
    Positions,
    stride,
    limit,
    H: tl.constexpr,
    W: tl.constexpr,
    Q,
    QS,
    G,
    KC,
    VC,
    KS,
    n,
    pages,
    pitch,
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
        table = _rotary_rows(Positions, Table, t, n, stride, limit, R, H, W)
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
        cs = _rotary_rows(Positions, Table, u, n, stride, limit, R, H, W)
        ck = extract_slice(cs, offsets=(0, 0), sizes=(T, R // 2), strides=(1, 1))
        sk = extract_slice(cs, offsets=(0, R // 2), sizes=(T, R // 2), strides=(1, 1))
        k = tl.load(X + u[:, None] * width + (2 * HQ + h) * D + d[None, :], u[:, None] < n, other=0)
        v = tl.load(X + u[:, None] * width + (2 * HQ + HK + h) * D + d[None, :], u[:, None] < n, other=0)
        inv = tl.load(Inv + h * D + d).to(tl.float32)
        z = _rotate_part(k, kw, ck, sk, EPS, T, D, R)
        k8, ks = _mx_groups(z.to(tl.bfloat16).to(tl.float32).reshape(T * 8, 32))
        val = v.to(tl.float32) * inv[None, :]
        v8 = tl.minimum(tl.maximum(val, -448.0), 448.0).to(tl.float8e4nv).to(tl.uint8, bitcast=True)
        # T=16 divides a page. Aligned, complete runs cannot cross pages.
        slot = tl.load(Slots + u, mask=u < n, other=-1)
        first = tl.load(Slots + (j // HK) * T)
        contiguous = tl.sum((slot == first + tl.arange(0, T)).to(tl.int32), 0) == T
        if first >= 0 and first < pages * 512 and first % T == 0 and contiguous:
            page_start = (first // 512).to(tl.int64) * pitch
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
            page = tl.maximum(slot, 0) // 512
            pos = tl.maximum(slot, 0) % 512
            valid = (slot >= 0) & (page < pages)
            base = page.to(tl.int64) * pitch
            dst = (base + pos * 32)[:, None] + ((h * 8 + d // 32) * (512 * 32) + d % 32)[None, :]
            tl.store(KC + dst, k8.reshape(T, D), valid[:, None])
            tl.store(VC + dst, v8, valid[:, None])
            group = tl.arange(0, 8)
            sd = (base + (h * 32 + pos // 16) * 128 + (pos % 16) * 2)[:, None] + (group // 2 * 32 + group % 2)[None, :]
            tl.store(KS + sd, ks.reshape(T, 8), valid[:, None])


@triton.jit(do_not_specialize=["size"])
def _qfa_sigmoid_mul_kernel(x, gate, out, size, BLOCK: tl.constexpr):
    for i in range(tl.program_id(0), tl.cdiv(size, BLOCK), tl.num_programs(0)):
        index = i * BLOCK + tl.arange(0, BLOCK)
        valid = index < size
        values = tl.load(x + index, mask=valid, other=0.0)
        logits = tl.load(gate + index, mask=valid, other=0.0)
        # Match the original BF16 sigmoid boundary before multiplying.
        weight = tl.sigmoid(logits.to(tl.float32)).to(logits.dtype)
        tl.store(out + index, values * weight, mask=valid)


def _valid_packet(cache, hk):
    if len(cache) != 4:
        return False
    kc, ks, vc, _ = cache
    pages = kc.shape[0] if kc.ndim else 0
    return (
        0 < pages <= 4194303
        and kc.shape == vc.shape == (pages, hk, 8, 512, 32)
        and ks.shape == (pages, hk, 32, 4, 16, 2)
        and kc.dtype == vc.dtype == torch.float8_e4m3fn
        and ks.dtype == torch.uint8
        and kc.stride() == vc.stride()
        and kc.stride(0) == ks.stride(0) >= hk * 131072
        and kc.stride()[1:] == (131072, 16384, 32, 1)
        and ks.stride()[1:] == (4096, 128, 32, 2, 1)
    )


def _valid_outputs(out, n, hq, inputs):
    """Check all destinations before launching a kernel that also mutates the cache."""
    if not isinstance(out, tuple) or len(out) != 3:
        return False

    specs = (((hq, 256), torch.float8_e4m3fn), ((hq, 4, 2), torch.uint8), ((hq * 256,), torch.bfloat16))
    storage = {t.untyped_storage().data_ptr() for t in inputs}
    for buf, (tail, dtype) in zip(out, specs, strict=True):
        if (
            not isinstance(buf, torch.Tensor)
            or buf.device != inputs[0].device
            or buf.dtype != dtype
            or buf.shape[1:] != tail
            or buf.shape[0] < n
            or not buf.is_contiguous()
        ):
            return False
        # A view into a live input or another destination would race the other programs.
        ptr = buf.untyped_storage().data_ptr()
        if ptr in storage:
            return False
        storage.add(ptr)
    return True


def triton_split_qkv_rmsnorm_mrope_mxfp8(
    x,
    qw,
    kw,
    positions,
    table,
    inv,
    slots,
    cache,
    *,
    hq,
    hk,
    eps,
    sections,
    out: tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None:
    """Prepare TND Q, scale bytes and gate and write owned KV slots.

    Optional caller-owned buffers may have extra rows. Only the live prefix is
    returned and written. Unsupported layouts decline before any mutation.
    """
    if x.ndim != 2 or (hq, hk) not in _HEAD_LAYOUTS or not _valid_packet(cache, hk):
        return None
    n = x.shape[0]
    if not (
        n >= 1024
        and x.numel() < 2**31
        and x.shape[1] == (hq + hk) * 512
        and qw.shape == kw.shape == (256,)
        and table.ndim == 2
        and table.shape[1] == 64
        and 0 < table.numel() < 2**31
        and len(sections) == 3
        and min(sections) >= 0
        and sum(sections) == 32
        and x.dtype == qw.dtype == kw.dtype == table.dtype == torch.bfloat16
        and positions.shape in ((n,), (3, n))
        and positions.stride(-1) == 1
        and positions.dtype in (torch.int32, torch.int64)
        and slots.shape == (n,)
        and slots.dtype in (torch.int32, torch.int64)
        and inv.shape == (hk * 256,)
        and inv.dtype in (torch.bfloat16, torch.float16, torch.float32)
        and all(t.is_contiguous() for t in (x, qw, kw, table, inv, slots))
        and all(t.device == x.device for t in (qw, kw, positions, table, inv, slots, *cache[:3]))
    ):
        return None
    kc, ks, vc, _ = cache
    if out is None:
        q = torch.empty((n, hq, 256), device=x.device, dtype=torch.float8_e4m3fn)
        qs = torch.empty((n, hq, 4, 2), device=x.device, dtype=torch.uint8)
        gate = x.new_empty((n, hq * 256))
    else:
        if not _valid_outputs(out, n, hq, (x, qw, kw, positions, table, inv, slots, *cache)):
            return None
        q, qs, gate = (buf[:n] if buf.shape[0] != n else buf for buf in out)
    _split_qkv_rmsnorm_mrope_mxfp8_kernel[(get_vectorcore_num(),)](
        x,
        qw,
        kw,
        table,
        inv,
        slots,
        positions,
        positions.stride(0) if positions.ndim == 2 else 0,
        table.shape[0],
        sections[1],
        sections[2],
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


def triton_qfa_sigmoid_mul(x, gate, out):
    """Fuse BF16 sigmoid and multiply directly into the live output rows."""
    if not (
        x.ndim == 3
        and x.shape[2] == 256
        and gate.shape == (x.shape[0], x.shape[1] * 256)
        and out.ndim == 3
        and out.shape[1:] == x.shape[1:]
        and out.shape[0] >= x.shape[0]
        and x.device == gate.device == out.device
        and x.dtype == gate.dtype == out.dtype == torch.bfloat16
        and x.is_contiguous()
        and gate.is_contiguous()
        and out.is_contiguous()
        and 0 < x.numel() < 2**31
    ):
        raise ValueError("Expected contiguous BF16 TND output and matching flattened gate")
    block = 8192
    _qfa_sigmoid_mul_kernel[(get_vectorcore_num(),)](x, gate, out, x.numel(), block)
    return out
