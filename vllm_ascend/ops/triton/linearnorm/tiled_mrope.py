# SPDX-License-Identifier: Apache-2.0
import torch
from vllm.triton_utils import tl, triton

from vllm_ascend.ops.triton.triton_utils import extract_slice, get_vectorcore_num, insert_slice


@triton.jit(do_not_specialize=["n", "stride", "limit"])
def _compact_mrope_kernel(
    P, C, Y, n, stride, limit, H: tl.constexpr, W: tl.constexpr, R: tl.constexpr, B: tl.constexpr
):
    col = tl.arange(0, R)
    lane = col % (R // 2)
    axis = tl.where(((lane % 3) == 1) & (lane <= 3 * H), 1, tl.where(((lane % 3) == 2) & (lane <= 3 * W), 2, 0))
    for i in range(tl.program_id(0), tl.cdiv(n, B), tl.num_programs(0)):
        t = i * B + tl.arange(0, B)
        pos = tl.load(P + t[:, None] + axis[None, :] * stride, t[:, None] < n, other=0)
        pos = tl.minimum(tl.maximum(pos, 0), limit - 1).to(tl.int32)
        y = tl.load(C + pos * R + col[None, :])
        tl.store(Y + t[:, None] * R + col[None, :], y, t[:, None] < n)


def compact(positions, cache, sections):
    n = positions.shape[-1]
    out = cache.new_empty((n, cache.shape[1]))
    _compact_mrope_kernel[(get_vectorcore_num(),)](
        positions,
        cache,
        out,
        n,
        positions.stride(0) if positions.ndim == 2 else 0,
        cache.shape[0],
        sections[1],
        sections[2],
        cache.shape[1],
        32,
    )
    return out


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


@triton.jit(do_not_specialize=["n"])
def _tiled_qkv_mrope_kernel(
    X,
    QW,
    KW,
    Table,
    Q,
    K,
    V,
    G,
    n,
    EPS: tl.constexpr,
    HQ: tl.constexpr,
    HK: tl.constexpr,
    D: tl.constexpr,
    R: tl.constexpr,
    B: tl.constexpr,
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
        tl.store(Q + t[:, None] * (HQ * D) + tl.arange(0, HQ * D)[None, :], y.reshape(B, HQ * D), t[:, None] < n)
        k = tl.load(
            X + t[:, None] * width + 2 * HQ * D + tl.arange(0, HK * D)[None, :], t[:, None] < n, other=0
        ).reshape(B * HK, D)
        v = tl.load(X + t[:, None] * width + (2 * HQ + HK) * D + tl.arange(0, HK * D)[None, :], t[:, None] < n, other=0)
        tl.store(V + t[:, None] * (HK * D) + tl.arange(0, HK * D)[None, :], v, t[:, None] < n)
        ck = tl.broadcast_to(c[:, None, :], (B, HK, R // 2)).reshape(B * HK, R // 2)
        sk = tl.broadcast_to(s[:, None, :], (B, HK, R // 2)).reshape(B * HK, R // 2)
        z = _rotate_part(k, kw, ck, sk, EPS, B * HK, D, R)
        tl.store(K + t[:, None] * (HK * D) + tl.arange(0, HK * D)[None, :], z.reshape(B, HK * D), t[:, None] < n)


def tiled(x, qw, kw, table, hq, hk, eps, block):
    n, d = x.shape[0], qw.numel()
    outputs = tuple(x.new_empty((n, h * d)) for h in (hq, hk, hk, hq))
    _tiled_qkv_mrope_kernel[(get_vectorcore_num(),)](
        x, qw, kw, table, *outputs, n, eps, hq, hk, d, table.shape[1], block
    )
    return outputs


def try_rotary_table(x, qw, kw, positions, cache, hq, hk, eps, sections):
    """One compact multimodal rotary table per eager forward, shared across layers."""
    from vllm.forward_context import get_forward_context, is_forward_context_available

    n = x.shape[0]
    if not (
        n >= 1024
        and hq in (4, 8, 16)
        and hk in (1, 2)
        and ((hq == 16 and hk == 1) or (hq != 16 and hq // hk in (4, 8)))
        and qw.shape == kw.shape == (256,)
        and qw.is_contiguous()
        and kw.is_contiguous()
        and qw.device == kw.device == x.device
        and qw.dtype == kw.dtype == torch.bfloat16
        and x.shape == (n, 2 * (hq + hk) * 256)
        and x.numel() < 2**31
        and cache.is_contiguous()
        and cache.shape[1] == 64
        and 0 < cache.numel() < 2**31
        and positions.stride(-1) == 1
        and positions.numel() > 0
        and len(sections) == 3
        and sum(sections) == 32
        and is_forward_context_available()
    ):
        return None
    ctx = get_forward_context()
    # Tensor identity is deliberate. Different rotary tables or a new forward
    # must never reuse rows just because their shapes and offsets match.
    entry = getattr(ctx, "_qwen_c8_rotary_rows", None)
    if entry is None or entry[0] is not positions or entry[1] is not cache or entry[2] != tuple(sections):
        table = compact(positions, cache, sections)
        ctx._qwen_c8_rotary_rows = (positions, cache, tuple(sections), table)
    else:
        table = entry[3]
    return table


def try_tiled_qkv(x, qw, kw, positions, cache, hq, hk, eps, sections):
    table = try_rotary_table(x, qw, kw, positions, cache, hq, hk, eps, sections)
    return None if table is None else tiled(x, qw, kw, table, hq, hk, eps, 16 // hq)
