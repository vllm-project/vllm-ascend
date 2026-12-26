# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# SPDX-FileCopyrightText: Songlin Yang, Yu Zhang
#
# This file contains code copied from the flash-linear-attention project.
# The original source code was licensed under the MIT license and included
# the following copyright notice:
# Copyright (c) 2023-2025, Songlin Yang, Yu Zhang

# ruff: noqa: E501
# mypy: ignore-errors

import torch
from vllm.triton_utils import tl, triton

from .utils import prepare_chunk_offsets, safe_exp


@triton.heuristics(
    {
        "USE_G": lambda args: args["g"] is not None,
        "IS_VARLEN": lambda args: args["cu_seqlens"] is not None,
    }
)
@triton.jit(do_not_specialize=["chunk_offsets", "scale", "T", "H", "Hg", "K", "V"])
def chunk_fwd_kernel_o(
    q,
    k,
    v,
    h,
    g,
    o,
    cu_seqlens,
    chunk_offsets,
    scale,
    T,
    H,
    Hg,
    K,
    V,
    BT: tl.constexpr,
    BK: tl.constexpr,
    BV: tl.constexpr,
    USE_G: tl.constexpr,
    IS_VARLEN: tl.constexpr,
):
    i_v, i_nh = tl.program_id(0), tl.program_id(1)
    i_n, i_h = i_nh // H, i_nh % H
    T_max = T

    if IS_VARLEN:
        bos, eos = tl.load(cu_seqlens + i_n).to(tl.int32), tl.load(cu_seqlens + i_n + 1).to(tl.int32)
        T = eos - bos
        NT = tl.cdiv(T, BT)
        boh = tl.load(chunk_offsets + i_n).to(tl.int64)
    else:
        bos, eos = i_n * T, i_n * T + T
        NT = tl.cdiv(T, BT)
        boh = i_n * NT

    # offset calculation
    q += (bos * Hg + i_h // (H // Hg)) * K
    k += (bos * Hg + i_h // (H // Hg)) * K
    v += (bos * H + i_h) * V
    o += (bos * H + i_h) * V

    for i_t in range(NT):
        i_tg = boh + i_t
        h_base = h + (i_tg * H + i_h).to(tl.int64) * K * V
        b_o = tl.zeros([BT, BV], dtype=tl.float32)
        b_A = tl.zeros([BT, BT], dtype=tl.float32)

        for i_k in range(tl.cdiv(K, BK)):
            p_q = tl.make_block_ptr(q, (T, K), (Hg * K, 1), (i_t * BT, i_k * BK), (BT, BK), (1, 0))
            p_k = tl.make_block_ptr(k, (K, T), (1, Hg * K), (i_k * BK, i_t * BT), (BK, BT), (0, 1))
            p_h = tl.make_block_ptr(h_base, (K, V), (V, 1), (i_k * BK, i_v * BV), (BK, BV), (1, 0))
            # [BT, BK]
            b_q = tl.load(p_q, boundary_check=(0, 1))
            # [BK, BT]
            b_k = tl.load(p_k, boundary_check=(0, 1))
            # [BK, BV]
            b_h = tl.load(p_h, boundary_check=(0, 1))

            # [BT, BK] @ [BK, BV] -> [BT, BV]
            b_o += tl.dot(b_q, b_h)
            # [BT, BK] @ [BK, BT] -> [BT, BT]
            b_A += tl.dot(b_q, b_k)

        if USE_G:
            offs_t = i_t * BT + tl.arange(0, BT)
            mask_t = offs_t < T
            g_ptr = g + bos + i_h * T_max
            b_g = tl.load(g_ptr + offs_t, mask=mask_t, other=0.0)

            b_o = b_o * tl.exp(b_g)[:, None]
            b_A = b_A * safe_exp(b_g[:, None] - b_g[None, :])

        o_i = tl.arange(0, BT).to(tl.float32)
        m_A = o_i[:, None] >= o_i[None, :]
        b_A = tl.where(m_A, b_A, 0)

        p_v = tl.make_block_ptr(v, (T, V), (H * V, 1), (i_t * BT, i_v * BV), (BT, BV), (1, 0))
        p_o = tl.make_block_ptr(o, (T, V), (H * V, 1), (i_t * BT, i_v * BV), (BT, BV), (1, 0))

        b_v = tl.load(p_v, boundary_check=(0, 1))
        # to fix mma -> mma layout conversion
        # already solved by fla v3.2 or higher
        b_o = b_o * scale + tl.dot(b_A.to(b_v.dtype), b_v) * scale
        tl.store(p_o, b_o.to(p_o.dtype.element_ty), boundary_check=(0, 1))


@triton.jit(do_not_specialize=["T", "scale"])
def chunk_fwd_kernel_o_par(
    q,
    k,
    v,
    h,
    g,  # [B, H, T] (B == 1), head-major (the wrapper transposes it)
    o,
    scale,
    T,
    H: tl.constexpr,
    K: tl.constexpr,
    V: tl.constexpr,
    BT: tl.constexpr,
    G: tl.constexpr,
):
    """Chunk-parallel variant of chunk_fwd_kernel_o.

    The stock kernel uses grid ``(cdiv(V, BV), N * H)``: for small V (e.g.
    V = 32) the first axis is 1, so all NT chunks of a head run serially in
    one program. This variant uses grid ``(T // BT, H // G)``: one program
    per (chunk, head-group), with an inner loop over the G heads of the
    group. Measured 1.387x end-to-end segment speedup on 910B4 (262.11 ->
    245.80 ms at T = 8192 in the fused GDN prefill segment).

    The wrapper only dispatches here for a single non-varlen sequence
    (B == 1, cu_seqlens is None) with T % BT == 0 and K * V <= 4096 (the
    (K, V) state tile must fit in one block, e.g. K == V == 32 or 64), and
    H % G == 0 with G == 4 (tuned on 910B4), and Hg == H: q/k are addressed
    by the value-head count H (no GQA mapping), so GQA inputs stay on the
    stock kernel.
    h keeps the stock contract: h[i_t] is the BEFORE-state of chunk i_t.
    Bit-exact with the stock kernel on in-domain data (verified:
    torch.equal against the stock kernel at T = 1024 / 4096 / 8192).
    """
    i_t = tl.program_id(0)
    i_hg = tl.program_id(1)
    o_i = tl.arange(0, BT)
    m_A = o_i[:, None] >= o_i[None, :]
    offs_t = i_t * BT + o_i
    for gi in range(G):
        i_h = i_hg * G + gi
        qh = q + (i_h * K).to(tl.int64)
        kh = k + (i_h * K).to(tl.int64)
        vh = v + (i_h * V).to(tl.int64)
        oh = o + (i_h * V).to(tl.int64)
        p_q = tl.make_block_ptr(qh, (T, K), (H * K, 1), (i_t * BT, 0), (BT, K), (1, 0))
        p_k = tl.make_block_ptr(kh, (K, T), (1, H * K), (0, i_t * BT), (K, BT), (0, 1))
        p_v = tl.make_block_ptr(vh, (T, V), (H * V, 1), (i_t * BT, 0), (BT, V), (1, 0))
        p_o = tl.make_block_ptr(oh, (T, V), (H * V, 1), (i_t * BT, 0), (BT, V), (1, 0))
        b_q = tl.load(p_q)
        b_k = tl.load(p_k)
        b_v = tl.load(p_v)
        hb = h + (i_t * H + i_h).to(tl.int64) * K * V
        p_h = tl.make_block_ptr(hb, (K, V), (V, 1), (0, 0), (K, V), (1, 0))
        b_h = tl.load(p_h)
        b_A = tl.dot(b_q, b_k)
        b_o = tl.dot(b_q, b_h)
        b_g = tl.load(g + (i_h * T).to(tl.int64) + offs_t)
        e_g = tl.exp(b_g)
        b_o = b_o * e_g[:, None]
        b_A = b_A * safe_exp(b_g[:, None] - b_g[None, :])
        b_A = tl.where(m_A, b_A, 0.0)
        b_o = b_o * scale + tl.dot(b_A.to(b_v.dtype), b_v) * scale
        tl.store(p_o, b_o.to(p_o.dtype.element_ty))


# NOTE: Legacy Triton GDN output kernel. Currently unreachable in end-to-end
# execution because chunk.py unconditionally calls torch.ops._C_ascend.chunk_fwd_o_vllm
# (replaced in #9018 / renamed in #17540). Kept only for unit-test compatibility.
def chunk_fwd_o(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    h: torch.Tensor,
    g: torch.Tensor | None = None,
    scale: float | None = None,
    cu_seqlens: torch.LongTensor | None = None,
    chunk_size: int = 64,
    chunk_offsets: torch.Tensor | None = None,
) -> torch.Tensor:
    B, T, Hg, K, V = *q.shape, v.shape[-1]
    H = v.shape[-2]
    BT = chunk_size

    if scale is None:
        scale = k.shape[-1] ** -0.5

    o = torch.empty_like(v)
    if cu_seqlens is None:
        N, chunk_offsets = B, None
    else:
        N = len(cu_seqlens) - 1
        if chunk_offsets is None:
            chunk_offsets = prepare_chunk_offsets(cu_seqlens, BT)

    def grid(meta):
        return (triton.cdiv(V, meta["BV"]), N * H)

    g = g.transpose(1, 2).contiguous()

    # Chunk-parallel fast path (see kernel docstring): grid
    # (T // BT, H // G) with G == 4 heads per program (tuned on 910B4)
    # instead of (cdiv(V, BV), N * H). Hg == H is required: the parallel
    # kernel addresses q/k by the value-head count H (no GQA mapping).
    _G = 4
    if B == 1 and cu_seqlens is None and T % BT == 0 and K * V <= 4096 and H % _G == 0 and Hg == H:
        chunk_fwd_kernel_o_par[(T // BT, H // _G)](
            q=q,
            k=k,
            v=v,
            h=h,
            g=g,
            o=o,
            scale=scale,
            T=T,
            H=H,
            K=K,
            V=V,
            BT=BT,
            G=_G,
            num_warps=4,
            num_stages=2,
        )
        return o

    chunk_fwd_kernel_o[grid](
        q=q,
        k=k,
        v=v,
        h=h,
        g=g,
        o=o,
        cu_seqlens=cu_seqlens,
        chunk_offsets=chunk_offsets,
        scale=scale,
        T=T,
        H=H,
        Hg=Hg,
        K=K,
        V=V,
        BT=BT,
        BK=128,
        BV=128,
        num_warps=4,
        num_stages=2,
    )
    return o
