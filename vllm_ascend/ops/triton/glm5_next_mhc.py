# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Fused Split-K (T<=12) and Cube Split-K (T=13..192) Triton mHC for GLM-5.3-Flash."""

from __future__ import annotations

import torch
import torch_npu
from vllm.triton_utils import tl, triton
from vllm.utils.torch_utils import direct_register_custom_op

_SPLITK_MAX_TOKENS = 12
MAX_MHC_TOKENS = 192


@triton.jit
def _mhc_post_proj_par_kernel(
    x_ptr,  # [T, H] bf16
    res_ptr,  # [T, 4, H] bf16
    post_ptr,  # [T, 4] fp32
    comb_ptr,  # [T, 4, 4] fp32
    fn_ptr,  # [24, 4*H] bf16 (L2-resident: 786 KB)
    res_out_ptr,  # [T, 4, H] bf16
    part_mix_ptr,  # [T, SPLIT_K, 24] fp32
    part_sq_ptr,  # [T, SPLIT_K] fp32
    T,
    H: tl.constexpr,
    SPLIT_K: tl.constexpr,
    CHUNK_H: tl.constexpr,
    STEP_H: tl.constexpr,
):
    pid = tl.program_id(0)
    row = pid // SPLIT_K
    cid = pid % SPLIT_K
    if row >= T:
        return

    p0 = tl.load(post_ptr + row * 4 + 0)
    p1 = tl.load(post_ptr + row * 4 + 1)
    p2 = tl.load(post_ptr + row * 4 + 2)
    p3 = tl.load(post_ptr + row * 4 + 3)

    cb = comb_ptr + row * 16
    c00 = tl.load(cb + 0)
    c01 = tl.load(cb + 1)
    c02 = tl.load(cb + 2)
    c03 = tl.load(cb + 3)
    c10 = tl.load(cb + 4)
    c11 = tl.load(cb + 5)
    c12 = tl.load(cb + 6)
    c13 = tl.load(cb + 7)
    c20 = tl.load(cb + 8)
    c21 = tl.load(cb + 9)
    c22 = tl.load(cb + 10)
    c23 = tl.load(cb + 11)
    c30 = tl.load(cb + 12)
    c31 = tl.load(cb + 13)
    c32 = tl.load(cb + 14)
    c33 = tl.load(cb + 15)

    n_offs = tl.arange(0, 32)
    n_mask = n_offs < 24
    acc_sq = 0.0
    acc_mix = tl.zeros([32], dtype=tl.float32)

    fn_stride_n = 4 * H
    x_row = x_ptr + row * H
    r_row = res_ptr + row * (4 * H)
    o_row = res_out_ptr + row * (4 * H)
    base_h = cid * CHUNK_H

    for sub in range(0, CHUNK_H, STEP_H):
        h_offs = base_h + sub + tl.arange(0, STEP_H)
        xv = tl.load(x_row + h_offs).to(tl.float32)
        r0 = tl.load(r_row + 0 * H + h_offs).to(tl.float32)
        r1 = tl.load(r_row + 1 * H + h_offs).to(tl.float32)
        r2 = tl.load(r_row + 2 * H + h_offs).to(tl.float32)
        r3 = tl.load(r_row + 3 * H + h_offs).to(tl.float32)

        o0 = (c00 * r0 + c10 * r1 + c20 * r2 + c30 * r3 + p0 * xv).to(tl.bfloat16)
        o1 = (c01 * r0 + c11 * r1 + c21 * r2 + c31 * r3 + p1 * xv).to(tl.bfloat16)
        o2 = (c02 * r0 + c12 * r1 + c22 * r2 + c32 * r3 + p2 * xv).to(tl.bfloat16)
        o3 = (c03 * r0 + c13 * r1 + c23 * r2 + c33 * r3 + p3 * xv).to(tl.bfloat16)

        tl.store(o_row + 0 * H + h_offs, o0)
        tl.store(o_row + 1 * H + h_offs, o1)
        tl.store(o_row + 2 * H + h_offs, o2)
        tl.store(o_row + 3 * H + h_offs, o3)

        f0 = o0.to(tl.float32)
        f1 = o1.to(tl.float32)
        f2 = o2.to(tl.float32)
        f3 = o3.to(tl.float32)
        acc_sq += tl.sum(f0 * f0 + f1 * f1 + f2 * f2 + f3 * f3, axis=0)

        w0 = tl.load(
            fn_ptr + n_offs[:, None] * fn_stride_n + 0 * H + h_offs[None, :],
            mask=n_mask[:, None],
            other=0.0,
        ).to(tl.float32)
        w1 = tl.load(
            fn_ptr + n_offs[:, None] * fn_stride_n + 1 * H + h_offs[None, :],
            mask=n_mask[:, None],
            other=0.0,
        ).to(tl.float32)
        w2 = tl.load(
            fn_ptr + n_offs[:, None] * fn_stride_n + 2 * H + h_offs[None, :],
            mask=n_mask[:, None],
            other=0.0,
        ).to(tl.float32)
        w3 = tl.load(
            fn_ptr + n_offs[:, None] * fn_stride_n + 3 * H + h_offs[None, :],
            mask=n_mask[:, None],
            other=0.0,
        ).to(tl.float32)
        acc_mix += tl.sum(
            f0[None, :] * w0 + f1[None, :] * w1 + f2[None, :] * w2 + f3[None, :] * w3,
            axis=1,
        )

    tl.store(part_sq_ptr + row * SPLIT_K + cid, acc_sq)
    tl.store(part_mix_ptr + (row * SPLIT_K + cid) * 24 + n_offs, acc_mix, mask=n_mask)


@triton.jit
def _mhc_reduce_sinkhorn_rmsnorm_kernel(
    res_ptr,  # [T, 4, H] bf16
    part_mix_ptr,  # [T, SPLIT_K, 24] fp32
    part_sq_ptr,  # [T, SPLIT_K] fp32
    scale_ptr,  # [3] fp32
    base_ptr,  # [24] fp32
    norm_w_ptr,  # [H] bf16
    post_out_ptr,  # [T, 4] fp32
    comb_out_ptr,  # [T, 4, 4] fp32
    y_out_ptr,  # [T, H] bf16
    T,
    rms_eps,
    hc_eps,
    H: tl.constexpr,
    SPLIT_K: tl.constexpr,
    SINKHORN_ITERS: tl.constexpr,
):
    row = tl.program_id(0)
    if row >= T:
        return

    s0 = tl.load(scale_ptr + 0)
    s1 = tl.load(scale_ptr + 1)
    s2 = tl.load(scale_ptr + 2)
    b_pre = tl.load(base_ptr + tl.arange(0, 4))
    b_post = tl.load(base_ptr + 4 + tl.arange(0, 4))
    b_comb = tl.load(base_ptr + 8 + tl.arange(0, 16))

    c_offs = tl.arange(0, SPLIT_K)
    sq = tl.sum(tl.load(part_sq_ptr + row * SPLIT_K + c_offs), axis=0)
    inv_rms = tl.rsqrt(sq / (4.0 * H) + rms_eps)

    mb = part_mix_ptr + (row * SPLIT_K + c_offs[:, None]) * 24
    m_pre = tl.sum(tl.load(mb + tl.arange(0, 4)[None, :]), axis=0) * inv_rms
    m_post = tl.sum(tl.load(mb + 4 + tl.arange(0, 4)[None, :]), axis=0) * inv_rms
    m_comb = tl.sum(tl.load(mb + 8 + tl.arange(0, 16)[None, :]), axis=0) * inv_rms

    pre_mix = tl.sigmoid(m_pre * s0 + b_pre) + hc_eps
    post_mix = tl.sigmoid(m_post * s1 + b_post) * 2.0
    tl.store(post_out_ptr + row * 4 + tl.arange(0, 4), post_mix)

    cl = tl.reshape(m_comb * s2 + b_comb, (4, 4))
    c_max = tl.max(cl, axis=1)[:, None]
    c_exp = tl.exp(cl - c_max)
    cm = c_exp / tl.sum(c_exp, axis=1)[:, None] + hc_eps
    cm = cm / (tl.sum(cm, axis=0)[None, :] + hc_eps)
    for _ in range(SINKHORN_ITERS - 1):
        cm = cm / (tl.sum(cm, axis=1)[:, None] + hc_eps)
        cm = cm / (tl.sum(cm, axis=0)[None, :] + hc_eps)
    tl.store(comb_out_ptr + row * 16 + tl.arange(0, 16), tl.reshape(cm, (16,)))

    pm0 = tl.sum(tl.where(tl.arange(0, 4) == 0, pre_mix, 0.0), axis=0)
    pm1 = tl.sum(tl.where(tl.arange(0, 4) == 1, pre_mix, 0.0), axis=0)
    pm2 = tl.sum(tl.where(tl.arange(0, 4) == 2, pre_mix, 0.0), axis=0)
    pm3 = tl.sum(tl.where(tl.arange(0, 4) == 3, pre_mix, 0.0), axis=0)

    r_base = res_ptr + row * (4 * H)
    offs = tl.arange(0, H)
    r0 = tl.load(r_base + 0 * H + offs).to(tl.float32)
    r1 = tl.load(r_base + 1 * H + offs).to(tl.float32)
    r2 = tl.load(r_base + 2 * H + offs).to(tl.float32)
    r3 = tl.load(r_base + 3 * H + offs).to(tl.float32)
    li = (pm0 * r0 + pm1 * r1 + pm2 * r2 + pm3 * r3).to(tl.bfloat16).to(tl.float32)
    inv_li_rms = tl.rsqrt(tl.sum(li * li, axis=0) / H + rms_eps)
    nw = tl.load(norm_w_ptr + offs).to(tl.float32)
    tl.store(y_out_ptr + row * H + offs, (li * inv_li_rms * nw).to(tl.bfloat16))


def fused_mhc_post_pre_rmsnorm_splitk(
    x: torch.Tensor,
    res: torch.Tensor,
    post: torch.Tensor,
    comb: torch.Tensor,
    fn_bf16: torch.Tensor,
    scale: torch.Tensor,
    base: torch.Tensor,
    norm_w: torch.Tensor,
    *,
    rms_eps: float = 1e-5,
    hc_eps: float = 1e-6,
    sinkhorn_iters: int = 20,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Two-kernel vector Split-K fused mHC Post+Proj+Sinkhorn+RMSNorm."""
    T, H = x.shape
    if T <= 2:
        split_k = 32
    elif T <= 4:
        split_k = 16
    elif T <= 8:
        split_k = 8
    else:
        split_k = 4
    chunk_h = H // split_k
    step_h = 256 if chunk_h >= 256 else 128

    res2 = torch.empty_like(res)
    part_mix = torch.empty((T, split_k, 24), dtype=torch.float32, device=x.device)
    part_sq = torch.empty((T, split_k), dtype=torch.float32, device=x.device)
    _mhc_post_proj_par_kernel[(T * split_k,)](
        x,
        res,
        post,
        comb,
        fn_bf16,
        res2,
        part_mix,
        part_sq,
        T,
        H=H,
        SPLIT_K=split_k,
        CHUNK_H=chunk_h,
        STEP_H=step_h,
    )
    post2 = torch.empty((T, 4), dtype=torch.float32, device=x.device)
    comb2 = torch.empty((T, 4, 4), dtype=torch.float32, device=x.device)
    y = torch.empty((T, H), dtype=x.dtype, device=x.device)
    _mhc_reduce_sinkhorn_rmsnorm_kernel[(T,)](
        res2,
        part_mix,
        part_sq,
        scale,
        base,
        norm_w,
        post2,
        comb2,
        y,
        T,
        rms_eps,
        hc_eps,
        H=H,
        SPLIT_K=split_k,
        SINKHORN_ITERS=sinkhorn_iters,
    )
    return res2, post2.unsqueeze(-1), comb2, y


@triton.jit
def _mhc_post_sq_highT_kernel(
    x_ptr,  # [T, H] bf16
    res_ptr,  # [T, 4, H] bf16
    post_ptr,  # [T, 4] fp32
    comb_ptr,  # [T, 4, 4] fp32
    res_out_ptr,  # [T, 4, H] bf16
    sq_out_ptr,  # [T] fp32
    T,
    H: tl.constexpr,
    BLOCK_H: tl.constexpr,
):
    row = tl.program_id(0)
    if row >= T:
        return
    p0 = tl.load(post_ptr + row * 4 + 0)
    p1 = tl.load(post_ptr + row * 4 + 1)
    p2 = tl.load(post_ptr + row * 4 + 2)
    p3 = tl.load(post_ptr + row * 4 + 3)
    cb = comb_ptr + row * 16
    c00 = tl.load(cb + 0)
    c01 = tl.load(cb + 1)
    c02 = tl.load(cb + 2)
    c03 = tl.load(cb + 3)
    c10 = tl.load(cb + 4)
    c11 = tl.load(cb + 5)
    c12 = tl.load(cb + 6)
    c13 = tl.load(cb + 7)
    c20 = tl.load(cb + 8)
    c21 = tl.load(cb + 9)
    c22 = tl.load(cb + 10)
    c23 = tl.load(cb + 11)
    c30 = tl.load(cb + 12)
    c31 = tl.load(cb + 13)
    c32 = tl.load(cb + 14)
    c33 = tl.load(cb + 15)

    acc_sq = 0.0
    x_row = x_ptr + row * H
    r_row = res_ptr + row * (4 * H)
    o_row = res_out_ptr + row * (4 * H)
    for h0 in range(0, H, BLOCK_H):
        ho = h0 + tl.arange(0, BLOCK_H)
        xv = tl.load(x_row + ho).to(tl.float32)
        r0 = tl.load(r_row + 0 * H + ho).to(tl.float32)
        r1 = tl.load(r_row + 1 * H + ho).to(tl.float32)
        r2 = tl.load(r_row + 2 * H + ho).to(tl.float32)
        r3 = tl.load(r_row + 3 * H + ho).to(tl.float32)
        o0 = (c00 * r0 + c10 * r1 + c20 * r2 + c30 * r3 + p0 * xv).to(tl.bfloat16)
        o1 = (c01 * r0 + c11 * r1 + c21 * r2 + c31 * r3 + p1 * xv).to(tl.bfloat16)
        o2 = (c02 * r0 + c12 * r1 + c22 * r2 + c32 * r3 + p2 * xv).to(tl.bfloat16)
        o3 = (c03 * r0 + c13 * r1 + c23 * r2 + c33 * r3 + p3 * xv).to(tl.bfloat16)
        tl.store(o_row + 0 * H + ho, o0)
        tl.store(o_row + 1 * H + ho, o1)
        tl.store(o_row + 2 * H + ho, o2)
        tl.store(o_row + 3 * H + ho, o3)
        f0 = o0.to(tl.float32)
        f1 = o1.to(tl.float32)
        f2 = o2.to(tl.float32)
        f3 = o3.to(tl.float32)
        acc_sq += tl.sum(f0 * f0 + f1 * f1 + f2 * f2 + f3 * f3, axis=0)
    tl.store(sq_out_ptr + row, acc_sq)


@triton.jit
def _mhc_cube_splitk_kernel(
    a_ptr,  # [T, K] bf16
    b_ptr,  # [K, N=32] bf16
    c_ptr,  # [T, SPLIT_K, N=32] fp32
    T,
    K: tl.constexpr,
    N: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_K: tl.constexpr,
    SPLIT_K: tl.constexpr,
):
    pid = tl.program_id(0)
    num_m = tl.cdiv(T, BLOCK_M)
    pid_m = pid % num_m
    pid_k = pid // num_m
    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = tl.arange(0, N)
    m_mask = offs_m < T
    k_per_split = K // SPLIT_K
    k_start = pid_k * k_per_split
    acc = tl.zeros((BLOCK_M, N), dtype=tl.float32)
    for k0 in range(0, k_per_split, BLOCK_K):
        offs_k = k_start + k0 + tl.arange(0, BLOCK_K)
        a = tl.load(a_ptr + offs_m[:, None] * K + offs_k[None, :], mask=m_mask[:, None], other=0.0)
        b = tl.load(b_ptr + offs_k[:, None] * N + offs_n[None, :])
        acc = tl.dot(a, b, acc, out_dtype=tl.float32)
    tl.store(c_ptr + (offs_m[:, None] * SPLIT_K + pid_k) * N + offs_n[None, :], acc, mask=m_mask[:, None])


@triton.jit
def _mhc_reduce_sinkhorn_rmsnorm_highT_kernel(
    res_ptr,  # [T, 4, H] bf16
    part_mix_ptr,  # [T, SPLIT_K, 32] fp32
    sq_ptr,  # [T] fp32
    scale_ptr,  # [3] fp32
    base_ptr,  # [24] fp32
    norm_w_ptr,  # [H] bf16
    post_out_ptr,  # [T, 4] fp32
    comb_out_ptr,  # [T, 4, 4] fp32
    y_out_ptr,  # [T, H] bf16
    T,
    rms_eps,
    hc_eps,
    H: tl.constexpr,
    SPLIT_K: tl.constexpr,
    SINKHORN_ITERS: tl.constexpr,
):
    row = tl.program_id(0)
    if row >= T:
        return
    sq = tl.load(sq_ptr + row)
    inv_r = tl.rsqrt(sq / (4.0 * H) + rms_eps)
    s0 = tl.load(scale_ptr + 0)
    s1 = tl.load(scale_ptr + 1)
    s2 = tl.load(scale_ptr + 2)

    sk = tl.arange(0, SPLIT_K)
    n = tl.arange(0, 32)
    pm = tl.load(part_mix_ptr + (row * SPLIT_K + sk[:, None]) * 32 + n[None, :])
    mix = tl.sum(pm, axis=0)
    base_v = tl.load(base_ptr + n, mask=n < 24, other=0.0)

    pre_v = tl.sigmoid(mix * inv_r * s0 + base_v) + hc_eps
    post_v = 2.0 * tl.sigmoid(mix * inv_r * s1 + base_v)

    tl.store(post_out_ptr + row * 4 + 0, tl.sum(tl.where(n == 4, post_v, 0.0), axis=0))
    tl.store(post_out_ptr + row * 4 + 1, tl.sum(tl.where(n == 5, post_v, 0.0), axis=0))
    tl.store(post_out_ptr + row * 4 + 2, tl.sum(tl.where(n == 6, post_v, 0.0), axis=0))
    tl.store(post_out_ptr + row * 4 + 3, tl.sum(tl.where(n == 7, post_v, 0.0), axis=0))

    pr0 = tl.sum(tl.where(n == 0, pre_v, 0.0), axis=0)
    pr1 = tl.sum(tl.where(n == 1, pre_v, 0.0), axis=0)
    pr2 = tl.sum(tl.where(n == 2, pre_v, 0.0), axis=0)
    pr3 = tl.sum(tl.where(n == 3, pre_v, 0.0), axis=0)

    ij = tl.arange(0, 16)
    pm16 = tl.load(part_mix_ptr + (row * SPLIT_K + sk[:, None]) * 32 + (8 + ij)[None, :])
    raw = tl.sum(pm16, axis=0) * inv_r * s2 + tl.load(base_ptr + 8 + ij)
    cl = tl.reshape(raw, (4, 4))
    c_max = tl.max(cl, axis=1)[:, None]
    c_exp = tl.exp(cl - c_max)
    cm = c_exp / tl.sum(c_exp, axis=1)[:, None] + hc_eps
    cm = cm / (tl.sum(cm, axis=0)[None, :] + hc_eps)
    for _ in range(SINKHORN_ITERS - 1):
        cm = cm / (tl.sum(cm, axis=1)[:, None] + hc_eps)
        cm = cm / (tl.sum(cm, axis=0)[None, :] + hc_eps)
    tl.store(comb_out_ptr + row * 16 + ij, tl.reshape(cm, (16,)))

    r_row = res_ptr + row * (4 * H)
    ho = tl.arange(0, H)
    r0 = tl.load(r_row + 0 * H + ho).to(tl.float32)
    r1 = tl.load(r_row + 1 * H + ho).to(tl.float32)
    r2 = tl.load(r_row + 2 * H + ho).to(tl.float32)
    r3 = tl.load(r_row + 3 * H + ho).to(tl.float32)
    h_pre = (pr0 * r0 + pr1 * r1 + pr2 * r2 + pr3 * r3).to(tl.bfloat16).to(tl.float32)
    inv_rms = tl.rsqrt(tl.sum(h_pre * h_pre, axis=0) / H + rms_eps)
    nw = tl.load(norm_w_ptr + ho).to(tl.float32)
    tl.store(y_out_ptr + row * H + ho, (h_pre * inv_rms * nw).to(tl.bfloat16))


def fused_mhc_post_pre_rmsnorm_cube_splitk(
    x: torch.Tensor,
    res: torch.Tensor,
    post: torch.Tensor,
    comb: torch.Tensor,
    fn_kn32: torch.Tensor,
    scale: torch.Tensor,
    base: torch.Tensor,
    norm_w: torch.Tensor,
    rms_eps: float = 1e-5,
    hc_eps: float = 1e-6,
    sinkhorn_iters: int = 20,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """3-kernel Cube Split-K fused mHC for medium/high concurrency (T=13..192)."""
    T, H = x.shape
    bm = 32 if T <= 64 else 64
    num_m = triton.cdiv(T, bm)
    split_k = 8
    res2 = torch.empty_like(res)
    sq_out = torch.empty((T,), dtype=torch.float32, device=x.device)
    part_mix = torch.empty((T, split_k, 32), dtype=torch.float32, device=x.device)
    post2 = torch.empty((T, 4), dtype=torch.float32, device=x.device)
    comb2 = torch.empty((T, 4, 4), dtype=torch.float32, device=x.device)
    y = torch.empty((T, H), dtype=x.dtype, device=x.device)

    _mhc_post_sq_highT_kernel[(T,)](x, res, post, comb, res2, sq_out, T, H=H, BLOCK_H=1024)
    _mhc_cube_splitk_kernel[(num_m * split_k,)](
        res2.view(T, 4 * H), fn_kn32, part_mix, T, K=4 * H, N=32, BLOCK_M=bm, BLOCK_K=128, SPLIT_K=split_k
    )
    _mhc_reduce_sinkhorn_rmsnorm_highT_kernel[(T,)](
        res2,
        part_mix,
        sq_out,
        scale,
        base,
        norm_w,
        post2,
        comb2,
        y,
        T,
        rms_eps,
        hc_eps,
        H=H,
        SPLIT_K=split_k,
        SINKHORN_ITERS=sinkhorn_iters,
    )
    return res2, post2.unsqueeze(-1), comb2, y


def _glm5next_mhc_post_pre_rmsnorm_impl(
    x: torch.Tensor,
    residual: torch.Tensor,
    post: torch.Tensor,
    comb: torch.Tensor,
    hc_fn_fp32: torch.Tensor,
    hc_fn_bf16: torch.Tensor,
    hc_fn_kn32: torch.Tensor,
    hc_scale: torch.Tensor,
    hc_base: torch.Tensor,
    norm_weight: torch.Tensor,
    rms_eps: float,
    hc_eps: float,
    sinkhorn_iters: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Fuse deferred mixing and normalization for eligible A3 Flash layers."""
    if not 0 < x.shape[0] <= MAX_MHC_TOKENS:
        # A compiled graph also receives long prefills. The caller already
        # checked the stream count, post factor and RMSNorm contract.
        mixed = torch.ops._C_ascend.npu_hc_post(
            x.unsqueeze(0), residual.unsqueeze(0), post.squeeze(-1).unsqueeze(0), comb.unsqueeze(0)
        ).squeeze(0)
        layer_input, next_post, next_comb = torch.ops._C_ascend.npu_hc_pre_v2(
            mixed, hc_fn_fp32, hc_scale, hc_base, 4, sinkhorn_iters, rms_eps, hc_eps
        )
        y, _ = torch_npu.npu_rms_norm(layer_input, norm_weight, epsilon=rms_eps)
        return mixed, next_post.unsqueeze(-1), next_comb, y

    if x.shape[0] <= _SPLITK_MAX_TOKENS:
        launch = fused_mhc_post_pre_rmsnorm_splitk
        weight = hc_fn_bf16
    else:
        launch = fused_mhc_post_pre_rmsnorm_cube_splitk
        weight = hc_fn_kn32
    return launch(
        x.contiguous(),
        residual.contiguous(),
        post.squeeze(-1).contiguous(),
        comb.contiguous(),
        weight,
        hc_scale,
        hc_base,
        norm_weight,
        rms_eps=rms_eps,
        hc_eps=hc_eps,
        sinkhorn_iters=sinkhorn_iters,
    )


def _glm5next_mhc_post_pre_rmsnorm_fake(
    x: torch.Tensor,
    residual: torch.Tensor,
    post: torch.Tensor,
    comb: torch.Tensor,
    hc_fn_fp32: torch.Tensor,
    hc_fn_bf16: torch.Tensor,
    hc_fn_kn32: torch.Tensor,
    hc_scale: torch.Tensor,
    hc_base: torch.Tensor,
    norm_weight: torch.Tensor,
    rms_eps: float,
    hc_eps: float,
    sinkhorn_iters: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    T = x.shape[0]
    return (
        torch.empty_like(residual),
        torch.empty((T, 4, 1), dtype=torch.float32, device=x.device),
        torch.empty((T, 4, 4), dtype=torch.float32, device=x.device),
        torch.empty_like(x),
    )


direct_register_custom_op(
    op_name="glm5next_mhc_post_pre_rmsnorm",
    op_func=_glm5next_mhc_post_pre_rmsnorm_impl,
    mutates_args=[],
    fake_impl=_glm5next_mhc_post_pre_rmsnorm_fake,
)
