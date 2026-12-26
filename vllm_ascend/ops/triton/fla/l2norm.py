# Adapt from https://github.com/vllm-project/vllm/blob/main/vllm/model_executor/layers/fla/ops/l2norm.py
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# SPDX-FileCopyrightText: Songlin Yang, Yu Zhang
#
# This file contains code copied from the flash-linear-attention project.
# The original source code was licensed under the MIT license and included
# the following copyright notice:
# Copyright (c) 2023-2025, Songlin Yang, Yu Zhang

import torch
from vllm.triton_utils import tl, triton

from vllm_ascend.ops.triton.triton_utils import get_vectorcore_num


@triton.jit(do_not_specialize=["eps", "M", "NUM_CHUNKS"])
def l2norm_fwd_kernel2_loop(X, Y, eps, M, N: tl.constexpr, MBLOCK: tl.constexpr, NUM_CHUNKS):
    base_row = tl.program_id(0) * (NUM_CHUNKS * MBLOCK)
    rindex = tl.arange(0, N)[None, :]

    for chunk in range(NUM_CHUNKS):
        # int64 so that N * row_idx does not overflow int32 for large batches.
        row_idx = (base_row + chunk * MBLOCK + tl.arange(0, MBLOCK)[:, None]).to(tl.int64)
        xmask = row_idx < M

        xs = tl.load(X + (rindex + N * row_idx), mask=xmask, other=0.0).to(tl.float32)
        square = xs * xs
        square_sum = tl.sum(square, 1)[:, None]
        rsqrt = tl.rsqrt(square_sum + eps)

        tl.store(Y + (rindex + N * row_idx), xs * rsqrt, xmask)


def l2norm_fwd(x: torch.Tensor, eps: float = 1e-6, output_dtype: torch.dtype | None = None):
    x_shape_og = x.shape
    x = x.reshape(-1, x.shape[-1])
    # allocate output
    if output_dtype is None:
        y = torch.empty_like(x)
    else:
        y = torch.empty_like(x, dtype=output_dtype)
    assert y.stride(-1) == 1
    T, D = x.shape[0], x.shape[-1]
    # Less than 64KB per feature: enqueue fused kernel
    MAX_FUSED_SIZE = 65536 // x.element_size()
    BD = min(MAX_FUSED_SIZE, triton.next_power_of_2(D))
    if D > BD:
        raise RuntimeError(f"l2norm_fwd: This layer doesn't support feature dim >= 64KB, got {D}.")

    MBLOCK = 69
    # M, N = x.shape
    num_core = get_vectorcore_num()
    main_bs = triton.cdiv(T, num_core)
    num_sub_blocks = triton.cdiv(main_bs, MBLOCK)
    grid = (num_core,)
    l2norm_fwd_kernel2_loop[grid](
        X=x,
        Y=y,
        eps=eps,
        M=T,
        N=D,
        MBLOCK=MBLOCK,
        NUM_CHUNKS=num_sub_blocks,
    )

    return y.view(x_shape_og)


# Fused dual L2 norm: normalizes q and k in a single kernel launch (two
# per-row reductions instead of two kernel launches' worth of fixed cost).
# MBLOCK rows per program; the row mask is elided when M is divisible by
# MBLOCK. Bit-exact with l2norm_fwd applied to each tensor (same fp32
# per-row reduction order).
@triton.jit(do_not_specialize=["eps"])
def l2norm_fwd_kernel_dual_nomask(XQ, XK, YQ, YK, eps, N: tl.constexpr, MBLOCK: tl.constexpr):
    pid = tl.program_id(0)
    rindex = tl.arange(0, N)[None, :]
    # int64 so that N * row does not overflow int32 for large batches.
    row = (pid * MBLOCK + tl.arange(0, MBLOCK)[:, None]).to(tl.int64)
    ptr = rindex + N * row
    xs = tl.load(XQ + ptr).to(tl.float32)
    ss = tl.sum(xs * xs, 1)[:, None]
    r = tl.rsqrt(ss + eps)
    tl.store(YQ + ptr, xs * r)
    xs = tl.load(XK + ptr).to(tl.float32)
    ss = tl.sum(xs * xs, 1)[:, None]
    r = tl.rsqrt(ss + eps)
    tl.store(YK + ptr, xs * r)


@triton.jit(do_not_specialize=["eps", "M"])
def l2norm_fwd_kernel_dual_mask(XQ, XK, YQ, YK, eps, M, N: tl.constexpr, MBLOCK: tl.constexpr):
    pid = tl.program_id(0)
    rindex = tl.arange(0, N)[None, :]
    # int64 so that N * row does not overflow int32 for large batches.
    row = (pid * MBLOCK + tl.arange(0, MBLOCK)[:, None]).to(tl.int64)
    xmask = row < M
    ptr = rindex + N * row
    xs = tl.load(XQ + ptr, mask=xmask, other=0.0).to(tl.float32)
    ss = tl.sum(xs * xs, 1)[:, None]
    r = tl.rsqrt(ss + eps)
    tl.store(YQ + ptr, xs * r, xmask)
    xs = tl.load(XK + ptr, mask=xmask, other=0.0).to(tl.float32)
    ss = tl.sum(xs * xs, 1)[:, None]
    r = tl.rsqrt(ss + eps)
    tl.store(YK + ptr, xs * r, xmask)


def l2norm_fwd_dual(xq: torch.Tensor, xk: torch.Tensor, eps: float = 1e-6):
    r"""Dual L2 norm: normalize q and k in one kernel launch.

    Args:
        xq (torch.Tensor): the query tensor, any shape with a last dim N.
        xk (torch.Tensor): the key tensor, must have the same shape as xq.
        eps (float): epsilon for numerical stability. Default: 1e-6.

    Returns:
        Tuple[torch.Tensor, torch.Tensor]: (yq, yk), each with xq/xk's shape.

    Non-contiguous inputs are made contiguous before the kernel launch (the
    kernels read rows as contiguous); this is a no-op for contiguous inputs.
    """
    sq, sk = xq.shape, xk.shape
    if sq != sk:
        raise ValueError(f"l2norm_fwd_dual: xq {tuple(sq)} and xk {tuple(sk)} must have the same shape")
    xq2 = xq.reshape(-1, sq[-1]).contiguous()
    xk2 = xk.reshape(-1, sk[-1]).contiguous()
    yq = torch.empty_like(xq2)
    yk = torch.empty_like(xk2)
    M, N = xq2.shape
    MBLOCK = 128
    grid = (triton.cdiv(M, MBLOCK),)
    if M % MBLOCK == 0:
        l2norm_fwd_kernel_dual_nomask[grid](xq2, xk2, yq, yk, eps, N=N, MBLOCK=MBLOCK, num_warps=2)
    else:
        l2norm_fwd_kernel_dual_mask[grid](xq2, xk2, yq, yk, eps, M, N=N, MBLOCK=MBLOCK, num_warps=2)
    return yq.view(sq), yk.view(sk)
