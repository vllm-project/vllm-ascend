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

from vllm_ascend.ops.triton.triton_utils import get_aicore_num

from .utils import prepare_chunk_indices, safe_exp


@triton.heuristics(
    {
        "IS_VARLEN": lambda args: args["cu_seqlens"] is not None,
        "USE_G": lambda args: args["g_cumsum"] is not None,
    }
)
@triton.jit(do_not_specialize=["T", "B", "bh_step", "task_num", "num_core"])
def chunk_scaled_dot_kkt_fwd_kernel(
    k,
    beta,  # [H, B, T]
    g_cumsum,  # [H, B, T]
    A,
    cu_seqlens,
    chunk_indices,
    T,
    B,
    bh_step,
    task_num,
    num_core,
    H: tl.constexpr,
    Hg: tl.constexpr,
    K: tl.constexpr,
    BT: tl.constexpr,
    BK: tl.constexpr,
    IS_VARLEN: tl.constexpr,
    USE_G: tl.constexpr,
):
    bt_stride = B * T
    core_id = tl.program_id(0)

    for task_id in tl.range(core_id, task_num, num_core):
        i_t_i = task_id // bh_step
        i_bh = task_id % bh_step
        i_b, i_h = i_bh // H, i_bh % H
        if IS_VARLEN:
            i_n, i_t = (
                tl.load(chunk_indices + i_t_i * 2).to(tl.int32),
                tl.load(chunk_indices + i_t_i * 2 + 1).to(tl.int32),
            )
            bos, eos = tl.load(cu_seqlens + i_n).to(tl.int32), tl.load(cu_seqlens + i_n + 1).to(tl.int32)
            T = eos - bos
        else:
            bos, eos = i_b * T, i_b * T + T
            i_t = i_t_i
        o_t = tl.arange(0, BT)
        o_t_fp32 = o_t.to(tl.float32)

        p_beta = tl.make_block_ptr(beta + i_h * bt_stride + bos, (T,), (1,), (i_t * BT,), (BT,), (0,))
        b_beta = tl.load(p_beta, boundary_check=(0,))

        # int64 so that bos * stride does not overflow int32 for large batches.
        bos64 = bos.to(tl.int64)
        b_A = tl.zeros([BT, BT], dtype=tl.float32)
        for i_k in range(tl.cdiv(K, BK)):
            p_k = tl.make_block_ptr(
                k + (bos64 * Hg + i_h // (H // Hg)) * K, (T, K), (Hg * K, 1), (i_t * BT, i_k * BK), (BT, BK), (1, 0)
            )
            b_k = tl.load(p_k, boundary_check=(0, 1))
            b_A += tl.dot(b_k, tl.trans(b_k))

        if USE_G:
            p_g = tl.make_block_ptr(g_cumsum + i_h * bt_stride + bos, (T,), (1,), (i_t * BT,), (BT,), (0,))
            b_g = tl.load(p_g, boundary_check=(0,))
            b_g_diff = b_g[:, None] - b_g[None, :]
            b_A *= safe_exp(b_g_diff)

        b_A *= b_beta[:, None]
        b_A = tl.where(o_t_fp32[:, None] > o_t_fp32[None, :], b_A, 0)
        p_A = tl.make_block_ptr(A + (bos64 * H + i_h) * BT, (T, BT), (BT * H, 1), (i_t * BT, 0), (BT, BT), (1, 0))
        tl.store(p_A, b_A.to(p_A.dtype.element_ty), boundary_check=(0, 1))


@triton.jit(do_not_specialize=["T"])
def chunk_scaled_dot_kkt_fwd_kernel_par(
    k,
    beta,  # [B, T, H] (B == 1), T-major, head stride H
    g_cumsum,  # [B, T, H] (B == 1), T-major
    A,
    T,
    H: tl.constexpr,
    Hg: tl.constexpr,
    K: tl.constexpr,
    BT: tl.constexpr,
    G: tl.constexpr,
):
    """Chunk-parallel variant of chunk_scaled_dot_kkt_fwd_kernel.

    The stock kernel runs as a persistent loop over ``num_core`` programs
    (grid ``(num_core,)``), so at short T the per-task fixed cost dominates.
    This variant launches one program per (chunk, head-group) pair -- grid
    ``(T // BT, H // G)`` -- which removes that fixed cost (measured ~2.0x at
    T = 1024 and ~1.26x at T = 2048 on 910B4; neutral or slightly slower at
    T >= 4096, where the A write becomes bandwidth-bound, hence the
    short-sequence-only gate in the wrapper).

    The wrapper only dispatches here when: B == 1, T % BT == 0, T <= 2048,
    single sequence, Hg == H (k is indexed per v-head), H % G == 0,
    K <= 128, and k / beta / g_cumsum are T-major contiguous. Otherwise it
    falls back to the stock kernel unchanged.
    Bit-exact with the stock kernel (verified: diff == 0 at T = 1024 and
    T = 8192).
    """
    i_t = tl.program_id(0)
    i_hg = tl.program_id(1)
    o_t = tl.arange(0, BT)
    for gi in range(G):
        i_h = i_hg * G + gi
        p_k = tl.make_block_ptr(k + i_h * K, (T, K), (Hg * K, 1), (i_t * BT, 0), (BT, K), (1, 0))
        b_k = tl.load(p_k, boundary_check=(0, 1))
        b_A = tl.dot(b_k, tl.trans(b_k))
        p_g = tl.make_block_ptr(g_cumsum + i_h, (T,), (H,), (i_t * BT,), (BT,), (0,))
        b_g = tl.load(p_g, boundary_check=(0,))
        b_A = b_A * safe_exp(b_g[:, None] - b_g[None, :])
        p_beta = tl.make_block_ptr(beta + i_h, (T,), (H,), (i_t * BT,), (BT,), (0,))
        b_beta = tl.load(p_beta, boundary_check=(0,))
        b_A = b_A * b_beta[:, None]
        b_A = tl.where(o_t[:, None] > o_t[None, :], b_A, 0.0)
        p_A = tl.make_block_ptr(A + i_h * BT, (T, BT), (H * BT, 1), (i_t * BT, 0), (BT, BT), (1, 0))
        tl.store(p_A, b_A.to(p_A.dtype.element_ty), boundary_check=(0, 1))


def chunk_scaled_dot_kkt_fwd(
    k: torch.Tensor,
    beta: torch.Tensor,
    g_cumsum: torch.Tensor | None = None,
    cu_seqlens: torch.LongTensor | None = None,
    chunk_indices: torch.Tensor | None = None,
    chunk_size: int = 64,
    output_dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
    r"""
    Compute beta * K * K^T.

    Args:
        k (torch.Tensor):
            The key tensor of shape `[B, T, H, K]`.
        beta (torch.Tensor):
            The beta tensor of shape `[B, T, H]`.
        g (torch.Tensor):
            The cumulative sum of the gate tensor of shape `[B, T, H]`. Default: `None`.
        gk (torch.Tensor):
            The cumulative sum of the gate tensor of shape `[B, T, H, K]` applied to the key tensor. Default: `None`.
        cu_seqlens (torch.LongTensor):
            The cumulative sequence lengths of the input tensor.
            Default: None
        chunk_size (int):
            The chunk size. Default: 64.
        output_dtype (torch.dtype):
            The dtype of the output tensor. Default: `torch.float32`

    Returns:
        beta * K * K^T of shape `[B, T, H, BT]` where `BT` is the chunk size.
    """
    B, T, Hg, K = k.shape

    H = beta.shape[-1]
    BT = chunk_size
    if cu_seqlens is not None and chunk_indices is None:
        chunk_indices = prepare_chunk_indices(cu_seqlens, BT)
    NT = triton.cdiv(T, BT) if cu_seqlens is None else len(chunk_indices)
    A = torch.empty(B, T, H, BT, device=k.device, dtype=output_dtype)

    # Chunk-parallel fast path for single-sequence short T (see kernel
    # docstring). G == 16 at T <= 1024, G == 8 at 1024 < T <= 2048 (tuned on
    # 910B4). beta / g_cumsum are consumed in their native T-major layout, so
    # this path also skips the two per-call permute+contiguous the stock path
    # needs.
    _G = 16 if T <= 1024 else 8
    if (
        B == 1
        and T % BT == 0
        and T <= 2048
        and Hg == H
        and H % _G == 0
        and K <= 128
        and k.is_contiguous()
        and beta.shape == (B, T, H)
        and beta.is_contiguous()
        and g_cumsum is not None
        and g_cumsum.shape == (B, T, H)
        and g_cumsum.is_contiguous()
        and (cu_seqlens is None or cu_seqlens.numel() == 2)
    ):
        chunk_scaled_dot_kkt_fwd_kernel_par[(T // BT, H // _G)](
            k,
            beta,
            g_cumsum,
            A,
            T,
            H=H,
            Hg=Hg,
            K=K,
            BT=BT,
            G=_G,
            num_warps=4,
            num_stages=2,
        )
        return A

    num_core = get_aicore_num()
    bh_step = B * H
    task_num = NT * bh_step

    from vllm_ascend.device.device_op import DeviceOperator

    A = DeviceOperator.chunk_scaled_dot_kkt_fwd(
        num_core=num_core,
        bh_step=bh_step,
        task_num=task_num,
        k=k,
        beta=torch.permute(beta, (2, 0, 1)).contiguous(),
        g_cumsum=torch.permute(g_cumsum, (2, 0, 1)).contiguous(),
        A=A,
        cu_seqlens=cu_seqlens,
        chunk_indices=chunk_indices,
        T=T,
        B=B,
        H=H,
        Hg=Hg,
        K=K,
        BT=BT,
        BK=128,
    )
    return A
