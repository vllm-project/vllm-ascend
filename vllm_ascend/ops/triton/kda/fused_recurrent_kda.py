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

from vllm.triton_utils import tl, triton


@triton.heuristics(
    {
        "USE_INITIAL_STATE": lambda args: args["h0"] is not None,
        "IS_VARLEN": lambda args: args["cu_seqlens"] is not None,
        "IS_CONTINUOUS_BATCHING": lambda args: args["ssm_state_indices"] is not None,
        "IS_SPEC_DECODING": lambda args: args["num_accepted_tokens"] is not None,
        "HAS_G_BIAS": lambda args: bool(args.get("COMPUTE_GATE", False)) and args.get("g_bias") is not None,
    }
)
@triton.jit(do_not_specialize=["N", "T", "scale", "lower_bound"])
def fused_recurrent_gated_delta_rule_fwd_kernel(
    q,
    k,
    v,
    g,
    beta,
    o,
    h0,
    ht,
    cu_seqlens,
    ssm_state_indices,
    num_accepted_tokens,
    scale,
    N: tl.int64,  # num of sequences
    T: tl.int64,  # num of tokens
    B: tl.constexpr,
    H: tl.constexpr,
    HV: tl.constexpr,
    K: tl.constexpr,
    V: tl.constexpr,
    BK: tl.constexpr,
    BV: tl.constexpr,
    stride_init_state_token: tl.constexpr,
    stride_final_state_token: tl.constexpr,
    stride_indices_seq: tl.constexpr,
    stride_indices_tok: tl.constexpr,
    USE_INITIAL_STATE: tl.constexpr,  # whether to use initial state
    INPLACE_FINAL_STATE: tl.constexpr,  # whether to store final state inplace
    IS_BETA_HEADWISE: tl.constexpr,  # whether beta is headwise vector or scalar,
    USE_QK_L2NORM_IN_KERNEL: tl.constexpr,
    IS_VARLEN: tl.constexpr,
    IS_CONTINUOUS_BATCHING: tl.constexpr,
    IS_SPEC_DECODING: tl.constexpr,
    IS_KDA: tl.constexpr,
    a_log=None,
    g_bias=None,
    lower_bound=-5.0,
    COMPUTE_GATE: tl.constexpr = False,
    HAS_G_BIAS: tl.constexpr = False,
    SIGMOID_BETA: tl.constexpr = False,
):
    i_k, i_v, i_nh = tl.program_id(0), tl.program_id(1), tl.program_id(2)
    i_n, i_hv = i_nh // HV, i_nh % HV
    i_h = i_hv // (HV // H)
    if IS_VARLEN:
        bos, eos = (
            tl.load(cu_seqlens + i_n).to(tl.int64),
            tl.load(cu_seqlens + i_n + 1).to(tl.int64),
        )
        all = T
        T = eos - bos
    else:
        bos, eos = i_n * T, i_n * T + T
        all = B * T

    if T == 0:
        return

    HAS_K_MASK: tl.constexpr = K != BK
    HAS_V_MASK: tl.constexpr = (V % BV) != 0

    o_k = i_k * BK + tl.arange(0, BK)
    o_v = i_v * BV + tl.arange(0, BV)

    p_q = q + (bos * H + i_h) * K + o_k
    p_k = k + (bos * H + i_h) * K + o_k
    p_v = v + (bos * HV + i_hv) * V + o_v
    if IS_BETA_HEADWISE:
        p_beta = beta + (bos * HV + i_hv) * V + o_v
    else:
        p_beta = beta + bos * HV + i_hv

    if not IS_KDA:
        p_g = g + bos * HV + i_hv
    else:
        p_gk = g + (bos * HV + i_hv) * K + o_k

    p_o = o + ((i_k * all + bos) * HV + i_hv) * V + o_v

    mask_k = o_k < K
    mask_v = o_v < V
    mask_h = mask_v[:, None] & mask_k[None, :]

    if COMPUTE_GATE:
        b_exp_a = tl.exp(tl.load(a_log + i_hv).to(tl.float32))
        if HAS_G_BIAS:
            if HAS_K_MASK:
                b_g_bias = tl.load(g_bias + i_hv * K + o_k, mask=mask_k, other=0.0).to(tl.float32)
            else:
                b_g_bias = tl.load(g_bias + i_hv * K + o_k).to(tl.float32)

    b_h = tl.zeros([BV, BK], dtype=tl.float32)
    if USE_INITIAL_STATE:
        if IS_CONTINUOUS_BATCHING:
            if IS_SPEC_DECODING:
                i_t = tl.load(num_accepted_tokens + i_n).to(tl.int64) - 1
            else:
                i_t = 0
            state_idx = tl.load(ssm_state_indices + i_n * stride_indices_seq + i_t * stride_indices_tok).to(tl.int64)
            if state_idx <= 0:
                return
            p_h0 = h0 + state_idx * stride_init_state_token
        else:
            p_h0 = h0 + bos * stride_init_state_token
        p_h0 = p_h0 + i_hv * V * K + o_v[:, None] * K + o_k[None, :]
        if HAS_K_MASK or HAS_V_MASK:
            b_h += tl.load(p_h0, mask=mask_h, other=0.0).to(tl.float32)
        else:
            b_h += tl.load(p_h0).to(tl.float32)

    for i_t in range(0, T):
        if HAS_K_MASK:
            b_q = tl.load(p_q, mask=mask_k, other=0.0).to(tl.float32)
            b_k = tl.load(p_k, mask=mask_k, other=0.0).to(tl.float32)
        else:
            b_q = tl.load(p_q).to(tl.float32)
            b_k = tl.load(p_k).to(tl.float32)

        if HAS_V_MASK:
            b_v = tl.load(p_v, mask=mask_v, other=0.0).to(tl.float32)
        else:
            b_v = tl.load(p_v).to(tl.float32)

        if USE_QK_L2NORM_IN_KERNEL:
            b_q = b_q * tl.rsqrt(tl.sum(b_q * b_q) + 1e-6)
            b_k = b_k * tl.rsqrt(tl.sum(b_k * b_k) + 1e-6)
        b_q = b_q * scale
        if not IS_KDA:
            b_g = tl.load(p_g).to(tl.float32)
            b_h *= tl.exp(b_g)
        else:
            if HAS_K_MASK:
                b_gk = tl.load(p_gk, mask=mask_k, other=0.0).to(tl.float32)
            else:
                b_gk = tl.load(p_gk).to(tl.float32)
            if COMPUTE_GATE:
                if HAS_G_BIAS:
                    b_gk = b_gk + b_g_bias
                b_gk = lower_bound * tl.sigmoid(b_exp_a * b_gk)
            b_exp_gk = tl.exp(b_gk)
            b_h *= b_exp_gk[None, :]
        b_v -= tl.sum(b_h * b_k[None, :], 1)
        if IS_BETA_HEADWISE:
            if HAS_V_MASK:
                b_beta = tl.load(p_beta, mask=mask_v, other=0.0).to(tl.float32)
            else:
                b_beta = tl.load(p_beta).to(tl.float32)
        else:
            b_beta = tl.load(p_beta).to(tl.float32)
        if SIGMOID_BETA:
            b_beta = tl.sigmoid(b_beta)
        b_v *= b_beta
        b_h += b_v[:, None] * b_k[None, :]
        b_o = tl.sum(b_h * b_q[None, :], 1)
        if HAS_V_MASK:
            tl.store(p_o, b_o.to(p_o.dtype.element_ty), mask=mask_v)
        else:
            tl.store(p_o, b_o.to(p_o.dtype.element_ty))

        if INPLACE_FINAL_STATE and IS_CONTINUOUS_BATCHING:
            final_state_idx = tl.load(ssm_state_indices + i_n * stride_indices_seq + i_t * stride_indices_tok).to(
                tl.int64
            )
            if final_state_idx > 0:
                p_ht = ht + final_state_idx * stride_final_state_token
                p_ht = p_ht + i_hv * V * K + o_v[:, None] * K + o_k[None, :]
                if HAS_K_MASK or HAS_V_MASK:
                    tl.store(p_ht, b_h.to(p_ht.dtype.element_ty), mask=mask_h)
                else:
                    tl.store(p_ht, b_h.to(p_ht.dtype.element_ty))
        else:
            p_ht = ht + (bos + i_t) * stride_final_state_token
            p_ht = p_ht + i_hv * V * K + o_v[:, None] * K + o_k[None, :]
            if HAS_K_MASK or HAS_V_MASK:
                tl.store(p_ht, b_h.to(p_ht.dtype.element_ty), mask=mask_h)
            else:
                tl.store(p_ht, b_h.to(p_ht.dtype.element_ty))

        p_q += H * K
        p_k += H * K
        p_o += HV * V
        p_v += HV * V
        if not IS_KDA:
            p_g += HV
        else:
            p_gk += HV * K
        p_beta += HV * (V if IS_BETA_HEADWISE else 1)
