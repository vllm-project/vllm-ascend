# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
"""Ascend single-token GDP decode, adapted from vllm-project/vllm#69214."""

import torch
from vllm.triton_utils import tl, triton


@triton.jit
def _softplus(x):
    z = tl.exp(-tl.abs(x))
    # On Ascend, even log1p can lose small tails amplified by exp(A_log).
    # Below 1/32 the fourth-order series has absolute error at most z**5 / 5.
    tail = z * (1.0 + z * (-0.5 + z * (1.0 / 3.0 - 0.25 * z)))
    return tl.maximum(x, 0.0) + tl.where(z < 0.03125, tail, tl.log(1.0 + z))


@triton.jit
def _gdp_decode_kernel(
    conv_ptr,
    b_ptr,
    a_ptr,
    log_ptr,
    bias_ptr,
    state_ptr,
    out_ptr,
    indices_ptr,
    stride_conv: tl.constexpr,
    stride_b: tl.constexpr,
    stride_a: tl.constexpr,
    stride_log: tl.constexpr,
    stride_bias: tl.constexpr,
    stride_slot: tl.constexpr,
    stride_head: tl.constexpr,
    stride_value: tl.constexpr,
    stride_out: tl.constexpr,
    stride_indices: tl.constexpr,
    M: tl.constexpr,
    H: tl.constexpr,
    HV: tl.constexpr,
    K: tl.constexpr,
    V: tl.constexpr,
    BK: tl.constexpr,
    BV: tl.constexpr,
):
    pid = tl.program_id(0)
    token = (pid // HV).to(tl.int64)
    head = pid % HV
    group = head // (HV // H)
    rows = tl.program_id(1) * BV + tl.arange(0, BV)
    valid = rows < V
    dest = out_ptr + token * stride_out + head * V + rows
    slot = tl.load(indices_ptr + token * stride_indices).to(tl.int64)
    if slot <= 0:
        tl.store(dest, tl.zeros((BV,), dtype=out_ptr.dtype.element_ty), mask=valid)
    else:
        cols = tl.arange(0, BK)
        mask = valid[:, None] & (cols[None, :] < K)
        base = state_ptr + slot * stride_slot + head * stride_head
        tile = base + rows[:, None] * stride_value + cols[None, :]
        state = tl.load(tile, mask=mask, other=0.0).to(tl.float32)

        # Decay once per real token, before the first virtual update.
        x = tl.load(a_ptr + token * stride_a + head).to(tl.float32)
        x += tl.load(bias_ptr + head * stride_bias).to(tl.float32)
        softplus = _softplus(x)
        state *= tl.exp(-tl.exp(tl.load(log_ptr + head * stride_log).to(tl.float32)) * softplus)

        values = conv_ptr + token * stride_conv
        keys = values + M * HV * V + group * K
        for step in tl.static_range(M):
            v = tl.load(values + (step * HV + head) * V + rows, mask=valid, other=0.0).to(tl.float32)
            k = tl.load(keys + step * H * K + cols, mask=cols < K, other=0.0).to(tl.float32)
            k = k / tl.sqrt(tl.sum(k * k, 0) + 1e-6)
            beta = tl.sigmoid(tl.load(b_ptr + token * stride_b + step * HV + head).to(tl.float32))
            error = v - tl.sum(state * k[None, :], 1)
            state += (beta * error)[:, None] * k[None, :]

        q = tl.load(keys + M * H * K + cols, mask=cols < K, other=0.0).to(tl.float32)
        q = q / tl.sqrt(tl.sum(q * q, 0) + 1e-6)
        result = tl.sum(state * (q * K**-0.5)[None, :], 1)
        tl.store(dest, result.to(out_ptr.dtype.element_ty), mask=valid)
        tl.store(tile, state.to(state_ptr.dtype.element_ty), mask=mask)


def fused_recurrent_gated_delta_product(
    conv_out: torch.Tensor,
    b: torch.Tensor,
    a: torch.Tensor,
    A_log: torch.Tensor,
    dt_bias: torch.Tensor,
    ssm_state: torch.Tensor,
    out: torch.Tensor,
    *,
    num_householder: int,
    num_groups: int,
    num_heads: int,
    state_dim: int,
    head_dim: int,
    ssm_state_indices: torch.Tensor,
) -> None:
    """Update distinct positive cache slots in place and write out[:T].

    Rows pack M values, M grouped keys and one grouped query. Nonpositive
    slots produce zero. Warm up with the capture layouts and keep addresses
    fixed across replays, including the device-resident slot table.
    """
    m, groups, heads, k, v = num_householder, num_groups, num_heads, state_dim, head_dim
    tokens = conv_out.shape[0]
    assert min(m, groups, heads, k, v) > 0 and heads % groups == 0
    assert conv_out.shape[1] == m * heads * v + (m + 1) * groups * k
    assert conv_out.stride(1) == b.stride(1) == a.stride(1) == 1
    assert A_log.shape == (heads,) and dt_bias.shape == (heads,)
    assert out.shape[0] >= tokens and out.shape[1:] == (heads, v) and out.is_contiguous()
    assert ssm_state.stride(-1) == 1 and ssm_state.shape[1:] == (heads, v, k)
    if tokens == 0:
        return

    # Bound one FP32 state tile to 32 KiB, leaving room for update temporaries.
    bk = triton.next_power_of_2(k)
    bv = min(32, triton.next_power_of_2(v), (32 * 1024) // (4 * bk))
    if bv == 0:
        raise ValueError("GDP requires a key row that fits in a 32 KiB FP32 tile")
    grid = (tokens * heads, triton.cdiv(v, bv))
    _gdp_decode_kernel[grid](
        conv_out,
        b,
        a,
        A_log,
        dt_bias,
        ssm_state,
        out,
        ssm_state_indices,
        conv_out.stride(0),
        b.stride(0),
        a.stride(0),
        A_log.stride(0),
        dt_bias.stride(0),
        ssm_state.stride(0),
        ssm_state.stride(1),
        ssm_state.stride(2),
        out.stride(0),
        ssm_state_indices.stride(0),
        m,
        groups,
        heads,
        k,
        v,
        bk,
        bv,
    )
