# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Prepare packed tree Verify inputs once for all value heads and tiles."""

import torch
from vllm.triton_utils import tl, triton

from vllm_ascend.device.hardware_profile import get_current_hardware_profile
from vllm_ascend.ops.triton.gdn import RECOVERSSM_HEAD_DIM, RECOVERSSM_QK_NORM_EPS, RECOVERSSM_SOFTPLUS_THRESHOLD
from vllm_ascend.ops.triton.spec_decode.tree import GROUPED_VALUE_HEADS_PER_KEY

_QK_NORM_EPS = tl.constexpr(RECOVERSSM_QK_NORM_EPS)
_SOFTPLUS_THRESHOLD = tl.constexpr(RECOVERSSM_SOFTPLUS_THRESHOLD)

# Normalize 32 vectors per tile and match the existing fused GDN gating tile.
_NORM_ROWS = 32
_GATE_ROWS = 64
_GATE_HEADS = 8


@triton.jit(do_not_specialize=["tokens", "norm_blocks"])
def _prepare_tree_verify_kernel(
    qkv_ptr,
    a_ptr,
    b_ptr,
    a_log_ptr,
    dt_bias_ptr,
    q_ptr,
    k_ptr,
    g_ptr,
    beta_ptr,
    tokens,
    norm_blocks,
    HK: tl.constexpr,
    HV: tl.constexpr,
    DIM: tl.constexpr,
    NORM_ROWS: tl.constexpr,
    GATE_ROWS: tl.constexpr,
    GATE_HEADS: tl.constexpr,
):
    pid = tl.program_id(0)
    # One program per tile of Q or K, independent of the number of V tiles.
    if pid < 2 * norm_blocks:
        row = (pid % norm_blocks) * NORM_ROWS + tl.arange(0, NORM_ROWS)
        col = tl.arange(0, DIM)
        head = row % HK + (pid // norm_blocks) * HK
        src = ((row // HK) * (2 * HK + HV) + head)[:, None] * DIM + col[None, :]
        dst = row[:, None] * DIM + col[None, :]
        mask = row[:, None] < tokens * HK
        x = tl.load(qkv_ptr + src, mask, other=0.0).to(tl.float32)
        y = x * tl.rsqrt(tl.sum(x * x, 1) + _QK_NORM_EPS)[:, None]
        if pid < norm_blocks:
            tl.store(q_ptr + dst, y, mask)
        else:
            tl.store(k_ptr + dst, y, mask)
    else:
        # Same softplus threshold and output dtypes as fused_gdn_gating.
        tile = pid - 2 * norm_blocks
        h = (tile % (HV // GATE_HEADS)) * GATE_HEADS + tl.arange(0, GATE_HEADS)
        t = (tile // (HV // GATE_HEADS)) * GATE_ROWS + tl.arange(0, GATE_ROWS)
        off = t[:, None] * HV + h[None, :]
        valid = t[:, None] < tokens
        av = tl.load(a_ptr + off, valid, other=0.0).to(tl.float32)
        bv = tl.load(b_ptr + off, valid, other=0.0).to(tl.float32)
        bias = tl.load(dt_bias_ptr + h).to(tl.float32)
        log_scale = tl.load(a_log_ptr + h).to(tl.float32)
        z = av + bias[None, :]
        softplus = tl.where(z <= _SOFTPLUS_THRESHOLD, tl.log(1.0 + tl.exp(z)), z)
        tl.store(g_ptr + off, -tl.exp(log_scale[None, :]) * softplus, valid)
        tl.store(beta_ptr + off, tl.sigmoid(bv), valid)


def prepare_tree_verify(
    qkv: torch.Tensor,
    a: torch.Tensor,
    b: torch.Tensor,
    a_log: torch.Tensor,
    dt_bias: torch.Tensor,
    num_k_heads: int,
    num_v_heads: int,
    head_dim: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor] | None:
    """Return normalized Q/K, values and gates, or decline before allocating.

    Only pure tree decode has projections in the same token order as QKV.
    The following Verify launch is the synchronization point for all consumers.
    """
    hk, hv = num_k_heads, num_v_heads
    if (
        head_dim != RECOVERSSM_HEAD_DIM
        or hk <= 0
        or hv != GROUPED_VALUE_HEADS_PER_KEY * hk
        or hv % _GATE_HEADS
        or qkv.ndim != 2
        or qkv.shape[1] != (2 * hk + hv) * head_dim
        or qkv.shape[0] == 0
        or a.shape != (qkv.shape[0], hv)
        or b.shape != a.shape
        or a_log.shape != (hv,)
        or dt_bias.shape != (hv,)
        or qkv.dtype != torch.bfloat16
        or a.dtype != qkv.dtype
        or b.dtype != qkv.dtype
        or a_log.dtype != torch.float32
        or dt_bias.dtype not in (torch.float32, torch.bfloat16)
        or any(x.device != qkv.device or not x.is_contiguous() for x in (qkv, a, b, a_log, dt_bias))
    ):
        return None
    tokens = qkv.shape[0]
    q = qkv.new_empty((1, tokens, hk, head_dim))
    k = torch.empty_like(q)
    v = qkv[:, 2 * hk * head_dim :].view(1, tokens, hv, head_dim)
    g = a.new_empty((1, tokens, hv), dtype=torch.float32)
    beta = b.new_empty((1, tokens, hv))
    norm_blocks = triton.cdiv(tokens * hk, _NORM_ROWS)
    grid = (2 * norm_blocks + triton.cdiv(tokens, _GATE_ROWS) * (hv // _GATE_HEADS),)
    _prepare_tree_verify_kernel[grid](
        qkv,
        a,
        b,
        a_log,
        dt_bias,
        q,
        k,
        g,
        beta,
        tokens,
        norm_blocks,
        hk,
        hv,
        head_dim,
        _NORM_ROWS,
        _GATE_ROWS,
        _GATE_HEADS,
    )
    # A dense copy can amortize repeated strided reads on wide trees.
    # Use the captured token count without reading any device metadata.
    min_tokens = get_current_hardware_profile().gdn_tree_contiguous_v_min_tokens
    if min_tokens is not None and tokens >= min_tokens:
        v = v.contiguous()
    return q, k, v, g, beta
