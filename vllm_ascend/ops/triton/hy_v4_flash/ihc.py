# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""HY4 iHC decode gate kernels."""

import torch
from vllm.triton_utils import tl, triton

DECODE_CHANNELS = 4

DECODE_HIDDEN_SIZE = 3072

_FUSED_PRE_GATE_BLOCK = 128

_FUSED_PRE_WEIGHT_BLOCK = 1024


@triton.jit(do_not_specialize=["tokens"])
def _ihc_pre_gate_logits_kernel(
    mixes,
    inverse_rms,
    scales,
    bias,
    pre_logits,
    post_logits,
    tokens,
    CHANNELS: tl.constexpr,
    MIX_ROW_STRIDE: tl.constexpr,
    MIX_COL_STRIDE: tl.constexpr,
    BLOCK: tl.constexpr,
):
    offset = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    live = offset < tokens * CHANNELS
    token = offset // CHANNELS
    channel = offset % CHANNELS
    inverse = tl.load(inverse_rms + token, live, 0.0)
    pre = tl.load(mixes + token * MIX_ROW_STRIDE + channel * MIX_COL_STRIDE, live, 0.0)
    post = tl.load(mixes + token * MIX_ROW_STRIDE + (CHANNELS + channel) * MIX_COL_STRIDE, live, 0.0)
    pre_scale = tl.load(scales)
    post_scale = tl.load(scales + 1)
    pre_bias = tl.load(bias + channel, live, 0.0)
    post_bias = tl.load(bias + CHANNELS + channel, live, 0.0)
    # Keep the eager FP32 operation order; launches disable FMA contraction.
    pre = (pre * inverse) * pre_scale + pre_bias
    post = (post * inverse) * post_scale + post_bias
    tl.store(pre_logits + offset, pre, live)
    tl.store(post_logits + offset, post, live)


@triton.jit(do_not_specialize=["tokens"])
def _ihc_pre_weighted_channels_kernel(
    hidden,
    pre_probability,
    post_probability,
    weighted,
    post_gates,
    tokens,
    CHANNELS: tl.constexpr,
    HIDDEN_SIZE: tl.constexpr,
    MAGNITUDE: tl.constexpr,
    EPSILON: tl.constexpr,
    GATE_BLOCK: tl.constexpr,
    BLOCK: tl.constexpr,
):
    offset = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    live = offset < tokens * CHANNELS * HIDDEN_SIZE
    channel_row = offset // HIDDEN_SIZE
    probability = tl.load(pre_probability + channel_row, live, 0.0)
    value = tl.load(hidden + offset, live, 0.0).to(tl.float32)
    tl.store(weighted + offset, (probability + EPSILON) * value, live)
    gate_start = tl.program_id(0) * GATE_BLOCK
    if gate_start < tokens * CHANNELS:
        gate = gate_start + tl.arange(0, GATE_BLOCK)
        gate_live = gate < tokens * CHANNELS
        post_gate_probability = tl.load(post_probability + gate, gate_live, 0.0)
        tl.store(post_gates + gate, MAGNITUDE * post_gate_probability + EPSILON, gate_live)


def fused_ihc_pre_tail(
    hidden: torch.Tensor,
    mixes: torch.Tensor,
    inverse_rms: torch.Tensor,
    scales: torch.Tensor,
    bias: torch.Tensor,
    magnitude: float,
    epsilon: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Fuse decode gate arithmetic while keeping CANN sigmoid and channel sum."""
    tokens, channels, width = hidden.shape
    pre_logits = torch.empty((tokens, channels), dtype=torch.float32, device=hidden.device)
    post_logits = torch.empty_like(pre_logits)
    _ihc_pre_gate_logits_kernel[(triton.cdiv(tokens * channels, _FUSED_PRE_GATE_BLOCK),)](
        mixes,
        inverse_rms,
        scales,
        bias,
        pre_logits,
        post_logits,
        tokens,
        channels,
        mixes.stride(0),
        mixes.stride(1),
        _FUSED_PRE_GATE_BLOCK,
        num_warps=1,
        enable_fp_fusion=False,
    )
    # Preserve the original [tokens, channels] native sigmoid calls. Folding
    # sigmoid or ReduceSum into Triton requires separate numerical validation.
    pre_probability = pre_logits.sigmoid()
    post_probability = post_logits.sigmoid()
    weighted = torch.empty(hidden.shape, dtype=torch.float32, device=hidden.device)
    post_gates = torch.empty_like(post_probability)
    _ihc_pre_weighted_channels_kernel[(triton.cdiv(hidden.numel(), _FUSED_PRE_WEIGHT_BLOCK),)](
        hidden,
        pre_probability,
        post_probability,
        weighted,
        post_gates,
        tokens,
        channels,
        width,
        magnitude,
        epsilon,
        _FUSED_PRE_GATE_BLOCK,
        _FUSED_PRE_WEIGHT_BLOCK,
        num_warps=1,
        enable_fp_fusion=False,
    )
    return torch.sum(weighted, dim=1).to(hidden.dtype), post_gates
