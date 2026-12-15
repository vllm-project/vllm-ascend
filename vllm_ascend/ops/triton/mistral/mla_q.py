# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""Mistral Large 4 MLA query preparation for BF16 decode."""

import torch
from vllm.triton_utils import tl, triton

_NOPE_DIM = 64
_ROPE_DIM = 64
_MAX_FUSED_TOKENS = 16
_MAX_LOCAL_HEADS = 64


@triton.jit
def _round_bf16(value):
    bits = value.to(tl.uint32, bitcast=True)
    rounded = (bits + 0x7FFF + ((bits >> 16) & 1)) & 0xFFFF0000
    return rounded.to(tl.float32, bitcast=True)


@triton.jit
def _ssmax_split_rope(
    query,
    log_positions,
    weight,
    bias,
    cos,
    sin,
    nope,
    pe,
    HEADS: tl.constexpr,
    COS_STRIDE: tl.constexpr,
    SIN_STRIDE: tl.constexpr,
    NOPE_DIM: tl.constexpr,
    ROPE_DIM: tl.constexpr,
):
    row = tl.program_id(0)
    token = row // HEADS
    head = row % HEADS
    log_pos = _round_bf16(tl.load(log_positions + token).to(tl.float32))
    slope = _round_bf16(tl.load(weight + head).to(tl.float32))
    intercept = _round_bf16(tl.load(bias + head).to(tl.float32))
    # Keep the original BF16 rounding after each SSMax operation.
    scale = _round_bf16(_round_bf16(log_pos * slope) + intercept)

    source = query + row * (NOPE_DIM + ROPE_DIM)
    lane = tl.arange(0, NOPE_DIM)
    content = _round_bf16(tl.load(source + lane).to(tl.float32) * scale)
    tl.store(nope + row * NOPE_DIM + lane, content)

    rope_half_dim: tl.constexpr = ROPE_DIM // 2
    pair = tl.arange(0, rope_half_dim)
    rope = source + NOPE_DIM
    even = tl.load(rope + 2 * pair).to(tl.float32)
    odd = tl.load(rope + 2 * pair + 1).to(tl.float32)
    c = tl.load(cos + token * COS_STRIDE + pair).to(tl.float32)
    s = tl.load(sin + token * SIN_STRIDE + pair).to(tl.float32)
    # npu_interleave_rope consumes adjacent pairs and writes split halves.
    rotated_even = _round_bf16(even * c - odd * s)
    rotated_odd = _round_bf16(odd * c + even * s)
    tl.store(pe + row * ROPE_DIM + pair, _round_bf16(rotated_even * scale))
    tl.store(pe + row * ROPE_DIM + rope_half_dim + pair, _round_bf16(rotated_odd * scale))


def try_ssmax_split_rope(
    query: torch.Tensor,
    log_positions: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor,
    cos: torch.Tensor | None,
    sin: torch.Tensor | None,
) -> tuple[torch.Tensor, torch.Tensor] | None:
    """Fuse an A5 MLA query with 64 NoPE and 64 RoPE lanes, or fall back."""
    tokens, heads, _ = query.shape
    if (
        query.dtype != torch.bfloat16
        or not query.is_contiguous()
        or not 0 < tokens <= _MAX_FUSED_TOKENS
        or not 0 < heads <= _MAX_LOCAL_HEADS
        or not all(
            x.is_contiguous() and x.dtype in (torch.float32, torch.bfloat16) for x in (log_positions, weight, bias)
        )
        or cos is None
        or sin is None
        or not all(
            x.shape[0] == tokens and x.shape[-1] == _ROPE_DIM and x.stride(-1) == 1 and x.dtype == query.dtype
            for x in (cos, sin)
        )
    ):
        return None

    nope = query.new_empty((tokens, heads, _NOPE_DIM))
    pe = query.new_empty((tokens, heads, _ROPE_DIM))
    _ssmax_split_rope[(tokens * heads,)](
        query,
        log_positions,
        weight,
        bias,
        cos,
        sin,
        nope,
        pe,
        heads,
        cos.stride(0),
        sin.stride(0),
        NOPE_DIM=_NOPE_DIM,
        ROPE_DIM=_ROPE_DIM,
        enable_fp_fusion=False,
    )
    return nope, pe
