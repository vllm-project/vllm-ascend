# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""Rotate the positional part of a Mistral Large 4 MLA KV projection."""

import torch
from vllm.triton_utils import tl, triton

from .mla_q import _round_bf16

_KV_LORA_RANK = 512
_ROPE_DIM = 64
_MAX_FUSED_TOKENS = 128


@triton.jit
def _slice_k_rope(
    kv,
    cos,
    sin,
    output,
    COS_STRIDE: tl.constexpr,
    SIN_STRIDE: tl.constexpr,
    KV_LORA_RANK: tl.constexpr,
    ROPE_DIM: tl.constexpr,
):
    token = tl.program_id(0)
    rope_half_dim: tl.constexpr = ROPE_DIM // 2
    pair = tl.arange(0, rope_half_dim)
    rope = kv + token * (KV_LORA_RANK + ROPE_DIM) + KV_LORA_RANK
    even = tl.load(rope + 2 * pair).to(tl.float32)
    odd = tl.load(rope + 2 * pair + 1).to(tl.float32)
    c = tl.load(cos + token * COS_STRIDE + pair).to(tl.float32)
    s = tl.load(sin + token * SIN_STRIDE + pair).to(tl.float32)
    # The packed cache expects the split-half output of npu_interleave_rope.
    row = output + token * ROPE_DIM
    tl.store(row + pair, _round_bf16(even * c - odd * s))
    tl.store(row + rope_half_dim + pair, _round_bf16(odd * c + even * s))


def try_slice_k_rope(kv: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor | None:
    """Rotate a [T, 1, 1, 576] KV view using the worker's RoPE tables."""
    tokens = kv.shape[0]
    if (
        not 0 < tokens <= _MAX_FUSED_TOKENS
        or kv.dtype != torch.bfloat16
        or not kv.is_contiguous()
        or any(table.shape[0] != tokens or table.dtype != kv.dtype for table in (cos, sin))
    ):
        return None

    output = kv.new_empty((tokens, 1, 1, _ROPE_DIM))
    _slice_k_rope[(tokens,)](
        kv,
        cos,
        sin,
        output,
        cos.stride(0),
        sin.stride(0),
        KV_LORA_RANK=_KV_LORA_RANK,
        ROPE_DIM=_ROPE_DIM,
        enable_fp_fusion=False,
    )
    return output
