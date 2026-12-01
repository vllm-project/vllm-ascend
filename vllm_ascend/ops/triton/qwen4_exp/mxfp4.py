# SPDX-License-Identifier: Apache-2.0
"""Static per-channel E2M1 value quantization for Qwen QSA."""

import torch
from vllm.triton_utils import tl, triton


@triton.jit
def _e2m1_rne(x):
    # Adjacent E2M1 levels are 0, .5, 1, 1.5, 2, 3, 4 and 6.
    # At an exact midpoint choose the level whose low mantissa bit is zero.
    a = tl.abs(x)
    code = (a > 0.25).to(tl.uint8) + (a >= 0.75).to(tl.uint8)
    code += (a > 1.25).to(tl.uint8) + (a >= 1.75).to(tl.uint8)
    code += (a > 2.5).to(tl.uint8) + (a >= 3.5).to(tl.uint8) + (a > 5.0).to(tl.uint8)
    sign = ((x.to(tl.uint32, bitcast=True) >> 28) & 8).to(tl.uint8)
    return sign | code


@triton.jit
def _pack_static_value(
    value_ptr,
    inverse_scale_ptr,
    packed_ptr,
    token_stride,
    head_stride,
    channel_stride,
    HEADS: tl.constexpr,
    DIM: tl.constexpr,
    PAIRS: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    head = row % HEADS
    token = row // HEADS
    pair = tl.arange(0, PAIRS)
    even = pair * 2
    valid = even < DIM
    channels = value_ptr + token * token_stride + head * head_stride
    inv = inverse_scale_ptr + head * DIM
    x_even = tl.load(channels + even * channel_stride, valid, other=0).to(tl.float32)
    x_odd = tl.load(channels + (even + 1) * channel_stride, valid, other=0).to(tl.float32)
    lo = _e2m1_rne(x_even * tl.load(inv + even, valid, other=1).to(tl.float32))
    hi = _e2m1_rne(x_odd * tl.load(inv + even + 1, valid, other=1).to(tl.float32))
    tl.store(packed_ptr + row * (DIM // 2) + pair, lo | (hi << 4), valid)


def quantize_qsa_mxfp4_value(value: torch.Tensor, inverse_scale: torch.Tensor) -> torch.Tensor:
    """Pack [T,H,D] values using the checkpoint's fixed per-channel inverse scales."""
    tokens, heads, dim = value.shape
    if dim not in (192, 256) or inverse_scale.numel() != heads * dim:
        raise ValueError("QSA MXFP4 requires D192/D256 and a V scale for each local KV channel")
    packed = torch.empty((tokens, heads, dim // 2), dtype=torch.uint8, device=value.device)
    if tokens:
        _pack_static_value[(tokens * heads,)](
            value,
            inverse_scale.contiguous(),
            packed,
            *value.stride(),
            HEADS=heads,
            DIM=dim,
            PAIRS=triton.next_power_of_2(dim // 2),
        )
    return packed
