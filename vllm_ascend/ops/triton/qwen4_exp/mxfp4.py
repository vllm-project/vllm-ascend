# SPDX-License-Identifier: Apache-2.0
"""ModelSlim FA3 MXFP4 quantization for Qwen QSA."""

import torch
from vllm.triton_utils import tl, triton


@triton.jit
def _e2m1_round_away(x):
    # ModelSlim rounds the magnitude up at the E2M1 midpoints.
    a = tl.abs(x)
    code = (a >= 0.25).to(tl.uint8) + (a >= 0.75).to(tl.uint8)
    code += (a >= 1.25).to(tl.uint8) + (a >= 1.75).to(tl.uint8)
    code += (a >= 2.5).to(tl.uint8) + (a >= 3.5).to(tl.uint8) + (a >= 5.0).to(tl.uint8)
    sign = ((x.to(tl.uint32, bitcast=True) >> 28) & 8).to(tl.uint8)
    return sign | code


@triton.jit
def _pack_dynamic_qk(
    input_ptr,
    packed_ptr,
    scales_ptr,
    HEAD_DIM: tl.constexpr,
    GROUP_COUNT: tl.constexpr,
    PADDED_GROUPS: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    group = tl.arange(0, PADDED_GROUPS)
    # Each scale covers 32 elements. Each byte contains two consecutive elements.
    even = group[:, None] * 32 + tl.arange(0, 16)[None, :] * 2
    active = group < GROUP_COUNT
    offset = row * HEAD_DIM + even
    x_even = tl.load(input_ptr + offset, active[:, None], other=0).to(tl.float32)
    x_odd = tl.load(input_ptr + offset + 1, active[:, None], other=0).to(tl.float32)
    block_max = tl.max(tl.maximum(tl.abs(x_even), tl.abs(x_odd)), axis=1)

    # FA3 uses floor(log2(amax * 8/7 + eps)) - 2. Its tensor operations
    # round the division, addition, and log2 to the activation dtype.
    source_dtype: tl.constexpr = input_ptr.dtype.element_ty
    adjusted = tl.div_rn(block_max, 0.875).to(source_dtype).to(tl.float32)
    adjusted = (adjusted + 9.6e-7).to(source_dtype).to(tl.float32)
    log_max = tl.log2(adjusted).to(source_dtype).to(tl.float32)
    exponent = tl.minimum(tl.floor(log_max) - 2.0, 125.0).to(tl.int32)
    # Construct the exact power of two. A rounded exp2 result can move an
    # E2M1 midpoint below its threshold on device.
    inverse_scale = ((127 - exponent) << 23).to(tl.float32, bitcast=True)
    low = _e2m1_round_away(x_even * inverse_scale[:, None])
    high = _e2m1_round_away(x_odd * inverse_scale[:, None])
    tl.store(packed_ptr + row * (HEAD_DIM // 2) + even // 2, low | (high << 4), active[:, None])
    tl.store(scales_ptr + row * GROUP_COUNT + group, (exponent + 127).to(tl.uint8), active)


def quantize_qsa_mxfp4(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Pack Q/K rows as E2M1 bytes with two E8M0 scales per 64 elements."""
    dim = x.shape[-1]
    if dim not in (128, 192, 256):
        raise ValueError("QSA MXFP4 Q/K requires head dimension 128, 192, or 256")
    packed = torch.empty((*x.shape[:-1], dim // 2), dtype=torch.uint8, device=x.device)
    scales = torch.empty((*x.shape[:-1], dim // 64, 2), dtype=torch.uint8, device=x.device)
    rows = x.numel() // dim
    if rows:
        groups = dim // 32
        _pack_dynamic_qk[(rows,)](x.contiguous(), packed, scales, dim, groups, triton.next_power_of_2(groups))
    return packed, scales.view(torch.float8_e8m0fnu)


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
    lo = _e2m1_round_away(x_even * tl.load(inv + even, valid, other=1).to(tl.float32))
    hi = _e2m1_round_away(x_odd * tl.load(inv + even + 1, valid, other=1).to(tl.float32))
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
