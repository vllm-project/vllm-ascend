# SPDX-License-Identifier: Apache-2.0
"""Fused QSA RoPE cache-row preparation for Qwen4Exp on Ascend NPUs."""

import torch
from vllm.triton_utils import HAS_TRITON, tl, triton


@triton.jit(
    do_not_specialize=[
        "pos_stride_axis",
        "pos_stride_token",
        "cache_stride_row",
        "cache_rows",
        "num_tokens",
    ]
)
def _prepare_qsa_rope_cache_kernel(
    positions_ptr,
    cache_ptr,
    out_ptr,
    cos_ptr,
    sin_ptr,
    pos_stride_axis,
    pos_stride_token,
    cache_stride_row,
    cache_rows,
    num_tokens,
    HALF_WIDTH: tl.constexpr,
    HAS_MROPE: tl.constexpr,
    WRITE_SPLIT_OUTPUT: tl.constexpr,
    BLOCK: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    token = row % num_tokens
    if HAS_MROPE:
        axis = row // num_tokens
        pos_offset = axis * pos_stride_axis + token * pos_stride_token
    else:
        pos_offset = token * pos_stride_token
    position = tl.load(positions_ptr + pos_offset).to(tl.int64)
    safe_position = tl.minimum(tl.maximum(position, 0), cache_rows - 1)
    offsets = tl.arange(0, BLOCK)
    mask = offsets < HALF_WIDTH
    cache_row = cache_ptr + safe_position * cache_stride_row
    cos = tl.load(cache_row + offsets, mask=mask, other=0.0)
    sin = tl.load(cache_row + HALF_WIDTH + offsets, mask=mask, other=0.0)
    packed_row = out_ptr + row * (2 * HALF_WIDTH)
    tl.store(packed_row + offsets, cos, mask=mask)
    tl.store(packed_row + HALF_WIDTH + offsets, sin, mask=mask)
    if WRITE_SPLIT_OUTPUT:
        tl.store(cos_ptr + row * HALF_WIDTH + offsets, cos, mask=mask)
        tl.store(sin_ptr + row * HALF_WIDTH + offsets, sin, mask=mask)


def prepare_qsa_rope_cache_npu(
    positions: torch.Tensor,
    cos_sin: torch.Tensor,
    output: torch.Tensor,
    cos_output: torch.Tensor | None = None,
    sin_output: torch.Tensor | None = None,
) -> bool:
    """Gather packed rotary rows and optional split cos/sin rows in one launch.

    Returns False when the tensor contract is unsupported so the caller keeps
    its eager gather fallback.
    """
    if not HAS_TRITON or positions.device.type != "npu":
        return False
    if positions.ndim not in (1, 2) or (positions.ndim == 2 and positions.shape[0] != 3):
        return False
    if positions.dtype not in (torch.int32, torch.int64):
        return False
    if cos_sin.ndim != 2 or cos_sin.shape[0] <= 0 or cos_sin.shape[1] <= 0 or cos_sin.shape[1] % 2:
        return False
    width = int(cos_sin.shape[1])
    half_width = width // 2
    if cos_sin.stride(1) != 1 or cos_sin.dtype != output.dtype:
        return False
    if positions.device != cos_sin.device or output.device != cos_sin.device:
        return False
    expected_shape = (*positions.shape, width)
    half_shape = (*positions.shape, half_width)
    if output.shape != expected_shape or not output.is_contiguous():
        return False
    if cos_output is not None or sin_output is not None:
        if cos_output is None or sin_output is None:
            return False
        if (
            cos_output.shape != half_shape
            or sin_output.shape != half_shape
            or not cos_output.is_contiguous()
            or not sin_output.is_contiguous()
            or cos_output.dtype != output.dtype
            or sin_output.dtype != output.dtype
            or cos_output.device != cos_sin.device
            or sin_output.device != cos_sin.device
        ):
            return False
    if positions.numel() == 0:
        return True
    num_tokens = int(positions.shape[-1])
    has_mrope = positions.ndim == 2
    _prepare_qsa_rope_cache_kernel[(int(positions.numel()),)](
        positions,
        cos_sin,
        output,
        cos_output if cos_output is not None else output,
        sin_output if sin_output is not None else output,
        positions.stride(0) if has_mrope else 0,
        positions.stride(-1),
        cos_sin.stride(0),
        int(cos_sin.shape[0]),
        num_tokens,
        HALF_WIDTH=half_width,
        HAS_MROPE=has_mrope,
        WRITE_SPLIT_OUTPUT=cos_output is not None,
        BLOCK=triton.next_power_of_2(half_width),
        num_warps=1,
    )
    return True


__all__ = ["prepare_qsa_rope_cache_npu"]
