# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project
"""HY4 DFly rounded add rms norm."""

import torch
from vllm.triton_utils import tl, triton

from vllm_ascend.device.device_config import get_ascend_device_type
from vllm_ascend.device.hardware import AscendDeviceType


@triton.jit
def _rounded_add_rms_kernel(
    hidden_ptr,
    residual_ptr,
    weight_ptr,
    normalized_ptr,
    updated_ptr,
    HIDDEN_SIZE: tl.constexpr,
    HIDDEN_ROW_STRIDE: tl.constexpr,
    HIDDEN_COL_STRIDE: tl.constexpr,
    RESIDUAL_ROW_STRIDE: tl.constexpr,
    RESIDUAL_COL_STRIDE: tl.constexpr,
    EPSILON: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
):
    row = tl.program_id(0)
    col = tl.arange(0, BLOCK_SIZE)
    live = col < HIDDEN_SIZE
    h = tl.load(hidden_ptr + row * HIDDEN_ROW_STRIDE + col * HIDDEN_COL_STRIDE, live, 0).to(tl.float32)
    r = tl.load(residual_ptr + row * RESIDUAL_ROW_STRIDE + col * RESIDUAL_COL_STRIDE, live, 0).to(tl.float32)
    value = (h + r).to(hidden_ptr.dtype.element_ty).to(tl.float32)
    value = tl.where(live, value, 0.0)
    inverse = tl.rsqrt(tl.sum(value * value, 0) / HIDDEN_SIZE + EPSILON)
    weight = tl.load(weight_ptr + col, live, 0).to(tl.float32)
    tl.store(updated_ptr + row * HIDDEN_SIZE + col, value, live)
    tl.store(normalized_ptr + row * HIDDEN_SIZE + col, value * inverse * weight, live)


def rounded_add_rms_norm(hidden: torch.Tensor, residual: torch.Tensor, norm) -> tuple[torch.Tensor, torch.Tensor]:
    """Return normalized and updated residual [T, H] without modifying inputs.

    The sum is rounded to hidden.dtype before the FP32 RMS reduction. This
    preserves the separate addition/norm's rounding and residual ownership.
    """
    if hidden.shape != residual.shape:
        raise ValueError("DFly fusion inputs must have matching shapes")
    rows, width = hidden.shape
    normalized = torch.empty((rows, width), device=hidden.device, dtype=hidden.dtype)
    updated = torch.empty_like(normalized)
    _rounded_add_rms_kernel[(rows,)](
        hidden,
        residual,
        norm.weight,
        normalized,
        updated,
        width,
        hidden.stride(0),
        hidden.stride(1),
        residual.stride(0),
        residual.stride(1),
        norm.variance_epsilon,
        triton.next_power_of_2(width),
        enable_fp_fusion=False,
    )
    return normalized, updated


def draft_add_rms_norm(hidden: torch.Tensor, residual: torch.Tensor, norm) -> tuple[torch.Tensor, torch.Tensor]:
    """Keep the residual out of place while fusing its addition and norm."""
    if (
        get_ascend_device_type() != AscendDeviceType.A5
        or hidden.device.type != "npu"
        or hidden.dtype != torch.bfloat16
        or hidden.shape != residual.shape
        or hidden.dtype != residual.dtype
        or norm.weight.dtype != hidden.dtype
    ):
        updated_residual = hidden + residual
        return norm(updated_residual), updated_residual
    return rounded_add_rms_norm(hidden, residual, norm)
