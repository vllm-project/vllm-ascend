# SPDX-License-Identifier: Apache-2.0
"""Fused residual add and RMSNorm with explicit residual/output dtypes."""

import torch
from vllm.triton_utils import tl, triton

from vllm_ascend.ops.triton.triton_utils import get_vectorcore_num


@triton.jit(do_not_specialize=["total_rows"])
def _fused_add_rms_norm_cast_kernel(
    x_ptr,
    residual_ptr,
    out_ptr,
    residual_out_ptr,
    weight_ptr,
    eps,
    total_rows,
    hidden_size,
    HAS_RESIDUAL: tl.constexpr,
    ZERO_CENTERED: tl.constexpr,
    BLOCK_N: tl.constexpr,
    ROUND_RESIDUAL: tl.constexpr = False,
    X_ROW_STRIDE: tl.constexpr = 0,
    X_COL_STRIDE: tl.constexpr = 1,
    RESIDUAL_ROW_STRIDE: tl.constexpr = 0,
    RESIDUAL_COL_STRIDE: tl.constexpr = 1,
    ROUNDED_WIDTH: tl.constexpr = 0,
    ROUNDED_EPS: tl.constexpr = 0.0,
):
    if ROUND_RESIDUAL:
        hidden_size = ROUNDED_WIDTH
        eps = ROUNDED_EPS
    core_id = tl.program_id(0)
    core_num = tl.num_programs(0)
    rows_per_core = tl.cdiv(total_rows, core_num)
    start_row = 0 if ROUND_RESIDUAL else core_id * rows_per_core
    end_row = 1 if ROUND_RESIDUAL else tl.minimum(start_row + rows_per_core, total_rows)

    offset_d = tl.arange(0, BLOCK_N)
    mask_d = offset_d < hidden_size
    weight = tl.load(weight_ptr + offset_d, mask=mask_d, other=0.0).to(tl.float32)
    if ZERO_CENTERED:
        weight = weight + 1.0

    # Retain the singleton row dimension so the RMS reduction returns a [1] tensor.
    # A 1D reduction lowered to scalar extraction and rebroadcast on Ascend 950DT.
    # Strided columns instead need 1D gathers: the 2D gather is much slower.
    STRIDED_COLUMNS: tl.constexpr = ROUND_RESIDUAL and (X_COL_STRIDE != 1 or RESIDUAL_COL_STRIDE != 1)
    cols = offset_d if STRIDED_COLUMNS else offset_d[None, :]
    mask = mask_d if STRIDED_COLUMNS else mask_d[None, :]
    for index in tl.range(start_row, end_row):
        row = core_id if ROUND_RESIDUAL else index
        offset = row * hidden_size + cols
        x_offset = row * X_ROW_STRIDE + cols * X_COL_STRIDE if ROUND_RESIDUAL else offset
        values = tl.load(x_ptr + x_offset, mask=mask, other=0.0).to(tl.float32)
        if HAS_RESIDUAL:
            residual_offset = row * RESIDUAL_ROW_STRIDE + cols * RESIDUAL_COL_STRIDE if ROUND_RESIDUAL else offset
            residual = tl.load(residual_ptr + residual_offset, mask=mask, other=0.0)
            values = values + residual
            if ROUND_RESIDUAL:
                values = values.to(x_ptr.dtype.element_ty).to(tl.float32)
            tl.store(residual_out_ptr + offset, values, mask=mask)

        variance = tl.sum(values * values, axis=0 if STRIDED_COLUMNS else 1) / hidden_size
        rstd = tl.rsqrt(variance + eps)
        if STRIDED_COLUMNS:
            out = values * rstd * weight
        else:
            out = values * rstd[:, None] * weight[None, :]
        tl.store(out_ptr + offset, out, mask=mask)


def can_use_fused_add_rms_norm_cast(
    x: torch.Tensor,
    residual: torch.Tensor | None,
    weight: torch.Tensor,
    fp32_residual: bool,
) -> bool:
    """Check whether the caller can use the contiguous FP32-residual path."""
    # The unfused A5 norm can round both its input and its zero-centered
    # scale in the weight dtype. The kernel keeps both in FP32.
    if not (
        fp32_residual
        and x.dtype in (torch.bfloat16, torch.float16, torch.float32)
        and weight.dtype == torch.float32
        and x.ndim > 0
        and x.shape[-1] > 0
        and weight.shape == (x.shape[-1],)
        and x.is_contiguous()
        and weight.is_contiguous()
    ):
        return False
    if residual is None:
        return x.dtype == torch.float32
    return residual.dtype == torch.float32 and residual.shape == x.shape and residual.is_contiguous()


def fused_add_rms_norm_cast(
    x: torch.Tensor,
    residual: torch.Tensor | None,
    weight: torch.Tensor,
    eps: float,
    zero_centered: bool,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return BF16 norm output and FP32 residual, reusing x when residual is None."""
    out = x.new_empty(x.shape, dtype=torch.bfloat16)
    residual_out = x if residual is None else x.new_empty(x.shape, dtype=torch.float32)
    if x.numel() == 0:
        return out, residual_out

    hidden_size = x.shape[-1]
    total_rows = x.numel() // hidden_size
    grid = (min(get_vectorcore_num(), total_rows),)
    block_n = triton.next_power_of_2(hidden_size)
    _fused_add_rms_norm_cast_kernel[grid](
        x,
        residual,
        out,
        residual_out if residual is not None else None,
        weight,
        eps,
        total_rows,
        hidden_size,
        HAS_RESIDUAL=residual is not None,
        ZERO_CENTERED=zero_centered,
        BLOCK_N=block_n,
    )
    return out, residual_out


def rounded_add_rms_norm(
    x: torch.Tensor, residual: torch.Tensor, weight: torch.Tensor, eps: float
) -> tuple[torch.Tensor, torch.Tensor]:
    """Normalize the dtype-rounded sum of strided [T,H] inputs out of place.

    Both outputs use x.dtype. The norm weight is a contiguous [H] vector;
    inputs remain read-only. The Step5 entry retains its FP32 residual mode.
    """
    if x.shape != residual.shape or x.ndim != 2:
        raise ValueError("Rounded add/RMSNorm requires matching [T,H] inputs")
    out = torch.empty(x.shape, dtype=x.dtype, device=x.device)
    residual_out = torch.empty_like(out)
    rows, hidden_size = x.shape
    if not rows:
        return out, residual_out
    _fused_add_rms_norm_cast_kernel[(rows,)](
        x,
        residual,
        out,
        residual_out,
        weight,
        eps,
        rows,
        hidden_size,
        HAS_RESIDUAL=True,
        ZERO_CENTERED=False,
        BLOCK_N=triton.next_power_of_2(hidden_size),
        ROUND_RESIDUAL=True,
        X_ROW_STRIDE=x.stride(0),
        X_COL_STRIDE=x.stride(1),
        RESIDUAL_ROW_STRIDE=residual.stride(0),
        RESIDUAL_COL_STRIDE=residual.stride(1),
        ROUNDED_WIDTH=hidden_size,
        ROUNDED_EPS=eps,
        enable_fp_fusion=False,
    )
    return out, residual_out
