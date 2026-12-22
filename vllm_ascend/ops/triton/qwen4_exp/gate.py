# SPDX-License-Identifier: Apache-2.0
"""Fused QSA output-gate activation for Ascend."""

from __future__ import annotations

import torch
from vllm.triton_utils import tl, triton
from vllm.utils.torch_utils import direct_register_custom_op

_PREFILL_MIN_ROWS = 128
_MAX_TILE_ELEMENTS = 8192


@triton.jit(do_not_specialize=["num_actual_tokens", "rows"])
def _qsa_sigmoid_mul_kernel(
    output_ptr,
    gate_ptr,
    output_row_stride,
    gate_row_stride,
    width,
    rows,
    num_actual_tokens,
    BLOCK_SIZE: tl.constexpr,
    BLOCK_ROWS: tl.constexpr,
    FLAT: tl.constexpr,
):
    if FLAT:
        output_offsets = tl.program_id(0) * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
        gate_offsets = output_offsets
        mask = output_offsets < rows * width
        live = output_offsets < num_actual_tokens * width
    else:
        row = tl.program_id(0) * BLOCK_ROWS + tl.arange(0, BLOCK_ROWS)[:, None]
        offsets = tl.arange(0, BLOCK_SIZE)[None, :]
        output_offsets = row * output_row_stride + offsets
        gate_offsets = row * gate_row_stride + offsets
        mask = (offsets < width) & (row < rows)
        live = row < num_actual_tokens
    values = tl.load(output_ptr + output_offsets, mask=mask & live, other=0.0).to(tl.float32)
    gates = tl.load(gate_ptr + gate_offsets, mask=mask & live, other=0.0).to(tl.float32)
    tl.store(
        output_ptr + output_offsets,
        tl.where(live, values * tl.sigmoid(gates), 0.0),
        mask=mask,
    )


def qsa_sigmoid_mul_(output: torch.Tensor, gate: torch.Tensor, num_actual_tokens: int) -> None:
    """Gate leading live rows in place; zero the remaining rows.

    Inputs are equally shaped NPU matrices with matching FP16/BF16/FP32 dtype,
    dense inner rows and non-overlapping storage. The outer row stride may
    include padding. The QSA caller guarantees device, dtype and live-prefix
    bounds; this wrapper checks addressing constraints and the tile limit.
    The production graph caller passes the physical row count, after attention
    has zeroed graph-padding rows.
    """
    if output.shape != gate.shape:
        raise ValueError("QSA output and gate must have the same shape")
    rows, width = output.shape
    if output.stride(1) != 1 or gate.stride(1) != 1:
        raise ValueError("QSA output and gate must be contiguous in the last dimension")
    if width > _MAX_TILE_ELEMENTS:
        raise ValueError("QSA gate width must not exceed 8192")
    if rows == 0 or width == 0:
        return
    flat = rows >= _PREFILL_MIN_ROWS and output.is_contiguous() and gate.is_contiguous()
    block_size = _MAX_TILE_ELEMENTS if flat else triton.next_power_of_2(width)
    # Amortize per-program overhead for prefill without reducing the number of
    # programs available to small decode batches. Bound tile storage at wide TP.
    block_rows = min(8, max(1, _MAX_TILE_ELEMENTS // block_size)) if rows >= _PREFILL_MIN_ROWS and not flat else 1
    programs = triton.cdiv(rows * width, block_size) if flat else triton.cdiv(rows, block_rows)
    _qsa_sigmoid_mul_kernel[(programs,)](
        output,
        gate,
        output.stride(0),
        gate.stride(0),
        width,
        rows,
        num_actual_tokens,
        BLOCK_SIZE=block_size,
        BLOCK_ROWS=block_rows,
        FLAT=flat,
        num_warps=8,
    )


def _qsa_sigmoid_mul_fake(output: torch.Tensor, gate: torch.Tensor, num_actual_tokens: int) -> None:
    return None


@triton.jit(do_not_specialize=["num_actual_tokens", "total_rows"])
def _qsa_masked_sigmoid_mul_out_kernel(
    src_ptr,
    gate_ptr,
    visible_ptr,
    output_ptr,
    src_row_stride,
    gate_row_stride,
    visible_stride,
    output_row_stride,
    width,
    total_rows,
    num_actual_tokens,
    BLOCK_SIZE: tl.constexpr,
):
    row = tl.program_id(0)
    cols = tl.arange(0, BLOCK_SIZE)
    cmask = cols < width
    live = row < num_actual_tokens
    vis = tl.load(visible_ptr + row * visible_stride, mask=live, other=False).to(tl.int1)
    active = live & vis
    vals = tl.load(src_ptr + row.to(tl.int64) * src_row_stride + cols, mask=cmask & active, other=0.0).to(tl.float32)
    gates = tl.load(gate_ptr + row.to(tl.int64) * gate_row_stride + cols, mask=cmask & active, other=0.0).to(tl.float32)
    res = tl.where(active, vals * tl.sigmoid(gates), 0.0)
    tl.store(output_ptr + row.to(tl.int64) * output_row_stride + cols, res, mask=cmask & (row < total_rows))


def qsa_masked_sigmoid_mul_out(
    src: torch.Tensor,
    gate: torch.Tensor,
    visible_mask: torch.Tensor,
    output: torch.Tensor,
    num_actual_tokens: int,
) -> None:
    """Fuse zero-fill, visibility masking, and output sigmoid gating in one launch."""
    total_rows = output.shape[0]
    width = output[0].numel() if total_rows > 0 else 0
    if total_rows == 0 or width == 0 or width > _MAX_TILE_ELEMENTS:
        return
    flat_src = src.view(src.shape[0], width)
    flat_gate = gate.view(gate.shape[0], width)
    flat_out = output.view(total_rows, width)
    flat_vis = visible_mask.view(-1)
    _qsa_masked_sigmoid_mul_out_kernel[(total_rows,)](
        flat_src,
        flat_gate,
        flat_vis,
        flat_out,
        flat_src.stride(0),
        flat_gate.stride(0),
        flat_vis.stride(0),
        flat_out.stride(0),
        width,
        total_rows,
        num_actual_tokens,
        BLOCK_SIZE=triton.next_power_of_2(width),
        num_warps=8,
    )


direct_register_custom_op(
    op_name="qwen4_exp_ascend_qsa_sigmoid_mul_",
    op_func=qsa_sigmoid_mul_,
    fake_impl=_qsa_sigmoid_mul_fake,
    mutates_args=["output"],
    dispatch_key="PrivateUse1",
)

__all__ = ["qsa_masked_sigmoid_mul_out", "qsa_sigmoid_mul_"]
