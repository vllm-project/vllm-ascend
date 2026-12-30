# SPDX-License-Identifier: Apache-2.0
"""Fused QSA output-gate activation for Ascend."""

from __future__ import annotations

import torch
from vllm.triton_utils import tl, triton
from vllm.utils.torch_utils import direct_register_custom_op

_PREFILL_MIN_ROWS = 128
_MAX_TILE_ELEMENTS = 8192
_QUANT_MAX_WIDTH = 2048
_QUANT_MAX_ROWS = 128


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


@triton.jit(do_not_specialize=["num_actual_tokens"])
def _qsa_sigmoid_mul_quant_kernel(
    output_ptr,
    gate_ptr,
    quant_ptr,
    scale_ptr,
    output_row_stride,
    gate_row_stride,
    quant_row_stride,
    width: tl.constexpr,
    num_actual_tokens,
    BLOCK_SIZE: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    offsets = tl.arange(0, BLOCK_SIZE)
    mask = offsets < width
    live = row < num_actual_tokens
    values = tl.load(output_ptr + row * output_row_stride + offsets, mask=mask & live, other=0.0).to(tl.float32)
    gates = tl.load(gate_ptr + row * gate_row_stride + offsets, mask=mask & live, other=0.0).to(tl.float32)
    gated = (values * tl.sigmoid(gates)).to(output_ptr.dtype.element_ty).to(tl.float32)
    masked = tl.where(mask & live, gated, 0.0)
    amax = tl.max(tl.abs(masked), axis=0)
    scale = tl.div_rn(amax, 127.0)
    safe_scale = tl.where(scale > 0.0, scale, 1.0)
    q_float = tl.div_rn(masked, safe_scale)
    q_rounded = tl.extra.cann.libdevice.nearbyint(q_float)
    q_int8 = tl.minimum(tl.maximum(q_rounded, -127.0), 127.0).to(tl.int8)
    tl.store(quant_ptr + row * quant_row_stride + offsets, q_int8, mask=mask)
    tl.store(scale_ptr + row, scale)


def _qsa_sigmoid_mul_quant_fake(
    output: torch.Tensor,
    gate: torch.Tensor,
    num_actual_tokens: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    del gate, num_actual_tokens
    rows, width = output.shape
    return (
        torch.empty((rows, width), dtype=torch.int8, device=output.device),
        torch.empty((rows,), dtype=torch.float32, device=output.device),
    )


def qsa_sigmoid_mul_quant(
    output: torch.Tensor,
    gate: torch.Tensor,
    num_actual_tokens: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Fuse QSA sigmoid output gating with per-token symmetric INT8 dynamic quantization.

    Inputs are equally shaped 2D FP16/BF16 matrices with unit last-dimension stride
    and ``width <= 2048``. Rows at or beyond ``num_actual_tokens`` are zeroed
    without reading their input values and emit ``scale = 0.0``, matching
    ``torch_npu.npu_dynamic_quant`` on zero rows. For large prefill batches
    (``rows > 128``), falls back internally to ``qsa_sigmoid_mul_`` plus
    ``torch_npu.npu_dynamic_quant`` without introducing Dynamo shape guards.
    """
    if output.ndim != 2 or gate.ndim != 2 or output.shape != gate.shape:
        raise ValueError("QSA output and gate must be 2D tensors with the same shape")
    if output.dtype != gate.dtype or output.dtype not in (torch.float16, torch.bfloat16):
        raise ValueError("QSA sigmoid_mul_quant requires matching FP16 or BF16 inputs")
    if output.device != gate.device:
        raise ValueError("QSA output and gate must reside on the same device")
    rows, width = output.shape
    if output.stride(1) != 1 or gate.stride(1) != 1:
        raise ValueError("QSA output and gate must be contiguous in the last dimension")
    if width > _QUANT_MAX_WIDTH:
        raise ValueError(f"QSA sigmoid_mul_quant width must not exceed {_QUANT_MAX_WIDTH}")
    if num_actual_tokens < 0 or num_actual_tokens > rows:
        raise ValueError("num_actual_tokens must satisfy 0 <= num_actual_tokens <= rows")

    if rows == 0 or width == 0:
        quant, scale = _qsa_sigmoid_mul_quant_fake(output, gate, num_actual_tokens)
        scale.zero_()
        return quant, scale

    if output.device.type != "npu":
        quant, scale = _qsa_sigmoid_mul_quant_fake(output, gate, num_actual_tokens)
        live = torch.arange(rows, device=output.device) < num_actual_tokens
        gated = torch.zeros((rows, width), dtype=output.dtype, device=output.device)
        if num_actual_tokens > 0:
            gated[:num_actual_tokens] = (
                output[:num_actual_tokens].float() * torch.sigmoid(gate[:num_actual_tokens].float())
            ).to(output.dtype)
        gated_f32 = gated.float()
        amax = gated_f32.abs().amax(dim=-1)
        scale_val = amax / 127.0
        safe_scale = torch.where(scale_val > 0.0, scale_val, torch.ones_like(scale_val))
        q_val = torch.round(gated_f32 / safe_scale.unsqueeze(-1)).clamp(-127.0, 127.0).to(torch.int8)
        quant.copy_(torch.where(live.unsqueeze(-1), q_val, torch.zeros_like(q_val)))
        scale.copy_(torch.where(live, scale_val, torch.zeros_like(scale_val)))
        return quant, scale

    if rows > _QUANT_MAX_ROWS:
        import torch_npu

        gated_buf = output.clone()
        qsa_sigmoid_mul_(gated_buf, gate, num_actual_tokens)
        return torch_npu.npu_dynamic_quant(gated_buf)

    quant, scale = _qsa_sigmoid_mul_quant_fake(output, gate, num_actual_tokens)
    _qsa_sigmoid_mul_quant_kernel[(rows,)](
        output,
        gate,
        quant,
        scale,
        output.stride(0),
        gate.stride(0),
        width,
        width=width,
        num_actual_tokens=num_actual_tokens,
        BLOCK_SIZE=triton.next_power_of_2(width),
    )
    return quant, scale


direct_register_custom_op(
    op_name="qwen4_exp_ascend_qsa_sigmoid_mul_",
    op_func=qsa_sigmoid_mul_,
    fake_impl=_qsa_sigmoid_mul_fake,
    mutates_args=["output"],
    dispatch_key="PrivateUse1",
)

direct_register_custom_op(
    op_name="qwen4_exp_ascend_qsa_sigmoid_mul_quant",
    op_func=qsa_sigmoid_mul_quant,
    fake_impl=_qsa_sigmoid_mul_quant_fake,
    mutates_args=[],
    dispatch_key="PrivateUse1",
)

__all__ = ["qsa_sigmoid_mul_", "qsa_sigmoid_mul_quant"]
