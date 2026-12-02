# SPDX-License-Identifier: Apache-2.0
"""Shared-expert dynamic-quant + gate pre-fusion and routed-output gate-add."""

import torch
import torch.nn.functional as F
from vllm.triton_utils import HAS_TRITON, tl, triton
from vllm.utils.torch_utils import direct_register_custom_op

_MAX_FUSED_GATE_QUANT_ROWS = 512
_QUANT_BLOCK_K = 512


@triton.jit
def _dynamic_quant_and_gate_2560_kernel(
    x_ptr,
    w_ptr,
    q_ptr,
    scale_ptr,
    gate_ptr,
    x_row_stride,
):
    row = tl.program_id(0)
    cols = tl.arange(0, 512)
    base_x = x_ptr + row * x_row_stride
    x0 = tl.load(base_x + 0 + cols).to(tl.float32)
    x1 = tl.load(base_x + 512 + cols).to(tl.float32)
    x2 = tl.load(base_x + 1024 + cols).to(tl.float32)
    x3 = tl.load(base_x + 1536 + cols).to(tl.float32)
    x4 = tl.load(base_x + 2048 + cols).to(tl.float32)

    w0 = tl.load(w_ptr + 0 + cols).to(tl.float32)
    w1 = tl.load(w_ptr + 512 + cols).to(tl.float32)
    w2 = tl.load(w_ptr + 1024 + cols).to(tl.float32)
    w3 = tl.load(w_ptr + 1536 + cols).to(tl.float32)
    w4 = tl.load(w_ptr + 2048 + cols).to(tl.float32)

    dot = (
        tl.sum(x0 * w0, axis=0)
        + tl.sum(x1 * w1, axis=0)
        + tl.sum(x2 * w2, axis=0)
        + tl.sum(x3 * w3, axis=0)
        + tl.sum(x4 * w4, axis=0)
    )
    tl.store(gate_ptr + row, dot.to(gate_ptr.dtype.element_ty))

    abs01 = tl.maximum(tl.abs(x0), tl.abs(x1))
    abs23 = tl.maximum(tl.abs(x2), tl.abs(x3))
    abs_max = tl.max(tl.maximum(tl.maximum(abs01, abs23), tl.abs(x4)), axis=0)
    scale = tl.div_rn(abs_max, 127.0)
    tl.store(scale_ptr + row, scale)

    divisor = tl.where(scale > 0.0, scale, 1.0)
    base_q = q_ptr + row * 2560
    q0 = tl.extra.cann.libdevice.nearbyint(tl.div_rn(x0, divisor))
    q1 = tl.extra.cann.libdevice.nearbyint(tl.div_rn(x1, divisor))
    q2 = tl.extra.cann.libdevice.nearbyint(tl.div_rn(x2, divisor))
    q3 = tl.extra.cann.libdevice.nearbyint(tl.div_rn(x3, divisor))
    q4 = tl.extra.cann.libdevice.nearbyint(tl.div_rn(x4, divisor))
    tl.store(base_q + 0 + cols, tl.minimum(tl.maximum(q0, -127.0), 127.0).to(tl.int8))
    tl.store(base_q + 512 + cols, tl.minimum(tl.maximum(q1, -127.0), 127.0).to(tl.int8))
    tl.store(base_q + 1024 + cols, tl.minimum(tl.maximum(q2, -127.0), 127.0).to(tl.int8))
    tl.store(base_q + 1536 + cols, tl.minimum(tl.maximum(q3, -127.0), 127.0).to(tl.int8))
    tl.store(base_q + 2048 + cols, tl.minimum(tl.maximum(q4, -127.0), 127.0).to(tl.int8))


@triton.jit
def _dynamic_quant_and_gate_generic_kernel(
    x_ptr,
    w_ptr,
    q_ptr,
    scale_ptr,
    gate_ptr,
    x_row_stride,
    WIDTH: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    row = tl.program_id(0)
    cols = tl.arange(0, BLOCK_K)
    base_x = x_ptr + row * x_row_stride
    dot = tl.zeros((), dtype=tl.float32)
    row_max = tl.zeros((), dtype=tl.float32)
    for k0 in tl.static_range(0, WIDTH, BLOCK_K):
        x = tl.load(base_x + k0 + cols).to(tl.float32)
        w = tl.load(w_ptr + k0 + cols).to(tl.float32)
        dot += tl.sum(x * w, axis=0)
        row_max = tl.maximum(row_max, tl.max(tl.abs(x), axis=0))
    tl.store(gate_ptr + row, dot.to(gate_ptr.dtype.element_ty))
    scale = tl.div_rn(row_max, 127.0)
    tl.store(scale_ptr + row, scale)
    divisor = tl.where(scale > 0.0, scale, 1.0)
    base_q = q_ptr + row * WIDTH
    for k0 in tl.static_range(0, WIDTH, BLOCK_K):
        x = tl.load(base_x + k0 + cols).to(tl.float32)
        q = tl.extra.cann.libdevice.nearbyint(tl.div_rn(x, divisor))
        tl.store(base_q + k0 + cols, tl.minimum(tl.maximum(q, -127.0), 127.0).to(tl.int8))


def can_fuse_dynamic_quant_and_gate(hidden_states: torch.Tensor, gate_weight: torch.Tensor) -> bool:
    """Metadata-only check for fused per-token INT8 dynamic quant + [1, K] gate projection."""
    return (
        hidden_states.ndim == 2
        and gate_weight.ndim == 2
        and 0 < hidden_states.shape[0] <= _MAX_FUSED_GATE_QUANT_ROWS
        and hidden_states.shape[1] > 0
        and hidden_states.shape[1] % _QUANT_BLOCK_K == 0
        and gate_weight.shape == (1, hidden_states.shape[1])
        and hidden_states.dtype in (torch.bfloat16, torch.float16)
        and gate_weight.dtype == hidden_states.dtype
        and hidden_states.device == gate_weight.device
        and hidden_states.stride(1) == 1
        and gate_weight.is_contiguous()
        and (hidden_states.device.type != "npu" or HAS_TRITON)
    )


def dynamic_quant_and_gate(
    hidden_states: torch.Tensor,
    gate_weight: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Compute (quantized_x [M, K] int8, pertoken_scale [M] fp32, gate_out [M, 1]) in one pass."""
    if not can_fuse_dynamic_quant_and_gate(hidden_states, gate_weight):
        raise ValueError("Unsupported shapes/dtypes for dynamic_quant_and_gate")
    rows, width = hidden_states.shape
    quantized = torch.empty((rows, width), dtype=torch.int8, device=hidden_states.device)
    scale = torch.empty((rows,), dtype=torch.float32, device=hidden_states.device)
    gate_out = torch.empty((rows, 1), dtype=hidden_states.dtype, device=hidden_states.device)
    if hidden_states.device.type != "npu":
        x_fp32 = hidden_states.float()
        abs_max = x_fp32.abs().amax(dim=-1)
        scale.copy_(abs_max / 127.0)
        divisor = torch.where(scale > 0.0, scale, torch.ones_like(scale)).unsqueeze(-1)
        quantized.copy_(torch.round(x_fp32 / divisor).clamp(-127.0, 127.0).to(torch.int8))
        gate_out.copy_(F.linear(x_fp32, gate_weight.float()).to(hidden_states.dtype))
        return quantized, scale, gate_out

    if width == 2560:
        _dynamic_quant_and_gate_2560_kernel[(rows,)](
            hidden_states,
            gate_weight,
            quantized,
            scale,
            gate_out,
            hidden_states.stride(0),
            enable_fp_fusion=False,
        )
    else:
        _dynamic_quant_and_gate_generic_kernel[(rows,)](
            hidden_states,
            gate_weight,
            quantized,
            scale,
            gate_out,
            hidden_states.stride(0),
            WIDTH=width,
            BLOCK_K=_QUANT_BLOCK_K,
            enable_fp_fusion=False,
        )
    return quantized, scale, gate_out


def _dynamic_quant_and_gate_fake(
    hidden_states: torch.Tensor,
    gate_weight: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    del gate_weight
    rows, width = hidden_states.shape
    quantized = torch.empty((rows, width), dtype=torch.int8, device=hidden_states.device)
    scale = torch.empty((rows,), dtype=torch.float32, device=hidden_states.device)
    gate_out = torch.empty((rows, 1), dtype=hidden_states.dtype, device=hidden_states.device)
    return quantized, scale, gate_out


direct_register_custom_op(
    op_name="ascend_dynamic_quant_and_gate",
    op_func=dynamic_quant_and_gate,
    fake_impl=_dynamic_quant_and_gate_fake,
    mutates_args=[],
    dispatch_key="PrivateUse1",
)


@triton.jit
def _shared_expert_gate_add_kernel(
    shared,
    gate,
    routed,
    output,
    shared_stride,
    gate_stride,
    routed_stride,
    width,
    BLOCK: tl.constexpr,
):
    row = tl.program_id(0)
    col = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    mask = col < width
    s = tl.load(shared + row * shared_stride + col, mask=mask, other=0).to(tl.float32)
    g = tl.load(gate + row * gate_stride).to(tl.float32)
    r = tl.load(routed + row * routed_stride + col, mask=mask, other=0).to(tl.float32)
    # Preserve both materializations in sigmoid(gate) * shared + routed.
    scale = tl.sigmoid(g).to(gate.dtype.element_ty).to(tl.float32)
    gated = (s * scale).to(shared.dtype.element_ty).to(tl.float32)
    tl.store(output + row * width + col, gated + r, mask=mask)


@triton.jit
def _shared_expert_gate_add_rows_kernel(
    shared,
    gate,
    routed,
    output,
    rows: tl.constexpr,
    width: tl.constexpr,
    shared_stride: tl.constexpr,
    gate_stride: tl.constexpr,
    routed_stride: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    row = tl.program_id(0) * BLOCK_M + tl.arange(0, BLOCK_M)
    col = tl.program_id(1) * BLOCK_N + tl.arange(0, BLOCK_N)
    mask = (row[:, None] < rows) & (col[None, :] < width)
    s = tl.load(shared + row[:, None] * shared_stride + col[None, :], mask, 0).to(tl.float32)
    r = tl.load(routed + row[:, None] * routed_stride + col[None, :], mask, 0).to(tl.float32)
    g = tl.load(gate + row * gate_stride, row < rows, 0).to(tl.float32)
    scale = tl.sigmoid(g).to(gate.dtype.element_ty).to(tl.float32)
    gated = (s * scale[:, None]).to(shared.dtype.element_ty).to(tl.float32)
    tl.store(output + row[:, None] * width + col[None, :], gated + r, mask)


def shared_expert_gate_add(shared: torch.Tensor, gate: torch.Tensor, routed: torch.Tensor) -> torch.Tensor:
    """Return sigmoid(gate) * shared + routed, retaining intermediate rounding.

    Inputs are same-dtype FP16/BF16/FP32 matrices on one device. Gate has
    one value per token; activation rows may have independent padding.
    This operator must run after any required shared/routed reductions.
    """
    if shared.ndim != 2 or routed.shape != shared.shape or gate.shape != (shared.shape[0], 1):
        raise ValueError("Expected matching shared/routed matrices and a [tokens, 1] gate")
    if shared.dtype not in (torch.float16, torch.bfloat16, torch.float32):
        raise ValueError("Shared-expert fusion requires floating-point inputs")
    if any(t.dtype != shared.dtype or t.device != shared.device for t in (gate, routed)):
        raise ValueError("Shared-expert inputs must have matching dtypes and devices")
    if shared.stride(1) != 1 or routed.stride(1) != 1:
        raise ValueError("Shared-expert activation features must be contiguous")
    if shared.device.type != "npu":
        scale = torch.sigmoid(gate.float()).to(gate.dtype).float()
        gated = (shared.float() * scale).to(shared.dtype).float()
        return (gated + routed.float()).to(shared.dtype)
    output = torch.empty(shared.shape, dtype=shared.dtype, device=shared.device)
    rows, width = shared.shape
    if rows and width:
        if rows >= 32 and width == 2560:
            _shared_expert_gate_add_rows_kernel[(triton.cdiv(rows, 8), triton.cdiv(width, 512))](
                shared,
                gate,
                routed,
                output,
                rows,
                width,
                shared.stride(0),
                gate.stride(0),
                routed.stride(0),
                8,
                512,
                enable_fp_fusion=False,
            )
            return output
        block = 1024
        _shared_expert_gate_add_kernel[(rows, triton.cdiv(width, block))](
            shared,
            gate,
            routed,
            output,
            shared.stride(0),
            gate.stride(0),
            routed.stride(0),
            width,
            BLOCK=block,
            enable_fp_fusion=False,
        )
    return output


def _shared_expert_gate_add_fake(shared: torch.Tensor, gate: torch.Tensor, routed: torch.Tensor) -> torch.Tensor:
    return torch.empty(shared.shape, dtype=shared.dtype, device=shared.device)


direct_register_custom_op(
    op_name="ascend_shared_expert_gate_add",
    op_func=shared_expert_gate_add,
    fake_impl=_shared_expert_gate_add_fake,
    mutates_args=[],
    dispatch_key="PrivateUse1",
)
