# SPDX-License-Identifier: Apache-2.0
"""Shared-expert output gate and routed-output addition."""

import torch
import torch.nn.functional as F
from vllm.triton_utils import tl, triton
from vllm.utils.torch_utils import direct_register_custom_op

# One bounded vector geometry for the strided expert outputs. Eight
# rows preserve vector gate rounding and avoid the old small/large-batch split;
# 512 features cap each program at 4096 elements. These are tiling choices,
# not restrictions on supported rows or hidden widths.
_GATE_ADD_ROWS_PER_TILE = 8
_GATE_ADD_FEATURES_PER_TILE = 512

# Fused gate-projection + sigmoid + mul (+ routed_add) is strictly decode-sized:
# launching one program per token eliminates 2 kernel launches per MoE layer
# (F.linear + sigmoid + mul -> 1 Triton kernel) without regressing large prefill
# batches where Cube GEMM saturates better.
_FUSED_GATE_MAX_ROWS = 128
_FUSED_GATE_MAX_WIDTH = 8192


def shared_expert_gate_add(
    shared: torch.Tensor,
    gate: torch.Tensor,
    routed: torch.Tensor,
    routed_row_offset: int | None = None,
) -> torch.Tensor:
    """Fuse gating and addition of an already-reduced routed output.

    Omit the offset for matching local matrices. An explicit nonnegative offset
    selects a contiguous token shard; routed rows past its end are padding and
    must be discarded by the caller after gathering. TP-partial outputs are
    never valid inputs.
    """
    routed_row_offset = _validate_inputs(shared, gate, routed, routed_row_offset)
    output = torch.empty(shared.shape, dtype=shared.dtype, device=shared.device)
    rows, width = shared.shape
    # Empty inputs have no output elements to initialize; no kernel is needed.
    if output.numel() == 0:
        return output
    # Keep gate arithmetic vector-valued even for small Decode shards.
    # The scalar lowering can discard BF16 intermediate rounding despite
    # enable_fp_fusion=False; the row kernel preserves both casts.
    block_m = _GATE_ADD_ROWS_PER_TILE
    block_n = min(_GATE_ADD_FEATURES_PER_TILE, triton.next_power_of_2(width))
    _shared_expert_gate_add_kernel[(triton.cdiv(rows, block_m), triton.cdiv(width, block_n))](
        shared,
        gate,
        routed,
        output,
        rows,
        width,
        shared.stride(0),
        gate.stride(0),
        routed.stride(0),
        shared.stride(1),
        routed.stride(1),
        routed.shape[0],
        routed_row_offset,
        block_m,
        block_n,
        enable_fp_fusion=False,
    )
    return output


@triton.jit(do_not_specialize=["rows", "routed_rows", "routed_row_offset"])
def _shared_expert_gate_add_kernel(
    shared_ptr,
    gate_ptr,
    routed_ptr,
    output_ptr,
    rows,
    WIDTH: tl.constexpr,
    SHARED_STRIDE: tl.constexpr,
    GATE_STRIDE: tl.constexpr,
    ROUTED_STRIDE: tl.constexpr,
    SHARED_COL_STRIDE: tl.constexpr,
    ROUTED_COL_STRIDE: tl.constexpr,
    routed_rows,
    routed_row_offset,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    row = (tl.program_id(0) * BLOCK_M + tl.arange(0, BLOCK_M)).to(tl.int64)
    col = (tl.program_id(1) * BLOCK_N + tl.arange(0, BLOCK_N)).to(tl.int64)
    mask = (row[:, None] < rows) & (col[None, :] < WIDTH)
    s = tl.load(shared_ptr + row[:, None] * SHARED_STRIDE + col[None, :] * SHARED_COL_STRIDE, mask, 0).to(tl.float32)
    routed_row = row + routed_row_offset
    r = tl.load(
        routed_ptr + routed_row[:, None] * ROUTED_STRIDE + col[None, :] * ROUTED_COL_STRIDE,
        mask & (routed_row[:, None] < routed_rows),
        0,
    ).to(tl.float32)
    g = tl.load(gate_ptr + row * GATE_STRIDE, row < rows, 0).to(tl.float32)
    scale = tl.sigmoid(g).to(gate_ptr.dtype.element_ty).to(tl.float32)
    gated = (s * scale[:, None]).to(shared_ptr.dtype.element_ty).to(tl.float32)
    tl.store(output_ptr + row[:, None] * WIDTH + col[None, :], gated + r, mask)


def _validate_inputs(
    shared: torch.Tensor,
    gate: torch.Tensor,
    routed: torch.Tensor,
    routed_row_offset: int | None,
) -> int:
    if routed_row_offset is None:
        if routed.shape != shared.shape:
            raise ValueError("Expected matching shared/routed matrices without a shard offset")
        routed_row_offset = 0
    elif routed_row_offset < 0:
        raise ValueError("Routed row offset must be nonnegative")
    if (
        shared.ndim != 2
        or routed.ndim != 2
        or routed.shape[1] != shared.shape[1]
        or gate.shape not in ((shared.shape[0],), (shared.shape[0], 1))
    ):
        raise ValueError("Expected matching shared/routed matrices and a [tokens] or [tokens, 1] gate")
    if shared.dtype not in (torch.float16, torch.bfloat16, torch.float32):
        raise ValueError("Shared-expert fusion requires floating-point inputs")
    if any(t.dtype != shared.dtype or t.device != shared.device for t in (gate, routed)):
        raise ValueError("Shared-expert inputs must have matching dtypes and devices")
    return routed_row_offset


@triton.jit
def _fused_shared_gate_mul_kernel(
    x_ptr,
    w_ptr,
    s_ptr,
    out_ptr,
    stride_xm,
    stride_sm,
    stride_om,
    WIDTH: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    offs = tl.arange(0, BLOCK_N).to(tl.int64)
    mask = offs < WIDTH
    x = tl.load(x_ptr + row * stride_xm + offs, mask=mask, other=0.0).to(tl.float32)
    w = tl.load(w_ptr + offs, mask=mask, other=0.0).to(tl.float32)
    s = tl.load(s_ptr + row * stride_sm + offs, mask=mask, other=0.0).to(tl.float32)
    logit = tl.sum(x * w, axis=0).to(x_ptr.dtype.element_ty).to(tl.float32)
    scale = tl.sigmoid(logit).to(x_ptr.dtype.element_ty).to(tl.float32)
    tl.store(out_ptr + row * stride_om + offs, (s * scale).to(s_ptr.dtype.element_ty), mask=mask)


@triton.jit(do_not_specialize=["routed_rows", "routed_row_offset"])
def _fused_shared_gate_mul_add_kernel(
    x_ptr,
    w_ptr,
    s_ptr,
    r_ptr,
    out_ptr,
    stride_xm,
    stride_sm,
    stride_rm,
    stride_om,
    routed_rows,
    routed_row_offset,
    WIDTH: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    offs = tl.arange(0, BLOCK_N).to(tl.int64)
    mask = offs < WIDTH
    x = tl.load(x_ptr + row * stride_xm + offs, mask=mask, other=0.0).to(tl.float32)
    w = tl.load(w_ptr + offs, mask=mask, other=0.0).to(tl.float32)
    s = tl.load(s_ptr + row * stride_sm + offs, mask=mask, other=0.0).to(tl.float32)
    logit = tl.sum(x * w, axis=0).to(x_ptr.dtype.element_ty).to(tl.float32)
    scale = tl.sigmoid(logit).to(x_ptr.dtype.element_ty).to(tl.float32)
    gated = (s * scale).to(s_ptr.dtype.element_ty).to(tl.float32)
    routed_row = row + routed_row_offset
    r = tl.load(
        r_ptr + routed_row * stride_rm + offs,
        mask=mask & (routed_row < routed_rows),
        other=0.0,
    ).to(tl.float32)
    tl.store(out_ptr + row * stride_om + offs, (gated + r).to(s_ptr.dtype.element_ty), mask=mask)


def _can_fuse_shared_gate_proj(
    hidden_states: torch.Tensor,
    gate_weight: torch.Tensor,
    shared: torch.Tensor,
) -> bool:
    if hidden_states.ndim != 2 or gate_weight.ndim != 2 or shared.ndim != 2:
        return False
    rows, width = hidden_states.shape
    if rows <= 0 or rows > _FUSED_GATE_MAX_ROWS or width <= 0 or width > _FUSED_GATE_MAX_WIDTH:
        return False
    if gate_weight.shape != (1, width) or shared.shape != (rows, width):
        return False
    if hidden_states.dtype not in (torch.float16, torch.bfloat16, torch.float32):
        return False
    if gate_weight.dtype != hidden_states.dtype or shared.dtype != hidden_states.dtype:
        return False
    if gate_weight.device != hidden_states.device or shared.device != hidden_states.device:
        return False
    return hidden_states.stride(-1) == 1 and gate_weight.stride(-1) == 1 and shared.stride(-1) == 1


def fused_shared_expert_gate_mul(
    hidden_states: torch.Tensor,
    gate_weight: torch.Tensor,
    shared: torch.Tensor,
) -> torch.Tensor:
    """Fuse ``sigmoid(hidden_states @ gate_weight.T) * shared`` for decode batches."""
    if not _can_fuse_shared_gate_proj(hidden_states, gate_weight, shared):
        return F.sigmoid(F.linear(hidden_states, gate_weight)) * shared
    rows, width = hidden_states.shape
    output = torch.empty(shared.shape, dtype=shared.dtype, device=shared.device)
    _fused_shared_gate_mul_kernel[(rows,)](
        hidden_states,
        gate_weight,
        shared,
        output,
        hidden_states.stride(0),
        shared.stride(0),
        output.stride(0),
        WIDTH=width,
        BLOCK_N=triton.next_power_of_2(width),
        enable_fp_fusion=False,
    )
    return output


def _fused_shared_expert_gate_mul_fake(
    hidden_states: torch.Tensor,
    gate_weight: torch.Tensor,
    shared: torch.Tensor,
) -> torch.Tensor:
    return torch.empty(shared.shape, dtype=shared.dtype, device=shared.device)


def fused_shared_expert_gate_mul_add(
    hidden_states: torch.Tensor,
    gate_weight: torch.Tensor,
    shared: torch.Tensor,
    routed: torch.Tensor,
    routed_row_offset: int | None = None,
) -> torch.Tensor:
    """Fuse ``sigmoid(hidden_states @ gate_weight.T) * shared + routed`` for decode batches."""
    if (
        not _can_fuse_shared_gate_proj(hidden_states, gate_weight, shared)
        or routed.ndim != 2
        or routed.shape[1] != shared.shape[1]
        or routed.dtype != shared.dtype
        or routed.device != shared.device
        or routed.stride(-1) != 1
        or (routed_row_offset is None and routed.shape != shared.shape)
        or (routed_row_offset is not None and routed_row_offset < 0)
    ):
        gate_out = F.linear(hidden_states, gate_weight)
        return shared_expert_gate_add(shared, gate_out, routed, routed_row_offset)
    rows, width = hidden_states.shape
    offset = 0 if routed_row_offset is None else routed_row_offset
    output = torch.empty(shared.shape, dtype=shared.dtype, device=shared.device)
    _fused_shared_gate_mul_add_kernel[(rows,)](
        hidden_states,
        gate_weight,
        shared,
        routed,
        output,
        hidden_states.stride(0),
        shared.stride(0),
        routed.stride(0),
        output.stride(0),
        routed.shape[0],
        offset,
        WIDTH=width,
        BLOCK_N=triton.next_power_of_2(width),
        enable_fp_fusion=False,
    )
    return output


def _fused_shared_expert_gate_mul_add_fake(
    hidden_states: torch.Tensor,
    gate_weight: torch.Tensor,
    shared: torch.Tensor,
    routed: torch.Tensor,
    routed_row_offset: int | None = None,
) -> torch.Tensor:
    return torch.empty(shared.shape, dtype=shared.dtype, device=shared.device)


direct_register_custom_op(
    op_name="qwen4_exp_fused_shared_gate_mul",
    op_func=fused_shared_expert_gate_mul,
    fake_impl=_fused_shared_expert_gate_mul_fake,
    mutates_args=[],
    dispatch_key="PrivateUse1",
)

direct_register_custom_op(
    op_name="qwen4_exp_fused_shared_gate_mul_add",
    op_func=fused_shared_expert_gate_mul_add,
    fake_impl=_fused_shared_expert_gate_mul_add_fake,
    mutates_args=[],
    dispatch_key="PrivateUse1",
)
