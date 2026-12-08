# SPDX-License-Identifier: Apache-2.0
"""Shared-expert output gate and routed-output addition."""

import torch
from vllm.triton_utils import tl, triton
from vllm.utils.torch_utils import direct_register_custom_op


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


@triton.jit(do_not_specialize=["rows"])
def _shared_expert_gate_add_rows_kernel(
    shared,
    gate,
    routed,
    output,
    rows,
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


@triton.jit(do_not_specialize=["rows", "routed_rows", "routed_row_offset"])
def _shared_expert_gate_add_shard_rows_kernel(
    shared,
    gate,
    routed,
    output,
    rows,
    width: tl.constexpr,
    shared_stride: tl.constexpr,
    gate_stride: tl.constexpr,
    routed_stride: tl.constexpr,
    routed_rows,
    routed_row_offset,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    row = tl.program_id(0) * BLOCK_M + tl.arange(0, BLOCK_M)
    col = tl.program_id(1) * BLOCK_N + tl.arange(0, BLOCK_N)
    mask = (row[:, None] < rows) & (col[None, :] < width)
    s = tl.load(shared + row[:, None] * shared_stride + col[None, :], mask, 0).to(tl.float32)
    routed_row = row + routed_row_offset
    r = tl.load(
        routed + routed_row[:, None] * routed_stride + col[None, :],
        mask & (routed_row[:, None] < routed_rows),
        0,
    ).to(tl.float32)
    g = tl.load(gate + row * gate_stride, row < rows, 0).to(tl.float32)
    scale = tl.sigmoid(g).to(gate.dtype.element_ty).to(tl.float32)
    gated = (s * scale[:, None]).to(shared.dtype.element_ty).to(tl.float32)
    tl.store(output + row[:, None] * width + col[None, :], gated + r, mask)


def shared_expert_gate_add_shard(
    shared: torch.Tensor,
    gate: torch.Tensor,
    routed: torch.Tensor,
    routed_row_offset: int,
) -> torch.Tensor:
    """Add a token shard of an already-reduced routed output before TP gather.

    Replicated shared-expert weights produce complete token-local values.
    Only padding beyond routed.shape[0] is masked; the caller must discard
    those rows after gathering. TP-partial routed inputs are not supported.
    """
    if routed_row_offset < 0:
        raise ValueError("Routed row offset must be nonnegative")
    return torch.ops.vllm.ascend_shared_expert_gate_add_shard(shared, gate, routed, routed_row_offset)


def _shared_expert_gate_add_shard_impl(
    shared: torch.Tensor,
    gate: torch.Tensor,
    routed: torch.Tensor,
    routed_row_offset: int,
) -> torch.Tensor:
    if shared.ndim != 2 or routed.ndim != 2 or routed.shape[1] != shared.shape[1] or gate.shape != (shared.shape[0], 1):
        raise ValueError("Expected matching shared/routed matrices and a [tokens, 1] gate")
    if shared.dtype not in (torch.float16, torch.bfloat16, torch.float32):
        raise ValueError("Shared-expert fusion requires floating-point inputs")
    if any(t.dtype != shared.dtype or t.device != shared.device for t in (gate, routed)):
        raise ValueError("Shared-expert inputs must have matching dtypes and devices")
    if shared.stride(1) != 1 or routed.stride(1) != 1:
        raise ValueError("Shared-expert activation features must be contiguous")
    output = torch.empty(shared.shape, dtype=shared.dtype, device=shared.device)
    rows, width = shared.shape
    if rows and width:
        # Keep gate arithmetic vector-valued even for small Decode shards.
        # The scalar lowering can discard BF16 intermediate rounding despite
        # enable_fp_fusion=False; the row kernel preserves both casts.
        _shared_expert_gate_add_shard_rows_kernel[(triton.cdiv(rows, 8), triton.cdiv(width, 512))](
            shared,
            gate,
            routed,
            output,
            rows,
            width,
            shared.stride(0),
            gate.stride(0),
            routed.stride(0),
            routed.shape[0],
            routed_row_offset,
            8,
            512,
            enable_fp_fusion=False,
        )
    return output


def _shared_expert_gate_add_shard_fake(
    shared: torch.Tensor,
    gate: torch.Tensor,
    routed: torch.Tensor,
    routed_row_offset: int,
) -> torch.Tensor:
    return torch.empty(shared.shape, dtype=shared.dtype, device=shared.device)


direct_register_custom_op(
    op_name="ascend_shared_expert_gate_add_shard",
    op_func=_shared_expert_gate_add_shard_impl,
    fake_impl=_shared_expert_gate_add_shard_fake,
    mutates_args=[],
    dispatch_key="PrivateUse1",
)
