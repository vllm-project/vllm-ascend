# SPDX-License-Identifier: Apache-2.0
"""Shared-expert output gate and routed-output addition."""

import torch
from vllm.triton_utils import tl, triton
from vllm.utils.torch_utils import direct_register_custom_op


def shared_expert_gate_add(shared: torch.Tensor, gate: torch.Tensor, routed: torch.Tensor) -> torch.Tensor:
    """Fuse a token-local shared gate with an already-reduced routed output."""
    if routed.shape != shared.shape:
        raise ValueError("Expected matching shared/routed matrices")
    return _shared_expert_gate_add_impl(shared, gate, routed, 0)


def _shared_expert_gate_add_fake(shared: torch.Tensor, gate: torch.Tensor, routed: torch.Tensor) -> torch.Tensor:
    return torch.empty(shared.shape, dtype=shared.dtype, device=shared.device)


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
    routed_rows,
    routed_row_offset,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    row = (tl.program_id(0) * BLOCK_M + tl.arange(0, BLOCK_M)).to(tl.int64)
    col = tl.program_id(1) * BLOCK_N + tl.arange(0, BLOCK_N)
    mask = (row[:, None] < rows) & (col[None, :] < WIDTH)
    s = tl.load(shared_ptr + row[:, None] * SHARED_STRIDE + col[None, :], mask, 0).to(tl.float32)
    routed_row = row + routed_row_offset
    r = tl.load(
        routed_ptr + routed_row[:, None] * ROUTED_STRIDE + col[None, :],
        mask & (routed_row[:, None] < routed_rows),
        0,
    ).to(tl.float32)
    g = tl.load(gate_ptr + row * GATE_STRIDE, row < rows, 0).to(tl.float32)
    scale = tl.sigmoid(g).to(gate_ptr.dtype.element_ty).to(tl.float32)
    gated = (s * scale[:, None]).to(shared_ptr.dtype.element_ty).to(tl.float32)
    tl.store(output_ptr + row[:, None] * WIDTH + col[None, :], gated + r, mask)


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
    return torch.ops.vllm.ascend_shared_expert_gate_add_shard(shared, gate, routed, routed_row_offset)


def _shared_expert_gate_add_impl(
    shared: torch.Tensor,
    gate: torch.Tensor,
    routed: torch.Tensor,
    routed_row_offset: int,
) -> torch.Tensor:
    if routed_row_offset < 0:
        raise ValueError("Routed row offset must be nonnegative")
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
        # Wide feature tiles reduce scheduling overhead for short token batches;
        # larger batches use more rows per tile to sustain memory throughput.
        block_m, block_n = (2, 2048) if rows <= 512 else (8, 512)
        block_n = min(block_n, triton.next_power_of_2(width))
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
            routed.shape[0],
            routed_row_offset,
            block_m,
            block_n,
            enable_fp_fusion=False,
        )
    return output


def _shared_expert_gate_add_shard_fake(
    shared: torch.Tensor,
    gate: torch.Tensor,
    routed: torch.Tensor,
    routed_row_offset: int,
) -> torch.Tensor:
    if routed_row_offset < 0:
        raise ValueError("Routed row offset must be nonnegative")
    return torch.empty(shared.shape, dtype=shared.dtype, device=shared.device)


direct_register_custom_op(
    op_name="ascend_shared_expert_gate_add_shard",
    op_func=_shared_expert_gate_add_impl,
    fake_impl=_shared_expert_gate_add_shard_fake,
    mutates_args=[],
    dispatch_key="PrivateUse1",
)


direct_register_custom_op(
    op_name="ascend_shared_expert_gate_add",
    op_func=shared_expert_gate_add,
    fake_impl=_shared_expert_gate_add_fake,
    mutates_args=[],
    dispatch_key="PrivateUse1",
)
