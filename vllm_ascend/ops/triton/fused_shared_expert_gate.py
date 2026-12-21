# SPDX-License-Identifier: Apache-2.0
"""Model-neutral fused decode shared-expert output gate and routed addition."""

import torch
import torch.nn.functional as F
from vllm.triton_utils import tl, triton
from vllm.utils.torch_utils import direct_register_custom_op

# Fused gate-projection + sigmoid + mul (+ routed_add) is strictly decode-sized:
# launching one program per token eliminates 2 kernel launches per MoE layer
# (F.linear + sigmoid + mul -> 1 Triton kernel) without regressing large prefill
# batches where Cube GEMM saturates better.
_FUSED_GATE_MAX_ROWS = 128
_FUSED_GATE_MAX_WIDTH = 8192


@triton.jit(do_not_specialize=["stride_xm", "stride_sm", "stride_om"])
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


@triton.jit(
    do_not_specialize=[
        "stride_xm",
        "stride_sm",
        "stride_rm",
        "stride_om",
        "routed_rows",
        "routed_row_offset",
    ]
)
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


def _fallback_gate_mul_add(
    hidden_states: torch.Tensor,
    gate_weight: torch.Tensor,
    shared: torch.Tensor,
    routed: torch.Tensor,
    routed_row_offset: int | None,
) -> torch.Tensor:
    if (
        shared.device.type == "npu"
        and hidden_states.ndim == 2
        and shared.ndim == 2
        and routed.ndim == 2
        and gate_weight.ndim == 2
        and (routed_row_offset is None or routed_row_offset >= 0)
    ):
        from vllm_ascend.ops.triton.qwen4_exp.moe_gate_add import shared_expert_gate_add

        gate_out = F.linear(hidden_states, gate_weight)
        if routed_row_offset is None:
            return shared_expert_gate_add(shared, gate_out, routed)
        return shared_expert_gate_add(shared, gate_out, routed, routed_row_offset)
    if routed_row_offset is None:
        if routed.shape != shared.shape:
            raise ValueError("Expected matching shared/routed matrices without a shard offset")
        gated = F.sigmoid(F.linear(hidden_states, gate_weight)) * shared
        return gated + routed
    if routed_row_offset < 0:
        raise ValueError("Routed row offset must be nonnegative")
    if routed.ndim != 2 or routed.shape[1] != shared.shape[1]:
        raise ValueError("Expected matching shared/routed feature widths")
    gated = F.sigmoid(F.linear(hidden_states, gate_weight)) * shared
    rows = shared.shape[0]
    end = min(routed_row_offset + rows, routed.shape[0])
    if end <= routed_row_offset:
        return gated
    valid = end - routed_row_offset
    if valid == rows:
        return gated + routed[routed_row_offset:end]
    out = gated.clone()
    out[:valid] += routed[routed_row_offset:end]
    return out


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
        return _fallback_gate_mul_add(hidden_states, gate_weight, shared, routed, routed_row_offset)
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
    op_name="fused_shared_expert_gate_mul",
    op_func=fused_shared_expert_gate_mul,
    fake_impl=_fused_shared_expert_gate_mul_fake,
    mutates_args=[],
    dispatch_key="PrivateUse1",
)

direct_register_custom_op(
    op_name="fused_shared_expert_gate_mul_add",
    op_func=fused_shared_expert_gate_mul_add,
    fake_impl=_fused_shared_expert_gate_mul_add_fake,
    mutates_args=[],
    dispatch_key="PrivateUse1",
)
