# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Ascend project
"""Triton-Ascend kernels for Qwen4Exp HyperConnection glue operations.

The math and public interfaces mirror
``vllm/models/qwen4_exp/nvidia/ops/hc.py``. CUDA PDL hooks are deliberately
omitted because triton-ascend launches on an NPU stream instead.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F
from vllm.triton_utils import tl, triton
from vllm.utils.torch_utils import direct_register_custom_op

from vllm_ascend.device.hardware_profile import HardwareCapability, get_current_hardware_profile

# Scale in the upstream HC injection formula: 2 * sigmoid(logit / hc_count).
_HC_INJECTION_SIGMOID_SCALE = tl.constexpr(2.0)
_HC_COMBINE_FINAL_BLOCK_SIZE = 1024
_HC_COMBINE_NORM_ROW_WISE_MIN_ROWS = 512


@triton.jit
def _grouped_gemma_rmsnorm_kernel(
    x_ptr,
    weight_ptr,
    output_ptr,
    stride_x_row,
    stride_output_row,
    GROUP_DIM: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
    NUM_GROUPS: tl.constexpr,
    WEIGHT_SHARED: tl.constexpr,
    EPS: tl.constexpr,
) -> None:
    program = tl.program_id(0)
    row = program // NUM_GROUPS
    group = program % NUM_GROUPS
    group_offsets = tl.arange(0, BLOCK_SIZE)
    mask = group_offsets < GROUP_DIM
    offsets = group * GROUP_DIM + group_offsets
    weight_offsets = group_offsets if WEIGHT_SHARED else offsets

    values = tl.load(
        x_ptr + row * stride_x_row + offsets,
        mask=mask,
        other=0.0,
    ).to(tl.float32)
    weights = tl.load(weight_ptr + weight_offsets, mask=mask, other=0.0)
    reciprocal_rms = tl.rsqrt(tl.sum(values * values) / GROUP_DIM + EPS)
    normalized = values * reciprocal_rms
    # Gemma RMSNorm uses (1 + weight), expressed as an FMA-friendly update.
    normalized += normalized * weights.to(tl.float32)
    tl.store(
        output_ptr + row * stride_output_row + offsets,
        normalized,
        mask=mask,
    )


def _grouped_gemma_rmsnorm(
    x: torch.Tensor,
    weight: torch.Tensor,
    eps: float,
    num_groups: int,
) -> torch.Tensor:
    num_groups = int(num_groups)
    eps = float(eps)
    if x.ndim != 2:
        raise ValueError("grouped Gemma RMSNorm expects a two-dimensional input")
    rows, dim = x.shape
    dim = int(dim)
    if num_groups <= 0 or dim % num_groups:
        raise ValueError(f"hidden dimension {dim} is not divisible by {num_groups}")
    if x.stride(1) != 1:
        raise ValueError("grouped Gemma RMSNorm requires unit inner stride")
    if not weight.is_contiguous():
        raise ValueError("grouped Gemma RMSNorm weight must be contiguous")
    group_dim = dim // num_groups
    weight_numel = int(weight.numel())
    if weight_numel not in (group_dim, dim):
        raise ValueError(f"expected {group_dim} or {dim} norm weights, got {weight_numel}")
    block_size = triton.next_power_of_2(group_dim)
    output = x.new_empty(x.shape)
    if rows:
        _grouped_gemma_rmsnorm_kernel[(rows * num_groups,)](
            x,
            weight,
            output,
            x.stride(0),
            output.stride(0),
            GROUP_DIM=group_dim,
            BLOCK_SIZE=block_size,
            NUM_GROUPS=num_groups,
            WEIGHT_SHARED=weight_numel == group_dim,
            EPS=eps,
        )
    return output


@triton.jit
def _hc_silu_kernel(
    x_ptr,
    output_ptr,
    stride_x_row,
    stride_output_row,
    DIM: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
    HC_COUNT: tl.constexpr,
) -> None:
    row = tl.program_id(0)
    offsets = tl.arange(0, BLOCK_SIZE)
    mask = offsets < DIM
    values = tl.load(
        x_ptr + row * stride_x_row + offsets,
        mask=mask,
        other=0.0,
    ).to(tl.float32)
    values /= HC_COUNT
    output = values * tl.sigmoid(values)
    tl.store(
        output_ptr + row * stride_output_row + offsets,
        output,
        mask=mask,
    )


def _hc_silu(x: torch.Tensor, hc_count: int) -> torch.Tensor:
    hc_count = int(hc_count)
    if x.ndim != 2 or x.stride(1) != 1:
        raise ValueError("HC SiLU expects a two-dimensional input with unit inner stride")
    if hc_count <= 0:
        raise ValueError("HC stream count must be positive")
    rows, dim = x.shape
    dim = int(dim)
    block_size = triton.next_power_of_2(dim)
    output = x.new_empty(x.shape)
    if rows:
        _hc_silu_kernel[(rows,)](
            x,
            output,
            x.stride(0),
            output.stride(0),
            DIM=dim,
            BLOCK_SIZE=block_size,
            HC_COUNT=hc_count,
        )
    return output


@triton.jit
def _hc_gate_mix_kernel(
    x_ptr,
    gate_ptr,
    output_ptr,
    stride_x_row,
    stride_gate_row,
    stride_output_row,
    GROUP_DIM: tl.constexpr,
    HC_COUNT: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
) -> None:
    row = tl.program_id(0)
    tile = tl.program_id(1)
    inner_offsets = tile * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = inner_offsets < GROUP_DIM
    accumulator = tl.zeros([BLOCK_SIZE], dtype=tl.float32)
    for stream in tl.static_range(HC_COUNT):
        offsets = stream * GROUP_DIM + inner_offsets
        gates = tl.load(
            gate_ptr + row * stride_gate_row + offsets,
            mask=mask,
            other=0.0,
        ).to(tl.float32)
        values = tl.load(
            x_ptr + row * stride_x_row + offsets,
            mask=mask,
            other=0.0,
        ).to(tl.float32)
        accumulator += tl.sigmoid(gates) * values
    accumulator /= HC_COUNT
    tl.store(
        output_ptr + row * stride_output_row + inner_offsets,
        accumulator,
        mask=mask,
    )


_HC_GATE_MIX_BLOCK_SIZE = 512
_HC_GATE_MIX_ROWS_PER_BLOCK = 8
_INT32_MAX = torch.iinfo(torch.int32).max


def _row_major_offset_exceeds_int32(rows: int, width: int, stride: int) -> bool:
    if rows == 0 or width == 0:
        return False
    return (rows - 1) * stride + width - 1 > _INT32_MAX


def _hc_gate_mix_needs_wide_offsets(
    rows: int,
    dim: int,
    group_dim: int,
    stride_x_row: int,
    stride_gate_row: int,
    stride_output_row: int,
) -> bool:
    return (
        _row_major_offset_exceeds_int32(rows, dim, stride_x_row)
        or _row_major_offset_exceeds_int32(rows, dim, stride_gate_row)
        or _row_major_offset_exceeds_int32(rows, group_dim, stride_output_row)
    )


def _hc_combine_norm_needs_wide_offsets(
    rows: int,
    residual_dim: int,
    group_dim: int,
    hc_count: int,
    stride_residual_row: int,
    stride_block_row: int,
    stride_injection_row: int,
    stride_combined_row: int,
    stride_normalized_row: int,
    has_injection: bool,
) -> bool:
    return (
        _row_major_offset_exceeds_int32(rows, residual_dim, stride_residual_row)
        or _row_major_offset_exceeds_int32(rows, group_dim, stride_block_row)
        or _row_major_offset_exceeds_int32(rows, residual_dim, stride_combined_row)
        or _row_major_offset_exceeds_int32(rows, residual_dim, stride_normalized_row)
        or (has_injection and _row_major_offset_exceeds_int32(rows, hc_count, stride_injection_row))
    )


@triton.jit(do_not_specialize=["rows"])
def _hc_gate_mix_row_block_kernel(
    x_ptr,
    gate_ptr,
    output_ptr,
    rows,
    stride_x_row,
    stride_gate_row,
    stride_output_row,
    GROUP_DIM: tl.constexpr,
    HC_COUNT: tl.constexpr,
    ROWS_PER_BLOCK: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
    WIDE_OFFSETS: tl.constexpr,
) -> None:
    row_block = tl.program_id(0)
    tile = tl.program_id(1)
    row_offsets = row_block * ROWS_PER_BLOCK + tl.arange(0, ROWS_PER_BLOCK)
    if WIDE_OFFSETS:
        # Triton row indices default to int32; widen before multiplying by a row stride.
        row_offsets = row_offsets.to(tl.int64)
    inner_offsets = tile * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    row_mask = row_offsets < rows
    inner_mask = inner_offsets < GROUP_DIM
    mask = row_mask[:, None] & inner_mask[None, :]
    accumulator = tl.zeros([ROWS_PER_BLOCK, BLOCK_SIZE], dtype=tl.float32)
    for stream in tl.static_range(HC_COUNT):
        column_offsets = stream * GROUP_DIM + inner_offsets
        x_offsets = row_offsets[:, None] * stride_x_row + column_offsets[None, :]
        gate_offsets = row_offsets[:, None] * stride_gate_row + column_offsets[None, :]
        gates = tl.load(gate_ptr + gate_offsets, mask=mask, other=0.0)
        values = tl.load(x_ptr + x_offsets, mask=mask, other=0.0)
        accumulator += tl.sigmoid(gates.to(tl.float32)) * values.to(tl.float32)
    accumulator /= HC_COUNT
    output_offsets = row_offsets[:, None] * stride_output_row + inner_offsets[None, :]
    tl.store(output_ptr + output_offsets, accumulator, mask=mask)


def _hc_gate_mix(
    x: torch.Tensor,
    gate: torch.Tensor,
    hc_count: int,
) -> torch.Tensor:
    hc_count = int(hc_count)
    if x.ndim != 2 or x.shape != gate.shape:
        raise ValueError("HyperConnection input and gate must be matching 2D tensors")
    if hc_count <= 0 or x.shape[1] % hc_count:
        raise ValueError("hidden dimension must be divisible by the HC stream count")
    if x.stride(1) != 1 or gate.stride(1) != 1:
        raise ValueError("HC gate mix requires unit inner strides")
    rows, dim = x.shape
    dim = int(dim)
    group_dim = dim // hc_count
    output = x.new_empty((rows, group_dim))
    block_size = _HC_GATE_MIX_BLOCK_SIZE
    profile = get_current_hardware_profile()
    if rows >= profile.qwen4exp_hc_gate_mix_row_block_min_rows and profile.supports(
        HardwareCapability.QWEN4EXP_HC_GATE_MIX_ROW_BLOCK
    ):
        wide_offsets = _hc_gate_mix_needs_wide_offsets(
            rows,
            dim,
            group_dim,
            x.stride(0),
            gate.stride(0),
            output.stride(0),
        )
        _hc_gate_mix_row_block_kernel[
            (
                triton.cdiv(rows, _HC_GATE_MIX_ROWS_PER_BLOCK),
                triton.cdiv(group_dim, block_size),
            )
        ](
            x,
            gate,
            output,
            rows,
            x.stride(0),
            gate.stride(0),
            output.stride(0),
            GROUP_DIM=group_dim,
            HC_COUNT=hc_count,
            ROWS_PER_BLOCK=_HC_GATE_MIX_ROWS_PER_BLOCK,
            BLOCK_SIZE=block_size,
            WIDE_OFFSETS=wide_offsets,
        )
    elif rows:
        _hc_gate_mix_kernel[(rows, triton.cdiv(group_dim, block_size))](
            x,
            gate,
            output,
            x.stride(0),
            gate.stride(0),
            output.stride(0),
            GROUP_DIM=group_dim,
            HC_COUNT=hc_count,
            BLOCK_SIZE=block_size,
        )
    return output


@triton.jit
def _hc_combine_kernel(
    residual_ptr,
    block_output_ptr,
    injection_ptr,
    output_ptr,
    stride_residual_row,
    stride_block_row,
    stride_injection_row,
    stride_output_row,
    GROUP_DIM: tl.constexpr,
    HC_COUNT: tl.constexpr,
    HAS_INJECTION: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
) -> None:
    row = tl.program_id(0)
    stream = tl.program_id(1)
    tile = tl.program_id(2)
    inner_offsets = tile * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = inner_offsets < GROUP_DIM
    offsets = stream * GROUP_DIM + inner_offsets
    residual = tl.load(
        residual_ptr + row * stride_residual_row + offsets,
        mask=mask,
        other=0.0,
    ).to(tl.float32)
    block_output = tl.load(
        block_output_ptr + row * stride_block_row + inner_offsets,
        mask=mask,
        other=0.0,
    ).to(tl.float32)
    if HAS_INJECTION:
        injection = tl.load(injection_ptr + row * stride_injection_row + stream).to(tl.float32)
        block_output *= 2.0 * tl.sigmoid(injection / HC_COUNT)
    tl.store(
        output_ptr + row * stride_output_row + offsets,
        residual + block_output,
        mask=mask,
    )


def _validate_combine_inputs(
    residual: torch.Tensor,
    block_output: torch.Tensor,
    injection_logits: torch.Tensor | None,
    hc_count: int,
) -> tuple[int, int]:
    hc_count = int(hc_count)
    if residual.ndim != 2:
        raise ValueError("residual must be [rows, HC * hidden_size]")
    rows, dim = residual.shape
    dim = int(dim)
    if hc_count <= 0 or dim % hc_count:
        raise ValueError("residual must be [rows, HC * hidden_size]")
    group_dim = dim // hc_count
    if block_output.shape != (rows, group_dim):
        raise ValueError(f"block output must have shape {(rows, group_dim)}")
    if residual.stride(1) != 1 or block_output.stride(1) != 1:
        raise ValueError("HC combine requires unit inner strides")
    if injection_logits is not None:
        if injection_logits.shape != (rows, hc_count):
            raise ValueError(f"injection logits must have shape {(rows, hc_count)}")
        if injection_logits.stride(1) != 1:
            raise ValueError("HC injection logits require unit inner stride")
    return rows, group_dim


def _hc_combine(
    residual: torch.Tensor,
    block_output: torch.Tensor,
    injection_logits: torch.Tensor | None,
    hc_count: int,
) -> torch.Tensor:
    hc_count = int(hc_count)
    rows, group_dim = _validate_combine_inputs(residual, block_output, injection_logits, hc_count)
    output = residual.new_empty(residual.shape)
    block_size = 512
    if rows:
        injection_ptr = residual if injection_logits is None else injection_logits
        injection_stride = 0 if injection_logits is None else injection_logits.stride(0)
        _hc_combine_kernel[(rows, hc_count, triton.cdiv(group_dim, block_size))](
            residual,
            block_output,
            injection_ptr,
            output,
            residual.stride(0),
            block_output.stride(0),
            injection_stride,
            output.stride(0),
            GROUP_DIM=group_dim,
            HC_COUNT=hc_count,
            HAS_INJECTION=injection_logits is not None,
            BLOCK_SIZE=block_size,
        )
    return output


def _validate_combine_final_inputs(
    residual: torch.Tensor,
    block_output: torch.Tensor,
    injection: torch.Tensor | None,
    hc_count: int,
) -> tuple[int, int]:
    hc_count = int(hc_count)
    if residual.ndim != 2:
        raise ValueError("residual must be [rows, HC * hidden_size]")
    rows, dim = residual.shape
    dim = int(dim)
    if hc_count <= 0 or dim % hc_count:
        raise ValueError("HC residual width must be divisible by a positive channel count")
    group_dim = dim // hc_count
    if block_output.shape != (rows, group_dim):
        raise ValueError(f"block output must have shape {(rows, group_dim)}")
    if residual.stride(1) != 1 or block_output.stride(1) != 1:
        raise ValueError("HC combine requires unit inner strides")
    if injection is not None:
        if injection.shape != (rows, hc_count):
            raise ValueError(f"final injection must have shape {(rows, hc_count)}")
        if injection.stride(1) != 1:
            raise ValueError("HC combine requires unit inner strides")
    return rows, group_dim


@triton.jit
def _hc_combine_final_kernel(
    residual_ptr,
    block_output_ptr,
    injection_ptr,
    output_ptr,
    stride_residual_row,
    stride_block_row,
    stride_injection_row,
    stride_output_row,
    GROUP_DIM: tl.constexpr,
    HC_COUNT: tl.constexpr,
    HAS_INJECTION: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
) -> None:
    row = tl.program_id(0)
    stream = tl.program_id(1)
    tile = tl.program_id(2)
    inner_offsets = tile * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = inner_offsets < GROUP_DIM
    offsets = stream * GROUP_DIM + inner_offsets
    residual = tl.load(
        residual_ptr + row * stride_residual_row + offsets,
        mask=mask,
        other=0.0,
    ).to(tl.float32)
    block_output = tl.load(
        block_output_ptr + row * stride_block_row + inner_offsets,
        mask=mask,
        other=0.0,
    ).to(tl.float32)
    if HAS_INJECTION:
        injection = tl.load(injection_ptr + row * stride_injection_row + stream).to(tl.float32)
        block_output *= injection
    tl.store(
        output_ptr + row * stride_output_row + offsets,
        residual + block_output,
        mask=mask,
    )


def _hc_combine_final(
    residual: torch.Tensor,
    block_output: torch.Tensor,
    injection: torch.Tensor | None,
    hc_count: int,
) -> torch.Tensor:
    hc_count = int(hc_count)
    if block_output.device != residual.device or (injection is not None and injection.device != residual.device):
        raise ValueError("HC combine inputs must be on the same NPU device")
    rows, group_dim = _validate_combine_final_inputs(residual, block_output, injection, hc_count)
    output = residual.new_empty(residual.shape)
    if rows:
        _hc_combine_final_kernel[(rows, hc_count, triton.cdiv(group_dim, _HC_COMBINE_FINAL_BLOCK_SIZE))](
            residual,
            block_output,
            residual if injection is None else injection,
            output,
            residual.stride(0),
            block_output.stride(0),
            0 if injection is None else injection.stride(0),
            output.stride(0),
            GROUP_DIM=group_dim,
            HC_COUNT=hc_count,
            HAS_INJECTION=injection is not None,
            BLOCK_SIZE=_HC_COMBINE_FINAL_BLOCK_SIZE,
        )
    return output


def _hc_combine_final_fake(
    residual: torch.Tensor,
    block_output: torch.Tensor,
    injection: torch.Tensor | None,
    hc_count: int,
) -> torch.Tensor:
    del block_output, injection, hc_count
    return residual.new_empty(residual.shape)


direct_register_custom_op(
    op_name="qwen4_exp_ascend_hc_combine_final",
    op_func=_hc_combine_final,
    fake_impl=_hc_combine_final_fake,
    mutates_args=[],
    dispatch_key="PrivateUse1",
)


def _fallback_hc_combine_final(
    residual: torch.Tensor,
    block_output: torch.Tensor,
    injection: torch.Tensor | None,
    hc_count: int,
) -> torch.Tensor:
    group_dim = residual.shape[-1] // hc_count
    residual_grouped = residual.unflatten(-1, (hc_count, group_dim)).float()
    block = block_output.float().unsqueeze(-2)
    if injection is not None:
        block = block * injection.float().unsqueeze(-1)
    return (residual_grouped + block).flatten(-2).to(residual.dtype)


def combine_final(
    residual: torch.Tensor,
    block_output: torch.Tensor,
    injection: torch.Tensor | None,
    hc_count: int,
) -> torch.Tensor:
    """Write back final injection weights without applying another sigmoid."""
    if residual.device.type != "npu":
        return _fallback_hc_combine_final(residual, block_output, injection, hc_count)
    return torch.ops.vllm.qwen4_exp_ascend_hc_combine_final(residual, block_output, injection, hc_count)


@triton.jit
def _hc_combine_norm_stream(
    residual_ptr,
    injection_ptr,
    weight_ptr,
    combined_ptr,
    normalized_ptr,
    block_output,
    row,
    stream,
    inner_offsets,
    mask,
    stride_residual_row,
    stride_injection_row,
    stride_combined_row,
    stride_normalized_row,
    GROUP_DIM: tl.constexpr,
    HC_COUNT: tl.constexpr,
    HAS_INJECTION: tl.constexpr,
    WEIGHT_SHARED: tl.constexpr,
    EPS: tl.constexpr,
) -> None:
    offsets = stream * GROUP_DIM + inner_offsets
    weight_offsets = inner_offsets if WEIGHT_SHARED else offsets

    residual = tl.load(
        residual_ptr + row * stride_residual_row + offsets,
        mask=mask,
        other=0.0,
    ).to(tl.float32)
    if HAS_INJECTION:
        injection = tl.load(injection_ptr + row * stride_injection_row + stream).to(tl.float32)
        block_output *= _HC_INJECTION_SIGMOID_SCALE * tl.sigmoid(injection / HC_COUNT)

    # Preserve the unfused combine -> BF16 materialization -> RMSNorm boundary.
    combined = (residual + block_output).to(combined_ptr.dtype.element_ty)
    tl.store(
        combined_ptr + row * stride_combined_row + offsets,
        combined,
        mask=mask,
    )
    combined_fp32 = combined.to(tl.float32)
    reciprocal_rms = tl.rsqrt(tl.sum(combined_fp32 * combined_fp32) / GROUP_DIM + EPS)
    weights = tl.load(weight_ptr + weight_offsets, mask=mask, other=0.0)
    normalized = combined_fp32 * reciprocal_rms
    normalized += normalized * weights.to(tl.float32)
    tl.store(
        normalized_ptr + row * stride_normalized_row + offsets,
        normalized,
        mask=mask,
    )


@triton.jit
def _hc_combine_norm_kernel(
    residual_ptr,
    block_output_ptr,
    injection_ptr,
    weight_ptr,
    combined_ptr,
    normalized_ptr,
    stride_residual_row,
    stride_block_row,
    stride_injection_row,
    stride_combined_row,
    stride_normalized_row,
    GROUP_DIM: tl.constexpr,
    HC_COUNT: tl.constexpr,
    HAS_INJECTION: tl.constexpr,
    WEIGHT_SHARED: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
    EPS: tl.constexpr,
    STREAMS_PER_PROGRAM: tl.constexpr,
    WIDE_OFFSETS: tl.constexpr,
) -> None:
    program = tl.program_id(0)
    stream_groups = HC_COUNT // STREAMS_PER_PROGRAM
    row = program // stream_groups
    stream_group = program % stream_groups
    if WIDE_OFFSETS:
        row = row.to(tl.int64)
    first_stream = stream_group * STREAMS_PER_PROGRAM
    inner_offsets = tl.arange(0, BLOCK_SIZE)
    mask = inner_offsets < GROUP_DIM
    block_output = tl.load(
        block_output_ptr + row * stride_block_row + inner_offsets,
        mask=mask,
        other=0.0,
    ).to(tl.float32)
    for stream_offset in tl.static_range(STREAMS_PER_PROGRAM):
        stream = first_stream + stream_offset
        _hc_combine_norm_stream(
            residual_ptr,
            injection_ptr,
            weight_ptr,
            combined_ptr,
            normalized_ptr,
            block_output,
            row,
            stream,
            inner_offsets,
            mask,
            stride_residual_row,
            stride_injection_row,
            stride_combined_row,
            stride_normalized_row,
            GROUP_DIM,
            HC_COUNT,
            HAS_INJECTION,
            WEIGHT_SHARED,
            EPS,
        )


def _hc_combine_norm(
    residual: torch.Tensor,
    block_output: torch.Tensor,
    injection_logits: torch.Tensor | None,
    norm_weight: torch.Tensor,
    eps: float,
    hc_count: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    hc_count = int(hc_count)
    eps = float(eps)
    rows, group_dim = _validate_combine_inputs(residual, block_output, injection_logits, hc_count)
    if not norm_weight.is_contiguous():
        raise ValueError("HC norm weight must be contiguous")
    residual_dim = int(residual.shape[1])
    norm_weight_numel = int(norm_weight.numel())
    if norm_weight_numel not in (group_dim, residual_dim):
        raise ValueError(f"expected {group_dim} or {residual_dim} norm weights, got {norm_weight_numel}")
    block_size = triton.next_power_of_2(group_dim)
    combined = residual.new_empty(residual.shape)
    normalized = residual.new_empty(residual.shape)
    if rows:
        injection_ptr = residual if injection_logits is None else injection_logits
        injection_stride = 0 if injection_logits is None else injection_logits.stride(0)
        # One program handles the historical single stream or all streams on
        # the row-wise path while loading the block-output row only once.
        streams_per_program = 1
        if rows >= _HC_COMBINE_NORM_ROW_WISE_MIN_ROWS and norm_weight_numel != group_dim:
            streams_per_program = hc_count
        stream_groups = hc_count // streams_per_program
        wide_offsets = _hc_combine_norm_needs_wide_offsets(
            rows,
            residual_dim,
            group_dim,
            hc_count,
            residual.stride(0),
            block_output.stride(0),
            injection_stride,
            combined.stride(0),
            normalized.stride(0),
            injection_logits is not None,
        )
        _hc_combine_norm_kernel[(rows * stream_groups,)](
            residual,
            block_output,
            injection_ptr,
            norm_weight,
            combined,
            normalized,
            residual.stride(0),
            block_output.stride(0),
            injection_stride,
            combined.stride(0),
            normalized.stride(0),
            GROUP_DIM=group_dim,
            HC_COUNT=hc_count,
            HAS_INJECTION=injection_logits is not None,
            WEIGHT_SHARED=norm_weight_numel == group_dim,
            BLOCK_SIZE=block_size,
            EPS=eps,
            STREAMS_PER_PROGRAM=streams_per_program,
            WIDE_OFFSETS=wide_offsets,
        )
    return combined, normalized


def _same_shape_fake(x: torch.Tensor, *args) -> torch.Tensor:
    return x.new_empty(x.shape)


def _hc_gate_mix_fake(
    x: torch.Tensor,
    gate: torch.Tensor,
    hc_count: int,
) -> torch.Tensor:
    del gate
    return x.new_empty((x.shape[0], x.shape[1] // hc_count))


def _hc_combine_fake(
    residual: torch.Tensor,
    block_output: torch.Tensor,
    injection_logits: torch.Tensor | None,
    hc_count: int,
) -> torch.Tensor:
    del block_output, injection_logits, hc_count
    return residual.new_empty(residual.shape)


def _hc_combine_norm_fake(
    residual: torch.Tensor,
    block_output: torch.Tensor,
    injection_logits: torch.Tensor | None,
    norm_weight: torch.Tensor,
    eps: float,
    hc_count: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    del block_output, injection_logits, norm_weight, eps, hc_count
    return residual.new_empty(residual.shape), residual.new_empty(residual.shape)


direct_register_custom_op(
    op_name="qwen4_exp_ascend_grouped_gemma_rmsnorm",
    op_func=_grouped_gemma_rmsnorm,
    fake_impl=_same_shape_fake,
    mutates_args=[],
    dispatch_key="PrivateUse1",
)
direct_register_custom_op(
    op_name="qwen4_exp_ascend_hc_silu",
    op_func=_hc_silu,
    fake_impl=_same_shape_fake,
    mutates_args=[],
    dispatch_key="PrivateUse1",
)
direct_register_custom_op(
    op_name="qwen4_exp_ascend_hc_gate_mix",
    op_func=_hc_gate_mix,
    fake_impl=_hc_gate_mix_fake,
    mutates_args=[],
    dispatch_key="PrivateUse1",
)
direct_register_custom_op(
    op_name="qwen4_exp_ascend_hc_combine",
    op_func=_hc_combine,
    fake_impl=_hc_combine_fake,
    mutates_args=[],
    dispatch_key="PrivateUse1",
)
direct_register_custom_op(
    op_name="qwen4_exp_ascend_hc_combine_norm",
    op_func=_hc_combine_norm,
    fake_impl=_hc_combine_norm_fake,
    mutates_args=[],
    dispatch_key="PrivateUse1",
)


def _fallback_grouped_gemma_rmsnorm(
    x: torch.Tensor,
    weight: torch.Tensor,
    eps: float,
    num_groups: int,
) -> torch.Tensor:
    if x.shape[-1] % num_groups:
        raise ValueError("hidden size must be divisible by the HC stream count")
    group_dim = x.shape[-1] // num_groups
    grouped = x.unflatten(-1, (num_groups, group_dim)).float()
    reciprocal_rms = torch.rsqrt(grouped.square().mean(dim=-1, keepdim=True) + eps)
    if weight.numel() == group_dim:
        affine = weight.reshape(1, 1, group_dim)
    elif weight.numel() == x.shape[-1]:
        affine = weight.reshape(1, num_groups, group_dim)
    else:
        raise ValueError("HC norm weight has an incompatible shape")
    return (grouped * reciprocal_rms * (1.0 + affine.float())).flatten(-2).to(x.dtype)


def _fallback_hc_gate_mix(
    x: torch.Tensor,
    gate: torch.Tensor,
    hc_count: int,
) -> torch.Tensor:
    if x.shape != gate.shape:
        raise ValueError("HC input and gate shapes must match")
    group_dim = x.shape[-1] // hc_count
    grouped = x.unflatten(-1, (hc_count, group_dim)).float()
    gates = torch.sigmoid(gate.float()).unflatten(-1, (hc_count, group_dim))
    return (grouped * gates).mean(dim=-2).to(x.dtype)


def _fallback_hc_combine(
    residual: torch.Tensor,
    block_output: torch.Tensor,
    injection_logits: torch.Tensor | None,
    hc_count: int,
) -> torch.Tensor:
    group_dim = residual.shape[-1] // hc_count
    residual_grouped = residual.unflatten(-1, (hc_count, group_dim)).float()
    block = block_output.float().unsqueeze(-2)
    if injection_logits is not None:
        injection = 2.0 * torch.sigmoid(injection_logits.float() / hc_count)
        block = block * injection.unsqueeze(-1)
    return (residual_grouped + block).flatten(-2).to(residual.dtype)


def grouped_gemma_rmsnorm(
    x: torch.Tensor,
    weight: torch.Tensor,
    eps: float,
    num_groups: int,
) -> torch.Tensor:
    if x.device.type != "npu":
        return _fallback_grouped_gemma_rmsnorm(x, weight, eps, num_groups)
    return torch.ops.vllm.qwen4_exp_ascend_grouped_gemma_rmsnorm(x, weight, eps, num_groups)


def hc_silu(x: torch.Tensor, hc_count: int) -> torch.Tensor:
    if x.device.type != "npu":
        return F.silu(x.float() / hc_count).to(x.dtype)
    return torch.ops.vllm.qwen4_exp_ascend_hc_silu(x, hc_count)


def hc_gate_mix(
    x: torch.Tensor,
    gate: torch.Tensor,
    hc_count: int,
) -> torch.Tensor:
    if x.device.type != "npu":
        return _fallback_hc_gate_mix(x, gate, hc_count)
    return torch.ops.vllm.qwen4_exp_ascend_hc_gate_mix(x, gate, hc_count)


def hc_combine(
    residual: torch.Tensor,
    block_output: torch.Tensor,
    injection_logits: torch.Tensor | None,
    hc_count: int,
) -> torch.Tensor:
    if residual.device.type != "npu":
        return _fallback_hc_combine(residual, block_output, injection_logits, hc_count)
    return torch.ops.vllm.qwen4_exp_ascend_hc_combine(residual, block_output, injection_logits, hc_count)


def hc_combine_norm(
    residual: torch.Tensor,
    block_output: torch.Tensor,
    injection_logits: torch.Tensor | None,
    norm_weight: torch.Tensor,
    eps: float,
    hc_count: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    if residual.device.type != "npu":
        combined = _fallback_hc_combine(residual, block_output, injection_logits, hc_count)
        normalized = _fallback_grouped_gemma_rmsnorm(combined, norm_weight, eps, hc_count)
        return combined, normalized
    return torch.ops.vllm.qwen4_exp_ascend_hc_combine_norm(
        residual,
        block_output,
        injection_logits,
        norm_weight,
        eps,
        hc_count,
    )


__all__ = [
    "grouped_gemma_rmsnorm",
    "hc_combine",
    "combine_final",
    "hc_combine_norm",
    "hc_gate_mix",
    "hc_silu",
    "gather_mtp_step0_rows",
    "tp_gather_transpose_grouped_gemma_rmsnorm",
]


@triton.jit
def _tp_gather_transpose_grouped_gemma_rmsnorm_kernel(
    gathered_ptr,
    weight_ptr,
    hidden_out_ptr,
    norm_out_ptr,
    stride_rank,
    stride_row,
    stride_group,
    stride_hidden_row,
    stride_norm_row,
    LOCAL_DIM: tl.constexpr,
    GROUP_DIM: tl.constexpr,
    TP_SIZE: tl.constexpr,
    NUM_GROUPS: tl.constexpr,
    WEIGHT_SHARED: tl.constexpr,
    EPS: tl.constexpr,
) -> None:
    """Fuse TP dim=0 AllGather transpose [TP, N, C, D/TP] -> [N, C*D] with grouped Gemma RMSNorm."""
    program = tl.program_id(0)
    row = program // NUM_GROUPS
    group = program % NUM_GROUPS
    local_offsets = tl.arange(0, LOCAL_DIM)
    sum_sq = 0.0
    for r in tl.static_range(0, TP_SIZE):
        src_ptr = gathered_ptr + r * stride_rank + row * stride_row + group * stride_group + local_offsets
        vals = tl.load(src_ptr)
        dst_off = group * GROUP_DIM + r * LOCAL_DIM + local_offsets
        tl.store(hidden_out_ptr + row * stride_hidden_row + dst_off, vals)
        vals_f32 = vals.to(tl.float32)
        sum_sq += tl.sum(vals_f32 * vals_f32)
    reciprocal_rms = tl.rsqrt(sum_sq / GROUP_DIM + EPS)
    for r in tl.static_range(0, TP_SIZE):
        src_ptr = gathered_ptr + r * stride_rank + row * stride_row + group * stride_group + local_offsets
        dst_off = group * GROUP_DIM + r * LOCAL_DIM + local_offsets
        vals_f32 = tl.load(src_ptr).to(tl.float32)
        w_off = (r * LOCAL_DIM + local_offsets) if WEIGHT_SHARED else dst_off
        weights = tl.load(weight_ptr + w_off).to(tl.float32)
        normalized = vals_f32 * reciprocal_rms
        normalized += normalized * weights
        tl.store(norm_out_ptr + row * stride_norm_row + dst_off, normalized)


def _tp_gather_transpose_grouped_gemma_rmsnorm(
    gathered_tp: torch.Tensor,
    weight: torch.Tensor,
    eps: float,
    num_groups: int,
    tp_size: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    tp_size = int(tp_size)
    num_groups = int(num_groups)
    if gathered_tp.ndim != 3:
        raise ValueError("TP gather transpose grouped Gemma RMSNorm expects a 3-D input [TP*N, C, D/TP]")
    total_rows, hc_count, local_dim = gathered_tp.shape
    if tp_size <= 0 or total_rows % tp_size != 0:
        raise ValueError(f"gathered rows {total_rows} is not divisible by tp_size {tp_size}")
    if hc_count != num_groups:
        raise ValueError(f"expected {num_groups} HC groups, got {hc_count}")
    if local_dim <= 0 or (local_dim & (local_dim - 1)) != 0:
        raise ValueError(f"local_dim {local_dim} must be a positive power of two")
    if not weight.is_contiguous():
        raise ValueError("grouped Gemma RMSNorm weight must be contiguous")
    rows = total_rows // tp_size
    group_dim = local_dim * tp_size
    hidden_dim = hc_count * group_dim
    weight_numel = int(weight.numel())
    if weight_numel not in (group_dim, hidden_dim):
        raise ValueError(f"expected {group_dim} or {hidden_dim} norm weights, got {weight_numel}")
    viewed = gathered_tp.view(tp_size, rows, hc_count, local_dim)
    hidden_out = gathered_tp.new_empty((rows, hidden_dim))
    norm_out = gathered_tp.new_empty((rows, hidden_dim))
    if rows:
        _tp_gather_transpose_grouped_gemma_rmsnorm_kernel[(rows * num_groups,)](
            viewed,
            weight,
            hidden_out,
            norm_out,
            viewed.stride(0),
            viewed.stride(1),
            viewed.stride(2),
            hidden_out.stride(0),
            norm_out.stride(0),
            LOCAL_DIM=local_dim,
            GROUP_DIM=group_dim,
            TP_SIZE=tp_size,
            NUM_GROUPS=num_groups,
            WEIGHT_SHARED=weight_numel == group_dim,
            EPS=float(eps),
        )
    return hidden_out, norm_out


def _tp_gather_transpose_grouped_gemma_rmsnorm_fake(
    gathered_tp: torch.Tensor,
    weight: torch.Tensor,
    eps: float,
    num_groups: int,
    tp_size: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    del weight, eps, num_groups
    total_rows, hc_count, local_dim = gathered_tp.shape
    rows = total_rows // tp_size
    hidden_dim = hc_count * local_dim * tp_size
    return gathered_tp.new_empty((rows, hidden_dim)), gathered_tp.new_empty((rows, hidden_dim))


direct_register_custom_op(
    op_name="ascend_tp_gather_transpose_grouped_gemma_rmsnorm",
    op_func=_tp_gather_transpose_grouped_gemma_rmsnorm,
    fake_impl=_tp_gather_transpose_grouped_gemma_rmsnorm_fake,
    mutates_args=[],
    dispatch_key="PrivateUse1",
)


def _fallback_tp_gather_transpose_grouped_gemma_rmsnorm(
    gathered_tp: torch.Tensor,
    weight: torch.Tensor,
    eps: float,
    num_groups: int,
    tp_size: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    total_rows, hc_count, local_dim = gathered_tp.shape
    rows = total_rows // tp_size
    hidden_out = (
        gathered_tp.view(tp_size, rows, hc_count, local_dim)
        .permute(1, 2, 0, 3)
        .reshape(rows, hc_count * local_dim * tp_size)
        .contiguous()
    )
    norm_out = _fallback_grouped_gemma_rmsnorm(hidden_out, weight, eps, num_groups)
    return hidden_out, norm_out


def tp_gather_transpose_grouped_gemma_rmsnorm(
    gathered_tp: torch.Tensor,
    weight: torch.Tensor,
    eps: float,
    num_groups: int,
    tp_size: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Transpose TP dim=0 gathered [TP*N, C, D/TP] into [N, C*D] and compute grouped Gemma RMSNorm."""
    if gathered_tp.device.type != "npu":
        return _fallback_tp_gather_transpose_grouped_gemma_rmsnorm(gathered_tp, weight, eps, num_groups, tp_size)
    return torch.ops.vllm.ascend_tp_gather_transpose_grouped_gemma_rmsnorm(
        gathered_tp, weight, float(eps), int(num_groups), int(tp_size)
    )


@triton.jit
def _gather_mtp_step0_rows_kernel(
    hidden_ptr,
    attn_ptr,
    inj_ptr,
    indices_ptr,
    out_hidden_ptr,
    out_attn_ptr,
    out_inj_ptr,
    stride_h_row,
    stride_a_row,
    stride_i_row,
    stride_oh_row,
    stride_oa_row,
    stride_oi_row,
    HIDDEN_DIM: tl.constexpr,
    ATTN_DIM: tl.constexpr,
    INJ_DIM: tl.constexpr,
    INJ_BLOCK: tl.constexpr,
    HAS_INJ: tl.constexpr,
    BLOCK: tl.constexpr,
) -> None:
    """Gather (hidden_states, attn_out, injection) rows for MTP Step 0 post-attention early slice."""
    out_row = tl.program_id(0)
    src_row = tl.load(indices_ptr + out_row).to(tl.int64)
    for start in tl.static_range(0, HIDDEN_DIM, BLOCK):
        offs = start + tl.arange(0, BLOCK)
        mask = offs < HIDDEN_DIM
        val = tl.load(hidden_ptr + src_row * stride_h_row + offs, mask=mask)
        tl.store(out_hidden_ptr + out_row * stride_oh_row + offs, val, mask=mask)
    for start in tl.static_range(0, ATTN_DIM, BLOCK):
        offs = start + tl.arange(0, BLOCK)
        mask = offs < ATTN_DIM
        val = tl.load(attn_ptr + src_row * stride_a_row + offs, mask=mask)
        tl.store(out_attn_ptr + out_row * stride_oa_row + offs, val, mask=mask)
    if HAS_INJ:
        inj_offs = tl.arange(0, INJ_BLOCK)
        inj_mask = inj_offs < INJ_DIM
        ival = tl.load(inj_ptr + src_row * stride_i_row + inj_offs, mask=inj_mask)
        tl.store(out_inj_ptr + out_row * stride_oi_row + inj_offs, ival, mask=inj_mask)


def gather_mtp_step0_rows(
    hidden_states: torch.Tensor,
    attn_out: torch.Tensor,
    injection: torch.Tensor | None,
    indices: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
    """Fused single-kernel gather of Step 0 post-attention tensors to num_reqs rows."""
    if hidden_states.device.type != "npu":
        idx = indices.to(torch.int64)
        out_hidden = hidden_states.index_select(0, idx)
        out_attn = attn_out.index_select(0, idx)
        out_inj = injection.index_select(0, idx) if injection is not None else None
        return out_hidden, out_attn, out_inj
    out_rows = int(indices.shape[0])
    out_hidden = hidden_states.new_empty((out_rows, hidden_states.shape[1]))
    out_attn = attn_out.new_empty((out_rows, attn_out.shape[1]))
    has_inj = injection is not None
    if has_inj:
        assert injection is not None
        out_inj = injection.new_empty((out_rows, injection.shape[1]))
        inj_tensor = injection
        inj_dim = int(injection.shape[1])
        inj_block = max(16, triton.next_power_of_2(inj_dim))
        stride_i = injection.stride(0)
        stride_oi = out_inj.stride(0)
    else:
        out_inj = out_attn
        inj_tensor = attn_out
        inj_dim = 1
        inj_block = 16
        stride_i = 0
        stride_oi = 0
    if out_rows > 0:
        _gather_mtp_step0_rows_kernel[(out_rows,)](
            hidden_states,
            attn_out,
            inj_tensor,
            indices,
            out_hidden,
            out_attn,
            out_inj,
            hidden_states.stride(0),
            attn_out.stride(0),
            stride_i,
            out_hidden.stride(0),
            out_attn.stride(0),
            stride_oi,
            HIDDEN_DIM=int(hidden_states.shape[1]),
            ATTN_DIM=int(attn_out.shape[1]),
            INJ_DIM=inj_dim,
            INJ_BLOCK=inj_block,
            HAS_INJ=has_inj,
            BLOCK=2048,
        )
    return out_hidden, out_attn, (out_inj if has_inj else None)
