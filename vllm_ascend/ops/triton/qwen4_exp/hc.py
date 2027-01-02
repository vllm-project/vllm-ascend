# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Ascend project
"""Triton-Ascend kernels for Qwen4Exp HyperConnection glue operations.

The math and public interfaces mirror
``vllm/models/qwen4_exp/nvidia/ops/hc.py``. CUDA PDL hooks are deliberately
omitted because triton-ascend launches on an NPU stream instead.
"""

from __future__ import annotations

from functools import lru_cache

import torch
import torch.nn.functional as F
from vllm import envs
from vllm.triton_utils import HAS_TRITON, tl, triton
from vllm.utils.torch_utils import direct_register_custom_op

from vllm_ascend.device.device_config import get_ascend_device_type
from vllm_ascend.device.hardware import AscendDeviceType
from vllm_ascend.device.hardware_profile import HardwareCapability, get_current_hardware_profile
from vllm_ascend.ops.triton.qwen4_exp import hc_prefill
from vllm_ascend.quantization.prepared_linear_input import PreparedLinearInput
from vllm_ascend.utils import ACL_FORMAT_FRACTAL_ND, is_internal_npu_format

_HC_COMBINE_FINAL_BLOCK_SIZE = 1024


@lru_cache(maxsize=1)
def _textgr_decomposed_nz_supported() -> bool:
    return get_ascend_device_type() in {AscendDeviceType.A2, AscendDeviceType.A3, AscendDeviceType.A5}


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
    row = (program // NUM_GROUPS).to(tl.int64)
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
    row = tl.program_id(0).to(tl.int64)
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
def _hc_down_silu_inject_kernel(
    down,
    activated,
    injection,
    row_stride,
    column_stride,
    LOWRANK: tl.constexpr,
    HC_COUNT: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
):
    row = tl.program_id(0)
    column = tl.arange(0, BLOCK_SIZE)
    values = (
        tl.load(
            down + row * row_stride + column * column_stride,
            column < LOWRANK + HC_COUNT,
            other=0,
        ).to(tl.float32)
        / HC_COUNT
    )
    sigmoid = tl.sigmoid(values)
    tl.store(activated + row * LOWRANK + column, values * sigmoid, column < LOWRANK)
    tl.store(
        injection + row * HC_COUNT + column - LOWRANK,
        2.0 * sigmoid,
        (column >= LOWRANK) & (column < LOWRANK + HC_COUNT),
    )


def _hc_down_silu_inject(down: torch.Tensor, lowrank: int, hc_count: int) -> tuple[torch.Tensor, torch.Tensor]:
    """Activate both outputs of TextGR's merged down projection."""
    if down.device.type != "npu":
        values = down.float() / hc_count
        return F.silu(values[:, :lowrank]).to(down.dtype), (2.0 * values[:, lowrank : lowrank + hc_count].sigmoid()).to(
            down.dtype
        )
    activated = down.new_empty((down.shape[0], lowrank))
    injection = down.new_empty((down.shape[0], hc_count))
    if down.shape[0]:
        _hc_down_silu_inject_kernel[(down.shape[0],)](
            down,
            activated,
            injection,
            down.stride(0),
            down.stride(1),
            lowrank,
            hc_count,
            triton.next_power_of_2(lowrank + hc_count),
            num_warps=1,
        )
    return activated, injection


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
    row = tl.program_id(0).to(tl.int64)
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


@triton.jit
def _hc_gate_mix_quant_kernel(
    x_ptr,
    gate_ptr,
    quant_ptr,
    scale_ptr,
    stride_x_row,
    stride_gate_row,
    stride_quant_row,
    GROUP_DIM: tl.constexpr,
    HC_COUNT: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
) -> None:
    row = tl.program_id(0).to(tl.int64)
    inner_offsets = tl.arange(0, BLOCK_SIZE)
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
    # Match two-step BF16/FP16 materialization before per-token INT8 quantization.
    rounded_acc = accumulator.to(x_ptr.dtype.element_ty).to(tl.float32)
    masked_acc = tl.where(mask, rounded_acc, 0.0)
    amax = tl.max(tl.abs(masked_acc), axis=0)
    scale = amax / 127.0
    safe_scale = tl.where(amax > 0.0, scale, 1.0)
    q_float = tl.div_rn(masked_acc, safe_scale)
    q_rounded = tl.extra.cann.libdevice.nearbyint(q_float)
    q_int8 = tl.minimum(tl.maximum(q_rounded, -127.0), 127.0).to(tl.int8)
    tl.store(quant_ptr + row * stride_quant_row + inner_offsets, q_int8, mask=mask)
    tl.store(scale_ptr + row, scale)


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
    row = tl.program_id(0).to(tl.int64)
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
) -> tuple[int, int, int]:
    hc_count = int(hc_count)
    if residual.ndim != 2:
        raise ValueError("residual must be [rows, HC * hidden_size]")
    rows, dim = residual.shape
    dim = int(dim)
    if hc_count <= 0 or dim % hc_count:
        raise ValueError("HC residual width must be divisible by a positive channel count")
    group_dim = dim // hc_count
    if block_output.ndim != 2 or block_output.shape[1] != group_dim or block_output.shape[0] > rows:
        raise ValueError(
            "block output must be [block_rows, hidden_size] with "
            f"block_rows <= {rows} and hidden_size == {group_dim}, got {tuple(block_output.shape)}"
        )
    if residual.stride(1) != 1 or block_output.stride(1) != 1:
        raise ValueError("HC combine requires unit inner strides")
    if injection is not None:
        if injection.shape != (rows, hc_count):
            raise ValueError(f"final injection must have shape {(rows, hc_count)}")
        if injection.stride(1) != 1:
            raise ValueError("HC combine requires unit inner strides")
    return rows, group_dim, int(block_output.shape[0])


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
    block_rows,
    GROUP_DIM: tl.constexpr,
    HC_COUNT: tl.constexpr,
    HAS_INJECTION: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
) -> None:
    row = tl.program_id(0).to(tl.int64)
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
        mask=mask & (row < block_rows),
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


@triton.jit
def _hc_combine_final_row_segment(
    residual_ptr,
    block_output_ptr,
    injection_ptr,
    output_ptr,
    START: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
    GROUP_DIM: tl.constexpr,
    HC_COUNT: tl.constexpr,
    HAS_INJECTION: tl.constexpr,
) -> None:
    offsets = START + tl.arange(0, BLOCK_SIZE)
    active = offsets < GROUP_DIM
    block_output = tl.load(block_output_ptr + offsets, mask=active, other=0).to(tl.float32)
    for channel in tl.static_range(HC_COUNT):
        group_offsets = channel * GROUP_DIM + offsets
        residual = tl.load(residual_ptr + group_offsets, mask=active, other=0).to(tl.float32)
        if HAS_INJECTION:
            multiplier = tl.load(injection_ptr + channel).to(tl.float32)
            combined = residual + block_output * multiplier
        else:
            combined = residual + block_output
        tl.store(output_ptr + group_offsets, combined, mask=active)


@triton.jit
def _hc_combine_final_rowpair_kernel(
    residual_ptr,
    block_output_ptr,
    injection_ptr,
    output_ptr,
    rows,
    stride_residual_row,
    stride_block_row,
    stride_injection_row,
    stride_output_row,
    GROUP_DIM: tl.constexpr,
    HC_COUNT: tl.constexpr,
    HAS_INJECTION: tl.constexpr,
    FULL_BLOCK: tl.constexpr,
    TAIL_BLOCK: tl.constexpr,
) -> None:
    # Widen before stride multiplication: valid HC batches can span >2^31 elements.
    first = tl.program_id(0).to(tl.int64) * 2
    for lane in tl.static_range(2):
        row = first + lane
        if row < rows:
            residual = residual_ptr + row * stride_residual_row
            block_output = block_output_ptr + row * stride_block_row
            injection = injection_ptr + row * stride_injection_row
            output = output_ptr + row * stride_output_row
            _hc_combine_final_row_segment(
                residual, block_output, injection, output, 0, FULL_BLOCK, GROUP_DIM, HC_COUNT, HAS_INJECTION
            )
            if TAIL_BLOCK:
                _hc_combine_final_row_segment(
                    residual,
                    block_output,
                    injection,
                    output,
                    FULL_BLOCK,
                    TAIL_BLOCK,
                    GROUP_DIM,
                    HC_COUNT,
                    HAS_INJECTION,
                )


def _hc_combine_final_rowpair(
    residual: torch.Tensor,
    block_output: torch.Tensor,
    injection: torch.Tensor | None,
    hc_count: int,
    rows: int,
    group_dim: int,
) -> torch.Tensor:
    """Launch the row-pair path with metadata validated by the caller."""
    if group_dim == 0:
        return residual.new_empty(residual.shape)
    output = residual.new_empty(residual.shape)
    if rows:
        full = 1 << (group_dim.bit_length() - 1)
        remainder = group_dim - full
        _hc_combine_final_rowpair_kernel[(triton.cdiv(rows, 2),)](
            residual,
            block_output,
            residual if injection is None else injection,
            output,
            rows,
            residual.stride(0),
            block_output.stride(0),
            0 if injection is None else injection.stride(0),
            output.stride(0),
            GROUP_DIM=group_dim,
            HC_COUNT=hc_count,
            HAS_INJECTION=injection is not None,
            FULL_BLOCK=full,
            TAIL_BLOCK=triton.next_power_of_2(remainder) if remainder else 0,
            enable_fp_fusion=False,
        )
    return output


# Row-pair launch is a tuning policy, not a validity restriction. Small
# batches use less work in the stream-tiled path; unrolling many channels
# reverses the row-pair gain. Keep the established bounded feature regime.
_HC_ROWPAIR_MIN_ROWS = 16
_HC_UNROLLED_MAX_CHANNELS = 8
_HC_UNROLLED_MAX_GROUP_DIM = 4096


def _hc_dense_input(tensor: torch.Tensor) -> torch.Tensor:
    # An NZ tensor can report contiguous logical strides. Triton reads physical rows.
    if not is_internal_npu_format(tensor):
        return tensor
    import torch_npu

    return torch_npu.npu_format_cast(tensor, ACL_FORMAT_FRACTAL_ND)


def _hc_prefill_supported() -> bool:
    # Switching between CANN and Triton at a row threshold can change BF16 rounding.
    return HAS_TRITON and not envs.VLLM_BATCH_INVARIANT and hc_prefill.TUNING is not None


def _has_prefill_layout(residual: torch.Tensor, *others: torch.Tensor) -> bool:
    # HC SP can leave a whole-row ND view on nonzero TP ranks. Its data pointer
    # already includes the offset. Reject partial rows and blocked views.
    if not residual.is_contiguous() or any(not t.is_contiguous() or t.storage_offset() != 0 for t in others):
        return False
    offset = residual.storage_offset()
    return offset == 0 or (offset % residual.shape[1] == 0 and not is_internal_npu_format(residual))


def _can_prepare_hc_prefill_mix(
    residual: torch.Tensor,
    block_output: torch.Tensor,
    injection: torch.Tensor,
    gamma: torch.Tensor,
    down: torch.Tensor,
    up: torch.Tensor,
) -> bool:
    """Check metadata only. Dynamo cannot query physical NPU formats on FakeTensors."""
    if gamma.ndim != 1 or gamma.dtype != torch.float32 or gamma.device != residual.device:
        return False
    matrices = (residual, block_output, injection, down, up)
    if any(t.ndim != 2 or t.dtype != torch.bfloat16 or t.device != residual.device for t in matrices):
        return False
    return hc_prefill.supports_mix_columns(
        residual.shape[1], block_output.shape[1], injection.shape[1], gamma.shape[0], down.shape, up.shape
    )


def try_hc_combine_mix(
    residual: torch.Tensor,
    block_output: torch.Tensor,
    injection: torch.Tensor | None,
    gamma: torch.Tensor | None,
    down: torch.Tensor,
    up: torch.Tensor,
    eps: float = 1e-6,
    *,
    use_combine: bool = True,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None] | None:
    """Check static model inputs, leaving concrete row counts and formats to runtime."""
    if injection is None or gamma is None or residual.device.type != "npu" or not _hc_prefill_supported():
        return None
    # A rank-only down weight is valid exclusively for a final mixer.
    if down.ndim != 2 or up.ndim != 2 or (down.shape[0] > up.shape[1]) != use_combine:
        return None
    inputs = (residual, block_output, injection, gamma, down, up)
    if torch.compiler.is_compiling():
        if not _can_prepare_hc_prefill_mix(*inputs):
            return None
        dispatch = torch.ops.vllm.qwen4_exp_ascend_hc_combine_mix
    else:
        dispatch = _try_hc_prefill
    result = dispatch(*inputs, float(eps))
    if result is None or use_combine:
        return result
    return result[0], result[1], None


def _try_hc_prefill(
    residual: torch.Tensor,
    block_output: torch.Tensor,
    injection: torch.Tensor,
    gamma: torch.Tensor,
    down: torch.Tensor,
    up: torch.Tensor,
    eps: float = 1e-6,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None:
    if residual.ndim != 2 or up.ndim != 2:
        return None
    rows, width = residual.shape
    if (
        not hc_prefill.supports_mix_rows(rows, width, up.shape[1])
        or not _can_prepare_hc_prefill_mix(residual, block_output, injection, gamma, down, up)
        or block_output.shape[0] != rows
        or injection.shape[0] != rows
        or not _has_prefill_layout(residual, block_output, injection, down, up, gamma)
        or any(is_internal_npu_format(t) for t in (down, up, gamma))
    ):
        return None
    return hc_prefill._launch_mix(
        _hc_dense_input(residual),
        _hc_dense_input(block_output),
        _hc_dense_input(injection),
        gamma,
        down,
        up,
        eps,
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
    rows, group_dim, block_rows = _validate_combine_final_inputs(residual, block_output, injection, hc_count)
    # All three kernels read logical rows through raw pointers; cast NZ activations to ND first.
    residual = _hc_dense_input(residual)
    block_output = _hc_dense_input(block_output)
    if injection is not None:
        injection = _hc_dense_input(injection)
    if (
        block_rows == rows
        and injection is not None
        and _hc_prefill_supported()
        and hc_prefill.supports_combine_shape(rows, hc_count, group_dim)
        and residual.dtype == block_output.dtype == injection.dtype == torch.bfloat16
        and _has_prefill_layout(residual, block_output, injection)
    ):
        return hc_prefill._launch_combine(residual, block_output, injection)
    if (
        _textgr_decomposed_nz_supported()
        and rows >= _HC_ROWPAIR_MIN_ROWS
        and block_rows == rows
        and hc_count <= _HC_UNROLLED_MAX_CHANNELS
        and group_dim <= _HC_UNROLLED_MAX_GROUP_DIM
    ):
        return _hc_combine_final_rowpair(residual, block_output, injection, hc_count, rows, group_dim)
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
            block_rows,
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


def _textgr_mix(
    hidden_states: torch.Tensor,
    gamma: torch.Tensor,
    down: torch.Tensor,
    up: torch.Tensor,
    *,
    hc_count: int,
    rank: int,
    eps: float,
    use_combine: bool,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
    """Use live projection weights for both the eager and compiled CANN fallback."""
    merged = down.detach()
    w_gate = merged[rank : rank + hc_count] if use_combine else None
    outputs = torch.ops.cann_ops_transformer.text_gated_residual(
        hidden_states.unsqueeze(0),
        merged[:rank] if use_combine else merged,
        up.detach(),
        w_gate=w_gate,
        channels=hc_count,
        gamma=gamma,
        eps=eps,
        need_backward=False,
    )
    return hidden_states, outputs[0].squeeze(0), outputs[1].squeeze(0) if use_combine else None


def _hc_combine_mix(
    residual: torch.Tensor,
    block_output: torch.Tensor,
    injection: torch.Tensor,
    gamma: torch.Tensor,
    down: torch.Tensor,
    up: torch.Tensor,
    eps: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Dispatch at runtime so one traced graph can serve short, mixed, and padded batches."""
    if _hc_prefill_supported():
        result = _try_hc_prefill(residual, block_output, injection, gamma, down, up, eps)
        if result is not None:
            return result
    streams = injection.shape[1]
    rank = up.shape[1]
    combined = _hc_combine_final(residual, block_output, injection, streams)
    _, mixed, next_injection = _textgr_mix(
        combined,
        gamma,
        down,
        up,
        hc_count=streams,
        rank=rank,
        eps=eps,
        use_combine=down.shape[0] > rank,
    )
    if next_injection is None:
        next_injection = injection.new_empty((combined.shape[0], 0))
    return combined, mixed, next_injection


def _hc_combine_mix_fake(
    residual: torch.Tensor,
    block_output: torch.Tensor,
    injection: torch.Tensor,
    gamma: torch.Tensor,
    down: torch.Tensor,
    up: torch.Tensor,
    eps: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    del gamma, eps
    # Graph padding can leave fewer live block rows than residual rows.
    rows = residual.shape[0]
    return (
        residual.new_empty(residual.shape),
        residual.new_empty((rows, block_output.shape[1])),
        residual.new_empty((rows, injection.shape[1] if down.shape[0] > up.shape[1] else 0)),
    )


direct_register_custom_op(
    op_name="qwen4_exp_ascend_hc_combine_mix",
    op_func=_hc_combine_mix,
    fake_impl=_hc_combine_mix_fake,
    mutates_args=[],
    dispatch_key="PrivateUse1",
)


_HC_INJECTION_SIGMOID_SCALE = tl.constexpr(hc_prefill.INJECTION_SIGMOID_SCALE)
_HC_COMBINE_NORM_ROW_WISE_MIN_ROWS = 512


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
    FINAL_INJECTION: tl.constexpr,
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
        if FINAL_INJECTION:
            block_output *= injection
        else:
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
    if FINAL_INJECTION:
        normalized *= 1.0 + weights.to(tl.float32)
    else:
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
    FINAL_INJECTION: tl.constexpr,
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
            FINAL_INJECTION,
        )


@triton.jit
def _hc_store_segmented_norm(
    values,
    weight_ptr,
    normalized_ptr,
    inner,
    offsets,
    reciprocal_rms,
    GROUP_DIM: tl.constexpr,
    WEIGHT_SHARED: tl.constexpr,
):
    mask = inner < GROUP_DIM
    weight_offsets = inner if WEIGHT_SHARED else offsets
    weights = tl.load(weight_ptr + weight_offsets, mask=mask, other=0.0).to(tl.float32)
    normalized = (values * reciprocal_rms) * (1.0 + weights)
    tl.store(normalized_ptr + offsets, normalized, mask=mask)


@triton.jit
def _hc_combine_final_norm_segmented_kernel(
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
    FULL_BLOCK: tl.constexpr,
    TAIL_BLOCK: tl.constexpr,
    STREAMS_PER_PROGRAM: tl.constexpr,
    STREAM_BLOCKS: tl.constexpr,
    EPS: tl.constexpr,
    WIDE_OFFSETS: tl.constexpr,
) -> None:
    program = tl.program_id(0)
    row = program // STREAM_BLOCKS
    if WIDE_OFFSETS:
        row = row.to(tl.int64)
    first_stream = (program % STREAM_BLOCKS) * STREAMS_PER_PROGRAM
    residual = residual_ptr + row * stride_residual_row
    combined = combined_ptr + row * stride_combined_row
    normalized = normalized_ptr + row * stride_normalized_row
    block_output = block_output_ptr + row * stride_block_row
    inner = tl.arange(0, FULL_BLOCK)
    updates = tl.load(block_output + inner).to(tl.float32)
    if TAIL_BLOCK:
        tail_inner = FULL_BLOCK + tl.arange(0, TAIL_BLOCK)
        tail_mask = tail_inner < GROUP_DIM
        tail_updates = tl.load(block_output + tail_inner, mask=tail_mask, other=0.0).to(tl.float32)
    if HAS_INJECTION:
        # Load a contiguous row once. Never read into the next row or its padding.
        gate_columns = tl.arange(0, 16)
        gates = tl.load(injection_ptr + row * stride_injection_row + gate_columns, gate_columns < HC_COUNT, 0.0)
        gates = gates.to(tl.float32)

    for lane in tl.static_range(STREAMS_PER_PROGRAM):
        stream = first_stream + lane
        if stream < HC_COUNT:
            scale = 1.0
            if HAS_INJECTION:
                scale = tl.sum(tl.where(gate_columns == stream, gates, 0.0))
            offsets = stream * GROUP_DIM + inner
            residual_part = tl.load(residual + offsets).to(tl.float32)
            merged = (residual_part + updates * scale).to(combined_ptr.dtype.element_ty)
            tl.store(combined + offsets, merged)
            values = merged.to(tl.float32)
            squares = tl.sum(values * values)
            if TAIL_BLOCK:
                tail_offsets = stream * GROUP_DIM + tail_inner
                tail_residual = tl.load(residual + tail_offsets, mask=tail_mask, other=0.0).to(tl.float32)
                tail_merged = (tail_residual + tail_updates * scale).to(combined_ptr.dtype.element_ty)
                tl.store(combined + tail_offsets, tail_merged, mask=tail_mask)
                tail_values = tl.where(tail_mask, tail_merged.to(tl.float32), 0.0)
                squares += tl.sum(tail_values * tail_values)
            reciprocal_rms = tl.rsqrt(squares / GROUP_DIM + EPS)
            _hc_store_segmented_norm(
                values, weight_ptr, normalized, inner, offsets, reciprocal_rms, GROUP_DIM, WEIGHT_SHARED
            )
            if TAIL_BLOCK:
                _hc_store_segmented_norm(
                    tail_values,
                    weight_ptr,
                    normalized,
                    tail_inner,
                    tail_offsets,
                    reciprocal_rms,
                    GROUP_DIM,
                    WEIGHT_SHARED,
                )


def _hc_combine_norm_impl(
    residual: torch.Tensor,
    block_output: torch.Tensor,
    injection: torch.Tensor | None,
    norm_weight: torch.Tensor,
    eps: float,
    hc_count: int,
    *,
    final_injection: bool,
    streams_per_program: int = 0,
) -> tuple[torch.Tensor, torch.Tensor]:
    hc_count = int(hc_count)
    eps = float(eps)
    if final_injection:
        tensors = (block_output, norm_weight) if injection is None else (block_output, norm_weight, injection)
        if any(t.device != residual.device for t in tensors):
            raise ValueError("HC combine norm inputs must be on the same NPU device")
        rows, group_dim, block_rows = _validate_combine_final_inputs(residual, block_output, injection, hc_count)
        if block_rows != rows:
            raise ValueError("HC combine norm requires one block-output row per residual row")
    else:
        rows, group_dim = _validate_combine_inputs(residual, block_output, injection, hc_count)
    if not norm_weight.is_contiguous():
        raise ValueError("HC norm weight must be contiguous")
    residual_dim = int(residual.shape[1])
    norm_weight_numel = int(norm_weight.numel())
    if norm_weight_numel not in (group_dim, residual_dim):
        raise ValueError(f"expected {group_dim} or {residual_dim} norm weights, got {norm_weight_numel}")
    combined = residual.new_empty(residual.shape)
    normalized = residual.new_empty(residual.shape)
    wide_offsets = _hc_combine_norm_needs_wide_offsets(
        rows,
        residual_dim,
        group_dim,
        hc_count,
        residual.stride(0),
        block_output.stride(0),
        0 if injection is None else injection.stride(0),
        combined.stride(0),
        normalized.stride(0),
        injection is not None,
    )
    if (
        rows
        and group_dim
        and streams_per_program
        and hc_count <= _HC_UNROLLED_MAX_CHANNELS
        and group_dim <= _HC_UNROLLED_MAX_GROUP_DIM
    ):
        full = 1 << (group_dim.bit_length() - 1)
        remainder = group_dim - full
        stream_blocks = triton.cdiv(hc_count, streams_per_program)
        _hc_combine_final_norm_segmented_kernel[(rows * stream_blocks,)](
            residual,
            block_output,
            residual if injection is None else injection,
            norm_weight,
            combined,
            normalized,
            residual.stride(0),
            block_output.stride(0),
            0 if injection is None else injection.stride(0),
            combined.stride(0),
            normalized.stride(0),
            GROUP_DIM=group_dim,
            HC_COUNT=hc_count,
            HAS_INJECTION=injection is not None,
            WEIGHT_SHARED=norm_weight_numel == group_dim,
            FULL_BLOCK=full,
            TAIL_BLOCK=triton.next_power_of_2(remainder) if remainder else 0,
            STREAMS_PER_PROGRAM=streams_per_program,
            STREAM_BLOCKS=stream_blocks,
            WIDE_OFFSETS=wide_offsets,
            EPS=eps,
            enable_fp_fusion=False,
        )
    elif rows and group_dim:
        launch_options = {"enable_fp_fusion": False} if final_injection else {}
        streams = hc_count if rows >= _HC_COMBINE_NORM_ROW_WISE_MIN_ROWS and norm_weight_numel != group_dim else 1
        _hc_combine_norm_kernel[(rows * (hc_count // streams),)](
            residual,
            block_output,
            residual if injection is None else injection,
            norm_weight,
            combined,
            normalized,
            residual.stride(0),
            block_output.stride(0),
            0 if injection is None else injection.stride(0),
            combined.stride(0),
            normalized.stride(0),
            GROUP_DIM=group_dim,
            HC_COUNT=hc_count,
            HAS_INJECTION=injection is not None,
            WEIGHT_SHARED=norm_weight_numel == group_dim,
            BLOCK_SIZE=triton.next_power_of_2(group_dim),
            EPS=eps,
            FINAL_INJECTION=final_injection,
            STREAMS_PER_PROGRAM=streams,
            WIDE_OFFSETS=wide_offsets,
            **launch_options,
        )
    return combined, normalized


def _hc_combine_norm(
    residual: torch.Tensor,
    block_output: torch.Tensor,
    injection_logits: torch.Tensor | None,
    norm_weight: torch.Tensor,
    eps: float,
    hc_count: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    return _hc_combine_norm_impl(
        residual, block_output, injection_logits, norm_weight, eps, hc_count, final_injection=False
    )


def _hc_combine_final_norm(
    residual: torch.Tensor,
    block_output: torch.Tensor,
    injection: torch.Tensor | None,
    norm_weight: torch.Tensor,
    eps: float,
    hc_count: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Experimental fusion for TextGR's already-activated injection weights."""
    return _hc_combine_norm_impl(residual, block_output, injection, norm_weight, eps, hc_count, final_injection=True)


def _hc_combine_final_norm_segmented(
    residual: torch.Tensor,
    block_output: torch.Tensor,
    injection: torch.Tensor | None,
    norm_weight: torch.Tensor,
    eps: float,
    hc_count: int,
    *,
    streams_per_program: int = 2,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Experimental final combine and norm with contiguous split feature tiles."""
    if streams_per_program not in (2, 4):
        raise ValueError("expected two or four HC streams per program")
    return _hc_combine_norm_impl(
        residual,
        block_output,
        injection,
        norm_weight,
        eps,
        hc_count,
        final_injection=True,
        streams_per_program=streams_per_program,
    )


_HC_GATE_MIX_QUANT_MAX_GROUP_DIM = 2048


def _hc_gate_mix_quant(
    x: torch.Tensor,
    gate: torch.Tensor,
    hc_count: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    if x.ndim != 2 or gate.shape != x.shape:
        raise ValueError("HC gate_mix_quant inputs must be 2D tensors with matching shapes")
    if x.stride(1) != 1 or gate.stride(1) != 1:
        raise ValueError("HC gate_mix_quant inputs must have unit inner stride")
    rows = int(x.shape[0])
    dim = int(x.shape[1])
    if hc_count <= 0 or dim % hc_count != 0:
        raise ValueError(f"HC dim {dim} must be divisible by hc_count={hc_count}")
    group_dim = dim // hc_count
    if group_dim > _HC_GATE_MIX_QUANT_MAX_GROUP_DIM:
        raise ValueError(
            f"HC gate_mix_quant group_dim={group_dim} exceeds single-block UB limit {_HC_GATE_MIX_QUANT_MAX_GROUP_DIM}"
        )
    quant = x.new_empty((rows, group_dim), dtype=torch.int8)
    scale = x.new_empty((rows,), dtype=torch.float32)
    if rows:
        block_size = triton.next_power_of_2(group_dim)
        _hc_gate_mix_quant_kernel[(rows,)](
            x,
            gate,
            quant,
            scale,
            x.stride(0),
            gate.stride(0),
            quant.stride(0),
            GROUP_DIM=group_dim,
            HC_COUNT=hc_count,
            BLOCK_SIZE=block_size,
        )
    return quant, scale


def _hc_gate_mix_quant_fake(
    x: torch.Tensor,
    gate: torch.Tensor,
    hc_count: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    del gate
    return (
        x.new_empty((x.shape[0], x.shape[1] // hc_count), dtype=torch.int8),
        x.new_empty((x.shape[0],), dtype=torch.float32),
    )


direct_register_custom_op(
    op_name="qwen4_exp_ascend_hc_gate_mix_quant",
    op_func=_hc_gate_mix_quant,
    fake_impl=_hc_gate_mix_quant_fake,
    mutates_args=[],
    dispatch_key="PrivateUse1",
)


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


def hc_gate_mix_quant(
    x: torch.Tensor,
    gate: torch.Tensor,
    hc_count: int,
) -> PreparedLinearInput:
    """Fuse HC gate_mix and per-token symmetric INT8 dynamic quantization."""
    if x.device.type != "npu":
        mixed = _fallback_hc_gate_mix(x, gate, hc_count)
        amax = mixed.abs().float().amax(dim=-1)
        scale = amax / 127.0
        safe_scale = torch.where(amax > 0, scale, torch.ones_like(amax))
        q = (mixed.float() / safe_scale.unsqueeze(-1)).round().clamp(-127, 127).to(torch.int8)
        return PreparedLinearInput(q, scale, x.dtype)
    q, scale = torch.ops.vllm.qwen4_exp_ascend_hc_gate_mix_quant(x, gate, hc_count)
    return PreparedLinearInput(q, scale, x.dtype)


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
    "try_hc_combine_mix",
    "hc_combine_norm",
    "hc_gate_mix",
    "hc_gate_mix_quant",
    "hc_silu",
]
