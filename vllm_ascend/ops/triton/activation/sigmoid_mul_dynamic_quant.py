# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Elementwise attention gate and symmetric per-token INT8 quantization."""

from typing import Any

import torch
from vllm.model_executor.warmup.jit_warmup import kernel_launcher
from vllm.model_executor.warmup.jit_warmup_triton_helper import LaunchSpec, TritonWarmupTensor
from vllm.triton_utils import tl, triton
from vllm.utils.torch_utils import direct_register_custom_op

from vllm_ascend.ops.triton.ascend_jit_warmup import AscendTritonJitKernel
from vllm_ascend.ops.triton.triton_utils import get_vectorcore_num, init_device_properties_triton

# One complete row must fit in UB, including the FP32 sigmoid and quantization temporaries.
SUPPORTED_WIDTHS = (256, 512, 1024, 2048, 4096)
_SCALES_PER_BLOCK = 32 // torch.float32.itemsize


@triton.jit(do_not_specialize=["num_rows", "rows_per_core"])
def _sigmoid_mul_dynamic_quant_kernel(
    attn_ptr,
    gate_ptr,
    quantized_ptr,
    scale_ptr,
    num_rows,
    rows_per_core,
    WIDTH: tl.constexpr,
):
    first = tl.program_id(0) * rows_per_core
    cols = tl.arange(0, WIDTH)
    for row in range(first, tl.minimum(first + rows_per_core, num_rows)):
        offsets = row.to(tl.int64) * WIDTH + cols
        gate = tl.load(gate_ptr + offsets).to(tl.float32)
        attn = tl.load(attn_ptr + offsets)
        # Both eager operations round to BF16 before the FP32 row reduction.
        weight = tl.sigmoid(gate).to(tl.bfloat16)
        gated = (attn * weight).to(tl.bfloat16).to(tl.float32)
        scale = tl.div_rn(tl.max(tl.abs(gated), axis=0), 127.0)
        # Preserve a zero scale for a zero row without dividing by zero.
        normalized = tl.div_rn(gated, tl.where(scale > 0.0, scale, 1.0))
        rounded = tl.extra.cann.libdevice.nearbyint(normalized)
        quantized = tl.minimum(tl.maximum(rounded, -127.0), 127.0).to(tl.int8)
        tl.store(quantized_ptr + offsets, quantized)
        tl.store(scale_ptr + row, scale)


class SigmoidMulDynamicQuantKernel(AscendTritonJitKernel[int]):
    kernel = _sigmoid_mul_dynamic_quant_kernel
    bind_launch_inputs = False

    def get_warmup_keys(self, width: int) -> list[int]:
        # Dtypes and layout are fixed. Token counts and the grid vary at runtime.
        return [width]

    def warmup_inputs(self, compile_key: int) -> dict[str, Any]:
        shape = (1, compile_key)
        return dict(
            attn=TritonWarmupTensor(torch.bfloat16, shape=shape),
            gate=TritonWarmupTensor(torch.bfloat16, shape=shape),
            quantized=TritonWarmupTensor(torch.int8, shape=shape),
            scale=TritonWarmupTensor(torch.float32, shape=(1,)),
            rows_per_core=_SCALES_PER_BLOCK,
            grid=(1,),
        )

    @kernel_launcher
    def __call__(self, attn, gate, quantized, scale, rows_per_core: int, grid: tuple[int, ...]) -> LaunchSpec:
        return grid, dict(
            attn_ptr=attn,
            gate_ptr=gate,
            quantized_ptr=quantized,
            scale_ptr=scale,
            num_rows=attn.shape[0],
            rows_per_core=rows_per_core,
            WIDTH=attn.shape[1],
            multibuffer=False,
        )


_GATE_QUANT_KERNEL = SigmoidMulDynamicQuantKernel()


def register_sigmoid_mul_dynamic_quant_warmup(width: int) -> None:
    _GATE_QUANT_KERNEL.register_warmup(width=width)


def supports_sigmoid_mul_dynamic_quant(attn_output: torch.Tensor, gate: torch.Tensor) -> bool:
    return (
        attn_output.ndim == 2
        and attn_output.shape[1] in SUPPORTED_WIDTHS
        and attn_output.shape == gate.shape
        and attn_output.dtype == gate.dtype == torch.bfloat16
        and attn_output.device.type == "npu"
        and attn_output.device == gate.device
        and attn_output.is_contiguous()
        and gate.is_contiguous()
    )


def _allocate_outputs(attn_output: torch.Tensor, gate: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    quantized = attn_output.new_empty(attn_output.shape, dtype=torch.int8)
    scale = attn_output.new_empty((attn_output.shape[0],), dtype=torch.float32)
    return quantized, scale


def sigmoid_mul_dynamic_quant(attn_output: torch.Tensor, gate: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Return fresh INT8 rows and FP32 scales for two packed BF16 NPU matrices."""
    if not supports_sigmoid_mul_dynamic_quant(attn_output, gate):
        raise ValueError(f"Expected matching contiguous BF16 NPU matrices with width in {SUPPORTED_WIDTHS}")
    quantized, scale = _allocate_outputs(attn_output, gate)
    rows = attn_output.shape[0]
    if rows:
        init_device_properties_triton()
        # Give each 32-byte block of FP32 scales a single writer, including the tail.
        blocks = triton.cdiv(rows, _SCALES_PER_BLOCK)
        blocks_per_core = triton.cdiv(blocks, get_vectorcore_num())
        grid = (triton.cdiv(blocks, blocks_per_core),)
        _GATE_QUANT_KERNEL(attn_output, gate, quantized, scale, blocks_per_core * _SCALES_PER_BLOCK, grid)
    return quantized, scale


direct_register_custom_op(
    op_name="triton_sigmoid_mul_dynamic_quant",
    op_func=sigmoid_mul_dynamic_quant,
    fake_impl=_allocate_outputs,
    mutates_args=[],
    dispatch_key="PrivateUse1",
)
