#
# Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# This file is a part of the vllm-ascend project.
#
"""Static per-tensor QINT8 activation quantization for contiguous 2D projection inputs.

Reads the stored reciprocal scale and offset from element 0 at runtime without
recomputing reciprocals or caching host values. Non-2D, non-contiguous, unsupported
dtypes, or device-internal NPU formats fall back to ``torch_npu.npu_quantize``.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import torch
import torch_npu
from vllm.model_executor.warmup.jit_warmup import kernel_launcher
from vllm.model_executor.warmup.jit_warmup_triton_helper import LaunchSpec, TritonWarmupTensor
from vllm.triton_utils import tl, triton

from vllm_ascend.ops.triton.ascend_jit_warmup import AscendTritonJitKernel
from vllm_ascend.ops.triton.static_quantize_tiling import _quantize_tile_bounds, _quantize_tiling
from vllm_ascend.ops.triton.triton_utils import (
    get_element,
    get_ub_size_bytes,
    get_vectorcore_num,
    init_device_properties_triton,
)
from vllm_ascend.utils import is_internal_npu_format

_SUPPORTED_DTYPES = (torch.bfloat16, torch.float16, torch.float32)


@triton.jit
def _load_scalar_fp32(ptr):
    """Load element 0 of a per-tensor parameter tensor as an FP32 scalar."""
    if ptr.dtype.element_ty == tl.float32:
        return tl.load(ptr)
    # Stage one 32-byte DMA block for FP16/BF16 and extract lane 0 without reading
    # past a 1-element parameter tensor.
    lanes = tl.arange(0, 16)
    raw = tl.load(ptr + lanes, lanes == 0, other=0)
    return get_element(raw, (0,)).to(tl.float32)


@triton.jit
def _quantize_values(x, reciprocal, offset):
    """Apply CANN static affine quantization with FP32 round-to-nearest-even."""
    product = x.to(tl.float32) * reciprocal
    affine = product + offset
    # Preserve NaNs through clamping. The final saturating INT8 cast matches
    # CANN's NaN-to-zero behavior.
    bounded = tl.minimum(
        tl.maximum(affine, -128.0, propagate_nan=tl.PropagateNan.ALL),
        127.0,
        propagate_nan=tl.PropagateNan.ALL,
    )
    # The FP32 spacing at 1.5 * 2**23 is one, so addition rounds ties to even.
    FP32_ROUNDING_BIAS: tl.constexpr = 12582912.0
    rounded = (bounded + FP32_ROUNDING_BIAS) - FP32_ROUNDING_BIAS
    # Finite, bounded integral FP32 values in [-128, 127] are exact in FP16.
    return rounded.to(tl.float16)


@triton.jit(
    do_not_specialize=["num_rows", "num_cols", "row_factor", "column_factor", "column_cores"],
    do_not_specialize_on_alignment=["x_ptr", "reciprocal_ptr", "offset_ptr"],
)
def _static_quantize_kernel(
    x_ptr,
    reciprocal_ptr,
    offset_ptr,
    output_ptr,
    num_rows,
    num_cols,
    row_factor,
    column_factor,
    column_cores,
    BLOCK_ROWS: tl.constexpr,
    BLOCK_COLS: tl.constexpr,
    FULL_COLUMNS: tl.constexpr,
):
    core = tl.program_id(0).to(tl.int64)
    row_start = (core // column_cores) * row_factor
    column_start = (core % column_cores) * column_factor
    row_end = tl.minimum(row_start + row_factor, num_rows)
    column_end = tl.minimum(column_start + column_factor, num_cols)
    reciprocal = _load_scalar_fp32(reciprocal_ptr)
    offset = _load_scalar_fp32(offset_ptr)
    col_offsets = tl.arange(0, BLOCK_COLS)

    if BLOCK_ROWS == 1:
        for column_tile in range(0, column_end - column_start, BLOCK_COLS):
            col_base = column_start + column_tile
            if not FULL_COLUMNS:
                column_mask = col_offsets < (column_end - col_base)
            for row in range(row_start, row_end):
                base = row * num_cols + col_base
                if FULL_COLUMNS:
                    x = tl.load(x_ptr + base + col_offsets)
                    half = _quantize_values(x, reciprocal, offset)
                    tl.store(output_ptr + base + col_offsets, half.cast(tl.int8, overflow_mode="saturate"))
                else:
                    x = tl.load(x_ptr + base + col_offsets, mask=column_mask, other=0)
                    half = _quantize_values(x, reciprocal, offset)
                    tl.store(
                        output_ptr + base + col_offsets,
                        half.cast(tl.int8, overflow_mode="saturate"),
                        mask=column_mask,
                    )
    else:
        row_offsets = tl.arange(0, BLOCK_ROWS)
        tile_offsets = row_offsets[:, None] * num_cols + col_offsets[None, :]
        for column_tile in range(0, column_end - column_start, BLOCK_COLS):
            col_base = column_start + column_tile
            if not FULL_COLUMNS:
                column_mask = col_offsets < (column_end - col_base)
            for row_batch in range(row_start, row_end, BLOCK_ROWS):
                base = row_batch * num_cols + col_base
                row_mask = row_offsets < (row_end - row_batch)
                if FULL_COLUMNS:
                    mask = row_mask[:, None]
                else:
                    mask = row_mask[:, None] & column_mask[None, :]
                x = tl.load(x_ptr + base + tile_offsets, mask=mask, other=0)
                half = _quantize_values(x, reciprocal, offset)
                flat_out = tl.reshape(half, (BLOCK_ROWS * BLOCK_COLS,)).cast(tl.int8, overflow_mode="saturate")
                tl.store(output_ptr + base + tile_offsets, tl.reshape(flat_out, (BLOCK_ROWS, BLOCK_COLS)), mask=mask)


class StaticQuantizeKernel(AscendTritonJitKernel["StaticQuantizeKernel.CompileKey"]):
    kernel = _static_quantize_kernel
    # Bind explicitly to avoid signature inspection on the eager hot path.
    bind_launch_inputs = False

    @dataclass(frozen=True)
    class CompileKey:
        x_dtype: torch.dtype
        param_dtype: torch.dtype
        block_rows: int
        block_cols: int
        full_columns: bool

    def dispatch(
        self,
        *,
        x_dtype: torch.dtype,
        param_dtype: torch.dtype,
        block_rows: int,
        block_cols: int,
        full_columns: bool,
    ) -> CompileKey:
        return self.CompileKey(
            x_dtype=x_dtype,
            param_dtype=param_dtype,
            block_rows=block_rows,
            block_cols=block_cols,
            full_columns=full_columns,
        )

    def get_warmup_keys(
        self,
        *,
        dtype: torch.dtype,
        width: int,
        param_dtype: torch.dtype | None = None,
    ) -> list[CompileKey]:
        if width <= 0 or dtype not in _SUPPORTED_DTYPES:
            return []
        resolved_param_dtype = dtype if param_dtype is None else param_dtype
        init_device_properties_triton()
        block_cols, max_block_rows = _quantize_tile_bounds(
            width,
            dtype.itemsize,
            resolved_param_dtype.itemsize,
            get_ub_size_bytes(),
        )
        block_rows_values = []
        block_rows = 1
        while block_rows <= max_block_rows:
            block_rows_values.append(block_rows)
            block_rows *= 2
        return self._trace_dispatch(self.dispatch)(
            x_dtype=dtype,
            param_dtype=resolved_param_dtype,
            block_rows=tuple(block_rows_values),
            block_cols=block_cols,
            full_columns=width % block_cols == 0,
        )

    def warmup_inputs(self, compile_key: CompileKey) -> dict[str, Any]:
        width = compile_key.block_cols if compile_key.full_columns else compile_key.block_cols - 1
        return {
            "x": TritonWarmupTensor(compile_key.x_dtype, shape=(compile_key.block_rows, width), strides=(width, 1)),
            "reciprocal": TritonWarmupTensor(compile_key.param_dtype, shape=(width,), strides=(1,)),
            "offset": TritonWarmupTensor(compile_key.param_dtype, shape=(width,), strides=(1,)),
            "output": TritonWarmupTensor(torch.int8, shape=(compile_key.block_rows, width), strides=(width, 1)),
            "num_rows": compile_key.block_rows,
            "num_cols": width,
            "row_factor": compile_key.block_rows,
            "column_factor": width,
            "column_cores": 1,
            "block_rows": compile_key.block_rows,
            "block_cols": compile_key.block_cols,
            "full_columns": compile_key.full_columns,
            "grid": (1,),
        }

    @kernel_launcher
    def __call__(
        self,
        x: torch.Tensor,
        reciprocal: torch.Tensor,
        offset: torch.Tensor,
        output: torch.Tensor,
        *,
        num_rows: int,
        num_cols: int,
        row_factor: int,
        column_factor: int,
        column_cores: int,
        block_rows: int,
        block_cols: int,
        full_columns: bool,
        grid: tuple[int, ...],
    ) -> LaunchSpec:
        return grid, {
            "x_ptr": x,
            "reciprocal_ptr": reciprocal,
            "offset_ptr": offset,
            "output_ptr": output,
            "num_rows": num_rows,
            "num_cols": num_cols,
            "row_factor": row_factor,
            "column_factor": column_factor,
            "column_cores": column_cores,
            "BLOCK_ROWS": block_rows,
            "BLOCK_COLS": block_cols,
            "FULL_COLUMNS": full_columns,
            "enable_fp_fusion": False,
            "multibuffer": False,
        }


_STATIC_QUANTIZE_KERNEL = StaticQuantizeKernel()


def register_static_quantize_warmup(
    dtype: torch.dtype,
    width: int,
    param_dtype: torch.dtype | None = None,
) -> None:
    """Register reachable static-quantize tile variants for startup JIT warmup.

    No-op outside an active ``JitWarmupRegistry`` window.
    """
    _STATIC_QUANTIZE_KERNEL.register_warmup(dtype=dtype, width=width, param_dtype=param_dtype)


def quantize(x: torch.Tensor, reciprocal: torch.Tensor, offset: torch.Tensor) -> torch.Tensor:
    """Quantize contiguous 2D BF16/FP16/FP32 activations with scalar broadcast; return contiguous INT8."""
    if not (x.ndim == 2 and x.is_contiguous() and x.dtype in _SUPPORTED_DTYPES and not is_internal_npu_format(x)):
        return torch_npu.npu_quantize(x, reciprocal, offset, torch.qint8, -1, False)
    output = torch.empty(x.shape, device=x.device, dtype=torch.int8)
    if x.numel() == 0:
        return output
    init_device_properties_triton()
    rows, width = x.shape
    plan = _quantize_tiling(
        rows,
        width,
        x.element_size(),
        reciprocal.element_size(),
        get_vectorcore_num(),
        get_ub_size_bytes(),
    )
    _STATIC_QUANTIZE_KERNEL(
        x=x,
        reciprocal=reciprocal,
        offset=offset,
        output=output,
        num_rows=rows,
        num_cols=width,
        row_factor=plan.row_factor,
        column_factor=plan.column_factor,
        column_cores=plan.column_cores,
        block_rows=plan.block_rows,
        block_cols=plan.block_cols,
        full_columns=plan.full_columns,
        grid=(plan.num_cores,),
    )
    return output
