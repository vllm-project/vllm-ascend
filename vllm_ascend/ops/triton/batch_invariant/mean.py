# Adapt from https://github.com/vllm-project/vllm/blob/main/vllm/model_executor/layers/batch_invariant.py
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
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

from functools import lru_cache

import torch
from vllm.triton_utils import tl, triton


@triton.jit
def _mean_row(row_ptr, stride, N, BLOCK_SIZE: tl.constexpr):
    acc = 0.0
    for start in range(0, N, BLOCK_SIZE):
        offsets = start + tl.arange(0, BLOCK_SIZE)
        vals = tl.load(row_ptr + offsets * stride, mask=offsets < N, other=0.0).to(tl.float32)
        acc += tl.sum(vals, axis=0)
    return acc / N


@triton.jit(do_not_specialize=["N"], do_not_specialize_on_alignment=["x", "out", "N"])
def _mean_last_dim_kernel(x, out, N):
    row = tl.program_id(0)
    tl.store(out + row, _mean_row(x + row * N, 1, N, 1024))


@lru_cache(maxsize=64)
def _last_dim_kernel(device: torch.device, input_dtype: torch.dtype, output_dtype: torch.dtype):
    # The grid determines the row count. N is a runtime int32 and neither
    # pointer has alignment requirements, so the same binary handles all rows.
    with torch.npu.device(device):
        return _mean_last_dim_kernel.warmup(input_dtype, output_dtype, 1024, grid=(1,))


@triton.jit
def mean_kernel(
    input_ptr,
    output_ptr,
    input_stride0,
    input_stride1,
    input_stride2,
    output_stride0,
    output_stride1,
    M,  # size before reduction dim
    N,  # size of reduction dim
    K,  # size after reduction dim
    BLOCK_SIZE: tl.constexpr,
):
    """
    Kernel for computing mean along a single dimension.
    Input is viewed as (M, N, K) where N is the dimension being reduced.
    """
    # Program ID gives us which output element we're computing
    pid = tl.program_id(0)

    # Compute output indices
    m_idx = pid // K
    k_idx = pid % K

    # Bounds check
    if m_idx >= M or k_idx >= K:
        return
    row_ptr = input_ptr + m_idx * input_stride0 + k_idx * input_stride2
    mean_val = _mean_row(row_ptr, input_stride1, N, BLOCK_SIZE)
    output_idx = m_idx * output_stride0 + k_idx * output_stride1
    tl.store(output_ptr + output_idx, mean_val)


def mean_dim(
    input_: torch.Tensor,
    dim: int,
    keepdim: bool = False,
    dtype: torch.dtype | None = None,
) -> torch.Tensor:
    """
    Triton implementation of torch.mean with single dimension reduction.

    Args:
        input: Input tensor
        dim: Single dimension along which to compute mean
        keepdim: Whether to keep the reduced dimension
        dtype: Output dtype. The default (None) preserves floating-point dtypes and promotes signed integers to float32.

    Returns:
        Tensor with mean values along specified dimension
    """
    # Validate inputs
    assert -input_.ndim <= dim < input_.ndim, f"Invalid dimension {dim} for tensor with {input_.ndim} dimensions"

    # Handle negative dim
    if dim < 0:
        dim = dim + input_.ndim
    # Handle dtype
    if dtype is None:
        if input_.dtype in [torch.int8, torch.int16, torch.int32, torch.int64]:
            dtype = torch.float32
        else:
            dtype = input_.dtype
    # Convert non-floating-point inputs to target dtype; floating-point inputs are promoted in-kernel
    if input_.dtype != dtype and not input_.is_floating_point():
        input_ = input_.to(dtype)

    if dim == input_.ndim - 1 and input_.is_contiguous() and 0 < input_.numel() < 2**31:
        shape = input_.shape
        output = input_.new_empty((*shape[:-1], 1) if keepdim else shape[:-1], dtype=dtype)
        kernel = _last_dim_kernel(input_.device, input_.dtype, dtype)
        kernel[(output.numel(), 1, 1)](input_, output, shape[-1])
        return output

    # Get input shape and strides
    shape = list(input_.shape)
    # Calculate dimensions for kernel
    M = 1
    for i in range(dim):
        M *= shape[i]

    N = shape[dim]

    K = 1
    for i in range(dim + 1, len(shape)):
        K *= shape[i]

    # Reshape input to 3D view (M, N, K)
    input_3d = input_.reshape(M, N, K)

    # Create output shape
    if keepdim:
        output_shape = shape.copy()
        output_shape[dim] = 1
    else:
        output_shape = shape[:dim] + shape[dim + 1 :]

    # Create output tensor
    output = torch.empty(output_shape, dtype=dtype, device=input_.device)

    # Reshape output for kernel
    if keepdim:
        output_2d = output.reshape(M, 1, K).squeeze(1)
    else:
        output_2d = output.reshape(M, K)

    # Launch kernel
    grid = (M * K,)
    BLOCK_SIZE = 1024

    mean_kernel[grid](
        input_3d,
        output_2d,
        input_3d.stride(0),
        input_3d.stride(1),
        input_3d.stride(2),
        output_2d.stride(0),
        output_2d.stride(1) if output_2d.ndim > 1 else 0,
        M,
        N,
        K,
        BLOCK_SIZE,
    )

    return output


def mean_batch_invariant(
    input_: torch.Tensor,
    dim: list[int] | None,
    keepdim: bool = False,
    dtype: torch.dtype | None = None,
) -> torch.Tensor:
    """NPU implementation of aten::mean.dim for batch-invariant inference."""
    output_dtype = dtype or input_.dtype
    supported = (torch.float16, torch.bfloat16, torch.float32)
    if input_.ndim == 0 or input_.numel() == 0 or input_.dtype not in supported or output_dtype not in supported:
        # Calling torch.mean here would dispatch back to this function.
        out = input_.new_empty(0, dtype=output_dtype)
        return torch.ops.aten.mean.out(input_, dim, keepdim, dtype=dtype, out=out)

    if dim and len(dim) == 1 and dim[0] in (-1, input_.ndim - 1):
        return mean_dim(input_, -1, keepdim=keepdim, dtype=output_dtype)

    dims = []
    for d in dim or range(input_.ndim):
        if not -input_.ndim <= d < input_.ndim:
            raise IndexError(f"Dimension out of range for tensor with {input_.ndim} dimensions: {d}")
        axis = d % input_.ndim
        if axis in dims:
            raise RuntimeError(f"dim {axis} appears multiple times in the list of dims")
        dims.append(axis)

    # Reduce higher axes first so removing them leaves lower axis indices intact.
    # Keep intermediate means in FP32 and cast only the final result.
    result = input_
    dims.sort()
    for axis in reversed(dims[1:]):
        result = mean_dim(result, axis, keepdim=keepdim, dtype=torch.float32)
    return mean_dim(result, dims[0], keepdim=keepdim, dtype=output_dtype)
