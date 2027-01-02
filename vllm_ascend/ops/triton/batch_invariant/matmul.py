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

from dataclasses import dataclass
from functools import lru_cache
from typing import Any

import torch
from vllm.model_executor.warmup.jit_warmup import kernel_launcher
from vllm.model_executor.warmup.jit_warmup_triton_helper import LaunchSpec, TritonWarmupTensor
from vllm.triton_utils import tl, triton

from vllm_ascend.ops.triton.ascend_jit_warmup import AscendTritonJitKernel
from vllm_ascend.ops.triton.triton_utils import get_aicore_num, init_device_properties_triton


@triton.jit
def matmul_bias_persistent_kernel(
    # Input tensor pointers
    x_ptr,
    y_ptr,
    bias_ptr,
    output_ptr,
    # Matrix dimensions
    M,
    N,
    K,
    # Stride information
    stride_xm,
    stride_xk,  # Strides of x: [M, K]
    stride_yk,
    stride_yn,  # Strides of y: [K, N]
    stride_bias,  # Stride of bias: [N]
    stride_outm,
    stride_outn,  # Strides of output: [M, N]
    # Whether to use bias
    has_bias: tl.constexpr,
    # Block sizes
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    pid_m = tl.program_id(0)  # Row block ID
    pid_n = tl.program_id(1)  # Column block ID

    # Calculate the starting position of the current block in the matrix
    rm_start = pid_m * BLOCK_M
    rn_start = pid_n * BLOCK_N

    # Create index ranges
    rm = rm_start + tl.arange(0, BLOCK_M)  # Row index range [BLOCK_M]
    rn = rn_start + tl.arange(0, BLOCK_N)  # Column index range [BLOCK_N]
    rk = tl.arange(0, BLOCK_K)  # K dimension index range [BLOCK_K]

    # Initialize accumulator to 0
    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)

    # Loop over the K dimension, processing BLOCK_K elements per iteration
    for k in range(0, tl.cdiv(K, BLOCK_K)):
        k_start = k * BLOCK_K
        # Calculate pointer offsets for x (row-major)
        x_ptrs = x_ptr + rm[:, None] * stride_xm + (rk[None, :] + k_start) * stride_xk
        # Calculate pointer offsets for y (row-major)
        y_ptrs = y_ptr + (rk[:, None] + k_start) * stride_yk + rn[None, :] * stride_yn

        # Create masks to prevent out-of-bounds access
        x_mask = (rm[:, None] < M) & ((rk[None, :] + k_start) < K)
        y_mask = ((rk[:, None] + k_start) < K) & (rn[None, :] < N)

        # Load data chunks from global memory
        x_chunk = tl.load(x_ptrs, mask=x_mask, other=0.0).to(tl.float32)
        y_chunk = tl.load(y_ptrs, mask=y_mask, other=0.0).to(tl.float32)

        # Compute matrix multiplication accumulation
        acc += tl.dot(x_chunk, y_chunk, allow_tf32=False)

    # Add bias if the has_bias flag is set
    if has_bias:
        # Load bias values (broadcast to all rows)
        bias_ptrs = bias_ptr + rn * stride_bias
        bias_mask = rn < N
        bias_vals = tl.load(bias_ptrs, mask=bias_mask, other=0.0).to(tl.float32)
        # Add bias to accumulator (automatic broadcasting)
        acc += bias_vals[None, :]

    # Calculate output pointer positions
    out_ptrs = output_ptr + rm[:, None] * stride_outm + rn[None, :] * stride_outn
    out_mask = (rm[:, None] < M) & (rn[None, :] < N)

    # Store result to global memory
    tl.store(out_ptrs, acc.to(out_ptrs.dtype.element_ty), mask=out_mask)


def matmul_persistent(x, y, bias=None):
    """
    Implement matrix multiplication with optional bias using Triton: x @ y + bias (if bias is not None)

    Parameters:
        x: torch.Tensor, shape [M, K]
        y: torch.Tensor, shape [K, N]
        bias: torch.Tensor, shape [N] or None

    Returns:
        output: torch.Tensor, shape [M, N]
    """
    # Validate input shapes
    assert x.dim() == 2, "x must be a 2D tensor"
    assert y.dim() == 2, "y must be a 2D tensor"
    assert x.shape[1] == y.shape[0], f"Matrix dimension mismatch: x.shape[1]={x.shape[1]}, y.shape[0]={y.shape[0]}"

    # Convert tensors to contiguous memory layout.
    # This prevents transposed tensors from causing incorrect stride() values,
    # which would lead to miscalculated data transfer volumes in subsequent operations.
    x = x.contiguous()
    y = y.contiguous()

    M, K = x.shape
    _, N = y.shape
    # Validate bias shape (if not None)
    if bias is not None:
        assert bias.dim() == 1, "bias must be a 1D tensor"
        assert y.shape[1] == bias.shape[0], (
            f"Bias dimension mismatch: y.shape[1]={y.shape[1]}, bias.shape[0]={bias.shape[0]}"
        )

    # Allocate output tensor (same data type as x)
    output = torch.empty((M, N), dtype=x.dtype, device=x.device)

    # Define block sizes (can be adjusted based on hardware)
    BLOCK_M, BLOCK_N, BLOCK_K = 128, 128, 64

    # Calculate grid size (one thread per block)
    grid = (triton.cdiv(M, BLOCK_M), triton.cdiv(N, BLOCK_N))

    # Handle case when bias is None
    if bias is None:
        # Create a dummy bias tensor (will not be used as has_bias=False)
        dummy_bias = torch.empty(0, dtype=x.dtype, device=x.device)
        has_bias = False
        bias_stride = 0
        bias_to_pass = dummy_bias
    else:
        has_bias = True
        bias_stride = bias.stride(0)
        bias_to_pass = bias
    # Launch kernel
    matmul_bias_persistent_kernel[grid](
        x,
        y,
        bias_to_pass,
        output,  # Input/Output tensors
        M,
        N,
        K,  # Matrix dimensions
        x.stride(0),
        x.stride(1),  # Strides of x
        y.stride(0),
        y.stride(1),  # Strides of y
        bias_stride,  # Stride of bias (0 if bias is None)
        output.stride(0),
        output.stride(1),  # Strides of output
        has_bias,  # Flag indicating whether to use bias
        BLOCK_M=BLOCK_M,
        BLOCK_N=BLOCK_N,
        BLOCK_K=BLOCK_K,
    )

    return output


@triton.jit
def linear_persistent_kernel(
    a_ptr,  # Pointer to tensor a, shape [M, K]
    b_ptr,  # Pointer to tensor b, shape [N, K]
    c_ptr,  # Pointer to output tensor c, shape [M, N]
    M,  # Number of rows in tensor a
    N,  # Number of rows in tensor b (number of columns in output c)
    K,  # Number of columns in both tensor a and tensor b
    stride_am,  # Stride of tensor a along dimension M (typically K)
    stride_ak,  # Stride of tensor a along dimension K (typically 1)
    stride_bn,  # Stride of tensor b along dimension N (typically K)
    stride_bk,  # Stride of tensor b along dimension K (typically 1)
    stride_cm,  # Stride of tensor c along dimension M (typically N)
    stride_cn,  # Stride of tensor c along dimension N (typically 1)
    BLOCK_M: tl.constexpr,  # Block size for M dimension
    BLOCK_N: tl.constexpr,  # Block size for N dimension
    BLOCK_K: tl.constexpr,  # Block size for K dimension
    NUM_BLOCKS_M: tl.constexpr,  # New: Number of blocks in M dimension
    NUM_BLOCKS_N: tl.constexpr,  # New: Number of blocks in N dimension
    GRID_SIZE: tl.constexpr,  # New: Fixed 1D grid size
):
    # Get current program's 1D index (1D grid)
    pid = tl.program_id(0)
    total_blocks = NUM_BLOCKS_M * NUM_BLOCKS_N  # Total number of output blocks

    # Loop over multiple blocks assigned to the current program
    for block_index in range(pid, total_blocks, GRID_SIZE):
        # Convert 1D block index to 2D coordinates (m_block, n_block)
        m_block = block_index // NUM_BLOCKS_N
        n_block = block_index % NUM_BLOCKS_N

        # Calculate starting indices of the current output block
        start_m = m_block * BLOCK_M
        start_n = n_block * BLOCK_N

        # Create row and column index ranges within the current block
        m_indices = start_m + tl.arange(0, BLOCK_M)
        n_indices = start_n + tl.arange(0, BLOCK_N)

        # Create masks to handle boundaries
        m_mask = m_indices < M
        n_mask = n_indices < N

        # Initialize accumulator to 0
        acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)

        # Loop over K dimension with step size BLOCK_K
        for k_offset in range(0, K, BLOCK_K):
            k_indices = k_offset + tl.arange(0, BLOCK_K)
            k_mask = k_indices < K

            # Load block of tensor a: shape [BLOCK_M, BLOCK_K]
            a_ptrs = a_ptr + m_indices[:, None] * stride_am + k_indices[None, :] * stride_ak
            a_vals = tl.load(a_ptrs, mask=m_mask[:, None] & k_mask[None, :], other=0.0)

            # Load block of tensor b: shape [BLOCK_N, BLOCK_K]
            b_ptrs = b_ptr + n_indices[:, None] * stride_bn + k_indices[None, :] * stride_bk
            b_vals = tl.load(b_ptrs, mask=n_mask[:, None] & k_mask[None, :], other=0.0)

            # Explicitly transpose b matrix using tl.trans: shape becomes [BLOCK_K, BLOCK_N]
            b_vals_transposed = tl.trans(b_vals)

            # Compute matrix multiplication: a_vals × b_vals_transposed
            product = tl.dot(a_vals, b_vals_transposed)
            acc += product
        # Store result to output tensor c
        c_ptrs = c_ptr + m_indices[:, None] * stride_cm + n_indices[None, :] * stride_cn
        tl.store(c_ptrs, acc, mask=m_mask[:, None] & n_mask[None, :])


def linear_persistent(x, y):
    """
    Implement matrix multiplication with Triton: x @ y^T
    Uses a fixed-size 1D grid

    Parameters:
        x: torch.Tensor, shape [M, K]
        y: torch.Tensor, shape [N, K]

    Returns:
        output: torch.Tensor, shape [M, N]
    """
    # Validate input shapes
    assert x.dim() == 2, "x must be a 2D tensor"
    assert y.dim() == 2, "y must be a 2D tensor"
    assert x.shape[1] == y.shape[1], f"Matrix dimension mismatch: x.shape[1]={x.shape[1]}, y.shape[1]={y.shape[1]}"

    M, K = x.shape
    N, _ = y.shape

    # Allocate output tensor (same data type as x)
    output = torch.zeros((M, N), dtype=x.dtype, device=x.device)

    grid_size = (
        triton.runtime.driver.active.utils.get_device_properties(torch.npu.current_device())["num_vectorcore"] // 2
    )

    # Define block sizes (can be adjusted based on hardware)
    BLOCK_K = 256
    if x.dtype == torch.float32:
        BLOCK_K = BLOCK_K // 2
    grid_size_div4 = grid_size // 4
    if M == 0 or N == 0:
        BLOCK_M, BLOCK_N, BLOCK_K = 128, 256, 256
    elif M < 256:
        BLOCK_M = M
        if grid_size * 128 <= N:
            if M <= 128:
                BLOCK_N = 256
            else:
                BLOCK_N = 128
        elif grid_size * 32 >= N:
            if M > N:
                BLOCK_M = triton.cdiv(M, grid_size_div4)
                BLOCK_N = triton.cdiv(N, 4)
            else:
                BLOCK_M = triton.cdiv(M, 4)
                BLOCK_N = triton.cdiv(N, grid_size_div4)
        else:
            BLOCK_N = triton.next_power_of_2(triton.cdiv(N, grid_size))
    elif M >= 256 and M < 1024:
        if M < N:
            BLOCK_M = 256
            nums_m = triton.cdiv(M, BLOCK_M)
            nums_n = grid_size // nums_m
            if 128 * nums_n <= N:
                BLOCK_N = 128
            else:
                BLOCK_N = min(triton.next_power_of_2(triton.cdiv(N, nums_n)), 128)
        else:
            BLOCK_M = min(triton.cdiv(M, grid_size_div4), 256)
            BLOCK_N = min(triton.cdiv(N, 4), 128)
    else:
        if M > N:
            BLOCK_M, BLOCK_N = 256, 128
            nums_m = triton.cdiv(M, BLOCK_M)
            nums_n = triton.cdiv(N, BLOCK_N)
            if nums_m * nums_n < grid_size:
                BLOCK_M = triton.cdiv(M, grid_size_div4)
                BLOCK_N = triton.cdiv(N, 4)
        else:
            BLOCK_M, BLOCK_N = 128, 256

    # Calculate number of blocks per dimension (ceil division)
    num_blocks_m = triton.cdiv(M, BLOCK_M)
    num_blocks_n = triton.cdiv(N, BLOCK_N)

    # Set fixed 1D grid size
    grid = (grid_size,)

    # Launch kernel
    linear_persistent_kernel[grid](
        a_ptr=x,
        b_ptr=y,
        c_ptr=output,
        M=M,
        N=N,
        K=K,
        stride_am=x.stride(0),
        stride_ak=x.stride(1),
        stride_bn=y.stride(0),
        stride_bk=y.stride(1),
        stride_cm=output.stride(0),
        stride_cn=output.stride(1),
        BLOCK_M=BLOCK_M,
        BLOCK_N=BLOCK_N,
        BLOCK_K=BLOCK_K,
        NUM_BLOCKS_M=num_blocks_m,  # Number of blocks in M dimension
        NUM_BLOCKS_N=num_blocks_n,  # Number of blocks in N dimension
        GRID_SIZE=grid_size,  # Fixed grid size
    )

    return output


def mm_batch_invariant(a, b):
    return matmul_persistent(a, b)


_BMM_DTYPES = (torch.float16, torch.bfloat16, torch.float32)
# Keep BLOCK_K fixed across all tile shapes so every output element accumulates
# along K in the exact same reduction order, preserving bitwise batch invariance.
_BMM_BLOCK_K = 64
_BMM_TILES = ((16, 128), (32, 128), (64, 128), (128, 128), (128, 64))
# Compact tile for the general strided fallback so non-constant inner strides stay
# within Ascend Unified Buffer multi-buffer limits.
_BMM_STRIDED_TILE = (16, 32)


@triton.jit
def _bmm_load(
    batch_ptr,
    ptrs,
    mask,
    row_start,
    col_start,
    rows_limit,
    cols_limit,
    row_stride,
    col_stride,
    ROWS: tl.constexpr,
    COLS: tl.constexpr,
    STRIDED: tl.constexpr,
    INDEX_TYPE: tl.constexpr,
):
    # Build 1D pointers directly with out-of-bounds offsets clamped to zero when an inner
    # stride is zero (broadcast views) to avoid Ascend 2D DMA zero-stride faults, pointer
    # reshape compiler assertions, and out-of-bounds scalar GM reads.
    if STRIDED and ((row_stride == 0) | (col_stride == 0)):
        idx = tl.arange(0, ROWS * COLS).to(INDEX_TYPE)
        rows = row_start + idx // COLS
        cols = col_start + idx % COLS
        flat_mask = (rows < rows_limit) & (cols < cols_limit)
        flat_offs = tl.where(flat_mask, rows * row_stride + cols * col_stride, 0)
        flat = tl.load(batch_ptr + flat_offs, flat_mask, other=0.0)
        values = tl.reshape(flat, (ROWS, COLS))
    else:
        values = tl.load(ptrs, mask, other=0.0)
    return values


@triton.jit(
    do_not_specialize=[
        "M",
        "N",
        "K",
        "total_tiles",
        "stride_ab",
        "stride_am",
        "stride_ak",
        "stride_bb",
        "stride_bk",
        "stride_bn",
        "stride_cb",
        "stride_cm",
        "stride_cn",
    ],
    do_not_specialize_on_alignment=["a_ptr", "b_ptr", "c_ptr"],
)
def _bmm_persistent_kernel(
    a_ptr,
    b_ptr,
    c_ptr,
    M,
    N,
    K,
    total_tiles,
    stride_ab,
    stride_am,
    stride_ak,
    stride_bb,
    stride_bk,
    stride_bn,
    stride_cb,
    stride_cm,
    stride_cn,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
    TRANSPOSE_B: tl.constexpr,
    STRIDED: tl.constexpr,
    LARGE_OFFSET: tl.constexpr,
):
    pid = tl.program_id(0)
    grid_size = tl.num_programs(0)
    num_m = tl.cdiv(M, BLOCK_M)
    num_n = tl.cdiv(N, BLOCK_N)
    index_type: tl.constexpr = tl.int64 if LARGE_OFFSET else tl.int32
    # Pin unit inner strides as compile-time constants on the dense fast paths so the
    # Ascend Triton compiler emits vectorized contiguous loads without extra UB buffering.
    if not STRIDED:
        stride_ak = 1
        if TRANSPOSE_B:
            stride_bk = 1
        else:
            stride_bn = 1
    for tile_id in range(pid, total_tiles, grid_size):
        pid_b = (tile_id // num_n // num_m).to(index_type)
        pid_m = (tile_id // num_n % num_m).to(index_type)
        pid_n = (tile_id % num_n).to(index_type)
        m_start = pid_m * BLOCK_M
        n_start = pid_n * BLOCK_N
        offs_m = m_start + tl.arange(0, BLOCK_M)
        offs_n = n_start + tl.arange(0, BLOCK_N)
        offs_k = tl.arange(0, BLOCK_K).to(index_type)
        a_batch = a_ptr + pid_b * stride_ab
        b_batch = b_ptr + pid_b * stride_bb
        a_base = a_batch + offs_m[:, None] * stride_am
        b_base = b_batch + offs_n[None, :] * stride_bn
        acc = tl.zeros((BLOCK_M, BLOCK_N), tl.float32)
        for k in range(0, K, BLOCK_K):
            kk = offs_k + k
            a = _bmm_load(
                a_batch,
                a_base + kk[None, :] * stride_ak,
                (offs_m[:, None] < M) & (kk[None, :] < K),
                m_start,
                k,
                M,
                K,
                stride_am,
                stride_ak,
                BLOCK_M,
                BLOCK_K,
                STRIDED,
                index_type,
            )
            b = _bmm_load(
                b_batch,
                b_base + kk[:, None] * stride_bk,
                (kk[:, None] < K) & (offs_n[None, :] < N),
                k,
                n_start,
                K,
                N,
                stride_bk,
                stride_bn,
                BLOCK_K,
                BLOCK_N,
                STRIDED,
                index_type,
            )
            acc = tl.dot(a, b, acc, input_precision="ieee")
        c_base = c_ptr + pid_b * stride_cb
        result = acc.to(c_ptr.dtype.element_ty)
        # Ascend 2D tl.store requires a unit inner stride; transpose when columns are
        # contiguous along M, and fall back to a flat 1D scatter store for arbitrary strides.
        if not STRIDED or stride_cn == 1:
            ptrs = c_base + offs_m[:, None] * stride_cm + offs_n[None, :]
            tl.store(ptrs, result, (offs_m[:, None] < M) & (offs_n[None, :] < N))
        elif stride_cm == 1:
            transposed = c_base + offs_n[:, None] * stride_cn + offs_m[None, :]
            tl.store(transposed, tl.trans(result), (offs_n[:, None] < N) & (offs_m[None, :] < M))
        else:
            idx = tl.arange(0, BLOCK_M * BLOCK_N).to(index_type)
            rows = pid_m * BLOCK_M + idx // BLOCK_N
            cols = pid_n * BLOCK_N + idx % BLOCK_N
            scattered = c_base + rows * stride_cm + cols * stride_cn
            tl.store(scattered, tl.reshape(result, (BLOCK_M * BLOCK_N,)), (rows < M) & (cols < N))


def _bmm_large_offset(shape: tuple[int, ...], stride: tuple[int, ...]) -> bool:
    # Account for padded tile lanes up to the largest tile extent (128) along matrix axes
    # so masked tail pointer arithmetic never overflows signed 32-bit offsets.
    padded = (shape[0], triton.cdiv(shape[1], 128) * 128, triton.cdiv(shape[2], 128) * 128)
    return sum((s - 1) * abs(st) for s, st in zip(padded, stride) if s > 0) >= (1 << 31)


def _bmm_strides(stride: tuple[int, ...], rows: int, cols: int) -> tuple[int, ...]:
    # Normalize unused strides on singleton matrix dimensions to positive canonical values.
    # Valid indices along a size-1 axis are always 0, while passing stride 0 to 2D Ascend
    # FIXP stores triggers a hardware parameter error.
    if rows != 1 and cols != 1:
        return stride
    return stride[0], max(cols, 1) if rows == 1 else stride[1], 1 if cols == 1 else stride[2]


class BmmBatchInvariantKernel(AscendTritonJitKernel["BmmBatchInvariantKernel.CompileKey"]):
    kernel = _bmm_persistent_kernel
    bind_launch_inputs = False

    @dataclass(frozen=True)
    class CompileKey:
        dtype: torch.dtype
        block_m: int
        block_n: int
        transpose_b: bool = False
        strided: bool = False
        large_offset: bool = False

    @classmethod
    @lru_cache(maxsize=128)
    def _select_key(cls, dtype, batch, m, k, n, a_stride, b_stride, out_stride, cores) -> CompileKey:
        large = (
            _bmm_large_offset((batch, m, k), a_stride)
            or _bmm_large_offset((batch, k, n), b_stride)
            or _bmm_large_offset((batch, m, n), out_stride)
        )
        a_dense = a_stride[2] == 1 and a_stride[1] > 0
        b_dense = b_stride[2] == 1 and b_stride[1] > 0
        b_transposed = b_stride[1] == 1 and b_stride[2] > 0
        if large or not a_dense or not (b_dense or b_transposed) or out_stride[2] != 1:
            return cls.CompileKey(dtype, *_BMM_STRIDED_TILE, strided=True, large_offset=large)
        # Split M into smaller power-of-two tiles when doing so fits within the same
        # AI-Core wave count, improving core utilization for small-M decode and low-batch shapes.
        columns = batch * triton.cdiv(n, 128)
        waves = triton.cdiv(columns * triton.cdiv(m, 128), cores)
        rows_per_tile = triton.cdiv(m, waves * cores // columns)
        block_m = max(16, triton.next_power_of_2(rows_per_tile))
        block_n = 64 if n <= 64 and block_m == 128 else 128
        return cls.CompileKey(dtype, block_m, block_n, transpose_b=not b_dense)

    def get_warmup_keys(self, vllm_config) -> list[CompileKey]:
        dtype = vllm_config.model_config.dtype
        if dtype not in _BMM_DTYPES:
            return []
        return [
            *(self.CompileKey(dtype, m, n, transpose_b=t) for t in (False, True) for m, n in _BMM_TILES),
            *(self.CompileKey(dtype, *_BMM_STRIDED_TILE, strided=True, large_offset=large) for large in (False, True)),
        ]

    def warmup_inputs(self, compile_key: CompileKey) -> dict[str, Any]:
        m, n, k = compile_key.block_m, compile_key.block_n, _BMM_BLOCK_K
        dtype = compile_key.dtype
        return dict(
            a=TritonWarmupTensor(dtype, shape=(1, m, k)),
            b=TritonWarmupTensor(dtype, shape=(1, k, n), strides=(k * n, 1, k) if compile_key.transpose_b else None),
            out=TritonWarmupTensor(dtype, shape=(1, m, n)),
            key=compile_key,
            cores=1,
        )

    @kernel_launcher
    def __call__(
        self, a: torch.Tensor, b: torch.Tensor, out: torch.Tensor, cores: int, key: CompileKey | None = None
    ) -> LaunchSpec:
        batch, m, k = a.shape
        n = b.shape[2]
        a_stride = _bmm_strides(a.stride(), m, k)
        b_stride = _bmm_strides(b.stride(), k, n)
        out_stride = _bmm_strides(out.stride(), m, n)
        if key is None:
            key = self._select_key(a.dtype, batch, m, k, n, a_stride, b_stride, out_stride, cores)
        total_tiles = batch * triton.cdiv(m, key.block_m) * triton.cdiv(n, key.block_n)
        grid_size = min(total_tiles, cores, 65535)
        return (grid_size,), dict(
            a_ptr=a,
            b_ptr=b,
            c_ptr=out,
            M=m,
            N=n,
            K=k,
            total_tiles=total_tiles,
            stride_ab=a_stride[0],
            stride_am=a_stride[1],
            stride_ak=a_stride[2] if key.strided else None,
            stride_bb=b_stride[0],
            stride_bk=None if key.transpose_b else b_stride[1],
            stride_bn=b_stride[2] if key.strided or key.transpose_b else None,
            stride_cb=out_stride[0],
            stride_cm=out_stride[1],
            stride_cn=out_stride[2] if key.strided else None,
            BLOCK_M=key.block_m,
            BLOCK_N=key.block_n,
            BLOCK_K=_BMM_BLOCK_K,
            TRANSPOSE_B=key.transpose_b,
            STRIDED=key.strided,
            LARGE_OFFSET=key.large_offset,
        )


_BMM_BATCH_INVARIANT_KERNEL = BmmBatchInvariantKernel()


def register_bmm_batch_invariant_warmup(vllm_config) -> None:
    _BMM_BATCH_INVARIANT_KERNEL.register_warmup(vllm_config)


def _copy_bmm_result(out: torch.Tensor, result: torch.Tensor) -> torch.Tensor:
    if out.shape != result.shape:
        out.resize_(result.shape)
    return out.copy_(result)


def bmm_batch_invariant(a: torch.Tensor, b: torch.Tensor, *, out: torch.Tensor | None = None) -> torch.Tensor:
    """Batch-invariant 3D batched matrix multiplication ``a @ b`` on NPU."""
    if a.ndim != 3 or b.ndim != 3:
        raise ValueError(f"bmm_batch_invariant expects 3D tensors, got shapes {a.shape} and {b.shape}")
    batch, m, k = a.shape
    if batch != b.shape[0] or k != b.shape[1]:
        raise ValueError(f"bmm batch and contracting dimensions must match, got {a.shape} and {b.shape}")
    if a.dtype != b.dtype or a.device != b.device:
        raise ValueError("bmm inputs must have the same dtype and device")
    if a.dtype not in _BMM_DTYPES:
        raise NotImplementedError(f"Unsupported bmm dtype {a.dtype}")
    shape = (batch, m, b.shape[2])
    if out is not None and (not isinstance(out, torch.Tensor) or out.dtype != a.dtype or out.device != a.device):
        raise ValueError(f"bmm out must be a tensor with dtype {a.dtype} and device {a.device}")
    # Isolate aliased output storage into a temporary buffer before resizing or
    # launching so unread inputs are never overwritten; re-check after resizing
    # in case an empty view sharing storage with an input overlaps once grown.
    aliased = out is not None and (torch._C._overlaps(out, a) or torch._C._overlaps(out, b))
    if out is not None and out.shape != shape and not aliased:
        out.resize_(shape)
        aliased = torch._C._overlaps(out, a) or torch._C._overlaps(out, b)
    result = a.new_empty(shape) if out is None or aliased else out
    if result.numel() == 0:
        if out is not None and aliased and out.shape != shape:
            out.resize_(shape)
        return out if out is not None else result
    if (
        out is not None
        and out.shape == shape
        and any(size > 1 and stride == 0 for size, stride in zip(shape, out.stride()))
    ):
        raise ValueError("bmm out cannot have overlapping elements")
    if k == 0:
        result.zero_()
        return _copy_bmm_result(out, result) if out is not None and aliased else result
    x, y, dst = a, b, result

    init_device_properties_triton()
    cores = get_aicore_num()
    # For single-column outputs (N == 1), compute (b^T @ a^T)^T so the wide M dimension
    # maps onto BLOCK_N=128 tiles instead of underutilized 1-column N tiles.
    if shape[2] == 1 and b.stride(1) == a.stride(2) == result.stride(1) == 1:
        x, y, dst = b.transpose(1, 2), a.transpose(1, 2), result.transpose(1, 2)

    _BMM_BATCH_INVARIANT_KERNEL(x, y, dst, cores)
    return _copy_bmm_result(out, result) if out is not None and aliased else result


def bmm_out_batch_invariant(a: torch.Tensor, b: torch.Tensor, *, out: torch.Tensor) -> torch.Tensor:
    return bmm_batch_invariant(a, b, out=out)


def addmm_batch_invariant(input_, a, b, *, beta=1, alpha=1):
    if alpha == 1 and beta == 1 and input_.dim() == 1:
        return matmul_persistent(a, b, bias=input_)

    output = matmul_persistent(a, b)
    return output * alpha + input_ * beta


def matmul_batch_invariant(a, b, *, out=None):
    # torch.matmul can handle various dimensions
    # For 2D x 2D, it's the same as matmul
    if a.ndim == 2 and b.ndim == 2:
        result = matmul_persistent(a, b)
        if out is not None:
            out.copy_(result)
            return out
        return result
    elif a.ndim == 3 and b.ndim == 3:
        # Handle batched case like bmm
        return bmm_batch_invariant(a, b, out=out)
    elif a.ndim == 3 and b.ndim == 2:
        # Handle 3D x 2D: common for linear layers
        # (batch, seq, hidden) @ (hidden, out) -> (batch, seq, out)
        # Reshape to 2D, do mm, reshape back
        batch, seq, hidden = a.shape
        a_2d = a.reshape(-1, hidden)
        result_2d = matmul_persistent(a_2d, b)
        result = result_2d.reshape(batch, seq, -1)
        if out is not None:
            out.copy_(result)
            return out
        return result
    elif a.ndim == 2 and b.ndim == 3:
        # Handle 2D x 3D: (M, K) @ (B, K, N) -> (B, M, N)
        # By broadcasting `a` to 3D, we can reuse the batched matrix
        # multiplication logic.
        a_expanded = a.unsqueeze(0).expand(b.shape[0], -1, -1)
        return bmm_batch_invariant(a_expanded, b, out=out)
    elif a.ndim == 4 and b.ndim == 4:
        # Handle 4D attention tensors: [batch, heads, seq, dim]
        # Reshape to 3D, process, reshape back
        batch, heads, seq_a, dim_a = a.shape
        _, _, dim_b, seq_b = b.shape

        # Reshape to [batch*heads, seq_a, dim_a]
        a_3d = a.reshape(batch * heads, seq_a, dim_a)
        b_3d = b.reshape(batch * heads, dim_b, seq_b)

        # Do batched matmul
        result_3d = bmm_batch_invariant(a_3d, b_3d)

        # Reshape back to [batch, heads, seq_a, seq_b]
        result = result_3d.reshape(batch, heads, seq_a, seq_b)

        if out is not None:
            out.copy_(result)
            return out
        return result
    else:
        raise ValueError(
            f"matmul_batch_invariant currently only supports 2D x 2D, 3D x 3D, "
            f"3D x 2D, 2D x 3D, and 4D x 4D, "
            f"got shapes {a.shape} and {b.shape}"
        )


def linear_batch_invariant(input_, weight, bias=None):
    input_shape = input_.shape
    input_2d = input_.reshape(-1, input_shape[-1])
    output = linear_persistent(input_2d, weight)
    output = output.reshape(input_shape[:-1] + (weight.shape[0],))

    if bias is not None:
        output = output + bias
    return output
