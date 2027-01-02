#
# Copyright (c) 2025 Huawei Technologies Co., Ltd. All Rights Reserved.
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
"""Triton kernel for SwigluStepAndMul activation.

Math (identical to vllm's SwigluStepAndMul.forward_native):
    gate = x[..., :N],  up = x[..., N:]      # x is row-major [..., 2N]
    out  = silu(gate).clamp(max=limit) * up.clamp(min=-limit, max=limit)
    where silu(g) = g * sigmoid(g).

Order matters: silu BEFORE clamp on the gate half (SwigluStep), as opposed to
clamp-then-silu (SwigluOAI).

Launch pattern: 1D grid of size (num_vectorcore,), each program loops over
M / num_vectorcore rows. Keeping program count == core count minimizes host
launch overhead compared with a 2D BLOCK_M x BLOCK_N grid (which spawns
O(M * N / tile) programs on large shapes). Same pattern as swiglu_quant.py /
rope.py.
"""

import torch
from vllm.triton_utils import tl, triton

from vllm_ascend.ops.triton.triton_utils import (
    get_vectorcore_num,
    init_device_properties_triton,
)

# Cap per-tile column width N so multibuffered gate/up loads and FP32 intermediates
# fit within 192 KB (A2/A3) and 248 KB (A5) Vector Core UB while keeping typical
# MoE intermediate sizes (e.g. Step-3.7 N=1280, N=2048) in a single unmasked pass.
MAX_SWIGLUSTEP_BLOCK_COLS = 2048


@triton.jit(do_not_specialize=["M"])
def _swiglustep_kernel(
    x_ptr,
    out_ptr,
    M,  # total rows (runtime value, not specialized)
    TOTAL_COLS: tl.constexpr,  # 2N
    HALF_COLS: tl.constexpr,  # N
    BLOCK_COLS: tl.constexpr,
    LIMIT: tl.constexpr,
    NUM_CORES: tl.constexpr,
):
    # even split of rows across cores; tail core handles the remainder
    block_size = (M - 1) // NUM_CORES + 1
    pid = tl.program_id(0)
    row_begin = pid * block_size
    if row_begin >= M:
        return
    row_end = tl.minimum((pid + 1) * block_size, M)

    tile_offsets = tl.arange(0, BLOCK_COLS)

    for row_idx in range(row_begin, row_end):
        row_idx64 = tl.cast(row_idx, tl.int64)
        row_in_base = row_idx64 * TOTAL_COLS
        row_out_base = row_idx64 * HALF_COLS
        for col_start in range(0, HALF_COLS, BLOCK_COLS):
            cols = col_start + tile_offsets
            if HALF_COLS > BLOCK_COLS:
                col_mask = cols < HALF_COLS
                gate = tl.load(x_ptr + row_in_base + cols, mask=col_mask, other=0.0).to(tl.float32)
                up = tl.load(x_ptr + row_in_base + HALF_COLS + cols, mask=col_mask, other=0.0).to(tl.float32)
            else:
                gate = tl.load(x_ptr + row_in_base + cols).to(tl.float32)
                up = tl.load(x_ptr + row_in_base + HALF_COLS + cols).to(tl.float32)

            # silu(gate) then clamp upper bound only
            s = gate * tl.sigmoid(gate)
            s = tl.minimum(s, LIMIT)
            # up clamp both sides
            up = tl.minimum(up, LIMIT)
            up = tl.maximum(-LIMIT, up)
            out = (s * up).to(x_ptr.dtype.element_ty)

            if HALF_COLS > BLOCK_COLS:
                tl.store(out_ptr + row_out_base + cols, out, mask=col_mask)
            else:
                tl.store(out_ptr + row_out_base + cols, out)


def swiglustep_forward_triton(x: torch.Tensor, limit: float = 7.0) -> torch.Tensor:
    """Fused SwigluStep: silu(gate).clamp(max=limit) * up.clamp(±limit).

    Args:
        x: row-major tensor of shape [..., 2N] (dtype: float16 / bfloat16).
        limit: clamp bound (scalar). Step-3.7 uses 7.0 for expert layers.
    Returns:
        tensor of shape [..., N], same dtype as x.
    """
    assert x.shape[-1] % 2 == 0, f"swiglustep: last dim must be 2N (even), got {x.shape[-1]}"
    if not x.is_contiguous():
        x = x.contiguous()

    orig_shape = x.shape
    total_cols = orig_shape[-1]
    half_cols = total_cols // 2

    # NPU vector core requires UB load/store to be 32-byte aligned. The store
    # of `half_cols` (=N) elements per row is the tightest constraint, so
    # N * element_size must be a multiple of 32 (N % 16 == 0 for bf16/fp16).
    # Real MoE shapes (Step-3.7 N=1280) satisfy this; non-aligned tiny shapes
    # are rejected up front instead of crashing the AIC.
    align_elems = 32 // x.element_size()
    assert half_cols % align_elems == 0, (
        f"swiglustep: N (={half_cols}) must be a multiple of {align_elems} for 32-byte UB alignment on NPU vector core"
    )
    if x.numel() == 0:
        return torch.empty((*orig_shape[:-1], half_cols), dtype=x.dtype, device=x.device)
    x_2d = x.view(-1, total_cols)
    M, _ = x_2d.shape

    out_2d = torch.empty(M, half_cols, dtype=x.dtype, device=x.device)

    # idempotent: worker.py calls it once at serve time; standalone scripts need it
    init_device_properties_triton()
    num_vectorcore = get_vectorcore_num()

    block_cols = min(half_cols, MAX_SWIGLUSTEP_BLOCK_COLS)
    _swiglustep_kernel[(num_vectorcore,)](
        x_2d,
        out_2d,
        M,
        TOTAL_COLS=total_cols,
        HALF_COLS=half_cols,
        BLOCK_COLS=block_cols,
        LIMIT=limit,
        NUM_CORES=num_vectorcore,
        multibuffer=True,
    )

    return out_2d.view(*orig_shape[:-1], half_cols)
