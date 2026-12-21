# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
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
"""Ascend-native zero-gather Triton kernel for DFlash2 grouped convolution.

Prior art: upstream ``vllm/model_executor/models/qwen3_dflash2.py`` (adapted
from LightSeek TokenSpeed PR #1399, Apache-2.0). The CUDA kernel loads per-group
deltas via indirect indexing ``delta_row + channels // GROUP_SIZE``, which
lowers to scalar gather on Ascend vector cores and scales poorly with batch
size. This kernel tiles ``[NUM_GROUPS, GROUP_SIZE]`` in UB, loads ``delta``
contiguously as 1D ``[NUM_GROUPS]`` with UB broadcast, and processes a full
request block (``BLOCK_SIZE`` rows) per program so ``base`` is loaded once.
"""

from __future__ import annotations

import torch
from vllm.triton_utils import tl, triton
from vllm.utils.torch_utils import direct_register_custom_op

_MAX_UB_CHANNELS = 4096
_MAX_BLOCK_SIZE = 16


@triton.jit(
    do_not_specialize=[
        "num_rows",
        "x_stride_row",
        "delta_stride_row",
        "delta_stride_tap",
        "base_stride_tap",
        "out_stride_row",
    ]
)
def _ascend_dflash2_grouped_conv_taps2_kernel(
    x_ptr,
    delta_ptr,
    base_ptr,
    out_ptr,
    num_rows,
    x_stride_row,
    delta_stride_row,
    delta_stride_tap,
    base_stride_tap,
    out_stride_row,
    NUM_GROUPS: tl.constexpr,
    GROUP_SIZE: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
    HAS_TAIL: tl.constexpr,
) -> None:
    blk = tl.program_id(0)
    g = tl.arange(0, NUM_GROUPS)
    s = tl.arange(0, GROUP_SIZE)
    ch = g[:, None] * GROUP_SIZE + s[None, :]

    b0 = tl.load(base_ptr + ch).to(tl.float32)
    b1 = tl.load(base_ptr + base_stride_tap + ch).to(tl.float32)

    base_row = blk * BLOCK_SIZE
    prev_x = tl.zeros((NUM_GROUPS, GROUP_SIZE), dtype=tl.float32)
    for pos in tl.static_range(0, BLOCK_SIZE):
        row = base_row + pos
        if HAS_TAIL:
            if row < num_rows:
                x_cur = tl.load(x_ptr + row * x_stride_row + ch).to(tl.float32)
                d0 = tl.load(delta_ptr + row * delta_stride_row + g).to(tl.float32)[:, None]
                acc = (b0 + d0) * x_cur
                if pos >= 1:
                    d1 = tl.load(delta_ptr + row * delta_stride_row + delta_stride_tap + g).to(tl.float32)[:, None]
                    acc += (b1 + d1) * prev_x
                tl.store(
                    out_ptr + row * out_stride_row + ch,
                    acc.to(out_ptr.dtype.element_ty),
                )
                prev_x = x_cur
        else:
            x_cur = tl.load(x_ptr + row * x_stride_row + ch).to(tl.float32)
            d0 = tl.load(delta_ptr + row * delta_stride_row + g).to(tl.float32)[:, None]
            acc = (b0 + d0) * x_cur
            if pos >= 1:
                d1 = tl.load(delta_ptr + row * delta_stride_row + delta_stride_tap + g).to(tl.float32)[:, None]
                acc += (b1 + d1) * prev_x
            tl.store(
                out_ptr + row * out_stride_row + ch,
                acc.to(out_ptr.dtype.element_ty),
            )
            prev_x = x_cur


def _is_pow2(value: int) -> bool:
    return value > 0 and (value & (value - 1)) == 0


def _can_use_ascend_kernel(
    x: torch.Tensor,
    delta: torch.Tensor,
    base: torch.Tensor,
    block_size: int,
    group_size: int,
) -> bool:
    if x.ndim != 2 or delta.ndim != 3 or base.ndim != 2:
        return False
    num_rows, num_channels = x.shape
    if num_rows == 0 or group_size <= 0 or block_size <= 0:
        return False
    if num_channels % group_size != 0:
        return False
    num_groups = num_channels // group_size
    return (
        x.device.type == "npu"
        and base.shape == (2, num_channels)
        and delta.shape == (num_rows, 2, num_groups)
        and _is_pow2(num_groups)
        and _is_pow2(group_size)
        and num_channels <= _MAX_UB_CHANNELS
        and block_size <= _MAX_BLOCK_SIZE
        and x.stride(-1) == 1
        and delta.stride(-1) == 1
        and base.stride(-1) == 1
    )


def ascend_dflash2_grouped_conv_impl(
    x: torch.Tensor,
    delta: torch.Tensor,
    base: torch.Tensor,
    block_size: int,
    group_size: int,
) -> torch.Tensor:
    num_rows = x.shape[0]
    if num_rows == 0:
        return torch.empty_like(x)
    if _can_use_ascend_kernel(x, delta, base, block_size, group_size):
        out = torch.empty_like(x)
        num_groups = x.shape[1] // group_size
        has_tail = (num_rows % block_size) != 0
        grid = (triton.cdiv(num_rows, block_size),)
        _ascend_dflash2_grouped_conv_taps2_kernel[grid](
            x,
            delta,
            base,
            out,
            num_rows,
            x.stride(0),
            delta.stride(0),
            delta.stride(1),
            base.stride(0),
            out.stride(0),
            NUM_GROUPS=num_groups,
            GROUP_SIZE=group_size,
            BLOCK_SIZE=block_size,
            HAS_TAIL=has_tail,
        )
        return out
    from vllm.model_executor.models.qwen3_dflash2 import dflash2_grouped_conv

    return dflash2_grouped_conv(x, delta, base, block_size, group_size)


def ascend_dflash2_grouped_conv_fake(
    x: torch.Tensor,
    delta: torch.Tensor,
    base: torch.Tensor,
    block_size: int,
    group_size: int,
) -> torch.Tensor:
    return torch.empty_like(x)


direct_register_custom_op(
    op_name="ascend_dflash2_grouped_conv",
    op_func=ascend_dflash2_grouped_conv_impl,
    fake_impl=ascend_dflash2_grouped_conv_fake,
    tags=(torch.Tag.needs_fixed_stride_order,),
)


def ascend_dflash2_grouped_conv(
    x: torch.Tensor,
    delta: torch.Tensor,
    base: torch.Tensor,
    block_size: int,
    group_size: int,
) -> torch.Tensor:
    return torch.ops.vllm.ascend_dflash2_grouped_conv(x, delta, base, block_size, group_size)
