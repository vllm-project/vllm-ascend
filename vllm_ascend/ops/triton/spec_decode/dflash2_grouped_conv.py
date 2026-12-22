# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Ascend project
# Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.
"""Single Ascend registration for Qwen DFlash2 grouped convolution."""

import torch
from vllm.model_executor.models.qwen3_dflash2 import dflash2_grouped_conv as upstream_grouped_conv
from vllm.triton_utils import tl, triton
from vllm.utils.torch_utils import direct_register_custom_op

_CHANNEL_TILE = 1024


@triton.jit(
    do_not_specialize=[
        "num_rows",
        "block_size",
        "x_stride_row",
        "delta_stride_row",
        "delta_stride_tap",
        "base_stride_tap",
    ]
)
def _ascend_dflash2_grouped_conv_kernel(
    x_ptr,
    delta_ptr,
    base_ptr,
    output_ptr,
    num_rows,
    block_size,
    x_stride_row,
    delta_stride_row,
    delta_stride_tap,
    base_stride_tap,
    TILES_PER_ROW: tl.constexpr,
    CHANNEL_TILE: tl.constexpr,
    GROUP_SIZE: tl.constexpr,
):
    pid = tl.program_id(0)
    start = (pid // TILES_PER_ROW) * block_size
    end = tl.minimum(start + block_size, num_rows)
    # Load one coefficient per group and broadcast it over that group's channels.
    groups_per_tile: tl.constexpr = CHANNEL_TILE // GROUP_SIZE
    groups = (pid % TILES_PER_ROW) * groups_per_tile + tl.arange(0, groups_per_tile)
    channels = groups[:, None] * GROUP_SIZE + tl.arange(0, GROUP_SIZE)[None, :]
    base0 = tl.load(base_ptr + channels).to(tl.float32)
    base1 = tl.load(base_ptr + base_stride_tap + channels).to(tl.float32)
    previous = tl.zeros_like(base0)
    for row in tl.range(start, end, loop_unroll_factor=2):
        current = tl.load(x_ptr + row * x_stride_row + channels).to(tl.float32)
        delta_row = delta_ptr + row * delta_stride_row + groups
        delta0 = tl.load(delta_row).to(tl.float32)
        acc = (base0 + delta0[:, None]) * current
        if row > start:
            # Both coefficients belong to the current row.
            delta1 = tl.load(delta_row + delta_stride_tap).to(tl.float32)
            acc += (base1 + delta1[:, None]) * previous
        tl.store(output_ptr + row * (TILES_PER_ROW * CHANNEL_TILE) + channels, acc)
        previous = current


def ascend_dflash2_grouped_conv_impl(
    x: torch.Tensor, delta: torch.Tensor, base: torch.Tensor, block_size: int, group_size: int
) -> torch.Tensor:
    rows, hidden = x.shape
    taps, channels = base.shape
    if block_size <= 0 or group_size <= 0 or hidden % group_size or taps == 0:
        raise ValueError("Invalid DFlash2 block size, group size or tap count.")
    if channels != hidden or delta.shape != (rows, taps, hidden // group_size):
        raise ValueError("Inconsistent DFlash2 grouped convolution shapes.")
    if x.device != delta.device or x.device != base.device:
        raise ValueError("DFlash2 grouped convolution inputs must be on the same device.")
    if x.numel() == 0:
        return x.new_empty(x.shape)

    # Both kernels assume unit inner strides. Keep packed projection[:, side] views.
    if x.stride(-1) != 1:
        x = x.contiguous()
    if delta.stride(-1) != 1:
        delta = delta.contiguous()
    if base.stride(-1) != 1:
        base = base.contiguous()
    if (
        taps != 2
        or hidden % _CHANNEL_TILE
        or _CHANNEL_TILE % group_size
        or x.dtype not in (torch.bfloat16, torch.float16)
        or delta.dtype != x.dtype
        or base.dtype != x.dtype
    ):
        return upstream_grouped_conv(x, delta, base, block_size, group_size)

    output = x.new_empty(x.shape)
    tiles = hidden // _CHANNEL_TILE
    _ascend_dflash2_grouped_conv_kernel[(triton.cdiv(rows, block_size) * tiles,)](
        x,
        delta,
        base,
        output,
        rows,
        block_size,
        x.stride(0),
        delta.stride(0),
        delta.stride(1),
        base.stride(0),
        TILES_PER_ROW=tiles,
        CHANNEL_TILE=_CHANNEL_TILE,
        GROUP_SIZE=group_size,
    )
    return output


def ascend_dflash2_grouped_conv_fake(
    x: torch.Tensor, delta: torch.Tensor, base: torch.Tensor, block_size: int, group_size: int
) -> torch.Tensor:
    return x.new_empty(x.shape)


direct_register_custom_op(
    op_name="ascend_dflash2_grouped_conv",
    op_func=ascend_dflash2_grouped_conv_impl,
    fake_impl=ascend_dflash2_grouped_conv_fake,
    dispatch_key="PrivateUse1",
    tags=(torch.Tag.needs_fixed_stride_order,),
)


def ascend_dflash2_grouped_conv(
    x: torch.Tensor, delta: torch.Tensor, base: torch.Tensor, block_size: int, group_size: int
) -> torch.Tensor:
    """Apply the causal grouped convolution to one side of a Qwen DFlash2 layer."""
    return torch.ops.vllm.ascend_dflash2_grouped_conv(x, delta, base, block_size, group_size)
