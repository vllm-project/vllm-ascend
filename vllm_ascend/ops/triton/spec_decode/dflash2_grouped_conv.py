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
        "x_stride_row",
        "delta_stride_row",
        "delta_stride_tap",
        "base_stride_tap",
        "output_stride_row",
    ]
)
def _ascend_dflash2_grouped_conv_kernel(
    x_ptr,
    delta_ptr,
    base_ptr,
    output_ptr,
    num_rows,
    x_stride_row,
    delta_stride_row,
    delta_stride_tap,
    base_stride_tap,
    output_stride_row,
    TILES_PER_ROW: tl.constexpr,
    CHANNEL_TILE: tl.constexpr,
    GROUP_SIZE: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
    HAS_TAIL: tl.constexpr,
):
    # Combine the request-local reuse from #26961 with #26978's channel tiles.
    pid = tl.program_id(0)
    first_row = (pid // TILES_PER_ROW) * BLOCK_SIZE
    tile = pid % TILES_PER_ROW
    channels = tile * CHANNEL_TILE + tl.arange(0, CHANNEL_TILE)
    groups = tile * (CHANNEL_TILE // GROUP_SIZE) + tl.arange(0, CHANNEL_TILE // GROUP_SIZE)
    shape: tl.constexpr = (CHANNEL_TILE // GROUP_SIZE, GROUP_SIZE)
    base0 = tl.reshape(tl.load(base_ptr + channels).to(tl.float32), shape)
    base1 = tl.reshape(tl.load(base_ptr + base_stride_tap + channels).to(tl.float32), shape)
    previous = tl.zeros(shape, dtype=tl.float32)
    for pos in tl.static_range(BLOCK_SIZE):
        row = first_row + pos
        valid = row < num_rows if HAS_TAIL else True
        if valid:
            current = tl.reshape(tl.load(x_ptr + row * x_stride_row + channels).to(tl.float32), shape)
            delta_row = delta_ptr + row * delta_stride_row + groups
            delta0 = tl.load(delta_row).to(tl.float32)
            acc = (base0 + delta0[:, None]) * current
            if pos == 0:
                # Match the sign of zero after the upstream masked tap adds +0.
                acc = tl.where(acc == 0.0, 0.0, acc)
            else:
                # Both coefficients come from the current row, even for the previous activation.
                delta1 = tl.load(delta_row + delta_stride_tap).to(tl.float32)
                acc += (base1 + delta1[:, None]) * previous
            tl.store(output_ptr + row * output_stride_row + channels, tl.reshape(acc, (CHANNEL_TILE,)))
            previous = current


def _can_use_ascend_kernel(
    x: torch.Tensor, delta: torch.Tensor, base: torch.Tensor, block_size: int, group_size: int
) -> bool:
    """Check the fast path after validating the layout and normalizing inner strides."""
    return (
        x.device.type == "npu"
        and x.dtype == delta.dtype == base.dtype
        and x.dtype in (torch.bfloat16, torch.float16)
        and base.shape[0] == 2
        and x.shape[1] % _CHANNEL_TILE == 0
        and _CHANNEL_TILE % group_size == 0
        and (block_size <= 16 or block_size == 32)
    )


def ascend_dflash2_grouped_conv_impl(
    x: torch.Tensor, delta: torch.Tensor, base: torch.Tensor, block_size: int, group_size: int
) -> torch.Tensor:
    if x.ndim != 2 or base.ndim != 2 or delta.ndim != 3:
        raise ValueError("Expected x[N,H], base[T,H] and delta[N,T,H/G].")
    rows, hidden = x.shape
    taps = base.shape[0]
    if block_size <= 0 or group_size <= 0 or hidden % group_size or taps == 0:
        raise ValueError("Expected positive block size, group size and tap count with group size dividing H.")
    if base.shape[1] != hidden or delta.shape != (rows, taps, hidden // group_size):
        raise ValueError("Inconsistent DFlash2 grouped convolution shapes.")
    if x.device != delta.device or x.device != base.device:
        raise ValueError("DFlash2 grouped convolution inputs must be on the same device.")
    if x.numel() == 0:
        return x.new_empty(x.shape)

    # Both kernels assume unit inner strides. Preserve the packed projection's
    # row/tap strides and storage offset for the usual projection[:, side].
    if x.stride(-1) != 1:
        x = x.contiguous()
    if delta.stride(-1) != 1:
        delta = delta.contiguous()
    if base.stride(-1) != 1:
        base = base.contiguous()
    if not _can_use_ascend_kernel(x, delta, base, block_size, group_size):
        return upstream_grouped_conv(x, delta, base, block_size, group_size)

    output = x.new_empty(x.shape)
    tiles = hidden // _CHANNEL_TILE
    _ascend_dflash2_grouped_conv_kernel[(triton.cdiv(rows, block_size) * tiles,)](
        x,
        delta,
        base,
        output,
        rows,
        x.stride(0),
        delta.stride(0),
        delta.stride(1),
        base.stride(0),
        output.stride(0),
        TILES_PER_ROW=tiles,
        CHANNEL_TILE=_CHANNEL_TILE,
        GROUP_SIZE=group_size,
        BLOCK_SIZE=block_size,
        HAS_TAIL=rows % block_size != 0,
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
