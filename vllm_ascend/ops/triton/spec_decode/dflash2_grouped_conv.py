# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Ascend project

import torch
from vllm.model_executor.models.qwen3_dflash2 import dflash2_grouped_conv as upstream_grouped_conv
from vllm.triton_utils import tl, triton
from vllm.utils.torch_utils import direct_register_custom_op

_CHANNEL_TILE = 1024


@triton.jit
def _ascend_dflash2_grouped_conv_kernel(
    x_ptr,
    delta_ptr,
    base_ptr,
    output_ptr,
    x_stride_row,
    delta_stride_row,
    delta_stride_tap,
    base_stride_tap,
    output_stride_row,
    TILES_PER_ROW: tl.constexpr,
    CHANNEL_TILE: tl.constexpr,
    GROUP_SIZE: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
):
    row = tl.program_id(0) // TILES_PER_ROW
    tile = tl.program_id(0) % TILES_PER_ROW
    channels = tile * CHANNEL_TILE + tl.arange(0, CHANNEL_TILE)
    # Adapt the two-tap broadcast from vllm-ascend #26297 to strided inputs.
    # Per-channel indexing of delta lowers to repeated scalar loads on Ascend.
    groups = tile * (CHANNEL_TILE // GROUP_SIZE) + tl.arange(0, CHANNEL_TILE // GROUP_SIZE)
    delta_row = delta_ptr + row * delta_stride_row
    acc = tl.full((CHANNEL_TILE // GROUP_SIZE, GROUP_SIZE), 0.0, tl.float32)
    for tap in tl.static_range(2):
        # Never read a previous request, even if its last row contains NaNs.
        if row % BLOCK_SIZE >= tap:
            x = tl.load(x_ptr + (row - tap) * x_stride_row + channels).to(tl.float32)
            base = tl.load(base_ptr + tap * base_stride_tap + channels).to(tl.float32)
            delta = tl.load(delta_row + tap * delta_stride_tap + groups).to(tl.float32)
            weight = tl.reshape(base, (CHANNEL_TILE // GROUP_SIZE, GROUP_SIZE)) + delta[:, None]
            acc += weight * tl.reshape(x, (CHANNEL_TILE // GROUP_SIZE, GROUP_SIZE))
    tl.store(output_ptr + row * output_stride_row + channels, tl.reshape(acc, (CHANNEL_TILE,)))


def _dflash2_grouped_conv_impl(
    x: torch.Tensor, delta: torch.Tensor, base: torch.Tensor, block_size: int, group_size: int
) -> torch.Tensor:
    rows, hidden = x.shape
    # Both kernels assume unit inner strides. Keep the strided side views
    # from the projection intact, copying only unusual inner slices.
    if x.stride(-1) != 1:
        x = x.contiguous()
    if delta.stride(-1) != 1:
        delta = delta.contiguous()
    if base.stride(-1) != 1:
        base = base.contiguous()

    if not (
        block_size in (4, 8, 16, 32)
        and group_size == 16
        and hidden % _CHANNEL_TILE == 0
        and base.shape == (2, hidden)
        and delta.shape == (rows, 2, hidden // group_size)
        and x.dtype == delta.dtype == base.dtype == torch.bfloat16
    ):
        return upstream_grouped_conv(x, delta, base, block_size, group_size)

    output = x.new_empty(x.shape)
    if output.numel() == 0:
        return output

    tiles = hidden // _CHANNEL_TILE
    _ascend_dflash2_grouped_conv_kernel[(rows * tiles,)](
        x,
        delta,
        base,
        output,
        x.stride(0),
        delta.stride(0),
        delta.stride(1),
        base.stride(0),
        output.stride(0),
        TILES_PER_ROW=tiles,
        CHANNEL_TILE=_CHANNEL_TILE,
        GROUP_SIZE=group_size,
        BLOCK_SIZE=block_size,
    )
    return output


def _dflash2_grouped_conv_fake(
    x: torch.Tensor, delta: torch.Tensor, base: torch.Tensor, block_size: int, group_size: int
) -> torch.Tensor:
    return x.new_empty(x.shape)


direct_register_custom_op(
    op_name="ascend_dflash2_grouped_conv",
    op_func=_dflash2_grouped_conv_impl,
    fake_impl=_dflash2_grouped_conv_fake,
    dispatch_key="PrivateUse1",
    tags=(torch.Tag.needs_fixed_stride_order,),
)


def dflash2_grouped_conv(
    x: torch.Tensor, delta: torch.Tensor, base: torch.Tensor, block_size: int, group_size: int
) -> torch.Tensor:
    """Apply the causal grouped convolution to one side of a Qwen DFlash2 layer."""
    return torch.ops.vllm.ascend_dflash2_grouped_conv(x, delta, base, block_size, group_size)
