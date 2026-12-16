# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import torch
from vllm.model_executor.models.qwen3_dflash2 import dflash2_grouped_conv
from vllm.triton_utils import tl, triton


@triton.jit
def _two_tap_conv(
    x,
    delta,
    base,
    out,
    H: tl.constexpr,
    ROW_STRIDE: tl.constexpr,
    WIDTH: tl.constexpr,
    GROUP_SIZE: tl.constexpr,
    TILE: tl.constexpr,
):
    pid = tl.program_id(0)
    row = pid // (H // TILE)
    start = pid % (H // TILE) * TILE
    channels = start + tl.arange(0, TILE)
    groups = start // GROUP_SIZE + tl.arange(0, TILE // GROUP_SIZE)
    # The projection packs both sides in each row. Read each coefficient
    # once and broadcast it across the channels in its group.
    coeff = delta + row * ROW_STRIDE + groups
    acc = tl.full((TILE // GROUP_SIZE, GROUP_SIZE), 0.0, tl.float32)
    for tap in tl.static_range(2):
        if row % WIDTH >= tap:
            values = tl.load(x + (row - tap) * H + channels).to(tl.float32)
            weights = tl.load(base + tap * H + channels).to(tl.float32)
            bias = tl.load(coeff + tap * (H // GROUP_SIZE)).to(tl.float32)
            scale = tl.reshape(weights, (TILE // GROUP_SIZE, GROUP_SIZE)) + bias[:, None]
            acc += scale * tl.reshape(values, (TILE // GROUP_SIZE, GROUP_SIZE))
    tl.store(out + row * H + channels, tl.reshape(acc, (TILE,)))


def dflash_two_tap_conv(
    x: torch.Tensor, delta: torch.Tensor, base: torch.Tensor, width: int, group_size: int
) -> torch.Tensor:
    """Broadcast each projected coefficient over its channel group within one request."""
    tile = 1024
    # DFlashGroupedConv.prepare packs both sides. The row stride can include
    # the other side, but groups and taps must be contiguous within a row.
    if (
        x.shape[1] % tile
        or tile % group_size
        or not x.is_contiguous()
        or not base.is_contiguous()
        or delta.stride()[1:] != (x.shape[1] // group_size, 1)
    ):
        return dflash2_grouped_conv(x.contiguous(), delta.contiguous(), base.contiguous(), width, group_size)
    out = torch.empty_like(x)
    if x.numel():
        _two_tap_conv[(x.numel() // tile,)](x, delta, base, out, x.shape[1], delta.stride(0), width, group_size, tile)
    return out
