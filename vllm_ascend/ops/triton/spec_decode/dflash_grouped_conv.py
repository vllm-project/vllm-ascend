# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import torch
from vllm.triton_utils import tl, triton


@triton.jit
def _two_tap_conv(
    x, delta, base, out, H: tl.constexpr, ROW_STRIDE: tl.constexpr, WIDTH: tl.constexpr, TILE: tl.constexpr
):
    pid = tl.program_id(0)
    row = pid // (H // TILE)
    start = pid % (H // TILE) * TILE
    channels = start + tl.arange(0, TILE)
    groups = start // 16 + tl.arange(0, TILE // 16)
    # The projection packs both sides in each row. Read each coefficient
    # once and broadcast in registers instead of gathering it 16 times.
    coeff = delta + row * ROW_STRIDE + groups
    acc = tl.full((TILE // 16, 16), 0.0, tl.float32)
    for tap in tl.static_range(2):
        if row % WIDTH >= tap:
            values = tl.load(x + (row - tap) * H + channels).to(tl.float32)
            weights = tl.load(base + tap * H + channels).to(tl.float32)
            bias = tl.load(coeff + tap * (H // 16)).to(tl.float32)
            scale = tl.reshape(weights, (TILE // 16, 16)) + bias[:, None]
            acc += scale * tl.reshape(values, (TILE // 16, 16))
    tl.store(out + row * H + channels, tl.reshape(acc, (TILE,)))


def dflash_two_tap_conv(x: torch.Tensor, delta: torch.Tensor, base: torch.Tensor, width: int) -> torch.Tensor:
    """A3 BF16 grouped convolution for complete 1024-channel tiles and groups of 16."""
    out = torch.empty_like(x)
    _two_tap_conv[(x.numel() // 1024,)](x, delta, base, out, x.shape[1], delta.stride(0), width, 1024)
    return out
