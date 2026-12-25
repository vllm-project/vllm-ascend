# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""Write a shared update to the three Mistral 5 residual streams."""

import torch
from vllm.triton_utils import tl, triton


@triton.jit
def _wide_residual_write(streams, update, retention, write, output, WIDTH: tl.constexpr, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    cols = tl.arange(0, BLOCK)
    mask = cols < WIDTH
    delta = tl.load(update + row * WIDTH + cols, mask=mask, other=0.0).to(tl.float32)
    for i in tl.static_range(3):
        offsets = (row * 3 + i) * WIDTH + cols
        x = tl.load(streams + offsets, mask=mask, other=0.0).to(tl.float32)
        keep = tl.load(retention + i).to(tl.float32)
        factor = tl.load(write + i).to(tl.float32)
        # The upstream BF16 multiply rounds before addcmul.
        retained = (x * keep).to(tl.bfloat16).to(tl.float32)
        tl.store(output + offsets, retained + delta * factor, mask=mask)


def wide_residual_write(
    streams: torch.Tensor, update: torch.Tensor, retention: torch.Tensor, write: torch.Tensor
) -> torch.Tensor:
    """Return new BF16 streams without modifying the inputs."""
    rows, width = update.shape
    output = torch.empty_like(streams)
    _wide_residual_write[(rows,)](streams, update, retention, write, output, width, triton.next_power_of_2(width))
    return output
