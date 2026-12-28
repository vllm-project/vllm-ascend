# SPDX-License-Identifier: Apache-2.0
import torch
from vllm.triton_utils import tl, triton


@triton.jit(do_not_specialize=["numel"])
def _clamped_relu2_kernel(input_ptr, output_ptr, numel, ROUTED: tl.constexpr, BLOCK_SIZE: tl.constexpr):
    for block in range(tl.program_id(0), tl.cdiv(numel, BLOCK_SIZE), tl.num_programs(0)):
        offsets = block * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
        mask = offsets < numel
        x = tl.load(input_ptr + offsets, mask, other=0.0).to(tl.float32)
        clamped = 16.0 * tl.extra.cann.libdevice.tanh(x * 0.0625, high_precision=True)
        # Routed experts round before ReLU. Dense and shared FFNs round only at the output.
        if ROUTED:
            clamped = clamped.to(tl.bfloat16).to(tl.float32)
        positive = tl.maximum(clamped, 0.0)
        tl.store(output_ptr + offsets, positive * positive, mask)


def fused_clamped_relu2(x: torch.Tensor, *, routed: bool) -> torch.Tensor:
    """Compute squared ReLU after a scale-16 tanh clamp on contiguous BF16 input."""
    output = torch.empty_like(x)
    block_size = 8192
    grid = (min(triton.cdiv(x.numel(), block_size), 64),)
    _clamped_relu2_kernel[grid](x, output, x.numel(), routed, block_size)
    return output
