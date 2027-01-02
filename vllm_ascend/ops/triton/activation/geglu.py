# SPDX-License-Identifier: Apache-2.0
from collections.abc import Callable

import torch
from vllm.triton_utils import tl, triton

from vllm_ascend.ops.triton.triton_utils import get_vectorcore_num, init_device_properties_triton


@triton.jit(do_not_specialize=["num_tiles"])
def _geglu_kernel(input_ptr, output_ptr, num_tiles, WIDTH: tl.constexpr, BLOCK_SIZE: tl.constexpr):
    for tile in range(tl.program_id(0), num_tiles, tl.num_programs(0)):
        row = tile // (WIDTH // BLOCK_SIZE)
        offsets = tile * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
        src = row * WIDTH + offsets
        gate = tl.load(input_ptr + src).to(tl.float32)
        up = tl.load(input_ptr + src + WIDTH).to(tl.float32)
        # tanh GELU expressed as x * sigmoid(2 * sqrt(2/pi) * (x + 0.044715 * x**3)).
        gelu = gate / (1.0 + tl.exp((-1.5957691216057308 * gate) * (1.0 + 0.044715 * gate * gate)))
        # Match the BF16 tensor materialized by F.gelu before the multiply.
        rounded = gelu.to(tl.bfloat16).to(tl.float32)
        tl.store(output_ptr + offsets, rounded * up)


def _geglu_block_size(input_width: int) -> int | None:
    """Use complete tiles for both full and tensor-parallel projections."""
    if input_width % (2 * 3072) == 0:
        return 3072
    if input_width % (2 * 2688) == 0:
        return 2688
    return None


def geglu(x: torch.Tensor, fallback: Callable[[torch.Tensor], torch.Tensor]) -> torch.Tensor:
    """Fuse eligible BF16 tanh GeGLU inputs, otherwise call the native path."""
    if (
        x.dtype != torch.bfloat16
        or x.device.type != "npu"
        or x.ndim != 2
        # Short eager batches cost more to dispatch than they save.
        or x.shape[0] < 512
        or not x.is_contiguous()
        or not 0 < x.numel() < 2**31
        or x.requires_grad
    ):
        return fallback(x)
    block = _geglu_block_size(x.shape[-1])
    if block is None:
        return fallback(x)

    width = x.shape[1] // 2
    out = x.new_empty((x.shape[0], width))
    init_device_properties_triton()
    _geglu_kernel[(get_vectorcore_num(),)](x, out, out.numel() // block, width, block)
    return out
