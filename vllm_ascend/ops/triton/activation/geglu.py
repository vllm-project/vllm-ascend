# SPDX-License-Identifier: Apache-2.0
import torch
from vllm.triton_utils import tl, triton

from vllm_ascend.ops.triton.triton_utils import get_vectorcore_num, init_device_properties_triton


@triton.jit(do_not_specialize=["num_tiles"])
def _geglu_kernel(x, out, num_tiles, width: tl.constexpr, BLOCK: tl.constexpr):
    for tile in range(tl.program_id(0), num_tiles, tl.num_programs(0)):
        row = tile // (width // BLOCK)
        offsets = tile * BLOCK + tl.arange(0, BLOCK)
        src = row * width + offsets
        gate = tl.load(x + src).to(tl.float32)
        up = tl.load(x + src + width).to(tl.float32)
        # tanh GELU expressed as x * sigmoid(2 * sqrt(2/pi) * (x + 0.044715 * x**3)).
        gelu = gate / (1.0 + tl.exp((-1.5957691216057308 * gate) * (1.0 + 0.044715 * gate * gate)))
        # Match the BF16 tensor materialized by F.gelu before the multiply.
        rounded = gelu.to(tl.bfloat16).to(tl.float32)
        tl.store(out + offsets, rounded * up)


def geglu_block_size(input_width: int) -> int | None:
    """Use complete tiles for both full and tensor-parallel projections."""
    if input_width % (2 * 3072) == 0:
        return 3072
    if input_width % (2 * 2688) == 0:
        return 2688
    return None


def geglu(x: torch.Tensor, block: int) -> torch.Tensor:
    """Fused tanh GeGLU for contiguous BF16 matrices with complete tiles."""
    width = x.shape[1] // 2
    out = x.new_empty((x.shape[0], width))
    init_device_properties_triton()
    _geglu_kernel[(get_vectorcore_num(),)](x, out, out.numel() // block, width, block)
    return out
