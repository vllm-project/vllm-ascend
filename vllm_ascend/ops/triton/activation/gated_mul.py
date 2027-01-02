# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project

import torch
from vllm.triton_utils import tl, triton


@triton.jit
def _gated_mul_kernel(
    input_ptr,
    output_ptr,
    width,
    threshold,
    FATRELU: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(0)
    tiles = tl.cdiv(width, BLOCK_SIZE)
    row = pid // tiles
    cols = (pid % tiles) * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    valid = cols < width
    offsets = row * (2 * width) + cols
    left = tl.load(input_ptr + offsets, mask=valid, other=0.0).to(tl.float32)
    right = tl.load(input_ptr + offsets + width, mask=valid, other=0.0).to(tl.float32)
    if FATRELU:
        left = tl.where(left <= threshold, 0.0, left)
    else:
        # Match the intermediate rounding of F.silu before the multiply.
        right = (right * tl.sigmoid(right)).to(input_ptr.dtype.element_ty).to(tl.float32)
    tl.store(output_ptr + row * width + cols, left * right, mask=valid)


def gated_mul(x: torch.Tensor, threshold: float | None = None) -> torch.Tensor:
    """Apply left FATReLU when a threshold is supplied, otherwise right SiLU."""
    if x.ndim == 0 or x.shape[-1] % 32 or not x.is_contiguous():
        raise ValueError("Expected contiguous input with two 32-byte aligned halves")
    if x.device.type != "npu" or x.dtype not in (torch.float16, torch.bfloat16) or x.numel() >= 2**31:
        raise ValueError("Expected an FP16 or BF16 NPU tensor with fewer than 2**31 elements")
    width = x.shape[-1] // 2
    out = x.new_empty((*x.shape[:-1], width))
    if x.numel() == 0:
        return out

    # NPU threshold compares in the input dtype, including at e.g. BF16 0.1.
    # This CPU scalar conversion runs only while recording the graph.
    limit = 0.0 if threshold is None else torch.tensor(threshold, dtype=x.dtype, device="cpu").item()
    rows = x.numel() // (2 * width)
    block_size = 1024
    grid = (rows * triton.cdiv(width, block_size),)
    _gated_mul_kernel[grid](
        x,
        out,
        width,
        limit,
        FATRELU=threshold is not None,
        BLOCK_SIZE=block_size,
    )
    return out
