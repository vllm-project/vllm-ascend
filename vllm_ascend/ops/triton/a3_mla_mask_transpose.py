# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import torch
from vllm.triton_utils import HAS_TRITON, tl, triton


@triton.jit
def _mask_transpose_kernel(
    input_ptr, mask_ptr, output_ptr, TOKENS: tl.constexpr, HEADS: tl.constexpr, DIM: tl.constexpr
):
    row = tl.program_id(0)
    token = row // HEADS
    head = row % HEADS
    col = tl.arange(0, DIM)
    invalid = tl.load(mask_ptr + token) != 0
    bits = tl.load(input_ptr + row * DIM + col)
    tl.store(output_ptr + (head * TOKENS + token) * DIM + col, tl.where(invalid, 0, bits).to(tl.int16))


def try_mask_transpose(output: torch.Tensor, mask: torch.Tensor) -> torch.Tensor | None:
    """Return a masked contiguous [H, T, D] tensor or defer to the A3 adapter."""
    # Limit dispatch to the measured small window (seven draft tokens and
    # their anchor). Other shapes can have different V-up layout costs.
    if (
        not HAS_TRITON
        or output.device.type != "npu"
        or output.shape != (8, 6, 512)
        or output.dtype != torch.bfloat16
        or not output.is_contiguous()
        or mask.device != output.device
        or mask.shape != (output.shape[0],)
        or mask.dtype != torch.bool
        or not mask.is_contiguous()
    ):
        return None

    tokens, heads, dim = output.shape
    result = output.new_empty((heads, tokens, dim))
    # Move BF16 bit patterns directly. Masked NaNs must become positive zero.
    _mask_transpose_kernel[(tokens * heads,)](
        output.view(torch.int16), mask, result.view(torch.int16), tokens, heads, dim
    )
    return result
