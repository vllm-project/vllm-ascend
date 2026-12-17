# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project
"""HY4 DFly gated residual."""

import torch
from vllm.triton_utils import tl, triton

# Established elementwise residual tile.
RESIDUAL_BLOCK = 1024


@triton.jit
def _gated_residual_kernel(
    anchor_ptr,
    branch_ptr,
    gate_ptr,
    output_ptr,
    NUM_ELEMENTS: tl.constexpr,
    HIDDEN_SIZE: tl.constexpr,
    ANCHOR_ROW_STRIDE: tl.constexpr,
    ANCHOR_COL_STRIDE: tl.constexpr,
    BRANCH_ROW_STRIDE: tl.constexpr,
    BRANCH_COL_STRIDE: tl.constexpr,
    GATE_STRIDE: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
):
    index = tl.program_id(0) * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    live = index < NUM_ELEMENTS
    row = index // HIDDEN_SIZE
    col = index % HIDDEN_SIZE
    x = tl.load(anchor_ptr + row * ANCHOR_ROW_STRIDE + col * ANCHOR_COL_STRIDE, live, 0).to(tl.float32)
    y = tl.load(branch_ptr + row * BRANCH_ROW_STRIDE + col * BRANCH_COL_STRIDE, live, 0).to(tl.float32)
    gain = tl.load(gate_ptr + col * GATE_STRIDE, live, 0).to(tl.float32)
    update = (gain * y).to(branch_ptr.dtype.element_ty).to(tl.float32)
    tl.store(output_ptr + index, x + update, live)


def gated_residual(anchor: torch.Tensor, branch: torch.Tensor, gate: torch.Tensor) -> torch.Tensor:
    """Return anchor + gate * branch for strided [T, H] and gate [H].

    Round the product to branch.dtype before adding it to anchor. The result
    uses anchor.dtype and fresh storage; all three inputs remain read-only.
    """
    if anchor.shape != branch.shape:
        raise ValueError("DFly fusion inputs must have matching shapes")
    output = torch.empty(anchor.shape, device=anchor.device, dtype=anchor.dtype)
    _gated_residual_kernel[(triton.cdiv(anchor.numel(), RESIDUAL_BLOCK),)](
        anchor,
        branch,
        gate,
        output,
        anchor.numel(),
        anchor.shape[-1],
        anchor.stride(0),
        anchor.stride(1),
        branch.stride(0),
        branch.stride(1),
        gate.stride(0),
        RESIDUAL_BLOCK,
        enable_fp_fusion=False,
    )
    return output
