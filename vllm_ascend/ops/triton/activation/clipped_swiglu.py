# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""A5 non-interleaved Clipped SwiGLU with eager BF16 rounding boundaries."""

import torch
from vllm.triton_utils import tl, triton

from vllm_ascend.ops.triton.triton_utils import get_vectorcore_num, init_device_properties_triton


@triton.jit
def _round_bf16(value):
    return value.to(tl.bfloat16, fp_downcast_rounding="rtne").to(tl.float32)


@triton.jit(do_not_specialize=["tiles"])
def _clipped_swiglu_kernel(X, Y, tiles, limit, alpha, beta, H: tl.constexpr, BLOCK_H: tl.constexpr):
    # Divide once per tile, never per element. Each program stays within a row.
    tiles_per_row: tl.constexpr = (H + BLOCK_H - 1) // BLOCK_H
    for tile in range(tl.program_id(0), tiles, tl.num_programs(0)):
        row = tile // tiles_per_row
        col = (tile - row * tiles_per_row) * BLOCK_H + tl.arange(0, BLOCK_H)
        mask = col < H
        row_offset = row.to(tl.int64) * H
        x_row = X + 2 * row_offset
        g = tl.load(x_row + col, mask, other=0.0).to(tl.float32)
        u = tl.load(x_row + H + col, mask, other=0.0).to(tl.float32)
        # Ordered comparisons preserve NaNs and the sign of unclipped zeros.
        g = _round_bf16(tl.where(g > limit, limit, g))
        u = _round_bf16(tl.where(u > limit, limit, tl.where(u < -limit, -limit, u)))
        scaled = _round_bf16(alpha * g)
        sigmoid = _round_bf16(tl.sigmoid(scaled))
        left = _round_bf16(g * sigmoid)
        right = _round_bf16(u + beta)
        y = (left * right).to(tl.bfloat16, fp_downcast_rounding="rtne")
        tl.store(Y + row_offset + col, y, mask)


def clipped_swiglu_triton(
    x: torch.Tensor, limit: float, alpha: float = 1.0, beta: float = 0.0
) -> torch.Tensor:
    """Return [..., H] for contiguous BF16 NPU gate/up pairs [..., 2H]."""
    if x.device.type != "npu" or x.dtype != torch.bfloat16 or x.ndim not in (2, 3) or not x.is_contiguous():
        raise ValueError("Expected a contiguous 2D or 3D BF16 NPU tensor")
    if not x.shape[-1] or x.shape[-1] % 2 or limit < 0:
        raise ValueError("Expected paired gate/up columns and a nonnegative limit")
    h = x.shape[-1] // 2
    out = x.new_empty((*x.shape[:-1], h))
    rows = x.numel() // (2 * h)
    if not rows:
        return out
    init_device_properties_triton()
    cores = get_vectorcore_num()
    # H=2304: nine exact tiles per DSpark row, wider tiles for larger batches.
    block_h = 256 if rows <= 8 else 512 if rows * 3 < cores else 1024
    tiles = rows * triton.cdiv(h, block_h)
    _clipped_swiglu_kernel[(min(tiles, cores),)](
        x, out, tiles, float(limit), float(alpha), float(beta), H=h, BLOCK_H=block_h
    )
    return out
