# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import torch
from vllm.triton_utils import HAS_TRITON, tl, triton

from vllm_ascend.ops.triton.triton_utils import get_vectorcore_num

# Leave headroom above the crossover measured for contiguous source tables.
_MIN_FUSED_TOKENS = 1024


@triton.jit
def _pcp_rope_gather_kernel(
    positions_ptr,
    full_cos_ptr,
    full_sin_ptr,
    out_cos_ptr,
    out_sin_ptr,
    num_tokens,
    num_positions,
    POS_STRIDE: tl.constexpr,
    COS_ROW_STRIDE: tl.constexpr,
    SIN_ROW_STRIDE: tl.constexpr,
    WIDTH: tl.constexpr,
    BLOCK_D: tl.constexpr,
):
    cols = tl.arange(0, BLOCK_D)
    col_mask = cols < WIDTH

    for token in tl.range(tl.program_id(0), num_tokens, tl.num_programs(0)):
        pos = tl.load(positions_ptr + token * POS_STRIDE).to(tl.int64)
        valid = (pos >= 0) & (pos < num_positions)
        tl.device_assert(valid, "PCP RoPE position out of range")

        cos = tl.load(
            full_cos_ptr + pos * COS_ROW_STRIDE + cols,
            mask=valid & col_mask,
            other=0,
        )
        sin = tl.load(
            full_sin_ptr + pos * SIN_ROW_STRIDE + cols,
            mask=valid & col_mask,
            other=0,
        )
        out_offset = token.to(tl.int64) * WIDTH + cols
        tl.store(out_cos_ptr + out_offset, cos, mask=col_mask)
        tl.store(out_sin_ptr + out_offset, sin, mask=col_mask)


def gather_pcp_rope(
    positions: torch.Tensor,
    full_cos: torch.Tensor,
    full_sin: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
) -> None:
    """Gather valid PCP positions into the builder's preallocated output views.

    Each position, including positions for graph padding, must index a source
    row. Source tables and destination views must not overlap.
    """
    num_tokens = positions.numel()
    if num_tokens == 0:
        return

    width = full_cos.shape[-1]
    supported = (
        num_tokens >= _MIN_FUSED_TOKENS
        and HAS_TRITON
        and positions.device.type == "npu"
        and positions.ndim == 1
        and positions.dtype == torch.int64
        and full_cos.ndim == 4
        and full_cos.shape[1:3] == (1, 1)
        and full_cos.shape == full_sin.shape
        and full_cos.shape[0] > 0
        and full_cos.stride(-1) == full_sin.stride(-1) == 1
        and full_cos.dtype == full_sin.dtype == cos.dtype == sin.dtype
        and full_cos.dtype in (torch.bfloat16, torch.float16, torch.float32)
        and cos.shape == sin.shape == (num_tokens, 1, 1, width)
        and cos.is_contiguous()
        and sin.is_contiguous()
        and positions.device == full_cos.device == full_sin.device
        and cos.device == sin.device == positions.device
        and width > 0
    )
    if not supported:
        indices = positions.reshape(-1, 1, 1, 1).expand(num_tokens, 1, 1, width)
        torch.gather(full_cos, 0, indices, out=cos)
        torch.gather(full_sin, 0, indices, out=sin)
        return

    grid = (min(num_tokens, get_vectorcore_num()),)
    _pcp_rope_gather_kernel[grid](
        positions,
        full_cos,
        full_sin,
        cos,
        sin,
        num_tokens,
        full_cos.shape[0],
        positions.stride(0),
        full_cos.stride(0),
        full_sin.stride(0),
        width,
        triton.next_power_of_2(width),
    )
