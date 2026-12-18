# SPDX-License-Identifier: Apache-2.0
"""Dynamic per-token/head INT8 C8 query quantization for Qwen4Exp GBSA."""

import torch
from vllm.triton_utils import tl, triton

from vllm_ascend.models.qwen4_exp.c8_formats import (
    INT8_C8_QUANT_MAX,
    INT8_C8_SCALE_MIN,
)
from vllm_ascend.ops.triton.triton_utils import get_vectorcore_num

_QUERY_BLOCK_ROWS = 16


@triton.jit(do_not_specialize=("num_rows", "num_blocks"))
def _quantize_c8_query(
    query,
    codes,
    scales,
    num_rows,
    num_blocks,
    DIM: tl.constexpr,
    BLOCK_ROWS: tl.constexpr,
    QUANT_MAX: tl.constexpr,
    SCALE_MIN: tl.constexpr,
):
    pid = tl.program_id(0)
    num_progs = tl.num_programs(0)
    base_blocks = num_blocks // num_progs
    extra_blocks = num_blocks % num_progs
    start_block = pid * base_blocks + tl.where(pid < extra_blocks, pid, extra_blocks)
    count = base_blocks + tl.where(pid < extra_blocks, 1, 0)
    channels = tl.arange(0, DIM)
    for block in range(start_block, start_block + count):
        rows = block * BLOCK_ROWS + tl.arange(0, BLOCK_ROWS)
        valid = rows < num_rows
        offsets = rows[:, None] * DIM + channels[None, :]
        values = tl.load(query + offsets, valid[:, None], other=0).to(tl.float32)
        # Match the PyTorch FP32 scale and division so halfway values reach
        # nearbyint with the same round-to-nearest-even semantics.
        scale = tl.maximum(tl.div_rn(tl.max(tl.abs(values), axis=1), QUANT_MAX), SCALE_MIN)
        rounded = tl.extra.cann.libdevice.nearbyint(tl.div_rn(values, scale[:, None]))
        codes_i8 = tl.minimum(tl.maximum(rounded, -QUANT_MAX), QUANT_MAX).to(tl.int8)
        tl.store(codes + offsets, codes_i8, valid[:, None])
        tl.store(scales + rows, scale, valid)


def quantize_qsa_query(query: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Fuse INT8 C8 query quantization with the reference FP32 division and rounding."""
    tokens, heads, dim = query.shape
    codes = torch.empty(query.shape, dtype=torch.int8, device=query.device)
    scales = torch.empty((tokens, heads), dtype=torch.float32, device=query.device)
    rows = tokens * heads
    if rows == 0:
        return codes, scales
    blocks = triton.cdiv(rows, _QUERY_BLOCK_ROWS)
    cores = min(blocks, get_vectorcore_num())
    _quantize_c8_query[(cores,)](
        query.contiguous(),
        codes,
        scales,
        rows,
        blocks,
        DIM=dim,
        BLOCK_ROWS=_QUERY_BLOCK_ROWS,
        QUANT_MAX=float(INT8_C8_QUANT_MAX),
        SCALE_MIN=INT8_C8_SCALE_MIN,
    )
    return codes, scales
