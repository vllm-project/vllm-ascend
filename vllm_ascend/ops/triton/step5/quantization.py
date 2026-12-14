# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Step5 per-row INT8 quantization with the DSV4 DynamicQuant scale rule.

Quantization multiplies by an FP32 127 / absmax factor, matching Ascend
DynamicQuant's arithmetic order. The dequantization scale absmax * (1/127)
is stored as FP16 only afterwards. All-zero rows produce zero integers and
a zero scale. Dividing by a separately rounded absmax / 127 can change
integer results at half-way boundaries, even if both intermediates are FP32.
"""

import torch
from vllm.triton_utils import tl, triton

PROXY_DIM = 256
SCALE_ROWS_PER_BLOCK = 16  # Sixteen FP16 scales own one complete 32-byte block.


@triton.jit
def dynamic_quantize_int8(value, AXIS: tl.constexpr):
    """Return INT8 values and the unrounded FP32 dequantization scale."""
    value = value.to(tl.float32)
    absolute_maximum = tl.max(tl.abs(value), axis=AXIS)
    factor = tl.div_rn(127.0, tl.where(absolute_maximum > 0, absolute_maximum, 1.0))
    normalized = value * tl.expand_dims(factor, AXIS)
    quantized = tl.extra.cann.libdevice.nearbyint(normalized)
    quantized = tl.minimum(tl.maximum(quantized, -127.0), 127.0).to(tl.int8)
    scale = absolute_maximum * (1.0 / 127.0)
    return quantized, scale


@triton.jit(do_not_specialize=["num_rows"])
def _quantize_step5_indexer_query_kernel(
    query_ptr,
    quantized_ptr,
    scale_ptr,
    num_rows,
    HEAD_DIM: tl.constexpr,
    BLOCK_ROWS: tl.constexpr,
):
    rows = tl.program_id(0) * BLOCK_ROWS + tl.arange(0, BLOCK_ROWS)
    dims = tl.arange(0, HEAD_DIM)
    offsets = rows[:, None] * HEAD_DIM + dims[None, :]
    values = tl.load(query_ptr + offsets, rows[:, None] < num_rows, other=0)
    quantized, scale = dynamic_quantize_int8(values, AXIS=1)
    tl.store(quantized_ptr + offsets, quantized, rows[:, None] < num_rows)
    # The allocation is padded to BLOCK_ROWS. The final program also owns a
    # complete scale block: no masked partial-block store or cross-core race.
    tl.store(scale_ptr + rows, scale.to(tl.float16))


def quantize_step5_indexer_query(query: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Quantize [tokens, heads, 256] into INT8 plus FP16 [tokens, heads].

    Accept BF16/FP16 finite inputs, matching Ascend DynamicQuant's input ABI.
    Strided inputs are made contiguous;
    the returned scale tensor owns padded storage but exposes only valid rows.
    Integer rounding uses an FP32 reciprocal factor before converting the
    returned scale to FP16, matching DSV4's split DynamicQuant path rather
    than the V4.1 query quantizer's rounded-scale division.
    """
    if query.ndim != 3 or query.shape[-1] != PROXY_DIM:
        raise ValueError(f"Step5 query must have shape [tokens, heads, {PROXY_DIM}], got {tuple(query.shape)}")
    if query.dtype not in (torch.bfloat16, torch.float16):
        raise TypeError(f"Step5 query must be BF16 or FP16, got {query.dtype}")
    query = query.contiguous()
    quantized = torch.empty_like(query, dtype=torch.int8)
    num_rows = query.numel() // PROXY_DIM
    num_blocks = triton.cdiv(num_rows, SCALE_ROWS_PER_BLOCK)
    scales = torch.empty(num_blocks * SCALE_ROWS_PER_BLOCK, device=query.device, dtype=torch.float16)
    if num_rows:
        _quantize_step5_indexer_query_kernel[(num_blocks,)](
            query,
            quantized,
            scales,
            num_rows,
            HEAD_DIM=PROXY_DIM,
            BLOCK_ROWS=SCALE_ROWS_PER_BLOCK,
            num_warps=4,
            enable_fp_fusion=False,
        )
    return quantized, scales[:num_rows].view(query.shape[:-1])
