# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""Full-vocabulary token selection for the XPress draft head."""

import torch
from vllm.triton_utils import tl, triton

DEFAULT_VOCAB_TILE_SIZE = 4096
_FP32_MAGNITUDE_MASK = tl.constexpr(0x7FFFFFFF)
_FP32_POSITIVE_INFINITY_BITS = tl.constexpr(0x7F800000)


@triton.jit
def _first_argmax(scores, lane, WIDTH: tl.constexpr):
    maximum = tl.max(scores, axis=0)
    is_nan = (scores.to(tl.int32, bitcast=True) & _FP32_MAGNITUDE_MASK) > _FP32_POSITIVE_INFINITY_BITS
    # NaNs occupy [0, WIDTH), numeric winners [WIDTH, 2*WIDTH).
    # Within either range the minimum is the first matching lane. These
    # integer priorities are exactly representable in FP32 for Triton tiles.
    lane_fp32 = lane.to(tl.float32)
    priority = tl.where(is_nan, lane_fp32, tl.where(scores == maximum, WIDTH + lane_fp32, 2.0 * WIDTH))
    first = tl.min(priority, axis=0).to(tl.int32)
    return first & (WIDTH - 1)


@triton.jit
def _argmax_partial_kernel(
    base_ptr, bias_ptr, val_ptr, idx_ptr, vocab, base_stride, bias_stride, val_stride, idx_stride, BLOCK_V: tl.constexpr
):
    chunk = tl.program_id(0)
    row = tl.program_id(1).to(tl.int64)
    lane = tl.arange(0, BLOCK_V)
    offset = chunk * BLOCK_V + lane
    valid = offset < vocab
    # With a nonempty valid prefix, padded -inf lanes always lose first-index ties.
    base = tl.load(base_ptr + row * base_stride + offset, mask=valid, other=-float("inf")).to(tl.float32)
    bias = tl.load(bias_ptr + row * bias_stride + offset, mask=valid, other=0).to(tl.float32)
    rounded = (base + bias).to(base_ptr.dtype.element_ty).to(tl.float32)
    pos = _first_argmax(rounded, lane, BLOCK_V)
    # Gather the selected lane so scratch also preserves the sign of a winning zero.
    value = tl.gather(rounded, pos[None], axis=0)
    tl.store((val_ptr + row * val_stride + chunk)[None], value)
    tl.store(idx_ptr + row * idx_stride + chunk, chunk * BLOCK_V + pos)


@triton.jit
def _argmax_to_block_kernel(val_ptr, idx_ptr, blk_ptr, chunks, steps, val_stride, idx_stride, TILE: tl.constexpr):
    row = tl.program_id(0).to(tl.int64)
    lane = tl.arange(0, TILE)
    values = tl.load(val_ptr + row * val_stride + lane, mask=lane < chunks, other=-float("inf"))
    chunk = _first_argmax(values, lane, TILE)
    token = tl.load(idx_ptr + row * idx_stride + chunk)
    tl.store(blk_ptr + row + row // steps + 1, token)


def fused_add_argmax_to_blk(
    base: torch.Tensor,
    bias: torch.Tensor,
    out_val: torch.Tensor,
    out_idx: torch.Tensor,
    blk: torch.Tensor,
    block_v: int = DEFAULT_VOCAB_TILE_SIZE,
) -> None:
    """Reduce contiguous vocab axes [N*(B-1),V] into blk[:,1:], retaining its anchor column.

    Round to base.dtype before selecting the first maximum. The two upstream scratch tensors
    store one FP32 value and one absolute token ID per row and vocabulary chunk.
    """
    rows, vocab = base.shape
    n, block = blk.shape
    if bias.shape != base.shape or block < 2 or rows != n * (block - 1):
        raise ValueError("Incompatible XPress score or block shape")
    if vocab < 1 or block_v < 1 or block_v & (block_v - 1):
        raise ValueError("XPress requires a nonempty vocabulary and a power-of-two tile size")
    chunks = triton.cdiv(vocab, block_v)
    for scratch in (out_val, out_idx):
        if scratch.ndim != 2 or scratch.shape[0] < rows or scratch.shape[1] < chunks:
            raise ValueError("XPress argmax scratch must hold one entry per row and vocabulary chunk")
    if rows == 0:
        return
    _argmax_partial_kernel[(chunks, rows)](
        base,
        bias,
        out_val,
        out_idx,
        vocab,
        base.stride(0),
        bias.stride(0),
        out_val.stride(0),
        out_idx.stride(0),
        block_v,
    )
    _argmax_to_block_kernel[(rows,)](
        out_val,
        out_idx,
        blk,
        chunks,
        blk.shape[1] - 1,
        out_val.stride(0),
        out_idx.stride(0),
        triton.next_power_of_2(chunks),
    )
