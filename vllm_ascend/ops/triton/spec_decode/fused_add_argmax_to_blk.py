# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""Full-vocabulary token selection for the XPress draft head."""

import torch
from vllm.triton_utils import tl, triton

from vllm_ascend.ops.triton.triton_utils import get_vectorcore_num, init_device_properties_triton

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
def _is_nan(value):
    return (value.to(tl.int32, bitcast=True) & _FP32_MAGNITUDE_MASK) > _FP32_POSITIVE_INFINITY_BITS


@triton.jit
def _scores(base, bias, offset, vocab, WIDTH: tl.constexpr):
    cols = offset + tl.arange(0, WIDTH)
    if offset + WIDTH <= vocab:
        a = tl.load(base + cols)
        b = tl.load(bias + cols)
    else:
        a = tl.load(base + cols, cols < vocab, -float("inf"))
        b = tl.load(bias + cols, cols < vocab, 0.0)
    return (a.to(tl.float32) + b.to(tl.float32)).to(base.dtype.element_ty)


@triton.jit
def _argmax_partial_kernel(
    base_ptr,
    bias_ptr,
    val_ptr,
    idx_ptr,
    blk_ptr,
    vocab,
    steps,
    group_size,
    base_stride,
    bias_stride,
    val_stride,
    idx_stride,
    WIDTH: tl.constexpr,
):
    group = tl.program_id(0)
    row = tl.program_id(1).to(tl.int64)
    base = base_ptr + row * base_stride
    bias = bias_ptr + row * bias_stride
    start = group * group_size
    peak = -float("inf")
    winner = start
    # Scan in vocabulary order. A tie or a later NaN cannot replace the first winner.
    for tile in range(tl.cdiv(tl.minimum(group_size, vocab - start), WIDTH)):
        offset = start + tile * WIDTH
        score = tl.max(_scores(base, bias, offset, vocab, WIDTH), 0).to(tl.float32)
        take = ~_is_nan(peak) & (_is_nan(score) | (score > peak))
        peak = tl.where(take, score, peak)
        winner = tl.where(take, offset, winner)

    # Only the winning tile needs an index. Normalize signed zeros for leftmost ties.
    scores = _scores(base, bias, winner, vocab, WIDTH)
    zero = tl.full((), 0.0, base_ptr.dtype.element_ty)
    _, pos = tl.max(tl.where(scores == zero, zero, scores), 0, return_indices=True, return_indices_tie_break_left=True)
    token = winner + pos
    if group_size >= vocab:
        tl.store(blk_ptr + row + row // steps + 1, token)
    else:
        value = tl.gather(scores.to(tl.float32), pos[None], axis=0)
        tl.store((val_ptr + row * val_stride + group)[None], value)
        tl.store(idx_ptr + row * idx_stride + group, token)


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

    Round to base.dtype before selecting the first maximum. Upstream scratch capacity
    is unchanged. Only the active group prefix is used for multi-program rows.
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
    init_device_properties_triton()
    cores = get_vectorcore_num()
    # Split short batches across cores. For enough rows, write directly to blk.
    target = 5 if rows * 5 <= cores else (2 if rows * 2 <= cores else 1)
    width = min(2 * block_v, 8192 if base.dtype == torch.bfloat16 else 4096)
    group_size = triton.cdiv(triton.cdiv(vocab, width), min(target, chunks)) * width
    groups = triton.cdiv(vocab, group_size)
    _argmax_partial_kernel[(groups, rows)](
        base,
        bias,
        out_val,
        out_idx,
        blk,
        vocab,
        block - 1,
        group_size,
        base.stride(0),
        bias.stride(0),
        out_val.stride(0),
        out_idx.stride(0),
        width,
        multibuffer=True,
    )
    if groups > 1:
        _argmax_to_block_kernel[(rows,)](
            out_val,
            out_idx,
            blk,
            groups,
            block - 1,
            out_val.stride(0),
            out_idx.stride(0),
            triton.next_power_of_2(groups),
        )
