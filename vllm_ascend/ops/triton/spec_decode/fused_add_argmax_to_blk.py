# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""Full-vocabulary token selection for XPress and MiniMax DSpark."""

import torch
from vllm.model_executor.warmup.jit_warmup_triton_helper import TritonWarmupTensor
from vllm.triton_utils import tl, triton

from vllm_ascend.ops.triton.spec_decode.xpress_latent_pass import XPressJitKernel
from vllm_ascend.ops.triton.triton_utils import get_vectorcore_num, init_device_properties_triton

DEFAULT_VOCAB_TILE_SIZE = 4096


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
def _tile_argmax(base, bias, offset, vocab, WIDTH: tl.constexpr):
    scores = _scores(base, bias, offset, vocab, WIDTH)
    scores = tl.where(scores == scores, scores, tl.full((), -float("inf"), base.dtype.element_ty))
    zero = tl.full((), 0.0, base.dtype.element_ty)
    _, pos = tl.max(tl.where(scores == zero, zero, scores), 0, return_indices=True, return_indices_tie_break_left=True)
    return scores, pos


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
    # Scan in vocabulary order. Keep the first tile on ties, including all -inf.
    for tile in range(tl.cdiv(tl.minimum(group_size, vocab - start), WIDTH)):
        offset = start + tile * WIDTH
        scores = _scores(base, bias, offset, vocab, WIDTH)
        score = tl.max(scores, 0).to(tl.float32)
        # Some backends propagate NaNs through max. Only rescan affected tiles.
        if score != score:
            safe = tl.where(scores == scores, scores, tl.full((), -float("inf"), base_ptr.dtype.element_ty))
            score = tl.max(safe, 0).to(tl.float32)
        take = score > peak
        peak = tl.where(take, score, peak)
        winner = tl.where(take, offset, winner)

    # Only the winning tile needs an index. Normalize signed zeros for leftmost ties.
    scores, pos = _tile_argmax(base, bias, winner, vocab, WIDTH)
    token = winner + pos
    if group_size >= vocab:
        tl.store(blk_ptr + row + row // steps + 1, token)
    else:
        value = tl.gather(scores.to(tl.float32), pos[None], axis=0)
        tl.store((val_ptr + row * val_stride + group)[None], value)
        tl.store(idx_ptr + row * idx_stride + group, token)


@triton.jit
def _merge_argmax(val_ptr, idx_ptr, row, chunks, val_stride, idx_stride, TILE: tl.constexpr):
    lane = tl.arange(0, TILE)
    values = tl.load(val_ptr + row * val_stride + lane, mask=lane < chunks, other=-float("inf"))
    values = tl.where(values == values, values, -float("inf"))
    values = tl.where(values == 0.0, 0.0, values)
    chunk = tl.argmax(values, axis=0, tie_break_left=True)
    return tl.load(idx_ptr + row * idx_stride + chunk, mask=chunk < chunks, other=0)


@triton.jit
def _argmax_to_block_kernel(val_ptr, idx_ptr, blk_ptr, chunks, steps, val_stride, idx_stride, TILE: tl.constexpr):
    row = tl.program_id(0).to(tl.int64)
    token = _merge_argmax(val_ptr, idx_ptr, row, chunks, val_stride, idx_stride, TILE)
    tl.store(blk_ptr + row + row // steps + 1, token)


_SCAN = XPressJitKernel(_argmax_partial_kernel, multibuffer=True)
_MERGE = XPressJitKernel(_argmax_to_block_kernel)


def _scan_width(block_v, dtype):
    return min(2 * block_v, 8192 if dtype == torch.bfloat16 else 4096)


def _layout(rows, vocab, block_v, dtype, cores):
    chunks = triton.cdiv(vocab, block_v)
    # Split short batches across cores. For enough rows, write directly to blk.
    target = 5 if rows * 5 <= cores else (2 if rows * 2 <= cores else 1)
    width = _scan_width(block_v, dtype)
    group_size = triton.cdiv(triton.cdiv(vocab, width), min(target, chunks)) * width
    groups = triton.cdiv(vocab, group_size)
    return width, group_size, groups


def register_argmax_warmup(head, steps):
    vocab, dtype, limit = head.vocab_size, head.w1.weight.dtype, head.max_num_reqs
    chunks = triton.cdiv(vocab, DEFAULT_VOCAB_TILE_SIZE)
    score = TritonWarmupTensor(dtype)
    val, idx = TritonWarmupTensor(torch.float32), TritonWarmupTensor(torch.int64)

    # All production group sizes are multiples of the same aligned scan width.
    width = _scan_width(DEFAULT_VOCAB_TILE_SIZE, dtype)
    _SCAN.register_warmup([(score, score, val, idx, idx, vocab, steps, width, vocab, vocab, chunks, chunks, width)])

    def merges():
        init_device_properties_triton()
        cores = get_vectorcore_num()
        groups = {_layout(n * steps, vocab, DEFAULT_VOCAB_TILE_SIZE, dtype, cores)[2] for n in range(1, limit + 1)}
        for count in sorted(groups - {1}):
            yield val, idx, idx, count, steps, chunks, chunks, triton.next_power_of_2(count)

    _MERGE.register_warmup(merges)


def fused_add_argmax_to_blk(
    base: torch.Tensor,
    bias: torch.Tensor,
    out_val: torch.Tensor,
    out_idx: torch.Tensor,
    blk: torch.Tensor,
    block_v: int = DEFAULT_VOCAB_TILE_SIZE,
) -> None:
    """Reduce contiguous vocab axes [N*(B-1),V] into blk[:,1:], retaining its anchor column.

    Round to base.dtype and treat NaNs as -inf before selecting the first maximum.
    Upstream scratch capacity is unchanged. Only the active group prefix is used for multi-program rows.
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
    steps = block - 1
    width, size, groups = _layout(rows, vocab, block_v, base.dtype, get_vectorcore_num())
    strides = out_val.stride(0), out_idx.stride(0)
    _SCAN(
        (base, bias, out_val, out_idx, blk, vocab, steps, size, base.stride(0), bias.stride(0), *strides, width),
        (groups, rows),
    )
    if groups > 1:
        _MERGE((out_val, out_idx, blk, groups, steps, *strides, triton.next_power_of_2(groups)), (rows,))


# DSpark consumes one step at a time. Each group covers exactly one tile,
# so there is no multi-tile scan or anchor column as in XPress.
@triton.jit
def _dspark_partial(base, bias, values, indices, base_stride, bias_stride, VOCAB: tl.constexpr, WIDTH: tl.constexpr):
    row = tl.program_id(0).to(tl.int64)
    tile = tl.program_id(1)
    start = tile * WIDTH
    scores, pos = _tile_argmax(base + row * base_stride, bias + row * bias_stride, start, VOCAB, WIDTH)
    offset = row * tl.cdiv(VOCAB, WIDTH) + tile
    tl.store((values + offset)[None], tl.gather(scores.to(tl.float32), pos[None], axis=0))
    tl.store(indices + offset, start + pos)


@triton.jit(do_not_specialize_on_alignment=["out"])
def _dspark_finish(values, indices, out, prev, stride, PARTS: tl.constexpr, TILE: tl.constexpr):
    row = tl.program_id(0).to(tl.int64)
    token = _merge_argmax(values, indices, row, PARTS, PARTS, PARTS, TILE)
    tl.store(out + row * stride, token)
    tl.store(prev + row, token)


class DSparkArgmax:
    """One workspace per draft model, reused in order like its draft token buffer."""

    def __init__(self, max_reqs, vocab, device):
        self.width = _scan_width(DEFAULT_VOCAB_TILE_SIZE, torch.bfloat16)
        self.parts = triton.cdiv(vocab, self.width)
        self.values = torch.empty((max_reqs, self.parts), device=device, dtype=torch.float32)
        self.indices = torch.empty_like(self.values, dtype=torch.int32)
        self.prev = torch.empty(max_reqs, device=device, dtype=torch.int64)

    def __call__(self, base, bias, out):
        rows, vocab = base.shape
        _dspark_partial[(rows, self.parts)](
            base, bias, self.values, self.indices, base.stride(0), bias.stride(0), vocab, self.width
        )
        _dspark_finish[(rows,)](
            self.values, self.indices, out, self.prev, out.stride(0), self.parts, triton.next_power_of_2(self.parts)
        )
        return self.prev[:rows]
