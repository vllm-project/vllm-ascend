# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""BGMV and SGMV LoRA B projections on Ascend."""

import torch
from vllm.triton_utils import tl, triton

from vllm_ascend.ops.triton.lora_shrink import _MAX_GRID, _segment


@triton.jit
def _write_output(dest, value, mask, ADD: tl.constexpr):
    if ADD:
        value += tl.load(dest, mask=mask, other=0.0).to(tl.float32)
    tl.store(dest, value, mask=mask)


@triton.jit
def _expand_vector_kernel(
    z_ptr,
    b_ptr,
    ids_ptr,
    lengths_ptr,
    y_ptr,
    rows,
    slots,
    tiles,
    stride,
    offset,
    b_stride,
    WIDTH: tl.constexpr,
    RANK: tl.constexpr,
    BLOCK_N: tl.constexpr,
    ADD: tl.constexpr,
):
    # A BGMV row is a segment of length one. Both layouts use the same
    # reduction for narrow slices, short segments and small decode batches.
    pid = tl.program_id(0)
    cols = tl.cdiv(WIDTH, BLOCK_N)
    if lengths_ptr is None:
        first = tl.full((), 0, tl.int64)
        size = rows
        start = pid
        step = tl.num_programs(0)
    else:
        first, size, segment_slot = _segment(ids_ptr, lengths_ptr, pid // tiles, rows)
        if (size <= 0) | (first >= rows):
            return
        start = pid % tiles
        step = tiles

    for job in range(start, size * cols, step):
        row = first + job // cols
        if lengths_ptr is None:
            slot = tl.load(ids_ptr + row)
        else:
            slot = segment_slot
        if (slot >= 0) & (slot < slots):
            col = (job % cols) * BLOCK_N + tl.arange(0, BLOCK_N)
            k = tl.arange(0, RANK)
            z = tl.load(z_ptr + row * RANK + k)
            b = tl.load(
                b_ptr + slot * b_stride + col[:, None] * RANK + k[None, :],
                mask=col[:, None] < WIDTH,
                other=0.0,
            )
            delta = tl.sum(z[None, :] * b.to(tl.float32), axis=1)
            _write_output(y_ptr + row * stride + offset + col, delta, col < WIDTH, ADD)


@triton.jit
def _expand_bgmv_dot_kernel(
    z_ptr,
    b_ptr,
    ids_ptr,
    y_ptr,
    rows,
    stride,
    offset,
    b_stride,
    SLOTS: tl.constexpr,
    WIDTH: tl.constexpr,
    RANK: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    ADD: tl.constexpr,
):
    pid = tl.program_id(0)
    row = (pid // tl.cdiv(WIDTH, BLOCK_N) * BLOCK_M + tl.arange(0, BLOCK_M)).to(tl.int64)
    col = pid % tl.cdiv(WIDTH, BLOCK_N) * BLOCK_N + tl.arange(0, BLOCK_N)
    k = tl.arange(0, RANK)
    slot = tl.load(ids_ptr + row, mask=row < rows, other=-1)
    live = (row < rows) & (slot >= 0) & (slot < SLOTS)
    z = tl.load(z_ptr + row[:, None] * RANK + k[None, :], mask=row[:, None] < rows, other=0.0)
    delta = tl.zeros((BLOCK_M, BLOCK_N), tl.float32)
    for s in tl.static_range(SLOTS):
        b = tl.load(
            b_ptr + s * b_stride + col[:, None] * RANK + k[None, :],
            mask=col[:, None] < WIDTH,
            other=0.0,
        )
        product = tl.dot(z, tl.trans(b.to(tl.float32)), input_precision="ieee", out_dtype=tl.float32)
        delta = tl.where(slot[:, None] == s, product, delta)
    dest = y_ptr + row[:, None] * stride + offset + col[None, :]
    _write_output(dest, delta, live[:, None] & (col[None, :] < WIDTH), ADD)


@triton.jit
def _expand_sgmv_dot_kernel(
    z_ptr,
    b_ptr,
    ids_ptr,
    lengths_ptr,
    y_ptr,
    rows,
    slots,
    tiles,
    stride,
    offset,
    b_stride,
    WIDTH: tl.constexpr,
    RANK: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    ADD: tl.constexpr,
):
    pid = tl.program_id(0)
    first, size, slot = _segment(ids_ptr, lengths_ptr, pid // tiles, rows)
    if (slot < 0) | (slot >= slots) | (first >= rows) | (size <= 0):
        return
    # Segment lengths can grow after capture. Derive the loop bound from
    # current device metadata, not the host maximum used for launch sizing.
    cols = tl.cdiv(WIDTH, BLOCK_N)
    for job in range(pid % tiles, tl.cdiv(size, BLOCK_M) * cols, tiles):
        local = job // cols * BLOCK_M + tl.arange(0, BLOCK_M)
        row = first + local
        col = job % cols * BLOCK_N + tl.arange(0, BLOCK_N)
        k = tl.arange(0, RANK)
        z = tl.load(z_ptr + row[:, None] * RANK + k[None, :], mask=local[:, None] < size, other=0.0)
        b = tl.load(
            b_ptr + slot * b_stride + col[:, None] * RANK + k[None, :],
            mask=col[:, None] < WIDTH,
            other=0.0,
        )
        delta = tl.dot(z, tl.trans(b.to(tl.float32)), input_precision="ieee", out_dtype=tl.float32)
        dest = y_ptr + row[:, None] * stride + offset + col[None, :]
        _write_output(dest, delta, (local[:, None] < size) & (col[None, :] < WIDTH), ADD)


def try_lora_expand(
    z: torch.Tensor,
    b: torch.Tensor,
    y: torch.Tensor,
    ids: torch.Tensor,
    offset: int,
    width: int,
    add_inputs: bool,
    lengths: torch.Tensor | None = None,
    max_len: int = 0,
) -> bool:
    """Update active output rows in FP32 and round once on store. False means no launch."""
    if z.ndim != 2 or b.ndim != 3 or y.ndim != 2 or ids.ndim != 1:
        return False
    rows, rank = z.shape
    if (
        z.device.type != "npu"
        or not (z.device == b.device == y.device == ids.device)
        or y.size(0) != rows
        or b.size(0) == 0
        or b.size(2) != rank
        or offset < 0
        or width < 0
        or width > b.size(1)
        or offset + width > y.size(1)
        or (lengths is None and ids.numel() != rows)
        or z.dtype != torch.float32
        or b.dtype not in (torch.float16, torch.bfloat16)
        or y.dtype not in (torch.float16, torch.bfloat16, torch.float32)
        or rank not in (8, 16, 32, 64)
        or ids.dtype != torch.int64
        or not (z.is_contiguous() and b.is_contiguous() and ids.is_contiguous())
        or y.stride(1) != 1
        or y.stride(0) < y.size(1)
        or (
            lengths is not None
            and (
                lengths.device != z.device
                or lengths.dtype != torch.int64
                or not lengths.is_contiguous()
                or lengths.shape != ids.shape
                or not 0 < lengths.numel() <= _MAX_GRID
            )
        )
    ):
        return False
    if not rows or not width:
        return True

    slots = b.size(0)
    # The LM head may have padding in either tensor. Use B's own slot
    # stride even when only the common prefix is updated.
    stride = y.stride(0)
    b_stride = b.stride(0)
    hint = min(rows, max(1, max_len))
    block_n = min(8192 // rank, max(16, triton.next_power_of_2(width)))
    cols = triton.cdiv(width, block_n)
    if rows * cols > 2**31 - 1:
        return False
    if lengths is None:
        # Keep the FP32 accumulator and masked read-modify-write within
        # A5's unified buffer, including partial tiles of a narrow slice.
        block_m = 32
        blocks = triton.cdiv(rows, block_m) * triton.cdiv(width, 128)
        if rows >= 64 and slots <= 2 and rank >= 16 and width >= 256 and blocks <= _MAX_GRID:
            _expand_bgmv_dot_kernel[(blocks,)](
                z, b, ids, y, rows, stride, offset, b_stride, slots, width, rank, block_m, 128, add_inputs
            )
            return True
        tiles = min(rows * cols, _MAX_GRID)
        grid = tiles
    else:
        count = ids.numel()
        vector = hint < 16 or (rank == 8 and (rows <= 256 or width >= 4096)) or width < 64
        if not vector or count * hint * cols > _MAX_GRID:
            block_m = 32 if hint <= 32 else 64
            block_n = 128 if rank == 64 else 256
            tiles = min(triton.cdiv(hint, block_m) * triton.cdiv(width, block_n), _MAX_GRID // count)
            _expand_sgmv_dot_kernel[(count * tiles,)](
                z,
                b,
                ids,
                lengths,
                y,
                rows,
                slots,
                tiles,
                stride,
                offset,
                b_stride,
                width,
                rank,
                block_m,
                block_n,
                add_inputs,
            )
            return True
        tiles = hint * cols
        grid = count * tiles

    _expand_vector_kernel[(grid,)](
        z, b, ids, lengths, y, rows, slots, tiles, stride, offset, b_stride, width, rank, block_n, add_inputs
    )
    return True
