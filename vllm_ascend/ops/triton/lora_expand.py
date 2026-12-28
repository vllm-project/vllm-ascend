# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""BGMV and SGMV LoRA B projections on Ascend."""

import torch
import vllm.envs as envs
from vllm.triton_utils import tl, triton

from vllm_ascend.device.device_config import is_950
from vllm_ascend.ops.triton.lora_shrink import _MAX_GRID, _launch, _launch_sgmv, _segment, _segment_starts


@triton.jit
def _write_output(dest, value, mask, add_inputs):
    # Mask the read itself so overwrite never consumes an uninitialized output.
    previous = tl.load(dest, mask=mask & (add_inputs != 0), other=0.0)
    tl.store(dest, value + previous.to(tl.float32), mask=mask)


@triton.jit(do_not_specialize=["rows", "tiles", "add_inputs"])
def _expand_vector_kernel(
    z_ptr,
    b_ptr,
    ids_ptr,
    lengths_ptr,
    starts_ptr,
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
    add_inputs,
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
        first, size, segment_slot = _segment(ids_ptr, lengths_ptr, starts_ptr, pid // tiles, rows)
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
            _write_output(y_ptr + row * stride + offset + col, delta, col < WIDTH, add_inputs)


@triton.jit(do_not_specialize=["rows", "add_inputs"])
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
    add_inputs,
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
    _write_output(dest, delta, live[:, None] & (col[None, :] < WIDTH), add_inputs)


@triton.jit(do_not_specialize=["rows", "tiles", "add_inputs"])
def _expand_sgmv_dot_kernel(
    z_ptr,
    b_ptr,
    ids_ptr,
    lengths_ptr,
    starts_ptr,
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
    add_inputs,
):
    pid = tl.program_id(0)
    first, size, slot = _segment(ids_ptr, lengths_ptr, starts_ptr, pid // tiles, rows)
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
        _write_output(dest, delta, (local[:, None] < size) & (col[None, :] < WIDTH), add_inputs)


@triton.jit(do_not_specialize=["rows"])
def _expand_slot_tiles(
    z, b, scratch, rows, b_stride, W: tl.constexpr, R: tl.constexpr, M: tl.constexpr, N: tl.constexpr
):
    # Write dense tiles first. Masking individual adapter rows in the dot
    # kernel causes expensive scattered stores on Ascend.
    p = tl.program_id(0)
    cols = tl.cdiv(W, N)
    blocks = tl.cdiv(rows, M)
    slot = (p // cols) // blocks
    row = (p // cols) % blocks * M + tl.arange(0, M)
    col = p % cols * N + tl.arange(0, N)
    k = tl.arange(0, R)
    x = tl.load(z + row[:, None] * R + k[None, :], mask=row[:, None] < rows, other=0.0)
    w = tl.load(b + slot.to(tl.int64) * b_stride + col[:, None] * R + k[None, :], mask=col[:, None] < W, other=0.0)
    delta = tl.dot(x, tl.trans(w.to(tl.float32)), input_precision="ieee", out_dtype=tl.float32)
    dest = scratch + (slot * rows + row[:, None]) * W + col[None, :]
    tl.store(dest, delta, mask=(row[:, None] < rows) & (col[None, :] < W))


@triton.jit(do_not_specialize=["rows", "add_inputs"])
def _select_slot_tiles(scratch, ids, y, rows, slots, stride, offset, W: tl.constexpr, N: tl.constexpr, add_inputs):
    p = tl.program_id(0)
    row = p // tl.cdiv(W, N)
    slot = tl.load(ids + row)
    if (slot >= 0) & (slot < slots):
        col = p % tl.cdiv(W, N) * N + tl.arange(0, N)
        delta = tl.load(scratch + (slot * rows + row) * W + col, mask=col < W, other=0.0)
        _write_output(y + row.to(tl.int64) * stride + offset + col, delta, col < W, add_inputs)


@triton.jit(do_not_specialize=["rows", "tiles", "add_inputs"])
def _segment_vector_expand(
    z_ptr,
    b_ptr,
    ids_ptr,
    lengths_ptr,
    starts_ptr,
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
    add_inputs,
):
    pid = tl.program_id(0)
    first, size, slot = _segment(ids_ptr, lengths_ptr, starts_ptr, pid // tiles, rows)
    if (slot < 0) | (slot >= slots) | (size <= 0) | (first >= rows):
        return
    cols = tl.cdiv(WIDTH, BLOCK_N)
    for job in range(pid % tiles, tl.cdiv(size, BLOCK_M) * cols, tiles):
        local = job // cols * BLOCK_M
        col = job % cols * BLOCK_N + tl.arange(0, BLOCK_N)
        k = tl.arange(0, RANK)
        b = tl.load(
            b_ptr + slot * b_stride + col[:, None] * RANK + k[None, :], mask=col[:, None] < WIDTH, other=0.0
        ).to(tl.float32)
        if RANK == 16:
            # Keep narrow projections parallel across columns.
            m = local + tl.arange(0, BLOCK_M)
            row = first + m
            z = tl.load(z_ptr + row[:, None] * RANK + k[None, :], mask=m[:, None] < size, other=0.0)
            delta = tl.sum(z[:, None, :] * b[None, :, :], axis=2)
            dest = y_ptr + row[:, None] * stride + offset + col[None, :]
            _write_output(dest, delta, (m[:, None] < size) & (col[None, :] < WIDTH), add_inputs)
        else:
            # Reuse one weight tile for consecutive rows of the same adapter.
            for i in tl.static_range(BLOCK_M):
                row = first + local + i
                live = local + i < size
                z = tl.load(z_ptr + row * RANK + k, mask=live, other=0.0)
                delta = tl.sum(z[None, :] * b, axis=1)
                _write_output(y_ptr + row * stride + offset + col, delta, live & (col < WIDTH), add_inputs)


@triton.jit
def _bgmv_linear_kernel(
    x,
    a,
    ids,
    b,
    y,
    scale,
    slots,
    xs,
    ys,
    offset,
    bs,
    H: tl.constexpr,
    W: tl.constexpr,
    K: tl.constexpr,
    N: tl.constexpr,
):
    # One program owns one output tile. For a few tokens it is cheaper to
    # recompute the eight FP32 intermediates than to launch a second kernel.
    p = tl.program_id(0)
    row = (p // tl.cdiv(W, N)).to(tl.int64)
    slot = tl.load(ids + row)
    if (slot >= 0) & (slot < slots):
        j = tl.arange(0, 8)
        acc = tl.zeros((8, K), tl.float32)
        for kk in range(tl.cdiv(H, K)):
            k = kk * K + tl.arange(0, K)
            xv = tl.load(x + row * xs + k, mask=k < H, other=0.0)
            av = tl.load(a + (slot * 8 + j[:, None]) * H + k[None, :], mask=k[None, :] < H, other=0.0)
            acc += xv[None, :].to(tl.float32) * av.to(tl.float32)
        z = tl.sum(acc, axis=1) * scale
        n = p % tl.cdiv(W, N) * N + tl.arange(0, N)
        bv = tl.load(b + slot * bs + n[:, None] * 8 + j[None, :], mask=n[:, None] < W, other=0.0)
        delta = tl.sum(z[None, :] * bv.to(tl.float32), axis=1)
        _write_output(y + row * ys + offset + n, delta, n < W, True)


def _can_run_linear(x, weights_a, weights_b, y, ids, widths):
    rows, hidden = x.shape
    if (
        not 8 < hidden <= 8192
        or sum(widths) > y.size(1)
        or ids.dtype != torch.int64
        or y.size(0) != rows
        or not len(weights_a) == len(weights_b) == len(widths)
        or x.device.type != "npu"
        or not (x.device == ids.device == y.device)
        or x.dtype not in (torch.float16, torch.bfloat16)
        or x.dtype != y.dtype
        or not (x.is_contiguous() and y.is_contiguous() and ids.is_contiguous())
        or x.untyped_storage().data_ptr() == y.untyped_storage().data_ptr()
    ):
        return False
    # Validate all slices before the first write so fallback cannot add twice.
    for a, b, width in zip(weights_a, weights_b, widths):
        if (
            not 0 < width <= 8192
            or a.ndim != 4
            or a.size(0) == 0
            or a.shape[1:] != (1, 8, hidden)
            or b.shape != (a.size(0), 1, width, 8)
            or not (x.device == a.device == b.device and x.dtype == a.dtype == b.dtype)
            or not (a.is_contiguous() and b.is_contiguous())
        ):
            return False
    return True


def try_sgmv_linear(x, weights_a, weights_b, y, ids, lengths, scale, widths, z):
    """Share checks and scratch storage for a short, single-segment prefill."""
    rows = x.size(0)
    if (
        not 4 < rows <= 256
        or ids.shape != (1,)
        or lengths.shape != (1,)
        or lengths.device != x.device
        or lengths.dtype != torch.int64
        or z.shape != (rows, 8)
        or z.dtype != torch.float32
        or z.device != x.device
        or not z.is_contiguous()
        or not _can_run_linear(x, weights_a, weights_b, y, ids, widths)
    ):
        return False
    offset = 0
    for a, b, width in zip(weights_a, weights_b, widths):
        # The row and width limits above bound the vector grid to 2048.
        _launch_sgmv(x, a, ids, lengths, z, scale, rows)
        _launch_expand(z, b, y, ids, offset, width, True, lengths, rows)
        offset += width
    return True


def try_bgmv_linear(x, weights_a, weights_b, y, ids, scale, widths):
    """Fuse small rank-eight batches in Eager to save one launch per slice.

    Punica keeps separate Shrink and Expand launches during graph capture.
    The fused kernel recomputes Shrink for each output tile.
    """
    rows, hidden = x.shape
    # The rank-eight Shrink tile matches invariant BGMV and SGMV.
    if not 0 < rows <= 4 or ids.shape != (rows,) or not _can_run_linear(x, weights_a, weights_b, y, ids, widths):
        return False
    offset = 0
    for a, b, width in zip(weights_a, weights_b, widths):
        _launch(
            _bgmv_linear_kernel,
            rows * triton.cdiv(width, 512),
            (x, a, ids, b, y),
            float(scale),
            a.size(0),
            x.stride(0),
            y.stride(0),
            offset,
            b.stride(0),
            hidden,
            width,
            1024,
            512,
        )
        offset += width
    return True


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
    starts: torch.Tensor | None = None,
) -> bool:
    """Update active output rows in FP32 and round once on store. False means no launch."""
    if b.ndim not in (3, 4) or (b.ndim == 4 and b.size(1) != 1):
        return False
    if z.ndim != 2 or y.ndim != 2 or ids.ndim != 1:
        return False
    rows, rank = z.shape
    if (
        z.device.type != "npu"
        or not (z.device == b.device == y.device == ids.device)
        or y.size(0) != rows
        or b.size(0) == 0
        or b.size(-1) != rank
        or offset < 0
        or width < 0
        or width > b.size(-2)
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

    return _launch_expand(z, b, y, ids, offset, width, add_inputs, lengths, max_len, starts)


def _launch_expand(z, b, y, ids, offset, width, add_inputs, lengths, max_len, starts=None):
    # Pass the write mode as an unspecialized scalar. Overwrite still skips the read.
    add_inputs = int(add_inputs)
    starts = _segment_starts(lengths, starts) if lengths is not None else None
    rows, rank = z.shape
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
    # Use the same rank reduction for decode and prefill even when the segment
    # lengths or the grid change. Narrow slices favor the vector kernel.
    invariant = envs.VLLM_BATCH_INVARIANT
    invariant_dot = invariant and rank >= 16 and width >= 512
    # Limit the FP32 scratch to 32 MiB. Both grids are then below _MAX_GRID.
    if (
        invariant_dot
        and lengths is None
        and rows >= 32
        and slots <= 4
        and slots * rows * width <= 8 * 1024 * 1024
        and not is_950()
    ):
        scratch = torch.empty((slots, rows, width), dtype=torch.float32, device=z.device)
        m, n = 64, 128 if rank == 64 else 256
        grid = slots * triton.cdiv(rows, m) * triton.cdiv(width, n)
        _launch(_expand_slot_tiles, grid, (z, b, scratch), rows, b_stride, width, rank, m, n)
        _launch(
            _select_slot_tiles,
            rows * triton.cdiv(width, 2048),
            (scratch, ids, y),
            rows,
            slots,
            stride,
            offset,
            width,
            2048,
            add_inputs,
        )
        return True
    if invariant_dot and lengths is None and rows > _MAX_GRID:
        # One implicit segment per token. Split only the launch, never the reduction.
        for start in range(0, rows, _MAX_GRID):
            chunk = slice(start, start + _MAX_GRID)
            _launch_expand(z[chunk], b, y[chunk], ids[chunk], offset, width, add_inputs, None, 1)
        return True
    if lengths is None and not invariant_dot:
        # Keep the FP32 accumulator and masked read-modify-write within
        # A5's unified buffer, including partial tiles of a narrow slice.
        block_m = 32
        blocks = triton.cdiv(rows, block_m) * triton.cdiv(width, 128)
        if not invariant and rows >= 64 and slots <= 2 and rank >= 16 and width >= 256 and blocks <= _MAX_GRID:
            _expand_bgmv_dot_kernel[(blocks,)](
                z, b, ids, y, rows, stride, offset, b_stride, slots, width, rank, block_m, 128, add_inputs
            )
            return True
        tiles = min(rows * cols, _MAX_GRID)
        grid = tiles
    else:
        count = ids.numel()
        if invariant:
            use_dot = invariant_dot
        else:
            vector = hint < 16 or (rank == 8 and rows <= 256) or (width < 64 and hint < 256)
            use_dot = not vector or count * hint * cols > _MAX_GRID
        if use_dot:
            block_m = 32 if hint <= 32 else 64
            block_n = 128 if rank == 64 else 256
            tiles = min(triton.cdiv(hint, block_m) * triton.cdiv(width, block_n), _MAX_GRID // count)
            # On A5 the dynamic CV pipeline can corrupt the read-modify-write
            # when a longer segment makes one program process several tiles.
            options = {"enable_dynamic_cv_pipeline": False} if is_950() else {}
            _launch(
                _expand_sgmv_dot_kernel,
                count * tiles,
                (z, b, ids, lengths, starts, y),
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
                **options,
            )
            return True
        if invariant and rank in (8, 16) and width >= 128:
            block_m = 8
            block_n = 64 if rank == 16 else block_n
            tiles = min(triton.cdiv(hint, block_m) * triton.cdiv(width, block_n), _MAX_GRID // count)
            _launch(
                _segment_vector_expand,
                count * tiles,
                (z, b, ids, lengths, starts, y),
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
        tiles = min(hint * cols, _MAX_GRID // count)
        grid = count * tiles

    _launch(
        _expand_vector_kernel,
        grid,
        (z, b, ids, lengths, starts, y),
        rows,
        slots,
        tiles,
        stride,
        offset,
        b_stride,
        width,
        rank,
        block_n,
        add_inputs,
    )
    return True
