# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""LoRA A projections for Ascend Punica in eager mode and graph capture."""

from collections.abc import Callable

import torch
import vllm.envs as envs
from vllm.triton_utils import tl, triton

# The default Triton-Ascend launch limits the flattened grid (coreDim)
# to UINT16_MAX. Do not require TRITON_ALL_BLOCKS_PARALLEL for larger grids.
_MAX_GRID = 65535
_launchers: dict[tuple, Callable[..., None]] = {}


def _launch(kernel, grid, tensors, *params, **options):
    # Dynamo can trace standalone projections outside the linear custom op.
    # Keep pointer inspection out of the traced graph and honor JIT hooks.
    if torch.compiler.is_compiling() or getattr(kernel, "pre_run_hooks", None):
        kernel[(grid,)](*tensors, *params, **options)
        return

    # The validated routing tensors are int64. Other element types, scalar
    # specializations and pointer alignment must match the compiled launch.
    x, w, ids = tensors[:3]
    out = tensors[-1]
    # The optional fourth input is lengths, or B with the same dtype as A.
    extra = tensors[3] if len(tensors) >= 5 else None
    starts = tensors[4] if len(tensors) == 6 else None
    key = (
        kernel,
        grid,
        x.device,
        x.dtype,
        w.dtype,
        out.dtype,
        params,
        tuple(options.items()) if options else (),
        x.data_ptr() % 16,
        w.data_ptr() % 16,
        ids.data_ptr() % 16,
        out.data_ptr() % 16,
        None if extra is None else extra.data_ptr() % 16,
        None if starts is None else starts.data_ptr() % 16,
    )
    run = _launchers.get(key)
    if run is not None:
        run(*tensors, *params)
        return
    compiled = kernel[(grid,)](*tensors, *params, **options)
    if compiled is not None:
        # Cache a bounded set of launchers, never the stream or tensor objects.
        if len(_launchers) >= 256:
            _launchers.clear()
        _launchers[key] = compiled[(grid, 1, 1)]


@triton.jit
def _bgmv_vector_kernel(
    x_ptr,
    a_ptr,
    ids_ptr,
    out_ptr,
    scale,
    slots,
    stride,
    jobs,
    HIDDEN: tl.constexpr,
    RANK: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    # One reduction per (token, output). Stride through jobs above the launch limit.
    for p in range(tl.program_id(0), jobs, tl.num_programs(0)):
        row = (p // RANK).to(tl.int64)
        slot = tl.load(ids_ptr + row)
        if (slot >= 0) & (slot < slots):
            acc = tl.zeros((BLOCK_K,), tl.float32)
            for part in range(tl.cdiv(HIDDEN, BLOCK_K)):
                k = part * BLOCK_K + tl.arange(0, BLOCK_K)
                xv = tl.load(x_ptr + row * stride + k, mask=k < HIDDEN, other=0.0)
                av = tl.load(a_ptr + (slot * RANK + p % RANK) * HIDDEN + k, mask=k < HIDDEN, other=0.0)
                acc += xv.to(tl.float32) * av.to(tl.float32)
            tl.store(out_ptr + p, tl.sum(acc, axis=0) * scale)


@triton.jit(do_not_specialize=["rows", "tiles"])
def _bgmv_rows_kernel(
    x_ptr,
    a_ptr,
    ids_ptr,
    lengths,
    starts,
    out_ptr,
    scale,
    slots,
    stride,
    rows,
    tiles,
    HIDDEN: tl.constexpr,
    RANK: tl.constexpr,
    BLOCK_R: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    # The invariant rank-8 path uses the same 8 x 1024 reduction as fused decode.
    if lengths is None:
        first = tl.full((), 0, tl.int64)
        size = rows
        start = tl.program_id(0)
        step = tl.num_programs(0)
    else:
        pid = tl.program_id(0)
        first, size, segment_slot = _segment(ids_ptr, lengths, starts, pid // tiles, rows)
        start = pid % tiles
        step = tiles
    for p in range(start, size * (RANK // BLOCK_R), step):
        row = first + (p // (RANK // BLOCK_R)).to(tl.int64)
        if lengths is None:
            slot = tl.load(ids_ptr + row)
        else:
            slot = segment_slot
        if (slot >= 0) & (slot < slots):
            j = p % (RANK // BLOCK_R) * BLOCK_R + tl.arange(0, BLOCK_R)
            acc = tl.zeros((BLOCK_R, BLOCK_K), tl.float32)
            for part in range(tl.cdiv(HIDDEN, BLOCK_K)):
                k = part * BLOCK_K + tl.arange(0, BLOCK_K)
                xv = tl.load(x_ptr + row * stride + k, mask=k < HIDDEN, other=0.0)
                av = tl.load(
                    a_ptr + (slot * RANK + j[:, None]) * HIDDEN + k[None, :],
                    mask=k[None, :] < HIDDEN,
                    other=0.0,
                )
                acc += av.to(tl.float32) * xv[None, :].to(tl.float32)
            tl.store(out_ptr + row * RANK + j, tl.sum(acc, axis=1) * scale)


@triton.jit
def _bgmv_dot_kernel(
    x_ptr,
    a_ptr,
    ids_ptr,
    out_ptr,
    scale,
    rows,
    stride,
    SLOTS: tl.constexpr,
    HIDDEN: tl.constexpr,
    RANK: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    # Each token can switch between the two slots or become inactive on replay.
    t = tl.program_id(0) * BLOCK_M + tl.arange(0, BLOCK_M)
    j = tl.arange(0, BLOCK_N)
    slot = tl.load(ids_ptr + t, mask=t < rows, other=-1)
    live = (t < rows) & (slot >= 0) & (slot < SLOTS)
    selected = tl.zeros((BLOCK_M, BLOCK_N), tl.float32)
    for s in tl.static_range(SLOTS):
        acc = tl.zeros((BLOCK_M, BLOCK_N), tl.float32)
        for part in range(tl.cdiv(HIDDEN, BLOCK_K)):
            k = part * BLOCK_K + tl.arange(0, BLOCK_K)
            xv = tl.load(
                x_ptr + t[:, None].to(tl.int64) * stride + k[None, :],
                mask=(t[:, None] < rows) & (k[None, :] < HIDDEN),
                other=0.0,
            )
            av = tl.load(
                a_ptr + (s * RANK + j[:, None]) * HIDDEN + k[None, :],
                mask=(j[:, None] < RANK) & (k[None, :] < HIDDEN),
                other=0.0,
            )
            acc = tl.dot(xv, tl.trans(av), acc, out_dtype=tl.float32)
        selected = tl.where(slot[:, None] == s, acc, selected)
    dest = out_ptr + t[:, None].to(tl.int64) * RANK + j[None, :]
    tl.store(dest, selected * scale, mask=live[:, None] & (j[None, :] < RANK))


def _segment_starts(lengths, starts):
    # Segment zero always starts at zero. Its pointer is masked in _segment.
    if lengths.numel() == 1:
        return lengths
    if (
        starts is not None
        and starts.shape == lengths.shape
        and starts.device == lengths.device
        and starts.dtype == torch.int64
        and starts.is_contiguous()
        and not torch.compiler.is_compiling()
        and not torch.npu.is_current_stream_capturing()
    ):
        return starts
    # A direct graph replay may only refresh lengths. Scan once per
    # projection on device, never once per output tile.
    return lengths.cumsum(0) - lengths


@triton.jit
def _segment(ids_ptr, lengths_ptr, starts_ptr, seq, rows):
    if lengths_ptr is None:
        # BGMV has one segment per token and needs no segment metadata.
        return seq.to(tl.int64), tl.full((), 1, tl.int32), tl.load(ids_ptr + seq)
    else:
        first = tl.load(starts_ptr + seq, mask=seq > 0, other=0)
        size = tl.minimum(tl.load(lengths_ptr + seq), rows - first)
        slot = tl.load(ids_ptr + seq, mask=(first >= 0) & (size > 0), other=-1)
        return first, size.to(tl.int32), slot


@triton.jit(do_not_specialize=["rows", "tiles"])
def _sgmv_dot_kernel(
    x_ptr,
    a_ptr,
    ids_ptr,
    lengths_ptr,
    starts_ptr,
    out_ptr,
    scale,
    rows,
    slots,
    tiles,
    stride,
    HIDDEN: tl.constexpr,
    RANK: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    pid = tl.program_id(0)
    seq, block = pid // tiles, pid % tiles
    first, size, slot = _segment(ids_ptr, lengths_ptr, starts_ptr, seq, rows)
    if (slot < 0) | (slot >= slots) | (first >= rows) | (size <= 0):
        return
    # A replay can have a longer segment than capture, with the same total T.
    for tile in range(block, tl.cdiv(size, BLOCK_M), tiles):
        local = tile * BLOCK_M + tl.arange(0, BLOCK_M)
        row = first + local
        live = (local < size) & (row >= 0) & (row < rows)
        rank = tl.arange(0, BLOCK_N)
        acc = tl.zeros((BLOCK_M, BLOCK_N), tl.float32)
        for step in range(tl.cdiv(HIDDEN, BLOCK_K)):
            col = step * BLOCK_K + tl.arange(0, BLOCK_K)
            xv = tl.load(
                x_ptr + row[:, None] * stride + col[None, :],
                mask=live[:, None] & (col[None, :] < HIDDEN),
                other=0.0,
            )
            av = tl.load(
                a_ptr + (slot * RANK + rank[:, None]) * HIDDEN + col[None, :],
                mask=(rank[:, None] < RANK) & (col[None, :] < HIDDEN),
                other=0.0,
            )
            acc = tl.dot(xv, tl.trans(av), acc, out_dtype=tl.float32)
        tl.store(
            out_ptr + row[:, None] * RANK + rank[None, :],
            acc * scale,
            mask=live[:, None] & (rank[None, :] < RANK),
        )


@triton.jit(do_not_specialize=["rows", "tiles"])
def _sgmv_vector_kernel(
    x_ptr,
    a_ptr,
    ids_ptr,
    lengths_ptr,
    starts_ptr,
    out_ptr,
    scale,
    rows,
    slots,
    tiles,
    stride,
    HIDDEN: tl.constexpr,
    RANK: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    pid = tl.program_id(0)
    seq, block = pid // tiles, pid % tiles
    first, size, slot = _segment(ids_ptr, lengths_ptr, starts_ptr, seq, rows)
    local, r = block // RANK, block % RANK
    row = first + local
    if (slot >= 0) & (slot < slots) & (local < size) & (row >= 0) & (row < rows):
        acc = tl.zeros((BLOCK_K,), tl.float32)
        for step in range(tl.cdiv(HIDDEN, BLOCK_K)):
            h = step * BLOCK_K + tl.arange(0, BLOCK_K)
            xv = tl.load(x_ptr + row * stride + h, mask=h < HIDDEN, other=0.0)
            av = tl.load(a_ptr + (slot * RANK + r) * HIDDEN + h, mask=h < HIDDEN, other=0.0)
            acc += xv.to(tl.float32) * av.to(tl.float32)
        tl.store(out_ptr + row * RANK + r, tl.sum(acc, axis=0) * scale)


def _launch_rows(x, a, ids, out, scale, block_r, block_k, lengths=None, starts=None, max_len=0):
    rows, hidden = x.shape
    rank = out.size(1)
    if lengths is None:
        tiles = grid = min(rows * (rank // block_r), _MAX_GRID)
    else:
        tiles = min(max(1, max_len), rows, _MAX_GRID // ids.numel())
        grid = ids.numel() * tiles
    _launch(
        _bgmv_rows_kernel,
        grid,
        (x, a, ids, lengths, starts, out),
        float(scale),
        a.size(0),
        x.stride(0),
        rows,
        tiles,
        hidden,
        rank,
        block_r,
        block_k,
    )


def _launch_bgmv(x, a, ids, out, scale):
    rows, hidden = x.shape
    slots, rank = a.size(0), out.size(1)
    block_m = 16 if rows <= 32 else 32 if rows <= 128 or rank == 64 else 64
    blocks = triton.cdiv(rows, block_m)
    invariant = envs.VLLM_BATCH_INVARIANT
    if invariant and rank == 8:
        # Parallelize a single token over outputs without splitting K.
        return _launch_rows(x, a, ids, out, scale, 1 if rows == 1 else 8, 1024)
    if invariant:
        # Use the same K=256 dot reduction as segmented prefill.
        slot_limit = 4 if rank == 16 else 2
        project_all_slots = rows >= 32 and slots <= slot_limit
        if slots > 2 and project_all_slots:
            block_m = 16
            blocks = triton.cdiv(rows, block_m)
    else:
        project_all_slots = slots <= 2 and ((rows >= 256 and rank == 8) or (rows >= 32 and rank >= 16))
    if project_all_slots and blocks <= _MAX_GRID:
        _bgmv_dot_kernel[(blocks,)](
            x, a, ids, out, scale, rows, x.stride(0), slots, hidden, rank, block_m, max(16, rank), 256
        )
    elif invariant:
        if rows <= _MAX_GRID:
            return _launch_sgmv(x, a, ids, None, out, scale, 1)
        for start in range(0, rows, _MAX_GRID):
            end = min(rows, start + _MAX_GRID)
            _launch_sgmv(x[start:end], a, ids[start:end], None, out[start:end], scale, 1)
    elif rows >= 4 and rank >= 8:
        block_r = 8 if rows >= 16 else 4
        block_k = min(8192 // block_r, triton.next_power_of_2(hidden))
        _launch_rows(x, a, ids, out, scale, block_r, block_k)
    else:
        jobs = rows * rank
        _launch(
            _bgmv_vector_kernel,
            min(jobs, _MAX_GRID),
            (x, a, ids, out),
            float(scale),
            slots,
            x.stride(0),
            jobs,
            hidden,
            rank,
            min(4096, triton.next_power_of_2(hidden)),
        )


def _launch_sgmv(x, a, ids, lengths, out, scale, max_len, starts=None):
    starts = _segment_starts(lengths, starts) if lengths is not None else None
    rows, hidden = x.shape
    rank = out.size(1)
    if rank == 8 and envs.VLLM_BATCH_INVARIANT:
        return _launch_rows(x, a, ids, out, scale, 8, 1024, lengths, starts, max_len)
    if rows <= 4 and not envs.VLLM_BATCH_INVARIANT:
        tiles = rows * rank
        _sgmv_vector_kernel[(ids.numel() * tiles,)](
            x,
            a,
            ids,
            lengths,
            starts,
            out,
            scale,
            rows,
            a.size(0),
            tiles,
            x.stride(0),
            hidden,
            rank,
            min(4096, triton.next_power_of_2(hidden)),
        )
        return

    # The hint controls parallelism only. The kernel reads the actual lengths.
    hint = min(rows, max(1, max_len))
    block_m = 16 if hint <= 16 else 32 if hint <= 32 else 64
    tiles = min(triton.cdiv(hint, block_m), _MAX_GRID // ids.numel())
    _launch(
        _sgmv_dot_kernel,
        ids.numel() * tiles,
        (x, a, ids, lengths, starts, out),
        float(scale),
        rows,
        a.size(0),
        tiles,
        x.stride(0),
        hidden,
        rank,
        block_m,
        max(rank, 16),
        256,
    )


def try_lora_shrink(
    x: torch.Tensor,
    a: torch.Tensor,
    out: torch.Tensor,
    ids: torch.Tensor,
    scale: float,
    lengths: torch.Tensor | None = None,
    max_len: int = 0,
    starts: torch.Tensor | None = None,
) -> bool:
    """Write active FP32 rows in place, returning False before launch on unsupported layouts.

    IDs denote one adapter per row (BGMV) or per segment (SGMV). A negative
    ID leaves the corresponding rows unchanged. No device metadata is read
    on the host. Launch failures propagate to avoid replaying partial work.
    """
    if x.ndim != 2 or out.ndim != 2 or a.ndim not in (3, 4) or (a.ndim == 4 and a.size(1) != 1):
        return False
    rows, hidden = x.shape
    rank = out.size(1)
    if (
        x.device.type != "npu"
        or not (x.device == a.device == out.device == ids.device)
        or x.dtype not in (torch.float16, torch.bfloat16)
        or x.dtype != a.dtype
        or out.dtype != torch.float32
        or rank not in (1, 2, 4, 8, 16, 32, 64)
        or hidden <= rank
        or rows != out.size(0)
        or rows * rank > 2**31 - 1
        or x.stride(1) != 1
        or x.stride(0) < hidden
        or a.size(0) == 0
        or a.shape[-2:] != (rank, hidden)
        or ids.ndim != 1
        or ids.dtype != torch.int64
        or not (a.is_contiguous() and out.is_contiguous() and ids.is_contiguous())
    ):
        return False
    if rows == 0:
        return True
    if lengths is None:
        if ids.numel() != rows:
            return False
        _launch_bgmv(x, a, ids, out, scale)
    else:
        if (
            lengths.device != x.device
            or lengths.dtype != torch.int64
            or lengths.shape != ids.shape
            or not lengths.is_contiguous()
            or not 0 < ids.numel() <= _MAX_GRID
            or (rows <= 4 and ids.numel() * rows * rank > _MAX_GRID and not envs.VLLM_BATCH_INVARIANT)
        ):
            return False
        _launch_sgmv(x, a, ids, lengths, out, scale, max_len, starts)
    return True
