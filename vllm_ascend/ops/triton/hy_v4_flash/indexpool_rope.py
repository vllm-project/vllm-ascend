# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""HY4 Flash indexpool rope."""

from __future__ import annotations

from functools import lru_cache

import torch
from vllm.triton_utils import tl, triton


@lru_cache(maxsize=32)
def rope_constants(device, stream, theta, rotary_dim, sections, interleaved):
    frequency = theta ** (-torch.arange(0, rotary_dim, 2, device=device, dtype=torch.float32) / rotary_dim)
    if sections and interleaved:
        channels = torch.arange(rotary_dim // 2, device=device)
        height = (channels % 3 == 1) & (channels < sections[1] * 3)
        width = (channels % 3 == 2) & (channels < sections[2] * 3)
        return frequency, height, width
    return frequency, None, None


def _make_factors(positions, theta, rotary_dim, sections, interleaved, stream):
    frequency, height, width = rope_constants(positions.device, stream, theta, rotary_dim, sections, interleaved)
    phase = positions.float().unsqueeze(-1) * frequency
    if positions.ndim == 2:
        if interleaved:
            phase = torch.where(width, phase[2], torch.where(height, phase[1], phase[0]))
        else:
            phase = torch.cat([part[axis] for axis, part in enumerate(phase.split(sections, dim=-1))], dim=-1)
    return phase.cos(), phase.sin()


@triton.jit(do_not_specialize=["rows"])
def _index_pool_rope_phase(
    positions,
    frequency,
    phase,
    rows,
    ROW_STRIDE: tl.constexpr,
    axis_stride,
    HEIGHT_LIMIT: tl.constexpr,
    WIDTH_LIMIT: tl.constexpr,
    ROW_TILE: tl.constexpr,
    BROADCAST_AXIS: tl.constexpr,
):
    row = tl.program_id(0) * ROW_TILE + tl.arange(0, ROW_TILE)
    col = tl.arange(0, 32)
    axis = tl.where((col % 3 == 2) & (col < WIDTH_LIMIT), 2, tl.where((col % 3 == 1) & (col < HEIGHT_LIMIT), 1, 0))
    stride = 0 if BROADCAST_AXIS else axis_stride
    position = tl.load(
        positions + row[:, None] * ROW_STRIDE + axis[None, :] * stride,
        row[:, None] < rows,
        other=0,
    ).to(tl.float32)
    inverse = tl.load(frequency + col)
    tl.store(phase + row[:, None] * 32 + col[None, :], position * inverse[None, :], row[:, None] < rows)


def make_indexpool_rope_factors(positions, theta, rotary_dim, sections, interleaved, stream):
    if (
        positions.device.type != "npu"
        or positions.dtype not in (torch.int32, torch.int64)
        or rotary_dim != 64
        or not 0 < positions.shape[-1] <= 4096
        or not (positions.ndim == 2 and positions.shape[0] == 3 and interleaved and sections)
    ):
        return _make_factors(positions, theta, rotary_dim, sections, interleaved, stream)
    frequency = rope_constants(positions.device, stream, theta, rotary_dim, sections, interleaved)[0]
    rows = positions.shape[-1]
    phase = torch.empty((rows, 32), dtype=torch.float32, device=positions.device)
    tile = 32
    axis_stride = positions.stride(0)
    _index_pool_rope_phase[(triton.cdiv(rows, tile),)](
        positions,
        frequency,
        phase,
        rows,
        positions.stride(-1),
        axis_stride,
        sections[1] * 3,
        sections[2] * 3,
        tile,
        BROADCAST_AXIS=axis_stride == 0,
    )
    return phase.cos(), phase.sin()


@triton.jit(do_not_specialize=["Rows", "Start"])
def _index_pool_rotate_rows(
    Vectors,
    Cos,
    Sin,
    Out,
    Rows,
    Heads: tl.constexpr,
    Start,
    Step: tl.constexpr,
    Block: tl.constexpr,
    GroupMap,
    HistoryCos,
    HistorySin,
    MAPPED: tl.constexpr,
    WITH_HISTORY: tl.constexpr,
    NormWeight,
    NormInverse,
    APPLY_NORM: tl.constexpr,
):
    row = tl.program_id(0) * Block + tl.arange(0, Block)
    col = tl.arange(0, 64)
    angle = tl.arange(0, 32)
    base = row[:, None] * 128
    mask = row[:, None] < Rows
    rope = tl.load(Vectors + base + 64 + col[None, :], mask, other=0).to(tl.float32)
    if APPLY_NORM:
        inverse = tl.load(NormInverse + row, row < Rows, other=0)
        rotary_weight = tl.load(NormWeight + 64 + col)
        rope = (rope * inverse[:, None]) * rotary_weight[None, :]
        rope = tl.cast(rope, tl.bfloat16, fp_downcast_rounding="rtne").to(tl.float32)
    even, odd = tl.split(tl.reshape(rope, (Block, 32, 2)))
    if MAPPED:
        pos = tl.load(GroupMap + row, row < Rows, other=0)
    else:
        pos = Start + row // Heads * Step
    if WITH_HISTORY and tl.min(pos, axis=0) < 0:
        # Ascend can gather both tables before selecting by sign. Redirect
        # inactive rows to row zero in each table before forming pointers.
        is_history = pos[:, None] < 0
        offset = tl.maximum(pos, 0)[:, None] * 32 + angle[None, :]
        history_offset = tl.maximum(-1 - pos, 0)[:, None] * 32 + angle[None, :]
        cos = tl.load(Cos + offset, mask, other=0)
        sin = tl.load(Sin + offset, mask, other=0)
        old_cos = tl.load(HistoryCos + history_offset, mask, other=0)
        old_sin = tl.load(HistorySin + history_offset, mask, other=0)
        cos = tl.where(is_history, old_cos, cos)
        sin = tl.where(is_history, old_sin, sin)
    else:
        offset = pos[:, None] * 32 + angle[None, :]
        cos = tl.load(Cos + offset, mask, other=0)
        sin = tl.load(Sin + offset, mask, other=0)
    even_rotated = even * cos - odd * sin
    odd_rotated = odd * cos + even * sin
    nope = tl.load(Vectors + base + col[None, :], mask, other=0)
    if APPLY_NORM:
        nope_weight = tl.load(NormWeight + col)
        nope = (nope * inverse[:, None]) * nope_weight[None, :]
    tl.store(Out + base + col[None, :], nope, mask)
    tl.store(Out + base + 64 + angle[None, :], even_rotated, mask)
    tl.store(Out + base + 96 + angle[None, :], odd_rotated, mask)


def apply_indexpool_rope_factors(
    vectors, factors, start=0, step=1, *, group_map=None, history_factors=None, normalization=None
):
    out = torch.empty_like(vectors) if normalization is None else torch.empty_like(vectors, dtype=torch.bfloat16)
    heads = vectors.shape[1] if vectors.ndim == 3 else 1
    rows = vectors.shape[0] * heads
    block = 128 if rows >= 32768 else 32
    _index_pool_rotate_rows[(triton.cdiv(rows, block),)](
        vectors,
        *factors,
        out,
        rows,
        heads,
        start,
        step,
        block,
        vectors if group_map is None else group_map,
        *(factors if history_factors is None else history_factors),
        group_map is not None,
        history_factors is not None,
        *(normalization if normalization is not None else (vectors, vectors)),
        normalization is not None,
        num_warps=1,
        enable_fp_fusion=False,
    )
    return out


@triton.jit
def _pack_rope_inputs(
    even,
    odd,
    cos,
    sin,
    packed,
    packed_cos,
    packed_sin,
    count,
    heads: tl.constexpr,
    half: tl.constexpr,
    even_row: tl.constexpr,
    even_head: tl.constexpr,
    even_col: tl.constexpr,
    odd_row: tl.constexpr,
    odd_head: tl.constexpr,
    odd_col: tl.constexpr,
    cos_row: tl.constexpr,
    cos_col: tl.constexpr,
    sin_row: tl.constexpr,
    sin_col: tl.constexpr,
    block: tl.constexpr,
):
    i = tl.program_id(0) * block + tl.arange(0, block)
    live = i < count
    col = i % (2 * half)
    head = (i // (2 * half)) % heads
    row = i // (heads * 2 * half)
    lane = col % half
    a = tl.load(even + row * even_row + head * even_head + lane * even_col, live & (col < half), 0)
    b = tl.load(odd + row * odd_row + head * odd_head + lane * odd_col, live & (col >= half), 0)
    tl.store(packed + i, tl.where(col < half, a, b), live)
    c = tl.load(cos + row * cos_row + lane * cos_col, live & (head == 0), 0)
    s = tl.load(sin + row * sin_row + lane * sin_col, live & (head == 0), 0)
    tl.store(packed_cos + row * (2 * half) + col, c, live & (head == 0))
    tl.store(packed_sin + row * (2 * half) + col, s, live & (head == 0))


def pack_rope_inputs(even, odd, cos, sin):
    """Return the same three FP32 concatenations, or None for fallback."""
    if (
        even.device.type != "npu"
        or even.ndim not in (2, 3)
        or odd.shape != even.shape
        or not even.shape[-1]
        or any(t.dtype != torch.float32 or t.device != even.device for t in (even, odd, cos, sin))
    ):
        return None
    rows, half = even.shape[0], even.shape[-1]
    heads = even.shape[1] if even.ndim == 3 else 1
    if not heads:
        return None
    factor_shape = (rows, 1, half) if even.ndim == 3 else (rows, half)
    if cos.shape != factor_shape or sin.shape != factor_shape:
        return None
    packed = torch.empty((*even.shape[:-1], 2 * half), dtype=even.dtype, device=even.device)
    packed_cos = torch.empty((rows, 1, 1, 2 * half), dtype=cos.dtype, device=cos.device)
    packed_sin = torch.empty_like(packed_cos)
    if packed.numel():
        _pack_rope_inputs[(triton.cdiv(packed.numel(), 256),)](
            even,
            odd,
            cos,
            sin,
            packed,
            packed_cos,
            packed_sin,
            packed.numel(),
            heads,
            half,
            even.stride(0),
            even.stride(1) if even.ndim == 3 else 0,
            even.stride(-1),
            odd.stride(0),
            odd.stride(1) if odd.ndim == 3 else 0,
            odd.stride(-1),
            cos.stride(0),
            cos.stride(-1),
            sin.stride(0),
            sin.stride(-1),
            256,
            num_warps=1,
            enable_fp_fusion=False,
        )
    return packed, packed_cos, packed_sin


def pack_indexpool_rope_output(nope, rotary):
    """Write both fields to their final layout with native copy/cast semantics.

    native_indexpool_rope supplies non-rotary and rotated fields;
    the original vector dtype is owned by nope. Keep native conversion when
    copying the FP32 rotary result into the final output's rotary slice.
    """
    prefix_width = nope.shape[-1]
    output = nope.new_empty((*nope.shape[:-1], prefix_width + rotary.shape[-1]))
    output[..., :prefix_width].copy_(nope)
    output[..., prefix_width:].copy_(rotary)
    return output
