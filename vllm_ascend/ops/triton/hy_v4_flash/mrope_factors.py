# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""HY4 Flash mrope factors."""

from __future__ import annotations

import torch
from vllm.triton_utils import tl, triton


@triton.jit
def has_prefill_rope_row(linear, req, is_prefill):
    if linear is not None:
        is_prefill = is_prefill & (tl.load(linear + req) == 0)
    return is_prefill


@triton.jit
def prefill_rope_position(row, absolute, delta, mask, use_table):
    if use_table:
        pos = tl.load(row + tl.maximum(absolute, 0), mask=mask, other=0).to(tl.int64)
    else:
        pos = absolute.to(tl.int64) + delta
    return pos


@triton.jit(do_not_specialize=["rows"])
def _gather_mrope_factors(
    cache,
    positions,
    cosine,
    sine,
    rows,
    POS_SIZE: tl.constexpr,
    POS_AXIS: tl.constexpr,
    POS_ROW: tl.constexpr,
    HEIGHT_BITS: tl.constexpr,
    WIDTH_BITS: tl.constexpr,
    BLOCK: tl.constexpr,
    PROLOG: tl.constexpr,
):
    row = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    lane = tl.arange(0, 64)
    # Prolog rotates split halves, while prefill rotates adjacent pairs.
    channel = lane % 32 if PROLOG else lane // 2
    hbits = tl.full((), HEIGHT_BITS, tl.uint32)
    wbits = tl.full((), WIDTH_BITS, tl.uint32)
    axis = ((hbits >> channel) & 1) + 2 * ((wbits >> channel) & 1)
    position = tl.load(positions + axis[None, :] * POS_AXIS + row[:, None] * POS_ROW, row[:, None] < rows, other=0)
    position = tl.where(position < 0, position + POS_SIZE, position).to(tl.int32)
    if PROLOG:
        position = tl.where((position >= 0) & (position < POS_SIZE), position, 0)
    index = position * 64 + channel[None, :]
    cos = tl.load(cache + index, row[:, None] < rows, other=0)
    sin = tl.load(cache + index + 32, row[:, None] < rows, other=0)
    offset = row[:, None] * 64 + lane[None, :]
    tl.store(cosine + offset, cos, row[:, None] < rows)
    tl.store(sine + offset, sin, row[:, None] < rows)


def mrope_channel_bits(section):
    return tuple(sum(1 << col for col in range(32) if col % 3 == axis and col < section[axis] * 3) for axis in (1, 2))


def gather_mrope_factors(cache, positions, channel_bits, *, prolog=False):
    """Gather adjacent pairs for prefill or repeated halves for SWA Prolog."""
    rows = positions.shape[1]
    cosine = torch.empty((1, rows, 1, 64), dtype=cache.dtype, device=cache.device)
    sine = torch.empty_like(cosine)
    block = 16
    _gather_mrope_factors[(triton.cdiv(rows, block),)](
        cache,
        positions,
        cosine,
        sine,
        rows,
        cache.shape[0],
        *positions.stride(),
        *channel_bits,
        block,
        prolog,
    )
    if prolog:
        return cosine.view(rows, 64), sine.view(rows, 64)
    return cosine, sine
