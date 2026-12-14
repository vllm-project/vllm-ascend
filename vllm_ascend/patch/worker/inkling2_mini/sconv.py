# SPDX-License-Identifier: Apache-2.0
"""Fuse the Ascend eager short-convolution arithmetic for decode and prefill batches."""

import torch
from vllm.triton_utils import tl, triton


@triton.jit
def _short_conv_decode_kernel(
    x_ptr,
    weights_ptr,
    dynamic_ptr,
    cache_ptr,
    positions_ptr,
    blocks_ptr,
    requests_ptr,
    slots_ptr,
    starts_ptr,
    addend_ptr,
    residual_ptr,
    output_ptr,
    sx0,
    sw0,
    sw1,
    sd0,
    sc0,
    sc1,
    sc2,
    sb0,
    N: tl.constexpr,
    C: tl.constexpr,
    WIDTH: tl.constexpr,
    OFFSET: tl.constexpr,
    W: tl.constexpr,
    SCALE: tl.constexpr,
    DYNAMIC: tl.constexpr,
    ADDEND: tl.constexpr,
    RESIDUAL: tl.constexpr,
    TILE: tl.constexpr,
):
    row = tl.program_id(0)
    col = tl.program_id(1) * TILE + tl.arange(0, TILE)
    head = col // WIDTH
    channel = head * sc1 + OFFSET + col % WIDTH
    valid_col = col < C
    pos = tl.load(positions_ptr + row)
    slot = tl.load(slots_ptr + row).to(tl.int64)
    request = tl.load(requests_ptr + row)
    start = tl.load(starts_ptr + row)
    current = tl.load(x_ptr + row * sx0 + col, valid_col, 0)
    acc = current.to(tl.float32)
    for lag in tl.static_range(W):
        prior = pos - lag
        cached = row - lag < start
        valid = (slot >= 0) & (prior >= 0)
        previous_block = tl.load(blocks_ptr + request * sb0 + tl.maximum(prior, 0) // N, cached & valid, 0).to(tl.int64)
        past = tl.load(
            cache_ptr + previous_block * sc0 + (tl.maximum(prior, 0) % N) * sc2 + channel,
            valid_col & cached & valid,
            0,
        ).to(tl.float32)
        recent = tl.load(x_ptr + tl.maximum(row - lag, 0) * sx0 + col, valid_col & ~cached & valid, 0).to(tl.float32)
        if DYNAMIC:
            tap = tl.load(weights_ptr + lag * sw0 + col * sw1, valid_col, 0).to(tl.float32)
            delta = tl.load(dynamic_ptr + row * sd0 + head * W + lag, valid_col, 0)
            tap = tap + delta.to(tl.float32)
        else:
            tap = tl.load(weights_ptr + col * sw0 + (W - 1 - lag) * sw1, valid_col, 0)
            tap = tap.to(tl.float32)
        acc = acc + tl.where(cached, past, recent) * tap
    value = (acc * SCALE).to(x_ptr.dtype.element_ty)
    if ADDEND:
        extra = tl.load(addend_ptr + row * C + col, valid_col, 0).to(tl.float32)
        if RESIDUAL:
            extra = tl.load(residual_ptr + row * C + col, valid_col, 0).to(tl.float32) + extra
        value = (value.to(tl.float32) + extra).to(x_ptr.dtype.element_ty)
    tl.store(
        cache_ptr + (tl.maximum(slot, 0) // N) * sc0 + (tl.maximum(slot, 0) % N) * sc2 + channel,
        current,
        valid_col & (slot >= 0),
    )
    tl.store(output_ptr + row * C + col, value, valid_col)


@triton.jit(do_not_specialize=["ROWS"])
def _short_conv_prefill_kernel(
    x_ptr,
    weights_ptr,
    dynamic_ptr,
    cache_ptr,
    positions_ptr,
    blocks_ptr,
    requests_ptr,
    slots_ptr,
    starts_ptr,
    addend_ptr,
    residual_ptr,
    output_ptr,
    sx0,
    sw0,
    sw1,
    sd0,
    sc0,
    sc1,
    sc2,
    sb0,
    N: tl.constexpr,
    C: tl.constexpr,
    WIDTH: tl.constexpr,
    OFFSET: tl.constexpr,
    W: tl.constexpr,
    SCALE: tl.constexpr,
    DYNAMIC: tl.constexpr,
    ADDEND: tl.constexpr,
    RESIDUAL: tl.constexpr,
    TILE: tl.constexpr,
    ROWS,
    RTILE: tl.constexpr,
):
    row = (tl.program_id(0) * RTILE + tl.arange(0, RTILE))[:, None]
    col = (tl.program_id(1) * TILE + tl.arange(0, TILE))[None, :]
    valid_row = row < ROWS
    head = col // WIDTH
    channel = head * sc1 + OFFSET + col % WIDTH
    valid_col = (col < C) & valid_row
    pos = tl.load(positions_ptr + row, valid_row, 0)
    slot = tl.load(slots_ptr + row, valid_row, 0).to(tl.int64)
    request = tl.load(requests_ptr + row, valid_row, 0)
    start = tl.load(starts_ptr + row, valid_row, 0)
    current = tl.load(x_ptr + row * sx0 + col, valid_col, 0)
    acc = current.to(tl.float32)
    for lag in tl.static_range(W):
        prior = pos - lag
        cached = row - lag < start
        valid = valid_row & (slot >= 0) & (prior >= 0)
        previous_block = tl.load(blocks_ptr + request * sb0 + tl.maximum(prior, 0) // N, cached & valid, 0).to(tl.int64)
        past = tl.load(
            cache_ptr + previous_block * sc0 + (tl.maximum(prior, 0) % N) * sc2 + channel,
            valid_col & cached & valid,
            0,
        ).to(tl.float32)
        recent = tl.load(x_ptr + tl.maximum(row - lag, 0) * sx0 + col, valid_col & ~cached & valid, 0).to(tl.float32)
        if DYNAMIC:
            tap = tl.load(weights_ptr + lag * sw0 + col * sw1, col < C, 0).to(tl.float32)
            delta = tl.load(dynamic_ptr + row * sd0 + head * W + lag, valid_col, 0)
            tap = tap + delta.to(tl.float32)
        else:
            tap = tl.load(weights_ptr + col * sw0 + (W - 1 - lag) * sw1, col < C, 0)
            tap = tap.to(tl.float32)
        acc = acc + tl.where(cached, past, recent) * tap
    value = (acc * SCALE).to(x_ptr.dtype.element_ty)
    if ADDEND:
        extra = tl.load(addend_ptr + row * C + col, valid_col, 0).to(tl.float32)
        if RESIDUAL:
            extra = tl.load(residual_ptr + row * C + col, valid_col, 0).to(tl.float32) + extra
        value = (value.to(tl.float32) + extra).to(x_ptr.dtype.element_ty)
    tl.store(
        cache_ptr + (tl.maximum(slot, 0) // N) * sc0 + (tl.maximum(slot, 0) % N) * sc2 + channel,
        current,
        valid_col & (slot >= 0),
    )
    tl.store(output_ptr + row * C + col, value, valid_col)


def install():
    from vllm.models.inkling2.nvidia import sconv
    from vllm.models.inkling2.nvidia.ops import conv_mix

    from . import eager

    reference = eager.short_conv

    def short_conv(
        x,
        weight,
        cache,
        pos,
        blocks,
        seq,
        slots,
        starts,
        offset,
        width,
        addend=None,
        residual=None,
        out=None,
        dynamic=None,
    ):
        """Apply static or dynamic short convolution and update paged state.

        The fast path uses unit channel strides and contiguous optional
        operands. It accumulates in FP32. Unsupported shapes and strides
        delegate to the eager implementation before writing either buffer.
        """
        if (
            x.ndim != 2
            or 16 < x.shape[0] <= 32
            or x.shape[0] > 2048
            or x.stride(1) != 1
            or cache.stride(-1) != 1
            or (dynamic is not None and dynamic.stride(-1) != 1)
            or any(t is not None and not t.is_contiguous() for t in (addend, residual, out))
        ):
            return reference(
                x,
                weight,
                cache,
                pos,
                blocks,
                seq,
                slots,
                starts,
                offset,
                width,
                addend,
                residual,
                out,
                dynamic,
            )
        if out is None:
            out = torch.empty_like(x, memory_format=torch.contiguous_format)
        tokens, channels = x.shape
        taps = weight.shape[0 if dynamic is not None else 1]
        tile = 512
        args = (
            x,
            weight,
            dynamic if dynamic is not None else weight,
            cache,
            pos,
            blocks,
            seq,
            slots,
            starts,
            addend if addend is not None else x,
            residual if residual is not None else x,
            out,
            x.stride(0),
            *weight.stride(),
            0 if dynamic is None else dynamic.stride(0),
            *cache.stride()[:3],
            blocks.stride(0),
            cache.shape[2],
            channels,
            width,
            offset,
            taps,
            (taps * (2 if dynamic is not None else 1) + 1) ** -0.5,
            dynamic is not None,
            addend is not None,
            residual is not None,
            tile,
        )
        if tokens <= 16:
            _short_conv_decode_kernel[(tokens, triton.cdiv(channels, tile))](*args, num_warps=4, enable_fp_fusion=False)
        else:
            row_tile = 8 if dynamic is None else 1
            _short_conv_prefill_kernel[(triton.cdiv(tokens, row_tile), triton.cdiv(channels, tile))](
                *args, tokens, row_tile, num_warps=4, enable_fp_fusion=False
            )
        return out

    eager.short_conv = short_conv
    sconv.short_conv = short_conv
    conv_mix.short_conv = short_conv
