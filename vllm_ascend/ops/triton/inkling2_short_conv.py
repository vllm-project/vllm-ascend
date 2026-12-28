# SPDX-License-Identifier: Apache-2.0
"""Paged short convolution for Inkling 2 Mini."""

from vllm.triton_utils import tl, triton


@triton.jit
def _paged_short_conv_kernel(
    x_ptr,
    weights_ptr,
    dynamic_ptr,
    cache_ptr,
    positions_ptr,
    blocks_ptr,
    requests_ptr,
    slots_ptr,
    starts_ptr,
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
    TILE: tl.constexpr,
):
    row = tl.program_id(0)
    col = tl.program_id(1) * TILE + tl.arange(0, TILE)
    head = col // WIDTH
    channel = head * sc1 + OFFSET + col % WIDTH
    valid_col = col < C
    pos = tl.load(positions_ptr + row)
    request = tl.load(requests_ptr + row)
    slot = tl.load(slots_ptr + row, request >= 0, -1).to(tl.int64)
    start = tl.load(starts_ptr + row)
    current = tl.load(x_ptr + row * sx0 + col, valid_col, 0)
    acc = current.to(tl.float32)
    for i in tl.static_range(W):
        lag = i if DYNAMIC else W - 1 - i
        prior = pos - lag
        cached = row - lag < start
        valid = (request >= 0) & (prior >= 0)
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
    tl.store(
        cache_ptr + (tl.maximum(slot, 0) // N) * sc0 + (tl.maximum(slot, 0) % N) * sc2 + channel,
        current,
        valid_col & (slot >= 0),
    )
    tl.store(output_ptr + row * C + col, value, valid_col)


def paged_short_conv(x, weight, cache, pos, blocks, seq, slots, starts, offset, width, out, dynamic=None):
    """Apply short convolution and update one stream of the paged BF16 cache.

    Inputs and outputs have unit channel stride.
    Static taps are [channels, taps], dynamic base taps [taps, channels].
    Accumulate in FP32 in native order. Negative slots skip writes.
    """
    tokens, channels = x.shape
    if not tokens:
        return
    taps = weight.shape[0 if dynamic is not None else 1]
    _paged_short_conv_kernel[(tokens, triton.cdiv(channels, 512))](
        x,
        weight,
        dynamic if dynamic is not None else weight,
        cache,
        pos,
        blocks,
        seq,
        slots,
        starts,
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
        512,
        num_warps=4,
        enable_fp_fusion=False,
    )
