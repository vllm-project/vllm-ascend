# SPDX-License-Identifier: Apache-2.0
"""Device-side KV writes and paged attention for small Ascend decode batches."""

import torch
from vllm.triton_utils import tl, triton


@triton.jit
def _write_kv_kernel(
    keys_ptr,
    values_ptr,
    key_cache_ptr,
    value_cache_ptr,
    slots_ptr,
    k0,
    k1,
    k2,
    v0,
    v1,
    v2,
    b0,
    b1,
    b2,
    b3,
    PAGE: tl.constexpr,
    HEADS: tl.constexpr,
    WIDTH: tl.constexpr,
    TILE: tl.constexpr,
):
    row = tl.program_id(0)
    col = tl.program_id(1) * TILE + tl.arange(0, TILE)
    slot = tl.load(slots_ptr + row).to(tl.int64)
    valid = (slot >= 0) & (col < HEADS * WIDTH)
    head, channel = col // WIDTH, col % WIDTH
    k = tl.load(keys_ptr + row * k0 + head * k1 + channel * k2, valid, 0)
    v = tl.load(values_ptr + row * v0 + head * v1 + channel * v2, valid, 0)
    destination = (slot // PAGE) * b0 + (slot % PAGE) * b1 + head * b2 + channel * b3
    tl.store(key_cache_ptr + destination, k, valid)
    tl.store(value_cache_ptr + destination, v, valid)


def write_kv(keys, values, key_cache, value_cache, slots):
    """Write [token, head, width] K/V in place to matching strided cache views.

    The views have shape [page, offset, head, width] and the same strides.
    Negative slots are padded rows and leave the cache untouched.
    """
    rows, heads, width = keys.shape
    _write_kv_kernel[(rows, triton.cdiv(heads * width, 512))](
        keys,
        values,
        key_cache,
        value_cache,
        slots,
        *keys.stride(),
        *values.stride(),
        *key_cache.stride(),
        key_cache.shape[1],
        heads,
        width,
        512,
        num_warps=4,
    )


@triton.jit
def _decode_part_kernel(
    q_ptr,
    relative_ptr,
    key_cache_ptr,
    value_cache_ptr,
    positions_ptr,
    slots_ptr,
    requests_ptr,
    blocks_ptr,
    parts_ptr,
    q0,
    q1,
    q2,
    r0,
    r1,
    r2,
    k0,
    k1,
    k2,
    k3,
    table_stride,
    PAGE: tl.constexpr,
    HEADS: tl.constexpr,
    REPEATS: tl.constexpr,
    WIDTH: tl.constexpr,
    REL: tl.constexpr,
    WINDOW: tl.constexpr,
    SPLITS: tl.constexpr,
    TILE_K: tl.constexpr,
    SCALE: tl.constexpr,
):
    query = tl.program_id(0)
    split = tl.program_id(1)
    row, head = query // HEADS, query % HEADS
    request = tl.load(requests_ptr + row).to(tl.int64)
    position = tl.load(positions_ptr + row)
    slot = tl.load(slots_ptr + row)
    first = tl.maximum(position - WINDOW + 1, 0) if WINDOW else 0
    key_pos = first + split * TILE_K + tl.arange(0, TILE_K)
    valid = (slot >= 0) & (key_pos <= position)
    page = tl.load(blocks_ptr + request * table_stride + key_pos // PAGE, valid, 0).to(tl.int64)
    channel = tl.arange(0, WIDTH)
    addresses = page * k0 + (key_pos % PAGE) * k1 + (head // REPEATS) * k2
    cache_offset = addresses[:, None] + channel[None, :] * k3
    keys = tl.load(key_cache_ptr + cache_offset, valid[:, None], 0).to(tl.float32)
    query_vec = tl.load(q_ptr + row * q0 + head * q1 + channel * q2).to(tl.float32)
    distance = position - key_pos
    bias = tl.load(relative_ptr + row * r0 + head * r1 + distance * r2, valid & (distance < REL), 0).to(tl.float32)
    score = tl.sum(keys * query_vec[None, :], axis=1) * SCALE + bias
    score = tl.where(valid, score, -1.0e30)
    maximum = tl.max(score, axis=0)
    weight = tl.where(valid, tl.exp(score - maximum), 0.0)
    values = tl.load(value_cache_ptr + cache_offset, valid[:, None], 0).to(tl.float32)
    mixed = tl.sum(weight[:, None] * values, axis=0)
    part = parts_ptr + (query * SPLITS + split) * (WIDTH + 2)
    tl.store(part + channel, mixed)
    tl.store(part + WIDTH, maximum)
    tl.store(part + WIDTH + 1, tl.sum(weight, axis=0))


@triton.jit
def _decode_join_kernel(
    parts_ptr,
    gate_ptr,
    sinks_ptr,
    output_ptr,
    g0,
    g1,
    s0,
    s1,
    o0,
    o1,
    HEADS: tl.constexpr,
    WIDTH: tl.constexpr,
    SPLITS: tl.constexpr,
    TILE_S: tl.constexpr,
):
    query = tl.program_id(0)
    row, head = query // HEADS, query % HEADS
    channel = tl.arange(0, WIDTH)
    split = tl.arange(0, TILE_S)
    part = parts_ptr + (query * SPLITS + split) * (WIDTH + 2)
    sink = tl.load(sinks_ptr + row * s0 + head * s1).to(tl.float32)
    maxima = tl.load(part + WIDTH, split < SPLITS, -1.0e30)
    denom = tl.load(part + WIDTH + 1, split < SPLITS, 0)
    largest = tl.maximum(tl.max(maxima, axis=0), sink)
    scale = tl.exp(maxima - largest)
    total = tl.sum(denom * scale, axis=0) + tl.exp(sink - largest)
    weighted = tl.load(part[:, None] + channel[None, :], (split < SPLITS)[:, None], 0)
    value = tl.sum(weighted * scale[:, None], axis=0) / total
    index = head * WIDTH + channel
    gate_value = tl.load(gate_ptr + row * g0 + index * g1).to(tl.float32)
    tl.store(output_ptr + row * o0 + index * o1, value * tl.sigmoid(gate_value))


def decode(
    q, relative, gate, sinks, key_cache, value_cache, positions, slots, requests, blocks, context, window, scale, output
):
    """Decode into the caller's output using matching strided K/V views.

    Queries are [token, head, width]. Attention accumulates in FP32 and
    stores in the output dtype. The caller bounds context and selects the
    eager path for ineligible inputs.
    """
    rows, heads, width = q.shape
    tile = 64
    splits = triton.cdiv(min(context, window) if window else context, tile)
    parts = torch.empty((rows * heads, splits, width + 2), device=q.device, dtype=torch.float32)
    _decode_part_kernel[(rows * heads, splits)](
        q,
        relative,
        key_cache,
        value_cache,
        positions,
        slots,
        requests,
        blocks,
        parts,
        *q.stride(),
        *relative.stride(),
        *key_cache.stride(),
        blocks.stride(0),
        key_cache.shape[1],
        heads,
        heads // key_cache.shape[2],
        width,
        relative.shape[-1],
        window,
        splits,
        tile,
        scale,
        num_warps=4,
        enable_fp_fusion=False,
    )
    _decode_join_kernel[(rows * heads,)](
        parts,
        gate,
        sinks,
        output,
        *gate.stride(),
        *sinks.stride(),
        *output.stride(),
        heads,
        width,
        splits,
        triton.next_power_of_2(splits),
        num_warps=4,
        enable_fp_fusion=False,
    )
