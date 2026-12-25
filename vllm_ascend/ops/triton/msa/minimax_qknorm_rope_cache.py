# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.
"""MiniMax-M3 QK normalization, NeoX RoPE and paged cache insertion.

Packed or separate main/index projections produce Q and index Q. Programs
process tokens cyclically and reuse FP32 Gemma normalization scales. All
input rows produce queries; only actual tokens with nonnegative slots
write K/V or index K into their independent paged caches. Long compact
prefills batch the final FP4 stores across multiple tokens.
"""

import torch
from vllm.triton_utils import tl, triton

from vllm_ascend.ops.triton.msa.msa_m3_compact_a8c4_cache import (
    A8C4_HEAD_DIM,
    A8C4_TOKENS_PER_PAGE,
    COMPACT_A8C4_PHYSICAL_HEAD_SIZE,
    _store_fp4,
    _store_prefill_fp4_kernel,
)
from vllm_ascend.ops.triton.triton_utils import (
    extract_slice,
    get_vectorcore_num,
    init_device_properties_triton,
    insert_slice,
)

FP8_E4M3_MAX = 448.0
# The live FP32 Q tile is capped at 32 KiB to leave UB space for
# the reductions, rotary halves and cache conversion intermediates.
_QUERY_ROWS = 4
_QUERY_ROWS_TL = tl.constexpr(_QUERY_ROWS)
# Graph replay only starts to benefit once at least eight tiles are active.
_MIN_DECODE_ROWS = 8 * _QUERY_ROWS
_MAX_QUERY_TILE_BYTES = 32 * 1024
# (KV rows, minimum prompt length). Quantization amortizes the extra
# tiling checks earlier, but also requires a smaller live KV tile.
_C8_PREFILL = (16, 1280)
_BF16_PREFILL = (32, 3584)


@triton.jit(do_not_specialize=["num_tokens"])
def _scatter_fp8_bnbd_kernel(
    key,
    value,
    k_cache,
    v_cache,
    slots,
    num_tokens,
    HEADS: tl.constexpr,
    K0: tl.constexpr,
    K1: tl.constexpr,
    V0: tl.constexpr,
    V1: tl.constexpr,
    KP: tl.constexpr,
    VP: tl.constexpr,
):
    h = tl.arange(0, HEADS)[:, None]
    d = tl.arange(0, 128)[None, :]
    for i in range(tl.program_id(0).to(tl.int64), num_tokens, tl.num_programs(0).to(tl.int64)):
        slot = tl.load(slots + i).to(tl.int64)
        if slot >= 0:
            page = slot // 128
            offset = (h * 128 + slot % 128) * 128 + d
            tl.store(k_cache + page * KP + offset, tl.load(key + i * K0 + h * K1 + d))
            tl.store(v_cache + page * VP + offset, tl.load(value + i * V0 + h * V1 + d))


def scatter_fp8_bnbd(key, value, views, slots):
    """Copy native E4M3 bytes into the same head-major pages as the fused writer."""
    k, v = views
    if (
        key.shape != value.shape
        or key.ndim != 3
        or key.shape[1:] != (k.shape[1], 128)
        or key.dtype != torch.float8_e4m3fn
        or value.dtype != key.dtype
        or key.stride(-1) != 1
        or value.stride(-1) != 1
        or slots.ndim != 1
        or not slots.is_contiguous()
        or slots.numel() > key.shape[0]
        or slots.dtype not in (torch.int32, torch.int64)
        or not (key.device == value.device == k.device == v.device == slots.device)
    ):
        raise ValueError("Expected FP8 [tokens, heads, 128] K/V and one slot per active token")
    if slots.numel():
        init_device_properties_triton()
        _scatter_fp8_bnbd_kernel[(min(slots.numel(), get_vectorcore_num()),)](
            key.view(torch.uint8),
            value.view(torch.uint8),
            k.view(torch.uint8),
            v.view(torch.uint8),
            slots,
            slots.numel(),
            key.shape[1],
            *key.stride()[:2],
            *value.stride()[:2],
            k.stride(0),
            v.stride(0),
        )


@triton.jit
def _norm_rope_with_scale(
    input_ptr,
    scale,
    cos_sin_ptr,
    HEADS: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    ROTARY_DIM: tl.constexpr,
    EPS: tl.constexpr,
):
    cols = tl.arange(0, HEAD_DIM)
    heads = tl.arange(0, HEADS)
    x = tl.load(input_ptr + heads[:, None] * HEAD_DIM + cols[None, :]).to(tl.float32)
    x = x * tl.rsqrt(tl.sum(x * x, 1) / HEAD_DIM + EPS)[:, None] * scale
    x = x.to(input_ptr.dtype.element_ty).to(tl.float32)
    half: tl.constexpr = ROTARY_DIM // 2
    cos = tl.load(cos_sin_ptr + tl.arange(0, half)).to(tl.float32)
    sin = tl.load(cos_sin_ptr + half + tl.arange(0, half)).to(tl.float32)
    a = extract_slice(x, (0, 0), (HEADS, half), (1, 1))
    b = extract_slice(x, (0, half), (HEADS, half), (1, 1))
    x = insert_slice(x, a * cos[None, :] - b * sin[None, :], (0, 0), (HEADS, half), (1, 1))
    x = insert_slice(x, b * cos[None, :] + a * sin[None, :], (0, half), (HEADS, half), (1, 1))
    return x


@triton.jit
def _pack_mxfp4_rows(iqk, ROWS: tl.constexpr, DECODE: tl.constexpr = False):
    # Reproduce scale_alg=0 on the BF16-rounded post-RoPE rows, 4 groups per head.
    bits = iqk.to(tl.bfloat16).to(tl.float32).to(tl.int32, bitcast=True).reshape(ROWS * 4, 32) >> 16
    magnitude = bits & 32767
    exponent = tl.max(magnitude, 1) >> 7
    scale = tl.where(exponent == 255, 255, tl.maximum(exponent - 2, 0))
    # Normal E2M1: keep one mantissa bit, rounding ties to even. Handle 0 and 0.5 separately.
    # In BF16 exponent units (128), 64 and -128 are the 0.75 and 0.25 rounding boundaries.
    centered = magnitude - (scale[:, None] << 7) + 128
    code = tl.minimum((centered + 31 + ((centered >> 6) & 1)) >> 6, 7)
    code = tl.where(centered < 128, (centered > -128).to(tl.int32) + (centered >= 64).to(tl.int32), code)
    if DECODE:
        # Preserve native DynamicMxQuant on padded decode batches. Scale zero emits
        # signed zero. Subnormal BF16 lanes have no implicit leading bit.
        tiny = tl.where(
            scale[:, None] == 1,
            (magnitude > 32).to(tl.int32) + (magnitude >= 96).to(tl.int32),
            ((scale[:, None] == 2) & (magnitude > 64)).to(tl.int32),
        )
        code = tl.where((scale[:, None] == 0) | (magnitude < 128), tiny, code)
    code = tl.where(scale[:, None] == 255, 0, code | ((bits >> 12) & 8))
    low, high = tl.split(code.reshape(ROWS * 64, 2))
    data = (low | (high << 4)).to(tl.uint8)
    return data, scale


@triton.jit
def _store_mxfp4_index_tile(
    index_packed,
    cos_sin,
    positions,
    iqk_scale,
    q_out,
    q_scales,
    k_out,
    k_scales,
    index_slots,
    start,
    num_tokens,
    num_slots,
    INDEX_STRIDE: tl.constexpr,
    OFFSET: tl.constexpr,
    POS_STRIDE: tl.constexpr,
    CS_STRIDE: tl.constexpr,
    EPS: tl.constexpr,
    TILE: tl.constexpr,
):
    # Each token has one index Q and one index K head. Rotate the first 64 lanes.
    tokens = start + tl.arange(0, TILE)
    valid = tokens < num_tokens
    token = start + tl.arange(0, TILE * 2) // 2
    head = tl.arange(0, TILE * 2) % 2
    pos = tl.load(positions + token * POS_STRIDE, token < num_tokens, other=0).to(tl.int64)
    cols = tl.arange(0, 128)
    ptr = index_packed + token[:, None] * INDEX_STRIDE + OFFSET + head[:, None] * 128 + cols[None, :]
    rows = tl.load(ptr, token[:, None] < num_tokens, other=0.0).to(tl.float32)
    gain = tl.broadcast_to(iqk_scale[None, :, :], (TILE, 2, 128)).reshape(TILE * 2, 128)
    rows = rows * tl.rsqrt(tl.sum(rows * rows, 1) / 128 + EPS)[:, None] * gain
    rows = rows.to(tl.bfloat16).to(tl.float32)
    cs = cos_sin + pos[:, None] * CS_STRIDE + tl.arange(0, 32)[None, :]
    co = tl.load(cs).to(tl.float32)
    si = tl.load(cs + 32).to(tl.float32)
    first = extract_slice(rows, (0, 0), (TILE * 2, 32), (1, 1))
    second = extract_slice(rows, (0, 32), (TILE * 2, 32), (1, 1))
    iqk = insert_slice(rows, first * co - second * si, (0, 0), (TILE * 2, 32), (1, 1))
    iqk = insert_slice(iqk, second * co + first * si, (0, 32), (TILE * 2, 32), (1, 1))
    data, scale = _pack_mxfp4_rows(iqk, TILE * 2)
    data = data.reshape(TILE, 128)
    scales = scale.to(tl.uint8).reshape(TILE, 8)
    byte = tl.arange(0, 64)
    group = tl.arange(0, 4)
    tl.store(
        q_out + tokens[:, None] * 64 + byte[None, :], extract_slice(data, (0, 0), (TILE, 64), (1, 1)), valid[:, None]
    )
    tl.store(
        q_scales + tokens[:, None] * 4 + group[None, :],
        extract_slice(scales, (0, 0), (TILE, 4), (1, 1)),
        valid[:, None],
    )
    target = tl.load(index_slots + tokens, tokens < num_slots, other=-1).to(tl.int64)
    tl.store(
        k_out + target[:, None] * 64 + byte[None, :],
        extract_slice(data, (0, 64), (TILE, 64), (1, 1)),
        target[:, None] >= 0,
    )
    tl.store(
        k_scales + target[:, None] * 4 + group[None, :],
        extract_slice(scales, (0, 4), (TILE, 4), (1, 1)),
        target[:, None] >= 0,
    )


# Request-dependent bounds must not specialize on their value or alignment.
# Head dimensions and layout strides below are fixed for a warmed deployment.
@triton.jit
def _quantize_int8(x, scale):
    q = tl.extra.cann.libdevice.nearbyint(tl.div_rn(x, scale))
    return tl.minimum(tl.maximum(q, -127.0), 127.0).to(tl.int8)


@triton.jit
def _quantize_rows(y):
    x = y.to(tl.float32)
    peak = tl.max(tl.abs(x), axis=1)
    scale = tl.where(peak > 0.0, peak * (1.0 / 127.0), 1.0)
    return _quantize_int8(x, scale[:, None]), scale


# Use a contiguous store per valid head for disjoint cache slots.
@triton.jit
def _write_disjoint_rows(
    key_ptr,
    value_ptr,
    scale_ptr,
    slot_ptr,
    base,
    key,
    value,
    scale,
    ROWS: tl.constexpr,
    PAGE_SIZE: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    CACHE_PAGE_STRIDE: tl.constexpr,
    SCALE_PAGE_STRIDE: tl.constexpr,
    actual=None,
):
    # A masked 2-D scatter serializes individual elements on A3. Write one
    # contiguous head per valid slot, including tiles crossing a page boundary.
    cols = tl.arange(0, HEAD_DIM)
    for i in range(0, ROWS):
        if actual is None:
            slot_id = tl.load(slot_ptr + base + i).to(tl.int32)
        else:
            slot_id = tl.load(slot_ptr + base + i, base + i < actual, other=-1).to(tl.int32)
        if slot_id >= 0:
            offset = slot_id // PAGE_SIZE * CACHE_PAGE_STRIDE + slot_id % PAGE_SIZE * HEAD_DIM
            tl.store(key_ptr + offset + cols[None, :], extract_slice(key, (i, 0), (1, HEAD_DIM), (1, 1)))
            if value_ptr is not None:
                tl.store(value_ptr + offset + cols[None, :], extract_slice(value, (i, 0), (1, HEAD_DIM), (1, 1)))
            if scale_ptr is not None:
                dst = slot_id // PAGE_SIZE * SCALE_PAGE_STRIDE + slot_id % PAGE_SIZE
                tl.store(scale_ptr + dst + tl.arange(0, 1), extract_slice(scale, (i,), (1,), (1,)))


@triton.jit
def _write_rows(
    key_ptr,
    value_ptr,
    scale_ptr,
    slot_ptr,
    base,
    key,
    value,
    scale,
    ROWS: tl.constexpr,
    PAGE_SIZE: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    CACHE_PAGE_STRIDE: tl.constexpr,
    SCALE_PAGE_STRIDE: tl.constexpr,
    actual=None,
):
    rows = tl.arange(0, ROWS)
    cols = tl.arange(0, HEAD_DIM)
    row = base + rows
    if actual is None:
        slot = tl.load(slot_ptr + row).to(tl.int32)
        first = tl.load(slot_ptr + base).to(tl.int32)
    else:
        slot = tl.load(slot_ptr + row, row < actual, other=-1).to(tl.int32)
        first = tl.load(slot_ptr + base, base < actual, other=-1).to(tl.int32)
        # With Indexer CP the whole tile often belongs to a different rank.
        if tl.max(slot, 0) < 0:
            return
    # Per-block K/V and C8 scales interrupt consecutive rows at page boundaries.
    fast = (first >= 0) & (tl.sum((slot != first + rows).to(tl.int32), 0) == 0)
    if CACHE_PAGE_STRIDE != PAGE_SIZE * HEAD_DIM:
        fast = fast & (first % PAGE_SIZE + ROWS <= PAGE_SIZE)
    if fast:
        start = first // PAGE_SIZE * CACHE_PAGE_STRIDE + first % PAGE_SIZE * HEAD_DIM
        offs = start + rows[:, None] * HEAD_DIM + cols[None, :]
        tl.store(key_ptr + offs, key)
        if value_ptr is not None:
            tl.store(value_ptr + offs, value)
        if scale_ptr is not None:
            tl.store(scale_ptr + first // PAGE_SIZE * SCALE_PAGE_STRIDE + first % PAGE_SIZE + rows, scale)
    else:
        _write_disjoint_rows(
            key_ptr,
            value_ptr,
            scale_ptr,
            slot_ptr,
            base,
            key,
            value,
            scale,
            ROWS,
            PAGE_SIZE,
            HEAD_DIM,
            CACHE_PAGE_STRIDE,
            SCALE_PAGE_STRIDE,
            actual,
        )


@triton.jit
def _tile_cos_sin(cos_sin_ptr, positions_ptr, base, ROWS: tl.constexpr, SCALAR: tl.constexpr, ROTARY_DIM: tl.constexpr):
    half: tl.constexpr = ROTARY_DIM // 2
    lane = tl.arange(0, ROTARY_DIM)
    if SCALAR:
        block = tl.full((ROWS, ROTARY_DIM), 0.0, tl.bfloat16)
        for j in tl.static_range(0, ROWS):
            pos = tl.load(positions_ptr + base + j).to(tl.int32)
            part = tl.load(cos_sin_ptr + pos * ROTARY_DIM + lane)
            block = insert_slice(block, part[None, :], (j, 0), (1, ROTARY_DIM), (1, 1))
    else:
        row = tl.arange(0, ROWS)
        pos = tl.load(positions_ptr + base + row).to(tl.int32)
        first = tl.load(positions_ptr + base).to(tl.int32)
        if tl.sum((pos != first + row).to(tl.int32), 0) == 0:
            block = tl.load(cos_sin_ptr + (first + row[:, None]) * ROTARY_DIM + lane[None, :])
        else:
            block = tl.load(cos_sin_ptr + pos[:, None] * ROTARY_DIM + lane[None, :])
    z = block.to(tl.float32)
    c = extract_slice(z, (0, 0), (ROWS, half), (1, 1))
    s = extract_slice(z, (0, half), (ROWS, half), (1, 1))
    return c, s


@triton.jit
def _rotate_halves(y, c, s, ROWS: tl.constexpr, HEADS: tl.constexpr):
    # Keep the two exact BF16 rounding points around the FP32 rotation.
    half: tl.constexpr = c.shape[1]
    size: tl.constexpr = ROWS * HEADS
    a = extract_slice(y, (0, 0), (size, half), (1, 1)).to(tl.float32)
    b = extract_slice(y, (0, half), (size, half), (1, 1)).to(tl.float32)
    if HEADS == 1:
        lo = a * c - b * s
        hi = b * c + a * s
    else:
        a3 = tl.reshape(a, (ROWS, HEADS, half))
        b3 = tl.reshape(b, (ROWS, HEADS, half))
        lo = tl.reshape(a3 * c[:, None, :] - b3 * s[:, None, :], (size, half))
        hi = tl.reshape(b3 * c[:, None, :] + a3 * s[:, None, :], (size, half))
    return lo.to(tl.bfloat16), hi.to(tl.bfloat16)


@triton.jit
def _qk_tile(
    src,
    dst,
    row,
    weights,
    c,
    s,
    ROWS: tl.constexpr,
    Q_HEADS: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    EPS: tl.constexpr,
    WITH_K: tl.constexpr = True,
):
    # The same projection handles Q-only, K-only and joint QK tiles.
    heads: tl.constexpr = Q_HEADS + WITH_K
    width: tl.constexpr = heads * HEAD_DIM
    raw = tl.load(src + tl.arange(0, width)[None, :])
    x = tl.reshape(raw, (ROWS * heads, HEAD_DIM)).to(tl.float32)
    rms = tl.rsqrt(tl.sum(x * x, 1) / HEAD_DIM + EPS)
    y = tl.reshape(x * rms[:, None], (ROWS, heads, HEAD_DIM)) * weights[None, :, :]
    y = tl.reshape(y.to(tl.bfloat16), (ROWS * heads, HEAD_DIM))
    half: tl.constexpr = c.shape[1]
    lo, hi = _rotate_halves(y, c, s, ROWS, heads)
    y = insert_slice(y, lo, (0, 0), (ROWS * heads, half), (1, 1))
    y = insert_slice(y, hi, (0, half), (ROWS * heads, half), (1, 1))
    y = tl.reshape(y, (ROWS, width))
    if Q_HEADS > 0:
        q = extract_slice(y, (0, 0), (ROWS, Q_HEADS * HEAD_DIM), (1, 1))
        tl.store(dst + row[:, None] * (Q_HEADS * HEAD_DIM) + tl.arange(0, Q_HEADS * HEAD_DIM)[None, :], q)
    if WITH_K:
        return extract_slice(y, (0, Q_HEADS * HEAD_DIM), (ROWS, HEAD_DIM), (1, 1))


@triton.jit
def _qk_weights(q_ptr, k_ptr, HEADS: tl.constexpr, KV_HEADS: tl.constexpr, HEAD_DIM: tl.constexpr):
    col = tl.arange(0, HEAD_DIM)
    wq = tl.load(q_ptr + col).to(tl.float32)
    wk = tl.load(k_ptr + col).to(tl.float32)
    return 1.0 + tl.where(tl.arange(0, HEADS + KV_HEADS)[:, None] < HEADS, wq[None, :], wk[None, :])


@triton.jit(do_not_specialize=["NUM_SLOTS", "NUM_TOKENS"])
def _minimax_qknorm_rope_cache_kernel(
    packed,
    index_packed,
    cos_sin,
    positions,
    q_weight,
    k_weight,
    iq_weight,
    ik_weight,
    query,
    index_query,
    key_cache,
    value_cache,
    index_cache,
    packed_k,
    packed_v,
    scale_k,
    scale_v,
    index_scale,
    k_scale,
    v_scale,
    slots,
    index_slots,
    mx_query_scale,
    mx_key_scale,
    NUM_SLOTS,
    NUM_TOKENS,
    Q_HEADS: tl.constexpr,
    KV_HEADS: tl.constexpr,
    IQ_HEADS: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    ROTARY_DIM: tl.constexpr,
    INPUT_STRIDE: tl.constexpr,
    INDEX_INPUT_STRIDE: tl.constexpr,
    INDEX_OFFSET: tl.constexpr,
    POSITION_STRIDE: tl.constexpr,
    COS_SIN_STRIDE: tl.constexpr,
    EPS: tl.constexpr,
    K_BLOCK: tl.constexpr,
    K_TOKEN: tl.constexpr,
    K_HEAD: tl.constexpr,
    V_BLOCK: tl.constexpr,
    V_TOKEN: tl.constexpr,
    V_HEAD: tl.constexpr,
    I_BLOCK: tl.constexpr,
    I_TOKEN: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
    INDEX_BLOCK_SIZE: tl.constexpr,
    A8C4: tl.constexpr,
    COMPACT_A8C4: tl.constexpr,
    PACK_PREFILL: tl.constexpr,
    PK_BLOCK: tl.constexpr,
    PV_BLOCK: tl.constexpr,
    SK_BLOCK: tl.constexpr,
    SV_BLOCK: tl.constexpr,
    CACHE_FP8: tl.constexpr,
    INDEX_FP8: tl.constexpr,
    QUERY_FP8: tl.constexpr,
    MATERIALIZE_INDEX_KEY: tl.constexpr,
    FP8_E4M3_MAX: tl.constexpr,
    INDEX_INT8: tl.constexpr,
    KV_INT8: tl.constexpr,
    KS_STRIDE: tl.constexpr,
    ROWS: tl.constexpr,
):
    if ROWS > 1:
        Q_ROWS: tl.constexpr = min(ROWS, _QUERY_ROWS_TL)
        pid = tl.program_id(0)
        grid = tl.num_programs(0)
        cols = tl.arange(0, HEAD_DIM)
        # Long prefills tile Q separately within this launch. Each core
        # handles its share of both loops. No intermediate tensor or barrier.
        if ROWS != Q_ROWS:
            w = 1.0 + tl.load(q_weight + cols).to(tl.float32)
            for group in range(pid, NUM_TOKENS // Q_ROWS, grid):
                base = group * Q_ROWS
                c, s = _tile_cos_sin(cos_sin, positions, base, Q_ROWS, True, ROTARY_DIM)
                row = base + tl.arange(0, Q_ROWS)
                src = packed + row[:, None] * INPUT_STRIDE
                _qk_tile(src, query, row, w[None, :], c, s, Q_ROWS, Q_HEADS, HEAD_DIM, EPS, WITH_K=False)
        # For smaller batches load Q and K jointly. The split loop above
        # already handled Q for larger tiles, so only K remains there.
        heads: tl.constexpr = Q_HEADS if ROWS == Q_ROWS else 0
        qw = _qk_weights(q_weight, k_weight, heads, KV_HEADS, HEAD_DIM)
        iw = _qk_weights(iq_weight, ik_weight, IQ_HEADS, 1, HEAD_DIM)
        if KV_INT8:
            vs = tl.load(v_scale + cols).to(tl.float32)
        for group in range(pid, NUM_TOKENS // ROWS, grid):
            base = group * ROWS
            row = base + tl.arange(0, ROWS)
            c, s = _tile_cos_sin(cos_sin, positions, base, ROWS, ROWS == Q_ROWS, ROTARY_DIM)
            src = packed + row[:, None] * INPUT_STRIDE
            ix = index_packed + row[:, None] * INDEX_INPUT_STRIDE + INDEX_OFFSET
            k = _qk_tile(src + (Q_HEADS - heads) * HEAD_DIM, query, row, qw, c, s, ROWS, heads, HEAD_DIM, EPS)
            ik = _qk_tile(ix, index_query, row, iw, c, s, ROWS, IQ_HEADS, HEAD_DIM, EPS)
            v = tl.load(src + (Q_HEADS + 1) * HEAD_DIM + cols[None, :])
            if KV_INT8:
                key, ks = _quantize_rows(k)
                val = _quantize_int8(v.to(tl.float32), vs[None, :])
            else:
                key, val, ks = k, v, None
            if INDEX_INT8:
                index_key, iscale = _quantize_rows(ik)
            else:
                index_key, iscale = ik, None
            actual = NUM_SLOTS if ROWS == Q_ROWS else None
            _write_rows(
                key_cache,
                value_cache,
                k_scale,
                slots,
                base,
                key,
                val,
                ks,
                ROWS,
                BLOCK_SIZE,
                HEAD_DIM,
                K_BLOCK,
                KS_STRIDE,
                actual,
            )
            _write_rows(
                index_cache,
                None,
                index_scale,
                index_slots,
                base,
                index_key,
                None,
                iscale,
                ROWS,
                INDEX_BLOCK_SIZE,
                HEAD_DIM,
                I_BLOCK,
                INDEX_BLOCK_SIZE,
                actual,
            )
        return

    program = tl.program_id(0).to(tl.int64)
    programs = tl.num_programs(0).to(tl.int64)
    qk_scale = _qk_weights(q_weight, k_weight, Q_HEADS, KV_HEADS, HEAD_DIM)
    iqk_scale = _qk_weights(iq_weight, ik_weight, IQ_HEADS, 1, HEAD_DIM)
    for token in range(program, NUM_TOKENS, programs):
        position = tl.load(positions + token * POSITION_STRIDE).to(tl.int64)
        cs = cos_sin + position * COS_SIN_STRIDE
        dim = tl.arange(0, HEAD_DIM)
        row = packed + token * INPUT_STRIDE
        qk = _norm_rope_with_scale(row, qk_scale, cs, Q_HEADS + KV_HEADS, HEAD_DIM, ROTARY_DIM, EPS)
        q = extract_slice(qk, (0, 0), (Q_HEADS, HEAD_DIM), (1, 1))
        offsets = token * Q_HEADS * HEAD_DIM + tl.arange(0, Q_HEADS)[:, None] * HEAD_DIM + dim[None, :]
        if QUERY_FP8:
            # Match the former BF16 output followed by clamp + FP8 cast.
            q = q.to(packed.dtype.element_ty).to(tl.float32)
            # Native clamp preserves NaNs; Triton's default min/max does not.
            q = tl.maximum(q, -FP8_E4M3_MAX, propagate_nan=tl.PropagateNan.ALL)
            q = tl.minimum(q, FP8_E4M3_MAX, propagate_nan=tl.PropagateNan.ALL)
        tl.store(query + offsets, q)
        slot = tl.load(slots + token, token < NUM_SLOTS, other=-1).to(tl.int64)
        if slot >= 0:
            k = extract_slice(qk, (Q_HEADS, 0), (KV_HEADS, HEAD_DIM), (1, 1))
            k = k.to(packed.dtype.element_ty).to(tl.float32)
            v = tl.load(
                row + (Q_HEADS + KV_HEADS) * HEAD_DIM + tl.arange(0, KV_HEADS)[:, None] * HEAD_DIM + dim[None, :]
            )
            if PACK_PREFILL:
                tl.store(packed_k + token * HEAD_DIM + dim, k.reshape(HEAD_DIM))
                tl.store(packed_v + token * HEAD_DIM + dim, v.reshape(HEAD_DIM))
            elif A8C4:
                _store_fp4(k, packed_k, scale_k, slot, KV_HEADS, PK_BLOCK, SK_BLOCK)
                _store_fp4(v, packed_v, scale_v, slot, KV_HEADS, PV_BLOCK, SV_BLOCK)
            if not COMPACT_A8C4:
                if CACHE_FP8:
                    k = tl.minimum(tl.maximum(k, -FP8_E4M3_MAX), FP8_E4M3_MAX)
                    v = tl.minimum(tl.maximum(v.to(tl.float32), -FP8_E4M3_MAX), FP8_E4M3_MAX)
                if KV_INT8:
                    # Main-cache GBSA quantType=7 writes. K: symmetric
                    # per-(token, head) dynamic quantization (max|x|/127, zero row
                    # -> 1, round-to-nearest-even, clip [-127, 127]); V: division
                    # by the static per-channel table. Quotients go through
                    # tl.div_rn (IEEE-correctly-rounded division) and nearbyint
                    # (half-to-even), matching the indexer cache kernels. The
                    # eager fallback's npu_dynamic_quant truncates ties where
                    # this rounds them; each side stays self-consistent with the
                    # scale it writes, which is all the GBSA kernel requires.
                    k, k_s = _quantize_rows(k)
                    v_s = tl.load(v_scale + tl.arange(0, KV_HEADS)[:, None] * HEAD_DIM + dim[None, :])
                    # Divide in FP32, symmetric with the reader: GBSA restores V
                    # as int8 * the unrounded FP32 table, so the division must
                    # see the same unrounded table — a BF16 downcast of the
                    # quotient or the table would bias dequantized V once
                    # calibrated scales dock (see _quantize_kv_int8's eager path).
                    v = _quantize_int8(v.to(tl.float32), v_s)
                k_offset = slot // BLOCK_SIZE * K_BLOCK + slot % BLOCK_SIZE * K_TOKEN
                v_offset = slot // BLOCK_SIZE * V_BLOCK + slot % BLOCK_SIZE * V_TOKEN
                tl.store(key_cache + k_offset + tl.arange(0, KV_HEADS)[:, None] * K_HEAD + dim[None, :], k)
                tl.store(value_cache + v_offset + tl.arange(0, KV_HEADS)[:, None] * V_HEAD + dim[None, :], v)
                if KV_INT8:
                    # GBSA K-scale ledger in [page, head, token] order; bit-identical
                    # placement to _quantize_kv_int8's eager scatter fallback.
                    tl.store(
                        k_scale
                        + slot // BLOCK_SIZE * KS_STRIDE
                        + tl.arange(0, KV_HEADS) * BLOCK_SIZE
                        + slot % BLOCK_SIZE,
                        k_s,
                    )
        if mx_query_scale is not None and IQ_HEADS == 4:
            # A decode program owns all four replicated Q heads and one local candidate K.
            row = index_packed + token * INDEX_INPUT_STRIDE + INDEX_OFFSET
            iqk = _norm_rope_with_scale(row, iqk_scale, cs, IQ_HEADS + 1, HEAD_DIM, ROTARY_DIM, EPS)
            data, scale = _pack_mxfp4_rows(iqk, IQ_HEADS + 1, DECODE=True)
            scales = scale.to(tl.uint8)
            tl.store(index_query + token * 256 + tl.arange(0, 256), extract_slice(data, (0,), (256,), (1,)))
            tl.store(mx_query_scale + token * 16 + tl.arange(0, 16), extract_slice(scales, (0,), (16,), (1,)))
            target = tl.load(index_slots + token, token < NUM_SLOTS, other=-1).to(tl.int64)
            if target >= 0:
                tl.store(index_cache + target * 64 + tl.arange(0, 64), extract_slice(data, (256,), (64,), (1,)))
                tl.store(mx_key_scale + target * 4 + tl.arange(0, 4), extract_slice(scales, (16,), (4,), (1,)))
        elif mx_query_scale is None:
            row = index_packed + token * INDEX_INPUT_STRIDE + INDEX_OFFSET
            iqk = _norm_rope_with_scale(row, iqk_scale, cs, IQ_HEADS + 1, HEAD_DIM, ROTARY_DIM, EPS)
            if INDEX_FP8:
                iqk = tl.minimum(tl.maximum(iqk, -FP8_E4M3_MAX), FP8_E4M3_MAX)
            iq = extract_slice(iqk, (0, 0), (IQ_HEADS, HEAD_DIM), (1, 1))
            offsets = token * IQ_HEADS * HEAD_DIM + tl.arange(0, IQ_HEADS)[:, None] * HEAD_DIM + dim[None, :]
            tl.store(index_query + offsets, iq)
            ik = extract_slice(iqk, (IQ_HEADS, 0), (1, HEAD_DIM), (1, 1))
            if MATERIALIZE_INDEX_KEY:
                tl.store(index_cache + token * HEAD_DIM + dim, ik.reshape(HEAD_DIM))
            else:
                slot = tl.load(index_slots + token, token < NUM_SLOTS, other=-1).to(tl.int64)
                if slot >= 0:
                    offset = slot // INDEX_BLOCK_SIZE * I_BLOCK + slot % INDEX_BLOCK_SIZE * I_TOKEN
                    if INDEX_INT8:
                        # Match the separate A8C8 path, which quantizes the post-rope
                        # BF16 tensor: round the FP32 rope output through BF16 first.
                        ik = ik.to(packed.dtype.element_ty).to(tl.float32)
                        # Symmetric per-token INT8 quantization, ST-golden contract:
                        # scale = max|x| * (1/127) (zero row -> 1), round-to-nearest-even,
                        # clip [-127, 127], via tl.div_rn + nearbyint like the indexer
                        # cache kernels.
                        amax = tl.max(tl.abs(ik))
                        scale = tl.where(amax > 0.0, amax * (1.0 / 127.0), 1.0)
                        ik_q = _quantize_int8(ik, scale)
                        tl.store(index_cache + offset + dim, ik_q.reshape(HEAD_DIM))
                        tl.store(index_scale + slot, scale)
                    else:
                        tl.store(index_cache + offset + dim, ik.reshape(HEAD_DIM))

    if mx_query_scale is not None and IQ_HEADS == 1:
        # Keep the per-token main path and distribute whole index tiles across the same grid.
        for tile in range(program, (NUM_TOKENS + 31) // 32, programs):
            _store_mxfp4_index_tile(
                index_packed,
                cos_sin,
                positions,
                iqk_scale,
                index_query,
                mx_query_scale,
                index_cache,
                mx_key_scale,
                index_slots,
                tile * 32,
                NUM_TOKENS,
                NUM_SLOTS,
                INDEX_INPUT_STRIDE,
                INDEX_OFFSET,
                POSITION_STRIDE,
                COS_SIN_STRIDE,
                EPS,
                32,
            )


def _supports_tiled_q(packed, index_packed, positions, cos_sin, width):
    # Each rotary half spans whole 32-byte BF16 vectors. Offsets are int32.
    if cos_sin.shape[1] % 32 or not cos_sin.is_contiguous() or not positions.is_contiguous():
        return False
    span = packed.shape[0] * max(packed.stride(0), index_packed.stride(0))
    return width * _QUERY_ROWS * 4 <= _MAX_QUERY_TILE_BYTES and max(span, cos_sin.numel()) < 2**31


def _supports_tiled_kv(key_cache, value_cache, index_cache, k_scale):
    # Each tiled store addresses one local KV head with 32-bit offsets.
    pages, page_size, heads, dim = key_cache.shape
    stride = key_cache.stride(0)
    if heads != 1 or key_cache.dtype == torch.float8_e4m3fn:
        return False
    if index_cache.shape[1:] != (page_size, dim) or not index_cache.is_contiguous():
        return False
    if max(pages * stride, index_cache.numel()) >= 2**31:
        return False
    # A single page never uses the outer stride.
    if pages == 1:
        return key_cache.is_contiguous() and value_cache.is_contiguous()
    # Tiled K/V stores share one page stride and address dense rows within each page.
    return (
        stride >= page_size * dim
        and key_cache.stride() == value_cache.stride() == (stride, dim, dim, 1)
        and (k_scale is None or k_scale.stride(0) * k_scale.element_size() == stride)
    )


def minimax_qknorm_rope_cache(
    packed: torch.Tensor,
    cos_sin_cache: torch.Tensor,
    positions: torch.Tensor,
    q_weight: torch.Tensor,
    k_weight: torch.Tensor,
    index_q_weight: torch.Tensor,
    index_k_weight: torch.Tensor,
    key_cache: torch.Tensor,
    value_cache: torch.Tensor,
    index_cache: torch.Tensor | None,
    slot_mapping: torch.Tensor,
    index_slot_mapping: torch.Tensor,
    num_actual_tokens: int,
    num_q_heads: int,
    num_kv_heads: int,
    num_index_heads: int,
    eps: float,
    index_packed: torch.Tensor | None = None,
    query_fp8: bool = False,
    index_scale: torch.Tensor | None = None,
    k_scale: torch.Tensor | None = None,
    v_scale: torch.Tensor | None = None,
    *,
    index_key_out: torch.Tensor | None = None,
    index_query_out: torch.Tensor | None = None,
    query_dtype: torch.dtype | None = None,
    a8c4_cache=None,
    compact_a8c4: bool = False,
    has_prefill: bool = False,
    tile_prefill: bool = False,
    tile_decode: bool = False,
    mxfp4_scales: tuple[torch.Tensor, torch.Tensor] | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return Q/index Q and insert K/V/index K.

    Long single-head compact prefills stage the new rows for tiled packing.
    Decode and short batches insert K/V in the normalization kernel.

    Caches use [block, token, head, dim] and [block, token, dim] layouts.
    Head dimensions must match (the MiniMax-M3 128-wide main/index heads).
    The caller owns cache lifetime and orders cache readers after this call.
    ``query_fp8`` preserves BF16 RoPE-output rounding before saturating to
    E4M3. Use it only when the query consumer accepts FP8; KV/index-cache
    writes and the index-query dtype are unchanged.
    tile_prefill and tile_decode allow multi-row programs on pure A3 steps.
    With mxfp4_scales=(query_scales, key_scales), return packed E2M1
    index queries and write the packed index keys, plus both E8M0 scales.
    Otherwise index_key_out can receive BF16 keys for native quantization.
    """
    head_dim = q_weight.numel()
    rotary_dim = cos_sin_cache.shape[-1]
    assert head_dim == k_weight.numel() == index_q_weight.numel() == index_k_weight.numel()
    assert head_dim in (64, 128, 256) and 0 < rotary_dim <= head_dim and rotary_dim % 2 == 0
    assert packed.ndim == 2 and packed.stride(1) == 1
    main_width = (num_q_heads + 2 * num_kv_heads) * head_dim
    index_width = (num_index_heads + 1) * head_dim
    if index_packed is None:
        assert packed.shape[1] == main_width + index_width
        index_packed = packed
        index_offset = main_width
    else:
        assert packed.shape[1] == main_width
        assert index_packed.shape == (packed.shape[0], index_width)
        assert index_packed.stride(1) == 1 and index_packed.dtype == packed.dtype
        index_offset = 0
    materialize_index_key = index_key_out is not None
    if index_key_out is not None:
        assert index_cache is None
        assert all(w.dtype == packed.dtype for w in (q_weight, k_weight, index_q_weight, index_k_weight))
        assert index_key_out.shape == (packed.shape[0], head_dim)
        assert index_key_out.dtype == packed.dtype and index_key_out.device == packed.device
        assert index_key_out.is_contiguous()
        # [token, 1, dim] keeps unused cache-layout constexprs independent
        # of the request length, so token-count changes reuse one variant.
        index_cache = index_key_out.unsqueeze(1)
    assert index_cache is not None
    assert key_cache.ndim == value_cache.ndim == 4 and index_cache.ndim == 3
    if compact_a8c4:
        assert torch.float8_e4m3fn == key_cache.dtype
        assert a8c4_cache is not None and head_dim == A8C4_HEAD_DIM and key_cache.shape[1] == A8C4_TOKENS_PER_PAGE
        physical_head_dim = COMPACT_A8C4_PHYSICAL_HEAD_SIZE
    else:
        physical_head_dim = head_dim
    assert key_cache.shape == value_cache.shape and key_cache.shape[2:] == (num_kv_heads, physical_head_dim)
    if mxfp4_scales is not None:
        query_scales, key_scales = mxfp4_scales
        assert query_fp8 and head_dim == 128 and rotary_dim == 64
        assert (has_prefill and not compact_a8c4 and num_index_heads == 1) or (not has_prefill and num_index_heads == 4)
        assert not materialize_index_key and index_query_out is None and index_scale is None
        assert index_cache.shape[1:] == (128, 64)
        assert query_scales.shape == (packed.shape[0], num_index_heads, 4)
        assert key_scales.shape == (*index_cache.shape[:2], 2, 2)
        assert all(
            t.is_contiguous() and t.dtype == torch.uint8 and t.device == packed.device
            for t in (index_cache, query_scales, key_scales)
        )
    else:
        assert index_cache.shape[-1] == head_dim
    assert key_cache.stride(-1) == value_cache.stride(-1) == index_cache.stride(-1) == 1
    assert 0 <= num_actual_tokens <= packed.shape[0]
    assert slot_mapping.numel() >= num_actual_tokens and index_slot_mapping.numel() >= num_actual_tokens
    assert positions.ndim == 1 and positions.numel() == packed.shape[0]
    assert cos_sin_cache.ndim == 2 and cos_sin_cache.stride(1) == 1
    assert packed.dtype == torch.bfloat16
    assert key_cache.dtype == value_cache.dtype and key_cache.dtype in (packed.dtype, torch.float8_e4m3fn, torch.int8)
    if query_dtype is not None:
        assert not query_fp8 or query_dtype == torch.float8_e4m3fn
        query_fp8 = query_dtype == torch.float8_e4m3fn
    assert not query_fp8 or key_cache.dtype == torch.float8_e4m3fn
    assert mxfp4_scales is not None or index_cache.dtype in (packed.dtype, torch.float8_e4m3fn, torch.int8)
    assert (key_cache.dtype == torch.int8) == (k_scale is not None and v_scale is not None)
    assert (index_cache.dtype == torch.int8) == (index_scale is not None)
    assert index_scale is None or (
        index_scale.dtype == torch.float32
        # Flat [page, 1, page_size] companion of the int8 index cache.
        and index_scale.is_contiguous()
        and index_scale.numel() == index_cache.shape[0] * index_cache.shape[1]
    )
    assert k_scale is None or (
        k_scale.dtype == torch.float32
        # GBSA K-scale ledger in [page, head, token] order, as written by the
        # kernel and the eager npu_scatter_nd_update_sk fallback.
        and k_scale.shape == (key_cache.shape[0], num_kv_heads, key_cache.shape[1])
        and k_scale.stride(2) == 1
        and k_scale.stride(1) == key_cache.shape[1]
    )
    assert v_scale is None or (
        v_scale.dtype == torch.float32 and v_scale.shape == (num_kv_heads, head_dim) and v_scale.is_contiguous()
    )
    assert all(w.ndim == 1 and w.is_contiguous() for w in (q_weight, k_weight, index_q_weight, index_k_weight))
    assert slot_mapping.ndim == index_slot_mapping.ndim == 1
    assert slot_mapping.is_contiguous() and index_slot_mapping.is_contiguous()
    num_tokens = packed.shape[0]
    query = torch.empty(
        (num_tokens, num_q_heads * head_dim),
        device=packed.device,
        dtype=torch.float8_e4m3fn if query_fp8 else (query_dtype or packed.dtype),
    )
    if mxfp4_scales is not None:
        index_query = torch.empty((num_tokens, num_index_heads * 64), dtype=torch.uint8, device=packed.device)
    elif index_query_out is None:
        # FP8 caches carry FP8 index queries into the scoring op; INT8 C8 caches
        # keep the query in BF16 (it is quantized per token/head at score entry).
        iq_dtype = index_cache.dtype if index_cache.dtype == torch.float8_e4m3fn else packed.dtype
        index_query = torch.empty((num_tokens, num_index_heads * head_dim), device=packed.device, dtype=iq_dtype)
    else:
        # Allow Q and K to occupy separate contiguous regions of one buffer,
        # so native MX quantization can process both without a concatenation.
        assert materialize_index_key
        assert index_query_out.shape == (num_tokens, num_index_heads * head_dim)
        assert index_query_out.dtype == index_cache.dtype and index_query_out.device == packed.device
        assert index_query_out.is_contiguous()
        index_query = index_query_out
    if num_tokens == 0:
        return query, index_query
    init_device_properties_triton()
    rows = 1
    if tile_decode and not has_prefill and num_tokens >= _MIN_DECODE_ROWS:
        rows = _QUERY_ROWS
    elif tile_prefill and num_tokens == num_actual_tokens and num_index_heads == 1:
        size, minimum = _C8_PREFILL if k_scale is not None else _BF16_PREFILL
        packed_qk = index_packed is packed and packed.is_contiguous()
        if num_tokens >= minimum and packed_qk and key_cache.dtype == index_cache.dtype:
            rows = size

    if rows > 1:
        width = max(num_q_heads, num_index_heads) * head_dim
        bf16 = query.dtype == index_query.dtype == cos_sin_cache.dtype == torch.bfloat16
        paged = not materialize_index_key and a8c4_cache is None
        if (
            num_tokens % rows
            or not (bf16 and paged)
            or not _supports_tiled_q(packed, index_packed, positions, cos_sin_cache, width)
            or not _supports_tiled_kv(key_cache, value_cache, index_cache, k_scale)
        ):
            rows = 1
    q_rows = min(rows, _QUERY_ROWS)
    num_programs = min(num_tokens // q_rows, get_vectorcore_num())
    extras = a8c4_cache if a8c4_cache is not None else (key_cache, value_cache, key_cache, value_cache)
    # For long single-KV-head batches, stage only the new BF16 rows (4 MiB
    # at Q=8192). Reuse the same slot mapping and physical C4 layout.
    pack_prefill = has_prefill and compact_a8c4 and num_kv_heads == 1 and num_actual_tokens >= 2048
    planes = extras if a8c4_cache is not None else (None,) * 4
    if pack_prefill:
        pending = torch.empty((2, num_actual_tokens, head_dim), device=packed.device, dtype=packed.dtype)
        planes = (pending[0], pending[1], extras[2], extras[3])
    _minimax_qknorm_rope_cache_kernel[(num_programs,)](
        packed,
        index_packed,
        cos_sin_cache,
        positions,
        q_weight,
        k_weight,
        index_q_weight,
        index_k_weight,
        query,
        index_query,
        key_cache,
        value_cache,
        index_cache,
        *planes,
        index_scale,
        k_scale,
        v_scale,
        slot_mapping,
        index_slot_mapping,
        *(mxfp4_scales if mxfp4_scales is not None else (None, None)),
        num_actual_tokens,
        num_tokens,
        num_q_heads,
        num_kv_heads,
        num_index_heads,
        head_dim,
        rotary_dim,
        packed.stride(0),
        index_packed.stride(0),
        index_offset,
        positions.stride(0),
        cos_sin_cache.stride(0),
        eps,
        *key_cache.stride()[:3],
        *value_cache.stride()[:3],
        *index_cache.stride()[:2],
        key_cache.shape[1],
        index_cache.shape[1],
        a8c4_cache is not None,
        compact_a8c4,
        pack_prefill,
        *(tensor.stride(0) for tensor in extras),
        CACHE_FP8=key_cache.dtype == torch.float8_e4m3fn,
        INDEX_FP8=index_cache.dtype == torch.float8_e4m3fn,
        QUERY_FP8=query_fp8,
        MATERIALIZE_INDEX_KEY=materialize_index_key,
        FP8_E4M3_MAX=FP8_E4M3_MAX,
        INDEX_INT8=index_scale is not None,
        KV_INT8=k_scale is not None and v_scale is not None,
        KS_STRIDE=k_scale.stride(0) if k_scale is not None else key_cache.shape[1],
        ROWS=rows,
        enable_fp_fusion=False,
        **({"multibuffer": False} if rows > 1 else {}),
    )
    if pack_prefill:
        tile = 64
        _store_prefill_fp4_kernel[(2 * triton.cdiv(num_actual_tokens, tile),)](
            pending,
            *extras,
            slot_mapping,
            num_actual_tokens,
            *(tensor.stride(0) for tensor in extras),
            tile,
            enable_fp_fusion=False,
        )
    return query, index_query
