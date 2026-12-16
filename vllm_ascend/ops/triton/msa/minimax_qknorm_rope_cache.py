# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.
"""MiniMax-M3 QK normalization, NeoX RoPE and paged cache insertion.

Packed or separate main/index projections produce Q and index Q. Programs
process tokens cyclically and reuse FP32 Gemma normalization scales. All
input rows produce queries; only actual tokens with nonnegative slots
write K/V or index K directly into their independent paged caches.
"""

import torch
from vllm.triton_utils import tl, triton

from vllm_ascend.ops.triton.triton_utils import (
    extract_slice,
    get_vectorcore_num,
    init_device_properties_triton,
    insert_slice,
)

FP8_E4M3_MAX = 448.0
# Q spans 16 heads per row. The single-head KV tiles also hold index Q/K
# and, for C8, the quantization intermediates.
_BF16_Q_ROWS = 4
_BF16_KV_ROWS = 32
_C8_KV_ROWS = 16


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
def _quantize_query(x, scales, token, HEADS: tl.constexpr, INDEX: tl.constexpr):
    # The separate path materializes BF16 before per-head dynamic quantization.
    x = x.to(tl.bfloat16).to(tl.float32)
    peak = tl.max(tl.abs(x), axis=1)
    multiplier = tl.div_rn(127.0, tl.where(peak > 0, peak, 1.0))
    quantized = tl.extra.cann.libdevice.nearbyint(x * multiplier[:, None])
    scale = peak * (1.0 / 127.0)
    if INDEX:
        scale = tl.where(peak > 0, scale, 1.0)
    tl.store(scales + token * HEADS + tl.arange(0, HEADS), scale)
    return tl.minimum(tl.maximum(quantized, -127.0), 127.0).to(tl.int8)


# Request-dependent bounds must not specialize on their value or alignment.
# Head dimensions and layout strides below are fixed for a warmed deployment.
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
    query_scale,
    index_query_scale,
    key_cache,
    value_cache,
    index_cache,
    index_scale,
    k_scale,
    v_scale,
    slots,
    index_slots,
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
    CACHE_FP8: tl.constexpr,
    INDEX_FP8: tl.constexpr,
    QUERY_FP8: tl.constexpr,
    MATERIALIZE_INDEX_KEY: tl.constexpr,
    FP8_E4M3_MAX: tl.constexpr,
    INDEX_INT8: tl.constexpr,
    KV_INT8: tl.constexpr,
    KS_STRIDE: tl.constexpr,
):
    program = tl.program_id(0).to(tl.int64)
    programs = tl.num_programs(0).to(tl.int64)
    weight_dim = tl.arange(0, HEAD_DIM)
    q_weight_value = tl.load(q_weight + weight_dim).to(tl.float32)
    k_weight_value = tl.load(k_weight + weight_dim).to(tl.float32)
    iq_weight_value = tl.load(iq_weight + weight_dim).to(tl.float32)
    ik_weight_value = tl.load(ik_weight + weight_dim).to(tl.float32)
    # Packed layout is Q, K, V, index Q, index K. Keep the raw V cache write.
    HEADS: tl.constexpr = Q_HEADS + 2 * KV_HEADS + IQ_HEADS + 1 if query_scale is not None else Q_HEADS + KV_HEADS
    if query_scale is not None:
        group = tl.arange(0, HEADS)[:, None]
        main = tl.where(group < Q_HEADS, q_weight_value[None, :], k_weight_value[None, :])
        index = tl.where(group < HEADS - 1, iq_weight_value[None, :], ik_weight_value[None, :])
        qk_scale = 1.0 + tl.where(group < Q_HEADS + 2 * KV_HEADS, main, index)
    else:
        qk_weight = tl.where(
            tl.arange(0, HEADS)[:, None] < Q_HEADS,
            q_weight_value[None, :],
            k_weight_value[None, :],
        )
        iqk_weight = tl.where(
            tl.arange(0, IQ_HEADS + 1)[:, None] < IQ_HEADS,
            iq_weight_value[None, :],
            ik_weight_value[None, :],
        )
        qk_scale = 1.0 + qk_weight
        iqk_scale = 1.0 + iqk_weight
    for token in range(program, NUM_TOKENS, programs):
        position = tl.load(positions + token * POSITION_STRIDE).to(tl.int64)
        cs = cos_sin + position * COS_SIN_STRIDE
        dim = tl.arange(0, HEAD_DIM)
        row = packed + token * INPUT_STRIDE
        qk = _norm_rope_with_scale(row, qk_scale, cs, HEADS, HEAD_DIM, ROTARY_DIM, EPS)
        q = extract_slice(qk, (0, 0), (Q_HEADS, HEAD_DIM), (1, 1))
        offsets = token * Q_HEADS * HEAD_DIM + tl.arange(0, Q_HEADS)[:, None] * HEAD_DIM + dim[None, :]
        if QUERY_FP8:
            # Match the former BF16 output followed by clamp + FP8 cast.
            q = q.to(packed.dtype.element_ty).to(tl.float32)
            # Native clamp preserves NaNs; Triton's default min/max does not.
            q = tl.maximum(q, -FP8_E4M3_MAX, propagate_nan=tl.PropagateNan.ALL)
            q = tl.minimum(q, FP8_E4M3_MAX, propagate_nan=tl.PropagateNan.ALL)
        if query_scale is not None:
            q = _quantize_query(q, query_scale, token, Q_HEADS, False)
        tl.store(query + offsets, q)
        slot = tl.load(slots + token, token < NUM_SLOTS, other=-1).to(tl.int64)
        if slot >= 0:
            k = extract_slice(qk, (Q_HEADS, 0), (KV_HEADS, HEAD_DIM), (1, 1))
            k = k.to(packed.dtype.element_ty).to(tl.float32)
            v = tl.load(
                row + (Q_HEADS + KV_HEADS) * HEAD_DIM + tl.arange(0, KV_HEADS)[:, None] * HEAD_DIM + dim[None, :]
            )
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
                k_amax = tl.max(tl.abs(k), axis=1)
                k_s = tl.where(k_amax > 0.0, k_amax * (1.0 / 127.0), 1.0)
                kr = tl.div_rn(k, k_s[:, None])
                k = tl.minimum(tl.maximum(tl.extra.cann.libdevice.nearbyint(kr), -127.0), 127.0).to(tl.int8)
                v_s = tl.load(v_scale + tl.arange(0, KV_HEADS)[:, None] * HEAD_DIM + dim[None, :])
                # Divide in FP32, symmetric with the reader: GBSA restores V
                # as int8 * the unrounded FP32 table, so the division must
                # see the same unrounded table — a BF16 downcast of the
                # quotient or the table would bias dequantized V once
                # calibrated scales dock (see _quantize_kv_int8's eager path).
                vr = tl.div_rn(v.to(tl.float32), v_s)
                v = tl.minimum(tl.maximum(tl.extra.cann.libdevice.nearbyint(vr), -127.0), 127.0).to(tl.int8)
            k_offset = slot // BLOCK_SIZE * K_BLOCK + slot % BLOCK_SIZE * K_TOKEN
            v_offset = slot // BLOCK_SIZE * V_BLOCK + slot % BLOCK_SIZE * V_TOKEN
            tl.store(key_cache + k_offset + tl.arange(0, KV_HEADS)[:, None] * K_HEAD + dim[None, :], k)
            tl.store(value_cache + v_offset + tl.arange(0, KV_HEADS)[:, None] * V_HEAD + dim[None, :], v)
            if KV_INT8:
                # GBSA K-scale ledger in [page, head, token] order; bit-identical
                # placement to _quantize_kv_int8's eager scatter fallback.
                tl.store(
                    k_scale + slot // BLOCK_SIZE * KS_STRIDE + tl.arange(0, KV_HEADS) * BLOCK_SIZE + slot % BLOCK_SIZE,
                    k_s,
                )
        if query_scale is not None:
            iqk = extract_slice(qk, (Q_HEADS + 2 * KV_HEADS, 0), (IQ_HEADS + 1, HEAD_DIM), (1, 1))
        else:
            row = index_packed + token * INDEX_INPUT_STRIDE + INDEX_OFFSET
            iqk = _norm_rope_with_scale(row, iqk_scale, cs, IQ_HEADS + 1, HEAD_DIM, ROTARY_DIM, EPS)
        if INDEX_FP8:
            iqk = tl.minimum(tl.maximum(iqk, -FP8_E4M3_MAX), FP8_E4M3_MAX)
        iq = extract_slice(iqk, (0, 0), (IQ_HEADS, HEAD_DIM), (1, 1))
        offsets = token * IQ_HEADS * HEAD_DIM + tl.arange(0, IQ_HEADS)[:, None] * HEAD_DIM + dim[None, :]
        if index_query_scale is not None:
            iq = _quantize_query(iq, index_query_scale, token, IQ_HEADS, True)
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
                    r = tl.div_rn(ik, scale)
                    ik_q = tl.minimum(tl.maximum(tl.extra.cann.libdevice.nearbyint(r), -127.0), 127.0).to(tl.int8)
                    tl.store(index_cache + offset + dim, ik_q.reshape(HEAD_DIM))
                    tl.store(index_scale + slot, scale)
                else:
                    tl.store(index_cache + offset + dim, ik.reshape(HEAD_DIM))


@triton.jit
def _rotate(x, weight, cosine, sine, ROWS: tl.constexpr, EPS: tl.constexpr):
    y = x.to(tl.float32)
    y = y * tl.rsqrt(tl.sum(y * y, 1) / 128 + EPS)[:, None] * weight[None, :]
    y = y.to(tl.bfloat16).to(tl.float32)
    a = extract_slice(y, (0, 0), (ROWS, 32), (1, 1))
    b = extract_slice(y, (0, 32), (ROWS, 32), (1, 1))
    y = insert_slice(y, a * cosine - b * sine, (0, 0), (ROWS, 32), (1, 1))
    y = insert_slice(y, b * cosine + a * sine, (0, 32), (ROWS, 32), (1, 1))
    return y.to(tl.bfloat16)


@triton.jit
def _int8(x, scale):
    q = tl.extra.cann.libdevice.nearbyint(tl.div_rn(x, scale))
    return tl.minimum(tl.maximum(q, -127.0), 127.0).to(tl.int8)


@triton.jit
def _dynamic(y):
    x = y.to(tl.float32)
    peak = tl.max(tl.abs(x), axis=1)
    scale = tl.where(peak > 0.0, peak * (1.0 / 127.0), 1.0)
    return _int8(x, scale[:, None]), scale


# Each packed TP4 row contains Q followed by K, V, index Q and index K.
@triton.jit(do_not_specialize=["tokens"])
def _c8_prefill_q_norm_rope(
    packed,
    cs,
    positions,
    qw,
    query,
    tokens,
    Q_HEADS: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    ROTARY_DIM: tl.constexpr,
    PACKED_WIDTH: tl.constexpr,
    EPS: tl.constexpr,
):
    dim = tl.arange(0, HEAD_DIM)
    h = tl.arange(0, Q_HEADS)
    half: tl.constexpr = ROTARY_DIM // 2
    w = 1.0 + tl.load(qw + dim).to(tl.float32)
    for token in range(tl.program_id(0), tokens, tl.num_programs(0)):
        pos = tl.load(positions + token).to(tl.int32)
        c = tl.load(cs + pos * ROTARY_DIM + tl.arange(0, half)).to(tl.float32)
        s = tl.load(cs + pos * ROTARY_DIM + half + tl.arange(0, half)).to(tl.float32)
        off = h[:, None] * HEAD_DIM + dim[None, :]
        x = tl.load(packed + token * PACKED_WIDTH + off)
        y = _rotate(x, w, c[None, :], s[None, :], Q_HEADS, EPS)
        tl.store(query + token * (Q_HEADS * HEAD_DIM) + off, y)


@triton.jit
def _write_rows(
    cache,
    values,
    scales,
    slots,
    base,
    actual,
    key,
    value,
    scale,
    ROWS: tl.constexpr,
    MAIN: tl.constexpr,
    PAGE_SIZE: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    CACHE_PAGE_STRIDE: tl.constexpr,
    SCALE_PAGE_STRIDE: tl.constexpr,
):
    r = tl.arange(0, ROWS)
    d = tl.arange(0, HEAD_DIM)
    row = base + r
    slot = tl.load(slots + row, row < actual, other=-1).to(tl.int32)
    # Cache strides count INT8 elements. Scale strides count FP32 elements.
    first = tl.load(slots + base, base < actual, other=-1).to(tl.int32)
    fast = (first >= 0) & ((first % PAGE_SIZE + ROWS) <= PAGE_SIZE) & (tl.sum((slot != first + r).to(tl.int32), 0) == 0)
    if fast:
        start = first // PAGE_SIZE * CACHE_PAGE_STRIDE + first % PAGE_SIZE * HEAD_DIM
        offs = start + r[:, None] * HEAD_DIM + d[None, :]
        tl.store(cache + offs, key)
        if MAIN:
            tl.store(values + offs, value)
        tl.store(scales + first // PAGE_SIZE * SCALE_PAGE_STRIDE + first % PAGE_SIZE + r, scale)
    else:
        safe = tl.maximum(slot, 0)
        offsets = safe // PAGE_SIZE * CACHE_PAGE_STRIDE + safe % PAGE_SIZE * HEAD_DIM
        dest = offsets[:, None] + d[None, :]
        tl.store(cache + dest, key, (slot >= 0)[:, None])
        if MAIN:
            tl.store(values + dest, value, (slot >= 0)[:, None])
        tl.store(scales + safe // PAGE_SIZE * SCALE_PAGE_STRIDE + safe % PAGE_SIZE, scale, slot >= 0)


@triton.jit
def _prefill_cos_sin(cs, positions, base, ROWS: tl.constexpr, SCALAR: tl.constexpr):
    lane = tl.arange(0, 64)
    if SCALAR:
        block = tl.full((ROWS, 64), 0.0, tl.bfloat16)
        for j in tl.static_range(0, ROWS):
            pos = tl.load(positions + base + j).to(tl.int32)
            part = tl.load(cs + pos * 64 + lane)
            block = insert_slice(block, part[None, :], (j, 0), (1, 64), (1, 1))
    else:
        row = tl.arange(0, ROWS)
        pos = tl.load(positions + base + row).to(tl.int32)
        first = tl.load(positions + base).to(tl.int32)
        if tl.sum((pos != first + row).to(tl.int32), 0) == 0:
            block = tl.load(cs + (first + row[:, None]) * 64 + lane[None, :])
        else:
            block = tl.load(cs + pos[:, None] * 64 + lane[None, :])
    z = block.to(tl.float32)
    c = extract_slice(z, (0, 0), (ROWS, 32), (1, 1))
    s = extract_slice(z, (0, 32), (ROWS, 32), (1, 1))
    return c, s


@triton.jit(do_not_specialize=["tokens", "actual"])
def _c8_prefill_kv(
    packed,
    cs,
    positions,
    kw,
    iw,
    fw,
    vs,
    key,
    value,
    ks,
    iq,
    idx,
    isc,
    slots,
    islots,
    actual,
    tokens,
    ROWS: tl.constexpr,
    PAGE_SIZE: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    Q_WIDTH: tl.constexpr,
    PACKED_WIDTH: tl.constexpr,
    CACHE_PAGE_STRIDE: tl.constexpr,
    SCALE_PAGE_STRIDE: tl.constexpr,
    EPS: tl.constexpr,
):
    d = tl.arange(0, HEAD_DIM)
    r = tl.arange(0, ROWS)
    km = 1.0 + tl.load(kw + d).to(tl.float32)
    vm = tl.load(vs + d).to(tl.float32)
    im = 1.0 + tl.load(iw + d).to(tl.float32)
    fm = 1.0 + tl.load(fw + d).to(tl.float32)
    for group in range(tl.program_id(0), tokens // ROWS, tl.num_programs(0)):
        base = group * ROWS
        row = base + r
        c, s = _prefill_cos_sin(cs, positions, base, ROWS, False)
        k_ptr = packed + row[:, None] * PACKED_WIDTH + Q_WIDTH + d[None, :]
        v_ptr = k_ptr + HEAD_DIM
        index_q_ptr = v_ptr + HEAD_DIM
        index_k_ptr = index_q_ptr + HEAD_DIM
        k = tl.load(k_ptr)
        z = _rotate(k, km, c, s, ROWS, EPS)
        kq, k_s = _dynamic(z)
        v = tl.load(v_ptr).to(tl.float32)
        vq = _int8(v, vm[None, :])
        _write_rows(
            key,
            value,
            ks,
            slots,
            base,
            actual,
            kq,
            vq,
            k_s,
            ROWS,
            True,
            PAGE_SIZE,
            HEAD_DIM,
            CACHE_PAGE_STRIDE,
            SCALE_PAGE_STRIDE,
        )
        q = tl.load(index_q_ptr)
        qn = _rotate(q, im, c, s, ROWS, EPS)
        tl.store(iq + row[:, None] * HEAD_DIM + d[None, :], qn)
        ik = tl.load(index_k_ptr)
        zn = _rotate(ik, fm, c, s, ROWS, EPS)
        ikq, i_s = _dynamic(zn)
        # Index K and its flat scale ledger are separate contiguous buffers.
        _write_rows(
            idx,
            idx,
            isc,
            islots,
            base,
            actual,
            ikq,
            ikq,
            i_s,
            ROWS,
            False,
            PAGE_SIZE,
            HEAD_DIM,
            PAGE_SIZE * HEAD_DIM,
            PAGE_SIZE,
        )


@triton.jit
def _bf16_norm(x, weight, EPS: tl.constexpr):
    y = x.to(tl.float32)
    y = y * tl.rsqrt(tl.sum(y * y, 1) / 128 + EPS)[:, None] * weight
    return y.to(tl.bfloat16)


@triton.jit
def _bf16_rot64(y, c, s, ROWS: tl.constexpr, HEADS: tl.constexpr):
    # Keep the two exact BF16 rounding points around the FP32 rotation.
    size: tl.constexpr = ROWS * HEADS
    a = extract_slice(y, (0, 0), (size, 32), (1, 1)).to(tl.float32)
    b = extract_slice(y, (0, 32), (size, 32), (1, 1)).to(tl.float32)
    if HEADS == 1:
        lo = a * c - b * s
        hi = b * c + a * s
    else:
        a3 = tl.reshape(a, (ROWS, HEADS, 32))
        b3 = tl.reshape(b, (ROWS, HEADS, 32))
        lo = tl.reshape(a3 * c[:, None, :] - b3 * s[:, None, :], (size, 32))
        hi = tl.reshape(b3 * c[:, None, :] + a3 * s[:, None, :], (size, 32))
    return lo.to(tl.bfloat16), hi.to(tl.bfloat16)


@triton.jit
def _bf16_rope(y, c, s, ROWS: tl.constexpr, HEADS: tl.constexpr):
    lo, hi = _bf16_rot64(y, c, s, ROWS, HEADS)
    y = insert_slice(y, lo, (0, 0), (ROWS * HEADS, 32), (1, 1))
    return insert_slice(y, hi, (0, 32), (ROWS * HEADS, 32), (1, 1))


@triton.jit(do_not_specialize=["tokens"])
def _bf16_prefill_q(
    packed,
    cs,
    positions,
    qw,
    query,
    tokens,
    ROWS: tl.constexpr,
    EPS: tl.constexpr,
):
    d = tl.arange(0, 128)
    w = 1.0 + tl.load(qw + d).to(tl.float32)
    for group in range(tl.program_id(0), tokens // ROWS, tl.num_programs(0)):
        base = group * ROWS
        c, s = _prefill_cos_sin(cs, positions, base, ROWS, True)
        x = tl.load(packed + (base + tl.arange(0, ROWS)[:, None]) * (20 * 128) + tl.arange(0, (16 * 128))[None, :])
        y = _bf16_norm(tl.reshape(x, (ROWS * 16, 128)), w[None, :], EPS)
        dest = query + base * (16 * 128)
        lo, hi = _bf16_rot64(y, c, s, ROWS, 16)
        tail = extract_slice(y, (0, 64), (ROWS * 16, 64), (1, 1))
        ptr = dest + tl.arange(0, ROWS * 16)[:, None] * 128
        tl.store(ptr + tl.arange(0, 32)[None, :], lo)
        tl.store(ptr + 32 + tl.arange(0, 32)[None, :], hi)
        tl.store(ptr + 64 + tl.arange(0, 64)[None, :], tail)


@triton.jit
def _store_bf16_rows(cache, value_cache, slots, base, actual, key, value, ROWS: tl.constexpr, MAIN: tl.constexpr):
    # BF16 K, V and IK are separate, contiguous tensors. Check every lane before
    # replacing the scatter by a single contiguous write.
    row = tl.arange(0, ROWS)
    d = tl.arange(0, 128)
    slot = tl.load(slots + base + row, base + row < actual, other=-1).to(tl.int32)
    first = tl.load(slots + base, base < actual, other=-1).to(tl.int32)
    if (first >= 0) & (tl.sum((slot != first + row).to(tl.int32), 0) == 0):
        off = (first + row[:, None]) * 128 + d[None, :]
        tl.store(cache + off, key)
        if MAIN:
            tl.store(value_cache + off, value)
    else:
        off2 = tl.maximum(slot, 0)[:, None] * 128 + d[None, :]
        tl.store(cache + off2, key, (slot >= 0)[:, None])
        if MAIN:
            tl.store(value_cache + off2, value, (slot >= 0)[:, None])


@triton.jit(do_not_specialize=["actual", "tokens"])
def _bf16_prefill_kv(
    packed,
    cs,
    positions,
    kw,
    iw,
    fw,
    key,
    value,
    iq,
    idx,
    slots,
    islots,
    actual,
    tokens,
    ROWS: tl.constexpr,
    EPS: tl.constexpr,
):
    d = tl.arange(0, 128)
    r = tl.arange(0, ROWS)
    km = 1.0 + tl.load(kw + d).to(tl.float32)
    im = 1.0 + tl.load(iw + d).to(tl.float32)
    fm = 1.0 + tl.load(fw + d).to(tl.float32)
    for group in range(tl.program_id(0), tokens // ROWS, tl.num_programs(0)):
        base = group * ROWS
        c, s = _prefill_cos_sin(cs, positions, base, ROWS, False)
        src = packed + (base + r[:, None]) * (20 * 128) + (16 * 128)
        off = src + d[None, :]
        k = _bf16_rope(_bf16_norm(tl.load(off), km[None, :], EPS), c, s, ROWS, 1)
        v = tl.load(off + 128)
        q = _bf16_rope(_bf16_norm(tl.load(off + 256), im[None, :], EPS), c, s, ROWS, 1)
        ik = _bf16_rope(_bf16_norm(tl.load(off + 384), fm[None, :], EPS), c, s, ROWS, 1)
        tl.store(iq + (base + r[:, None]) * 128 + d[None, :], q)
        _store_bf16_rows(key, value, slots, base, actual, k, v, ROWS, True)
        _store_bf16_rows(idx, idx, islots, base, actual, ik, ik, ROWS, False)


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
    query_scales: tuple[torch.Tensor, torch.Tensor] | None = None,
    c8_prefill: bool = False,
    bf16_prefill: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return Q/index Q and insert K/V/index K, with no intermediate KV tensors.

    Caches use [block, token, head, dim] and [block, token, dim] layouts.
    Head dimensions must match (the MiniMax-M3 128-wide main/index heads).
    The caller owns cache lifetime and orders cache readers after this call.
    ``query_fp8`` preserves BF16 RoPE-output rounding before saturating to
    E4M3. Use it only when the query consumer accepts FP8; KV/index-cache
    writes and the index-query dtype are unchanged.
    For quantized index caches, index_key_out receives normalized/rotated
    BF16 keys for the caller's existing quantization and insertion path.
    """
    query_scale, index_query_scale = query_scales if query_scales is not None else (None, None)
    if query_scales is not None:
        assert index_packed is None and index_scale is not None and k_scale is not None
        assert query_dtype is None and index_query_out is None
        for scale, heads in zip(query_scales, (num_q_heads, num_index_heads)):
            assert scale.shape == (packed.shape[0], heads) and scale.is_contiguous()
            assert scale.dtype == torch.float32 and scale.device == packed.device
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
    assert key_cache.shape == value_cache.shape and key_cache.shape[2:] == (num_kv_heads, head_dim)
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
    assert index_cache.dtype in (packed.dtype, torch.float8_e4m3fn, torch.int8)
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
        dtype=torch.int8
        if query_scales is not None
        else (torch.float8_e4m3fn if query_fp8 else (query_dtype or packed.dtype)),
    )
    if index_query_out is None:
        iq_dtype = (
            index_cache.dtype if query_scales is not None or index_cache.dtype == torch.float8_e4m3fn else packed.dtype
        )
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
    # Each program owns tokens congruent to its id modulo this grid.
    vector_cores = get_vectorcore_num()
    num_programs = min(num_tokens, vector_cores)
    # This specialization uses packed offsets and signed int32 page arithmetic.
    page_size = key_cache.shape[1]
    c8_page_bytes = page_size * (2 * head_dim + torch.float32.itemsize)
    packed_prefill = (
        (c8_prefill or bf16_prefill)
        and num_tokens == num_actual_tokens
        # The packed kernels load complete tiles without a tail mask.
        and num_tokens % (_BF16_KV_ROWS if bf16_prefill else _C8_KV_ROWS) == 0
        and packed.numel() < 2**31
        and index_packed is packed
        and (num_q_heads, num_kv_heads, num_index_heads, head_dim, rotary_dim) == (16, 1, 1, 128, 64)
        and query.dtype == index_query.dtype == torch.bfloat16
        and packed.is_contiguous()
        and cos_sin_cache.dtype == torch.bfloat16
        and cos_sin_cache.is_contiguous()
        and cos_sin_cache.numel() <= 2**31
        and positions.is_contiguous()
        and all(t.dtype in (torch.int32, torch.int64) for t in (positions, slot_mapping, index_slot_mapping))
        and all(w.dtype == torch.bfloat16 for w in (q_weight, k_weight, index_q_weight, index_k_weight))
        and key_cache.shape[1:] == (128, 1, 128)
        and index_cache.shape[1:] == (128, 128)
        and index_cache.is_contiguous()
        and index_cache.numel() < 2**31
    )
    if (
        packed_prefill
        and bf16_prefill
        and key_cache.dtype == index_cache.dtype == torch.bfloat16
        and key_cache.is_contiguous()
        and value_cache.is_contiguous()
        and key_cache.numel() < 2**31
        and cos_sin_cache.device == positions.device == packed.device
        and slot_mapping.device == index_slot_mapping.device == packed.device
    ):
        _bf16_prefill_q[(min(vector_cores, num_tokens // _BF16_Q_ROWS),)](
            packed,
            cos_sin_cache,
            positions,
            q_weight,
            query,
            num_tokens,
            _BF16_Q_ROWS,
            eps,
            enable_fp_fusion=False,
            multibuffer=False,
        )
        _bf16_prefill_kv[(min(vector_cores, num_tokens // _BF16_KV_ROWS),)](
            packed,
            cos_sin_cache,
            positions,
            k_weight,
            index_q_weight,
            index_k_weight,
            key_cache,
            value_cache,
            index_query,
            index_cache,
            slot_mapping,
            index_slot_mapping,
            num_actual_tokens,
            num_tokens,
            _BF16_KV_ROWS,
            eps,
            enable_fp_fusion=False,
            multibuffer=False,
        )
        return query, index_query
    if (
        packed_prefill
        and c8_prefill
        and key_cache.dtype == index_cache.dtype == torch.int8
        and key_cache.stride() == value_cache.stride() == (c8_page_bytes, head_dim, head_dim, 1)
        and key_cache.shape[0] * c8_page_bytes < 2**31
        and k_scale is not None
        and k_scale.stride(0) == c8_page_bytes // k_scale.element_size()
    ):
        _c8_prefill_q_norm_rope[(num_programs,)](
            packed,
            cos_sin_cache,
            positions,
            q_weight,
            query,
            num_tokens,
            Q_HEADS=num_q_heads,
            HEAD_DIM=head_dim,
            ROTARY_DIM=rotary_dim,
            PACKED_WIDTH=packed.shape[1],
            EPS=eps,
            enable_fp_fusion=False,
        )
        _c8_prefill_kv[(min(vector_cores, num_tokens // _C8_KV_ROWS),)](
            packed,
            cos_sin_cache,
            positions,
            k_weight,
            index_q_weight,
            index_k_weight,
            v_scale,
            key_cache,
            value_cache,
            k_scale,
            index_query,
            index_cache,
            index_scale,
            slot_mapping,
            index_slot_mapping,
            num_actual_tokens,
            num_tokens,
            ROWS=_C8_KV_ROWS,
            PAGE_SIZE=page_size,
            HEAD_DIM=head_dim,
            Q_WIDTH=num_q_heads * head_dim,
            PACKED_WIDTH=packed.shape[1],
            CACHE_PAGE_STRIDE=key_cache.stride(0),
            SCALE_PAGE_STRIDE=k_scale.stride(0),
            EPS=eps,
            enable_fp_fusion=False,
            multibuffer=False,
        )
        return query, index_query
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
        query_scale,
        index_query_scale,
        key_cache,
        value_cache,
        index_cache,
        index_scale if index_scale is not None else index_cache,
        k_scale if k_scale is not None else key_cache,
        v_scale if v_scale is not None else key_cache,
        slot_mapping,
        index_slot_mapping,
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
        CACHE_FP8=key_cache.dtype == torch.float8_e4m3fn,
        INDEX_FP8=index_cache.dtype == torch.float8_e4m3fn,
        QUERY_FP8=query_fp8,
        MATERIALIZE_INDEX_KEY=materialize_index_key,
        FP8_E4M3_MAX=FP8_E4M3_MAX,
        INDEX_INT8=index_scale is not None,
        KV_INT8=k_scale is not None and v_scale is not None,
        KS_STRIDE=k_scale.stride(0) if k_scale is not None else key_cache.shape[1],
        enable_fp_fusion=False,
    )
    return query, index_query
