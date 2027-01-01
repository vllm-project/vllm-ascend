# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.
"""MiniMax-M3 QK normalization, NeoX RoPE and paged cache insertion.

Packed or separate main/index projections produce Q and index Q. The A5
FP8/MXFP4 path schedules tiles across local attention groups. All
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
    bits = iqk.to(tl.bfloat16).to(tl.int16, bitcast=True).to(tl.int32).reshape(ROWS * 4, 32)
    magnitude = bits & 32767
    exponent = tl.max(magnitude, 1) >> 7
    scale = tl.where(exponent == 255, 255, tl.maximum(exponent - 2, 0))
    # Normal E2M1: keep one mantissa bit, rounding ties to even. Handle 0 and 0.5 separately.
    # In BF16 exponent units (128), 64 and -128 are the 0.75 and 0.25 rounding boundaries.
    if DECODE:
        # Compare the original BF16 magnitudes against two cutoffs per group.
        # Scales 1 and 2 need (32, 96) and (64, 192) for subnormals. At scale
        # zero move both cutoffs beyond 0x7fff, preserving the sign below.
        bias = tl.where(scale == 0, 65536, scale << 7)
        lower = tl.maximum(bias - 256, scale << 5)
        upper = tl.maximum(bias - 64, 96)
        small = (magnitude > lower[:, None]).to(tl.int32) + (magnitude >= upper[:, None]).to(tl.int32)
        # Bias is a multiple of 128. The tie bit therefore comes directly
        # from magnitude. Fold the rounding offset into the per-group bias.
        shifted = magnitude + (159 - bias)[:, None]
        rounded = (shifted + ((magnitude >> 6) & 1)) >> 6
        # Below the normal range the two exact BF16 cutoffs dominate.
        # At and above it the rounded result is at least two.
        code = tl.minimum(tl.maximum(rounded, small), 7)
        keep = tl.where(scale == 255, 0, 15)
        code = (code | ((bits >> 12) & 8)) & keep[:, None]
    else:
        centered = magnitude - (scale[:, None] << 7) + 128
        small = (centered > -128).to(tl.int32) + (centered >= 64).to(tl.int32)
        code = tl.minimum((centered + 31 + ((centered >> 6) & 1)) >> 6, 7)
        code = tl.where(centered < 128, small, code)
        code = tl.where(scale[:, None] == 255, 0, code | ((bits >> 12) & 8))
    low, high = tl.split(code.reshape(ROWS * 64, 2))
    data = (low | (high << 4)).to(tl.uint8)
    return data, scale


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
        if mx_query_scale is not None:
            # The index projection ends in a single K after the local or replicated Q heads.
            q_bytes: tl.constexpr = IQ_HEADS * 64
            q_groups: tl.constexpr = IQ_HEADS * 4
            row = index_packed + token * INDEX_INPUT_STRIDE + INDEX_OFFSET
            iqk = _norm_rope_with_scale(row, iqk_scale, cs, IQ_HEADS + 1, HEAD_DIM, ROTARY_DIM, EPS)
            data, scale = _pack_mxfp4_rows(iqk, IQ_HEADS + 1, DECODE=True)
            scales = scale.to(tl.uint8)
            tl.store(index_query + token * q_bytes + tl.arange(0, q_bytes), extract_slice(data, (0,), (q_bytes,), (1,)))
            tl.store(
                mx_query_scale + token * q_groups + tl.arange(0, q_groups),
                extract_slice(scales, (0,), (q_groups,), (1,)),
            )
            target = tl.load(index_slots + token, token < NUM_SLOTS, other=-1).to(tl.int64)
            if target >= 0:
                tl.store(index_cache + target * 64 + tl.arange(0, 64), extract_slice(data, (q_bytes,), (64,), (1,)))
                tl.store(mx_key_scale + target * 4 + tl.arange(0, 4), extract_slice(scales, (q_groups,), (4,), (1,)))
        else:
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


@triton.jit
def _encode_compact_fp4_rows(x):
    amax = tl.max(tl.abs(x), axis=1)
    scale = tl.where(amax > 0, amax / 6.0, 1.0).to(tl.bfloat16).to(tl.float32)
    y = tl.minimum(tl.abs(x / scale[:, None]), 6.0)
    # E2M1 in [0, 2) has step 0.5. FP32 spacing at 2**22 is 0.5, so adding
    # it performs one nearest-even rounding. Above 2, round away the low 22
    # mantissa bits with an even-tie correction, retaining the exponent carry.
    # 2097151 = 2**21 - 1. The FP32-to-E2M1 exponent bias change is (127 - 1) * 2.
    # Keep the normalized quotient in FP32: a BF16 cast can move it across a tie.
    raw = y.to(tl.int32, bitcast=True)
    upper = ((raw + 2097151 + ((raw >> 22) & 1)) >> 22) - 252
    lower = (y + 4194304.0).to(tl.int32, bitcast=True) & 7
    code = tl.where(y < 2.0, lower, upper)
    code = code | ((x < 0).to(tl.int32) << 3)
    return code, scale


@triton.jit
def _norm_rope_tile(
    ptr,
    scale,
    table,
    pos,
    tokens,
    valid,
    STRIDE: tl.constexpr,
    POSITION_STRIDE: tl.constexpr,
    COS_SIN_STRIDE: tl.constexpr,
    EPS: tl.constexpr,
    TILE: tl.constexpr,
    HEADS: tl.constexpr,
    bulk_start=None,
):
    # Read one pair of sine/cosine vectors per token for all HEADS heads.
    cols = tl.arange(0, HEADS * 128)
    rows = tl.load(ptr + tokens[:, None] * STRIDE + cols[None, :], valid[:, None], 0.0)
    x = rows.to(tl.float32).reshape(TILE * HEADS, 128)
    x = x * tl.rsqrt(tl.sum(x * x, 1) / 128 + EPS)[:, None] * scale
    # Keep unrotated lanes in BF16. Widen only the rotary slices for arithmetic.
    x = x.to(tl.bfloat16)
    p = tl.load(pos + tokens * POSITION_STRIDE, valid, 0).to(tl.int64)
    # Only the prefill K loop supplies a start. Recheck positions on every replay.
    if bulk_start is not None and COS_SIN_STRIDE == 64:
        first = tl.load(pos + bulk_start * POSITION_STRIDE).to(tl.int64)
        consecutive = tl.min(((first + tl.arange(0, TILE) == p) & valid).to(tl.int32), 0) == 1
    else:
        first, consecutive = 0, False
    if consecutive:
        cs = tl.load(table + first * 64 + tl.arange(0, TILE * 64)).reshape(TILE, 64)
    else:
        cs = tl.load(table + p[:, None] * COS_SIN_STRIDE + tl.arange(0, 64)[None, :])
    a = extract_slice(x, (0, 0), (TILE * HEADS, 32), (1, 1)).reshape(TILE, HEADS, 32).to(tl.float32)
    b = extract_slice(x, (0, 32), (TILE * HEADS, 32), (1, 1)).reshape(TILE, HEADS, 32).to(tl.float32)
    co = extract_slice(cs, (0, 0), (TILE, 32), (1, 1))[:, None, :].to(tl.float32)
    si = extract_slice(cs, (0, 32), (TILE, 32), (1, 1))[:, None, :].to(tl.float32)
    x = insert_slice(x, (a * co - b * si).to(x.dtype).reshape(TILE * HEADS, 32), (0, 0), (TILE * HEADS, 32), (1, 1))
    x = insert_slice(x, (b * co + a * si).to(x.dtype).reshape(TILE * HEADS, 32), (0, 32), (TILE * HEADS, 32), (1, 1))
    return x


@triton.jit
def _write_query_tile(
    pid,
    dim,
    packed,
    cos_sin,
    positions,
    q_weight,
    query,
    NUM_TOKENS,
    INPUT_STRIDE: tl.constexpr,
    POSITION_STRIDE: tl.constexpr,
    COS_SIN_STRIDE: tl.constexpr,
    EPS: tl.constexpr,
    Q_TILE: tl.constexpr,
    Q_PER_KV: tl.constexpr,
    GROUPS: tl.constexpr = 1,
):
    head = pid % GROUPS
    width: tl.constexpr = Q_PER_KV * 128
    tok = (pid // GROUPS) * Q_TILE + tl.arange(0, Q_TILE)
    good = tok < NUM_TOKENS
    gain = 1.0 + tl.load(q_weight + dim).to(tl.float32)
    q = _norm_rope_tile(
        packed + head * width,
        gain[None, :],
        cos_sin,
        positions,
        tok,
        good,
        INPUT_STRIDE,
        POSITION_STRIDE,
        COS_SIN_STRIDE,
        EPS,
        Q_TILE,
        Q_PER_KV,
    )
    if query.dtype.element_ty != tl.bfloat16:
        q = q.to(tl.float32)
        q = tl.maximum(q, -448.0, propagate_nan=tl.PropagateNan.ALL)
        q = tl.minimum(q, 448.0, propagate_nan=tl.PropagateNan.ALL)
    tl.store(
        query + (tok[:, None] * GROUPS + head) * width + tl.arange(0, width)[None, :],
        q.reshape(Q_TILE, width),
        good[:, None],
    )


@triton.jit
def _write_index_tile(
    pid,
    dim,
    index_packed,
    cos_sin,
    positions,
    iq_weight,
    ik_weight,
    index_query,
    index_cache,
    index_slots,
    mx_query_scale,
    mx_key_scale,
    NUM_TOKENS,
    NUM_SLOTS,
    IQ_HEADS: tl.constexpr,
    INDEX_INPUT_STRIDE: tl.constexpr,
    INDEX_OFFSET: tl.constexpr,
    POSITION_STRIDE: tl.constexpr,
    COS_SIN_STRIDE: tl.constexpr,
    EPS: tl.constexpr,
    INDEX_TILE: tl.constexpr,
    INDEX_I32: tl.constexpr = False,
    DECODE: tl.constexpr = False,
):
    it = pid * INDEX_TILE + tl.arange(0, INDEX_TILE)
    iv = it < NUM_TOKENS
    iqa = tl.load(iq_weight + dim).to(tl.float32)
    ika = tl.load(ik_weight + dim).to(tl.float32)
    h: tl.constexpr = IQ_HEADS + 1
    ig = 1.0 + tl.where((tl.arange(0, INDEX_TILE * h) % h)[:, None] < IQ_HEADS, iqa[None, :], ika[None, :])
    x = _norm_rope_tile(
        index_packed + INDEX_OFFSET,
        ig,
        cos_sin,
        positions,
        it,
        iv,
        INDEX_INPUT_STRIDE,
        POSITION_STRIDE,
        COS_SIN_STRIDE,
        EPS,
        INDEX_TILE,
        h,
    )
    bytes_, sc = _pack_mxfp4_rows(x, INDEX_TILE * h, DECODE=DECODE)
    by = bytes_.reshape(INDEX_TILE, h * 64)
    s = sc.to(tl.uint8).reshape(INDEX_TILE, h * 4)
    target = tl.load(index_slots + it, it < NUM_SLOTS, -1).to(tl.int64)
    if INDEX_I32:
        # The caller bounds valid byte offsets by the contiguous index cache size.
        # Normalize all negative sentinels before narrowing to keep them masked.
        target = tl.maximum(target, -1).to(tl.int32)
    tl.store(
        index_query + it[:, None] * (IQ_HEADS * 64) + tl.arange(0, IQ_HEADS * 64)[None, :],
        extract_slice(by, (0, 0), (INDEX_TILE, IQ_HEADS * 64), (1, 1)),
        iv[:, None],
    )
    tl.store(
        mx_query_scale + it[:, None] * (IQ_HEADS * 4) + tl.arange(0, IQ_HEADS * 4)[None, :],
        extract_slice(s, (0, 0), (INDEX_TILE, IQ_HEADS * 4), (1, 1)),
        iv[:, None],
    )
    tl.store(
        index_cache + target[:, None] * 64 + tl.arange(0, 64)[None, :],
        extract_slice(by, (0, IQ_HEADS * 64), (INDEX_TILE, 64), (1, 1)),
        target[:, None] >= 0,
    )
    tl.store(
        mx_key_scale + target[:, None] * 4 + tl.arange(0, 4)[None, :],
        extract_slice(s, (0, IQ_HEADS * 4), (INDEX_TILE, 4), (1, 1)),
        target[:, None] >= 0,
    )


@triton.jit
def _store_cache_rows(
    dst, x, slot, first, contiguous, PAGE_STRIDE: tl.constexpr, ROWS: tl.constexpr, WIDTH: tl.constexpr
):
    if contiguous:
        start = (first >> 7) * PAGE_STRIDE + (first & 127) * WIDTH
        tl.store(dst + start + tl.arange(0, ROWS * WIDTH), x.reshape(ROWS * WIDTH))
    else:
        offset = (slot >> 7) * PAGE_STRIDE + (slot & 127) * WIDTH
        tl.store(dst + offset[:, None] + tl.arange(0, WIDTH)[None, :], x.reshape(ROWS, WIDTH), slot[:, None] >= 0)


@triton.jit
def _store_c4_plane(
    x,
    data,
    scales,
    slot,
    first,
    contiguous,
    DATA_STRIDE: tl.constexpr,
    SCALE_STRIDE: tl.constexpr,
    TILE: tl.constexpr,
    GROUPS: tl.constexpr,
    HEAD_MAJOR: tl.constexpr = False,
):
    code, sc = _encode_compact_fp4_rows(x.reshape(TILE * GROUPS * 8, 16))
    lo, hi = tl.split(code.reshape(TILE * GROUPS * 64, 2))
    packed = (lo | (hi << 4)).to(tl.uint8)
    if HEAD_MAJOR:
        # Head-major C4 planes are [page, head, token, lane]. Keep the page
        # stride independent for codes (bytes) and scales (BF16 elements).
        row = slot & 127
        page = slot >> 7
        c = tl.arange(0, GROUPS * 64)
        s = tl.arange(0, GROUPS * 8)
        code_col = (c // 64) * (128 * 64) + c % 64
        scale_col = (s // 8) * (128 * 8) + s % 8
        kv = slot[:, None] >= 0
        code_base = data + (page * DATA_STRIDE + row * 64)[:, None]
        scale_base = scales + (page * SCALE_STRIDE + row * 8)[:, None]
        tl.store(code_base + code_col[None, :], packed.reshape(TILE, GROUPS * 64), kv)
        tl.store(scale_base + scale_col[None, :], sc.reshape(TILE, GROUPS * 8), kv)
    else:
        _store_cache_rows(data, packed, slot, first, contiguous, DATA_STRIDE, TILE, GROUPS * 64)
        _store_cache_rows(scales, sc, slot, first, contiguous, SCALE_STRIDE, TILE, GROUPS * 8)


@triton.jit
def _write_main_cache_tile(
    pid,
    dim,
    packed,
    cos_sin,
    positions,
    k_weight,
    key_cache,
    value_cache,
    packed_k,
    packed_v,
    scale_k,
    scale_v,
    slots,
    NUM_TOKENS,
    NUM_SLOTS,
    INPUT_STRIDE: tl.constexpr,
    POSITION_STRIDE: tl.constexpr,
    COS_SIN_STRIDE: tl.constexpr,
    EPS: tl.constexpr,
    PK_BLOCK: tl.constexpr,
    PV_BLOCK: tl.constexpr,
    SK_BLOCK: tl.constexpr,
    SV_BLOCK: tl.constexpr,
    COMPACT_A8C4: tl.constexpr,
    KV_TILE: tl.constexpr,
    Q_PER_KV: tl.constexpr,
    SPLIT_V: tl.constexpr = False,
    PREFILL: tl.constexpr = False,
    GROUPS: tl.constexpr = 1,
    KV_I32: tl.constexpr = False,
    HEAD_MAJOR: tl.constexpr = False,
):
    # One program owns all local KV heads of a row.
    start = pid * KV_TILE
    kt = start + tl.arange(0, KV_TILE)
    slot = tl.load(slots + kt, kt < NUM_SLOTS, -1).to(tl.int64)
    kg = 1.0 + tl.load(k_weight + dim).to(tl.float32)
    kv = kt < NUM_TOKENS
    k = _norm_rope_tile(
        packed + GROUPS * Q_PER_KV * 128,
        kg[None, :],
        cos_sin,
        positions,
        kt,
        kv,
        INPUT_STRIDE,
        POSITION_STRIDE,
        COS_SIN_STRIDE,
        EPS,
        KV_TILE,
        GROUPS,
        bulk_start=start if PREFILL else None,
    )
    k = k.to(tl.float32)
    cols = tl.arange(0, GROUPS * 128)
    v = tl.load(
        packed + GROUPS * (Q_PER_KV + 1) * 128 + kt[:, None] * INPUT_STRIDE + cols[None, :], kv[:, None], 0.0
    ).to(tl.float32)
    if KV_I32:
        # Keep negative int64 sentinels masked when narrowing.
        slot = tl.maximum(slot, -1).to(tl.int32)
    if (GROUPS > 1 or PREFILL) and not HEAD_MAJOR:
        # Validate the live mapping on every replay. Even consecutive slots
        # cannot cross a C4 page's scale plane or a gap between physical pages.
        first = tl.load(slots + start, start < NUM_SLOTS, -1).to(tl.int64)
        if PREFILL:
            contiguous = (first >= 0) & (tl.min((slot == first + tl.arange(0, KV_TILE)).to(tl.int32), 0) == 1)
        else:
            # The short decode tiles need only a few scalar comparisons.
            contiguous = first >= 0
            for i in tl.static_range(1, KV_TILE):
                other = tl.load(slots + start + i, start + i < NUM_SLOTS, -1).to(tl.int64)
                contiguous = contiguous & (other == first + i)
        if COMPACT_A8C4 or PK_BLOCK != GROUPS * 16384 or PV_BLOCK != GROUPS * 16384:
            contiguous = contiguous & ((first & 127) + KV_TILE <= 128)
    else:
        first = 0
        contiguous = False
    if COMPACT_A8C4:
        _store_c4_plane(k, packed_k, scale_k, slot, first, contiguous, PK_BLOCK, SK_BLOCK, KV_TILE, GROUPS, HEAD_MAJOR)
        if not SPLIT_V:
            _store_c4_plane(
                v, packed_v, scale_v, slot, first, contiguous, PV_BLOCK, SV_BLOCK, KV_TILE, GROUPS, HEAD_MAJOR
            )
    else:
        k = tl.minimum(tl.maximum(k, -448.0), 448.0)
        v = tl.minimum(tl.maximum(v, -448.0), 448.0)
        _store_cache_rows(key_cache, k, slot, first, contiguous, PK_BLOCK, KV_TILE, GROUPS * 128)
        _store_cache_rows(value_cache, v, slot, first, contiguous, PV_BLOCK, KV_TILE, GROUPS * 128)


@triton.jit
def _prefill_q_start(core, grid, nq, ni, tail):
    # Price extra KV and index tiles as one and five Q tiles on A5.
    extra = ni % grid
    work = nq + 6 * extra
    kv = tl.minimum(core, extra)
    index = tl.maximum(core - (grid - extra), 0)
    # The partial KV tile uses masked loads and stores. Leave enough Q work
    # for a core that owns both remainders so the boundaries stay monotonic.
    last = (ni - 1) % grid
    penalty = tl.where(tail, tl.minimum(work // grid - 6, 6), 0)
    return core * (work + penalty) // grid - kv - 5 * index - tl.where(core > last, penalty, 0)


@triton.jit(do_not_specialize=["NUM_TOKENS", "NUM_SLOTS"])
def _minimax_qknorm_rope_cache_tiled_kernel(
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
    slots,
    index_slots,
    mx_query_scale,
    mx_key_scale,
    NUM_TOKENS,
    NUM_SLOTS,
    IQ_HEADS: tl.constexpr,
    INPUT_STRIDE: tl.constexpr,
    INDEX_INPUT_STRIDE: tl.constexpr,
    INDEX_OFFSET: tl.constexpr,
    POSITION_STRIDE: tl.constexpr,
    COS_SIN_STRIDE: tl.constexpr,
    EPS: tl.constexpr,
    PK_BLOCK: tl.constexpr,
    PV_BLOCK: tl.constexpr,
    SK_BLOCK: tl.constexpr,
    SV_BLOCK: tl.constexpr,
    COMPACT_A8C4: tl.constexpr,
    Q_TILE: tl.constexpr,
    INDEX_TILE: tl.constexpr,
    KV_TILE: tl.constexpr,
    INDEX_I32: tl.constexpr,
    PREFILL: tl.constexpr,
    GROUPS: tl.constexpr,
    Q_PER_KV: tl.constexpr,
    SPLIT_V: tl.constexpr,
    PAIR_QI: tl.constexpr,
    KV_I32: tl.constexpr,
    HEAD_MAJOR: tl.constexpr,
):
    rows = NUM_TOKENS
    pid = tl.program_id(0).to(tl.int64)
    ni = (rows + INDEX_TILE - 1) // INDEX_TILE
    dim = tl.arange(0, 128)

    if PREFILL:
        nq = (rows + Q_TILE - 1) // Q_TILE
        grid = tl.num_programs(0).to(tl.int64)
        tl.static_assert(INDEX_TILE == KV_TILE)
        if KV_TILE == 64:
            tail = rows % KV_TILE != 0
            qfirst = _prefill_q_start(pid, grid, nq, ni, tail)
            qend = _prefill_q_start(pid + 1, grid, nq, ni, tail)
            qstep = 1
        else:
            qfirst, qend, qstep = pid, nq, grid
        for qi in range(qfirst, qend, qstep):
            _write_query_tile(
                qi,
                dim,
                packed,
                cos_sin,
                positions,
                q_weight,
                query,
                NUM_TOKENS,
                INPUT_STRIDE,
                POSITION_STRIDE,
                COS_SIN_STRIDE,
                EPS,
                Q_TILE,
                Q_PER_KV,
            )
        # Low cores own the K/V remainder, high cores the index remainder.
        for ii in range(grid - 1 - pid, ni, grid):
            _write_index_tile(
                ii,
                dim,
                index_packed,
                cos_sin,
                positions,
                iq_weight,
                ik_weight,
                index_query,
                index_cache,
                index_slots,
                mx_query_scale,
                mx_key_scale,
                NUM_TOKENS,
                NUM_SLOTS,
                IQ_HEADS,
                INDEX_INPUT_STRIDE,
                INDEX_OFFSET,
                POSITION_STRIDE,
                COS_SIN_STRIDE,
                EPS,
                INDEX_TILE,
                INDEX_I32,
            )
        for ki in range(pid, ni, grid):
            _write_main_cache_tile(
                ki,
                dim,
                packed,
                cos_sin,
                positions,
                k_weight,
                key_cache,
                value_cache,
                packed_k,
                packed_v,
                scale_k,
                scale_v,
                slots,
                NUM_TOKENS,
                NUM_SLOTS,
                INPUT_STRIDE,
                POSITION_STRIDE,
                COS_SIN_STRIDE,
                EPS,
                PK_BLOCK,
                PV_BLOCK,
                SK_BLOCK,
                SV_BLOCK,
                COMPACT_A8C4,
                KV_TILE,
                Q_PER_KV,
                PREFILL=True,
            )
    else:
        # Pair equally sized Q and index tiles only for a single KV group.
        nk = (rows + KV_TILE - 1) // KV_TILE
        nv = (rows + 7) // 8 if SPLIT_V else 0
        if PAIR_QI:
            ki, ii, qi = pid - ni, pid, pid
            write_k = pid >= ni
        else:
            ki, ii, qi = pid, pid - nk - nv, pid - nk - nv - ni
            write_k = pid < nk
        if write_k:
            _write_main_cache_tile(
                ki,
                dim,
                packed,
                cos_sin,
                positions,
                k_weight,
                key_cache,
                value_cache,
                packed_k,
                packed_v,
                scale_k,
                scale_v,
                slots,
                rows,
                NUM_SLOTS,
                INPUT_STRIDE,
                POSITION_STRIDE,
                COS_SIN_STRIDE,
                EPS,
                PK_BLOCK,
                PV_BLOCK,
                SK_BLOCK,
                SV_BLOCK,
                COMPACT_A8C4,
                KV_TILE,
                Q_PER_KV,
                SPLIT_V,
                GROUPS=GROUPS,
                KV_I32=KV_I32,
                HEAD_MAJOR=HEAD_MAJOR,
            )
        elif SPLIT_V and pid < nk + nv:
            # A single KV group can use spare programs for independent V tiles.
            vt = (pid - nk) * 8 + tl.arange(0, 8)
            slot = tl.load(slots + vt, vt < NUM_SLOTS, -1).to(tl.int64)
            if KV_I32:
                slot = tl.maximum(slot, -1).to(tl.int32)
            v = tl.load(
                packed + (Q_PER_KV + 1) * 128 + vt[:, None] * INPUT_STRIDE + dim[None, :], (vt < rows)[:, None], 0.0
            )
            _store_c4_plane(v.to(tl.float32), packed_v, scale_v, slot, 0, False, PV_BLOCK, SV_BLOCK, 8, 1)
        else:
            if ii < ni:
                _write_index_tile(
                    ii,
                    dim,
                    index_packed,
                    cos_sin,
                    positions,
                    iq_weight,
                    ik_weight,
                    index_query,
                    index_cache,
                    index_slots,
                    mx_query_scale,
                    mx_key_scale,
                    rows,
                    NUM_SLOTS,
                    IQ_HEADS,
                    INDEX_INPUT_STRIDE,
                    INDEX_OFFSET,
                    POSITION_STRIDE,
                    COS_SIN_STRIDE,
                    EPS,
                    INDEX_TILE,
                    INDEX_I32,
                    DECODE=True,
                )
            if PAIR_QI or ii >= ni:
                _write_query_tile(
                    qi,
                    dim,
                    packed,
                    cos_sin,
                    positions,
                    q_weight,
                    query,
                    rows,
                    INPUT_STRIDE,
                    POSITION_STRIDE,
                    COS_SIN_STRIDE,
                    EPS,
                    Q_TILE,
                    Q_PER_KV,
                    GROUPS=GROUPS,
                )


def _decode_tiles(
    rows: int, groups: int, index_heads: int, cores: int, compact: bool
) -> tuple[int, int, int, bool, bool]:
    """Return Q, index and KV tile heights, Q/index pairing and a separate V flag."""
    q = triton.cdiv(rows, 4)
    if groups > 1:
        # Try to keep the grid within one or two waves. Widen Q first, then KV.
        kv = max(2, 8 // groups)
        nk = triton.cdiv(rows, kv)
        wide = groups * triton.cdiv(rows, 8)
        for budget in (cores - q, 2 * cores - q):
            if groups * q + nk <= budget:
                break
            if wide + nk <= budget:
                return 8, 4, kv, False, False
            if wide + q <= budget:
                return 8, 4, 4, False, False
        return 4, 4, kv, False, False
    # Split C4 K and V only when all four groups fit in a single wave.
    if 2 * triton.cdiv(rows, 6) + triton.cdiv(rows, 2) + triton.cdiv(rows, 8) <= cores:
        return 6, 2, 6 if compact else 8, False, compact
    if 3 * q <= cores:
        return 4, 4, 4, False, False
    # Pair equal Q/index tiles. A single index head leaves room to rebalance
    # compact KV writes or to pull the entire grid back into one wave.
    waves = triton.cdiv(q + triton.cdiv(rows, 10), cores)
    if index_heads == 1:
        if compact and 2 * q <= cores:
            return 4, 4, 4, True, False
        if waves > 1 and triton.cdiv(rows, 6) + triton.cdiv(rows, 8) <= cores:
            return 6, 6, 8, True, False
    kv = 8 if q + triton.cdiv(rows, 8) <= waves * cores else 10
    return 4, 4, kv, True, False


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

    Main and index caches use [block, token, head, dim] and [block, token, dim].
    Tiled writes also accept compact views with the head and token axes swapped.
    Head dimensions must match (the MiniMax-M3 128-wide main/index heads).
    The caller owns cache lifetime and orders cache readers after this call.
    ``query_fp8`` preserves BF16 RoPE-output rounding before saturating to
    E4M3. Use it only when the query consumer accepts FP8; KV/index-cache
    writes and the index-query dtype are unchanged.
    tile_prefill and tile_decode allow multi-row programs on pure A3 steps.
    A5 multi-head prefill uses the flat grid for BF16 and FP8 queries.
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
        assert head_dim == 128 and rotary_dim == 64 and num_index_heads in (1, 2, 4)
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
    cores = get_vectorcore_num()
    extras = a8c4_cache if a8c4_cache is not None else (key_cache, value_cache, key_cache, value_cache)
    # Multi-head prefill may feed BF16 Q directly into sparse attention.
    multi_prefill = (
        has_prefill
        and num_kv_heads in (2, 4)
        and torch.float8_e4m3fn == key_cache.dtype
        and query.dtype in (torch.bfloat16, torch.float8_e4m3fn)
    )
    # The persistent prefill loop owns a single KV head. For multiple
    # heads use the flat grid, where each Q tile owns one group.
    single_prefill = has_prefill and num_kv_heads == num_index_heads == 1 and not compact_a8c4
    if (
        mxfp4_scales is not None
        and (query_fp8 or multi_prefill)
        and num_q_heads in (8 * num_kv_heads, 16 * num_kv_heads)
        and key_cache.shape[1] == 128
        and (
            compact_a8c4
            or (
                a8c4_cache is None
                and key_cache.stride()[1:] == value_cache.stride()[1:] == (128 * num_kv_heads, 128, 1)
            )
        )
        and (not has_prefill or multi_prefill or single_prefill)
    ):
        # Only narrow offsets if the entire physical allocation fits, including page gaps.
        kv_i32 = not has_prefill and all(
            0 < plane.shape[0] * plane.stride(0) * plane.element_size() <= 2**31 for plane in extras
        )
        if single_prefill:
            bq, pair_qi, split_v, n = 8, False, False, cores
            # Widen once one 32-row tile per core no longer covers the input.
            bi = bk = 64 if num_tokens > cores * 32 else 32
        else:
            if multi_prefill:
                bq, bi, bk, pair_qi, split_v = 8, 8, 4, False, False
            else:
                bq, bi, bk, pair_qi, split_v = _decode_tiles(
                    num_tokens, num_kv_heads, num_index_heads, cores, compact_a8c4
                )
            n = triton.cdiv(num_tokens, bi) + triton.cdiv(num_tokens, bk)
            if split_v:
                n += triton.cdiv(num_tokens, 8)
            if not pair_qi:
                n += num_kv_heads * triton.cdiv(num_tokens, bq)
        # The physical byte container always looks token-major. Only the
        # compact views describe the order of heads and tokens within a page.
        head_major = compact_a8c4 and num_kv_heads > 1 and extras[0].shape[1] == num_kv_heads
        _minimax_qknorm_rope_cache_tiled_kernel[(n,)](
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
            *extras,
            slot_mapping,
            index_slot_mapping,
            *mxfp4_scales,
            num_tokens,
            num_actual_tokens,
            num_index_heads,
            packed.stride(0),
            index_packed.stride(0),
            index_offset,
            positions.stride(0),
            cos_sin_cache.stride(0),
            eps,
            *(tensor.stride(0) for tensor in extras),
            compact_a8c4,
            bq,
            bi,
            bk,
            # Index K has 64 bytes per slot, its scale only four.
            index_cache.numel() <= 2**31,
            single_prefill,
            num_kv_heads,
            num_q_heads // num_kv_heads,
            split_v,
            pair_qi,
            kv_i32,
            head_major,
            multibuffer=False,
            hfusion_enable_multiple_consumer_fusion=True,
            enable_fp_fusion=False,
        )
        return query, index_query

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
    num_programs = min(num_tokens // q_rows, cores)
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
