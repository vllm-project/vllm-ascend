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
):
    program = tl.program_id(0).to(tl.int64)
    programs = tl.num_programs(0).to(tl.int64)
    weight_dim = tl.arange(0, HEAD_DIM)
    q_weight_value = tl.load(q_weight + weight_dim).to(tl.float32)
    k_weight_value = tl.load(k_weight + weight_dim).to(tl.float32)
    iq_weight_value = tl.load(iq_weight + weight_dim).to(tl.float32)
    ik_weight_value = tl.load(ik_weight + weight_dim).to(tl.float32)
    qk_weight = tl.where(
        tl.arange(0, Q_HEADS + KV_HEADS)[:, None] < Q_HEADS,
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
                        r = tl.div_rn(ik, scale)
                        ik_q = tl.minimum(tl.maximum(tl.extra.cann.libdevice.nearbyint(r), -127.0), 127.0).to(tl.int8)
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
):
    # Read one pair of sine/cosine vectors per token for all HEADS heads.
    cols = tl.arange(0, HEADS * 128)
    rows = tl.load(ptr + tokens[:, None] * STRIDE + cols[None, :], valid[:, None], 0.0)
    x = rows.to(tl.float32).reshape(TILE * HEADS, 128)
    x = x * tl.rsqrt(tl.sum(x * x, 1) / 128 + EPS)[:, None] * scale
    x = x.to(tl.bfloat16).to(tl.float32)
    p = tl.load(pos + tokens * POSITION_STRIDE, valid, 0).to(tl.int64)
    cs = tl.load(table + p[:, None] * COS_SIN_STRIDE + tl.arange(0, 64)[None, :]).to(tl.float32)
    a = extract_slice(x, (0, 0), (TILE * HEADS, 32), (1, 1)).reshape(TILE, HEADS, 32)
    b = extract_slice(x, (0, 32), (TILE * HEADS, 32), (1, 1)).reshape(TILE, HEADS, 32)
    co = extract_slice(cs, (0, 0), (TILE, 32), (1, 1))[:, None, :]
    si = extract_slice(cs, (0, 32), (TILE, 32), (1, 1))[:, None, :]
    x = insert_slice(x, (a * co - b * si).reshape(TILE * HEADS, 32), (0, 0), (TILE * HEADS, 32), (1, 1))
    x = insert_slice(x, (b * co + a * si).reshape(TILE * HEADS, 32), (0, 32), (TILE * HEADS, 32), (1, 1))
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
):
    tok = pid * Q_TILE + tl.arange(0, Q_TILE)
    good = tok < NUM_TOKENS
    gain = 1.0 + tl.load(q_weight + dim).to(tl.float32)
    q = _norm_rope_tile(
        packed,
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
        16,
    )
    q = q.to(tl.bfloat16).to(tl.float32)
    q = tl.maximum(q, -448.0, propagate_nan=tl.PropagateNan.ALL)
    q = tl.minimum(q, 448.0, propagate_nan=tl.PropagateNan.ALL)
    tl.store(query + tok[:, None] * 2048 + tl.arange(0, 2048)[None, :], q.reshape(Q_TILE, 2048), good[:, None])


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
    bytes_, sc = _pack_mxfp4_rows(x, INDEX_TILE * h, DECODE=IQ_HEADS == 4)
    by = bytes_.reshape(INDEX_TILE, h * 64)
    s = sc.to(tl.uint8).reshape(INDEX_TILE, h * 4)
    target = tl.load(index_slots + it, it < NUM_SLOTS, -1).to(tl.int64)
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
):
    # M3 main layout is 16 Q heads, one K head and one V head of width 128.
    kt = pid * KV_TILE + tl.arange(0, KV_TILE)
    slot = tl.load(slots + kt, kt < NUM_SLOTS, -1).to(tl.int64)
    kg = 1.0 + tl.load(k_weight + dim).to(tl.float32)
    kv = kt < NUM_TOKENS
    k = _norm_rope_tile(
        packed + 2048,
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
        1,
    )
    k = k.to(tl.bfloat16).to(tl.float32)
    v = tl.load(packed + 2176 + kt[:, None] * INPUT_STRIDE + dim[None, :], kv[:, None], 0.0).to(tl.float32)
    block = slot // 128
    off = slot % 128
    if COMPACT_A8C4:
        for side in tl.static_range(2):
            if side == 0:
                data_ptr = packed_k
                sc_ptr = scale_k
                bi = block * PK_BLOCK
                bs = block * SK_BLOCK
                mat = k
            else:
                data_ptr = packed_v
                sc_ptr = scale_v
                bi = block * PV_BLOCK
                bs = block * SV_BLOCK
                mat = v
            code, scales = _encode_compact_fp4_rows(mat.reshape(KV_TILE * 8, 16))
            lo, hi = tl.split(code.reshape(KV_TILE * 64, 2))
            data = (lo | (hi << 4)).to(tl.uint8).reshape(KV_TILE, 64)
            tl.store(data_ptr + (bi + off * 64)[:, None] + tl.arange(0, 64)[None, :], data, slot[:, None] >= 0)
            tl.store(
                sc_ptr + (bs + off * 8)[:, None] + tl.arange(0, 8)[None, :],
                scales.reshape(KV_TILE, 8),
                slot[:, None] >= 0,
            )
    else:
        k = tl.minimum(tl.maximum(k, -448.0), 448.0)
        v = tl.minimum(tl.maximum(v, -448.0), 448.0)
        tl.store(key_cache + (block * PK_BLOCK + off * 128)[:, None] + dim[None, :], k, slot[:, None] >= 0)
        tl.store(value_cache + (block * PV_BLOCK + off * 128)[:, None] + dim[None, :], v, slot[:, None] >= 0)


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
):
    # On decode, separate program ranges own Q, index Q/K and main K/V tiles.
    pid = tl.program_id(0).to(tl.int64)
    nq = (NUM_TOKENS + Q_TILE - 1) // Q_TILE
    ni = (NUM_TOKENS + INDEX_TILE - 1) // INDEX_TILE
    dim = tl.arange(0, 128)

    if IQ_HEADS == 1:
        # Long prefills reuse a fixed grid across all three sets of tiles.
        grid = tl.num_programs(0).to(tl.int64)
        for qi in range(pid, nq, grid):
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
            )
        for ii in range(pid, ni, grid):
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
            )
        for ki in range(pid, (NUM_TOKENS + KV_TILE - 1) // KV_TILE, grid):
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
            )
    else:
        if pid < nq:
            _write_query_tile(
                pid,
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
            )
        elif pid < nq + ni:
            _write_index_tile(
                pid - nq,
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
            )
        else:
            _write_main_cache_tile(
                pid - nq - ni,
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
    # Each program owns tokens congruent to its id modulo this grid.
    num_programs = min(num_tokens, get_vectorcore_num())
    extras = a8c4_cache if a8c4_cache is not None else (key_cache, value_cache, key_cache, value_cache)
    # For long single-KV-head batches, stage only the new BF16 rows (4 MiB
    # at Q=8192). Reuse the same slot mapping and physical C4 layout.
    pack_prefill = has_prefill and compact_a8c4 and num_kv_heads == 1 and num_actual_tokens >= 2048
    planes = extras
    if pack_prefill:
        pending = torch.empty((2, num_actual_tokens, head_dim), device=packed.device, dtype=packed.dtype)
        planes = (pending[0], pending[1], extras[2], extras[3])
    if (
        mxfp4_scales is not None
        and num_q_heads == 16
        and num_kv_heads == 1
        and query_fp8
        and packed.dtype == torch.bfloat16
        and torch.float8_e4m3fn == key_cache.dtype
        and key_cache.shape[1] == 128
        and ((not has_prefill and 32 <= num_tokens <= 512) or (has_prefill and not compact_a8c4 and num_tokens >= 4096))
        and get_vectorcore_num() in (56, 64)
        and (compact_a8c4 or (a8c4_cache is None and key_cache.stride(1) == value_cache.stride(1) == 128))
    ):
        if has_prefill:
            bq, bi, bk = 4, 32, 32
            n = get_vectorcore_num()
        else:
            # A 64-row decode fits a single wave of 54 programs on both A5 SKUs.
            # For longer batches allow finer Q scheduling and amortize FP4 packing.
            bq, bi, bk = (4, 3, 4) if num_tokens <= 66 else (2, 4, 8)
            n = triton.cdiv(num_tokens, bq) + triton.cdiv(num_tokens, bi) + triton.cdiv(num_tokens, bk)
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
            *planes,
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
            enable_fp_fusion=False,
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
        key_cache,
        value_cache,
        index_cache,
        *planes,
        index_scale if index_scale is not None else index_cache,
        k_scale if k_scale is not None else key_cache,
        v_scale if v_scale is not None else key_cache,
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
        enable_fp_fusion=False,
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
