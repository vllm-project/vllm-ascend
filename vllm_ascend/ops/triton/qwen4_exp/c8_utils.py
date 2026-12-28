# SPDX-License-Identifier: Apache-2.0
"""Shared symmetric INT8 C8 rounding and MRoPE helpers for Qwen4Exp QSA."""

from __future__ import annotations

from vllm.triton_utils import tl, triton

from vllm_ascend.models.qwen4_exp.c8_formats import INT8_C8_QUANT_MAX
from vllm_ascend.ops.triton.qwen4_exp.qsa_layout import GBSA_COMPRESS_RATIO, INDEXER_HEAD_DIM, MXFP8_HEAD_DIM
from vllm_ascend.ops.triton.triton_utils import get_vectorcore_num, init_device_properties_triton

QSA_COMPRESS_RATIO = GBSA_COMPRESS_RATIO
QSA_MAIN_HEAD_DIM = MXFP8_HEAD_DIM
QSA_INDEX_HEAD_DIM = INDEXER_HEAD_DIM
QSA_ROPE_DIM = 64
# Qwen4Exp / Qwen3.8 interleaved 3D MRoPE half-dimension [T, H, W] = [11, 11, 10] (sum = 32 = ROPE_DIM // 2).
QSA_MROPE_SECTION_H = 11
QSA_MROPE_SECTION_W = 10
QSA_MROPE_STRIDE_MOD = 3
QSA_QUANT_MAX = float(INT8_C8_QUANT_MAX)
QSA_VALUE_MIN = -128.0


def get_qsa_c8_vector_cores() -> int:
    """Return active NPU vector-core count, initializing Triton device properties on demand."""
    try:
        return get_vectorcore_num()
    except AssertionError:
        init_device_properties_triton()
        return get_vectorcore_num()


@triton.jit
def round_c8_symmetric(x, scale):
    """Round finite BF16 values promoted to FP32 using a positive FP32 C8 scale.

    Return integral FP32 values. Callers clamp and cast to symmetric INT8.
    """
    QUANT_MAX: tl.constexpr = 127.0
    LOCATOR_MARGIN: tl.constexpr = 0.25
    # Keep the leading 16 of 24 significand bits so multiplying by a
    # half-step (at most 8 significant bits) is exact in FP32.
    SCALE_HI_MASK: tl.constexpr = -(1 << 8)
    inv = tl.div_rn(1.0, scale)
    # Bias only the locator toward zero by at most 0.25 codes. This keeps
    # ties in the same interval and avoids 127.5 * scale overflowing at
    # BF16 max. Use the unmodified reciprocal for the actual correction.
    locator = inv * ((QUANT_MAX - LOCATOR_MARGIN) / QUANT_MAX)
    half = tl.floor(x * locator) + 0.5
    # Near a tie, rescale the small residual before rounding to even.
    hi = (scale.to(tl.int32, bitcast=True) & SCALE_HI_MASK).to(tl.float32, bitcast=True)
    residual = (x - half * hi) - half * (scale - hi)
    return tl.extra.cann.libdevice.nearbyint(half + residual * inv)


@triton.jit
def _clamp_pos(pos, cache_rows):
    return tl.minimum(tl.maximum(pos, 0), cache_rows - 1).to(tl.int64)


@triton.jit
def _mrope_cos_sin_scalar(
    p0_in,
    p1_in,
    p2_in,
    cos_sin_ptr,
    cache_rows,
    cache_stride,
    HALF_ROPE: tl.constexpr,
    SINGLE_AXIS: tl.constexpr,
    H_LIM: tl.constexpr = QSA_MROPE_STRIDE_MOD * QSA_MROPE_SECTION_H,
    W_LIM: tl.constexpr = QSA_MROPE_STRIDE_MOD * QSA_MROPE_SECTION_W,
    MOD: tl.constexpr = QSA_MROPE_STRIDE_MOD,
):
    """Load one token's interleaved [11, 11, 10] MRoPE (cos, sin) row."""
    p0 = _clamp_pos(p0_in, cache_rows)
    offs = tl.arange(0, HALF_ROPE)
    b0 = cos_sin_ptr + p0 * cache_stride
    if SINGLE_AXIS:
        c = tl.load(b0 + offs)
        s = tl.load(b0 + HALF_ROPE + offs)
    else:
        p1 = _clamp_pos(p1_in, cache_rows)
        p2 = _clamp_pos(p2_in, cache_rows)
        if (p0 == p1) & (p0 == p2):
            c = tl.load(b0 + offs)
            s = tl.load(b0 + HALF_ROPE + offs)
        else:
            hm = ((offs % MOD) == 1) & (offs <= H_LIM)
            wm = ((offs % MOD) == 2) & (offs <= W_LIM)
            tm = ~(hm | wm)
            b1 = cos_sin_ptr + p1 * cache_stride
            b2 = cos_sin_ptr + p2 * cache_stride
            c = (
                tl.load(b0 + offs, mask=tm, other=0.0)
                + tl.load(b1 + offs, mask=hm, other=0.0)
                + tl.load(b2 + offs, mask=wm, other=0.0)
            )
            s = (
                tl.load(b0 + HALF_ROPE + offs, mask=tm, other=0.0)
                + tl.load(b1 + HALF_ROPE + offs, mask=hm, other=0.0)
                + tl.load(b2 + HALF_ROPE + offs, mask=wm, other=0.0)
            )
    return c.to(tl.float32), s.to(tl.float32)


@triton.jit
def _load_mrope_cos_sin_bm(
    tok_ids,
    tok_mask,
    positions_ptr,
    cos_sin_ptr,
    pos_stride_axis,
    cache_rows,
    cache_stride,
    HALF_ROPE: tl.constexpr,
    SINGLE_AXIS: tl.constexpr,
    H_LIM: tl.constexpr = QSA_MROPE_STRIDE_MOD * QSA_MROPE_SECTION_H,
    W_LIM: tl.constexpr = QSA_MROPE_STRIDE_MOD * QSA_MROPE_SECTION_W,
    MOD: tl.constexpr = QSA_MROPE_STRIDE_MOD,
):
    """Load ``BM`` tokens' interleaved [11, 11, 10] MRoPE (cos, sin) rows."""
    offs = tl.arange(0, HALF_ROPE)
    p0 = _clamp_pos(tl.load(positions_ptr + tok_ids, mask=tok_mask, other=0), cache_rows)
    b0 = cos_sin_ptr + p0[:, None] * cache_stride
    if SINGLE_AXIS:
        c = tl.load(b0 + offs[None, :], mask=tok_mask[:, None], other=0.0)
        s = tl.load(b0 + HALF_ROPE + offs[None, :], mask=tok_mask[:, None], other=0.0)
    else:
        p1 = _clamp_pos(tl.load(positions_ptr + pos_stride_axis + tok_ids, mask=tok_mask, other=0), cache_rows)
        p2 = _clamp_pos(tl.load(positions_ptr + 2 * pos_stride_axis + tok_ids, mask=tok_mask, other=0), cache_rows)
        if tl.sum((tok_mask & ((p0 != p1) | (p0 != p2))).to(tl.int32), axis=0) == 0:
            c = tl.load(b0 + offs[None, :], mask=tok_mask[:, None], other=0.0)
            s = tl.load(b0 + HALF_ROPE + offs[None, :], mask=tok_mask[:, None], other=0.0)
        else:
            hm = ((offs % MOD) == 1) & (offs <= H_LIM)
            wm = ((offs % MOD) == 2) & (offs <= W_LIM)
            tm = ~(hm | wm)
            b1 = cos_sin_ptr + p1[:, None] * cache_stride
            b2 = cos_sin_ptr + p2[:, None] * cache_stride
            c = (
                tl.load(b0 + offs[None, :], mask=tok_mask[:, None] & tm[None, :], other=0.0)
                + tl.load(b1 + offs[None, :], mask=tok_mask[:, None] & hm[None, :], other=0.0)
                + tl.load(b2 + offs[None, :], mask=tok_mask[:, None] & wm[None, :], other=0.0)
            )
            s = (
                tl.load(b0 + HALF_ROPE + offs[None, :], mask=tok_mask[:, None] & tm[None, :], other=0.0)
                + tl.load(b1 + HALF_ROPE + offs[None, :], mask=tok_mask[:, None] & hm[None, :], other=0.0)
                + tl.load(b2 + HALF_ROPE + offs[None, :], mask=tok_mask[:, None] & wm[None, :], other=0.0)
            )
    return c.to(tl.float32), s.to(tl.float32)
