# SPDX-License-Identifier: Apache-2.0
"""Main Q RMSNorm+MRoPE, BF16 Gate split, and shared MRoPE helpers for Qwen4Exp INT8 C8 QSA."""

from __future__ import annotations

import torch
from vllm.triton_utils import tl, triton

from vllm_ascend.models.qwen4_exp.c8_formats import INT8_C8_QUANT_MAX, INT8_C8_SCALE_MIN
from vllm_ascend.ops.triton.qwen4_exp.qsa_layout import GBSA_COMPRESS_RATIO, INDEXER_HEAD_DIM, MXFP8_HEAD_DIM
from vllm_ascend.ops.triton.triton_utils import (
    extract_slice,
    get_vectorcore_num,
    init_device_properties_triton,
    insert_slice,
)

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
_Q_CHUNK_CANDIDATES = (8, 6, 4, 3, 2, 1)
_Q_CHUNK_FUSED_CANDIDATES = (16, 8, 6, 4, 3, 2, 1)


def get_qsa_c8_vector_cores() -> int:
    """Return active NPU vector-core count, initializing Triton device properties on demand."""
    try:
        return get_vectorcore_num()
    except AssertionError:
        init_device_properties_triton()
        return get_vectorcore_num()


def pick_q_chunk_heads(num_q_heads: int, *, fuse_main_c8_query: bool = False) -> int:
    """Pick the largest head chunk dividing ``num_q_heads`` (up to 16 when fusing INT8 Q, <= 8 otherwise)."""
    candidates = _Q_CHUNK_FUSED_CANDIDATES if fuse_main_c8_query else _Q_CHUNK_CANDIDATES
    return next((c for c in candidates if num_q_heads % c == 0), 1)


@triton.jit
def _round_c8_1d_scale(x, scale_1d):
    """Bit-identical 2D specialization of ``round_c8_symmetric`` hoisting 1D per-head reciprocals."""
    QUANT_MAX: tl.constexpr = 127.0
    LOCATOR_MARGIN: tl.constexpr = 0.25
    SCALE_HI_MASK: tl.constexpr = -(1 << 8)
    inv_1d = tl.div_rn(1.0, scale_1d)
    loc_1d = inv_1d * ((QUANT_MAX - LOCATOR_MARGIN) / QUANT_MAX)
    hi_1d = (scale_1d.to(tl.int32, bitcast=True) & SCALE_HI_MASK).to(tl.float32, bitcast=True)
    lo_1d = scale_1d - hi_1d
    half = tl.floor(x * loc_1d[:, None]) + 0.5
    residual = (x - half * hi_1d[:, None]) - half * lo_1d[:, None]
    return tl.extra.cann.libdevice.nearbyint(half + residual * inv_1d[:, None])


@triton.jit
def _clamp_pos(pos, cache_rows):
    return tl.minimum(tl.maximum(pos, 0), cache_rows - 1).to(tl.int64)


@triton.jit
def _rmsnorm_neox_mrope(
    x,
    weight,
    cos_h,
    sin_h,
    N_ROWS: tl.constexpr,
    HEAD_SIZE: tl.constexpr,
    HALF_ROPE_DIM: tl.constexpr,
    EPS: tl.constexpr,
):
    """Apply zero-centered RMSNorm and partial NeoX MRoPE across ``N_ROWS`` heads."""
    rstd = (1.0 / tl.sqrt(tl.sum(x * x, axis=1) / HEAD_SIZE + EPS)).reshape(N_ROWS, 1)
    normed = x * rstd * weight
    x1 = extract_slice(normed, offsets=(0, 0), sizes=(N_ROWS, HALF_ROPE_DIM), strides=(1, 1))
    x2 = extract_slice(normed, offsets=(0, HALF_ROPE_DIM), sizes=(N_ROWS, HALF_ROPE_DIM), strides=(1, 1))
    normed = insert_slice(normed, (-x2) * sin_h + x1 * cos_h, (0, 0), (N_ROWS, HALF_ROPE_DIM), (1, 1))
    return insert_slice(normed, x1 * sin_h + x2 * cos_h, (0, HALF_ROPE_DIM), (N_ROWS, HALF_ROPE_DIM), (1, 1))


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


@triton.jit(do_not_specialize=("total_rows", "num_live", "pos_stride_axis", "rotary_rows", "rotary_stride"))
def _qsa_main_q_gate_kernel(
    in_qkv_ptr,
    q_weight_ptr,
    cos_sin_ptr,
    positions_ptr,
    out_q_ptr,
    out_gate_ptr,
    q_codes_ptr,
    q_scales_ptr,
    total_rows,
    num_live,
    pos_stride_axis,
    rotary_rows,
    rotary_stride,
    NUM_Q_HEADS: tl.constexpr,
    Q_CHUNK_HEADS: tl.constexpr,
    INPUT_ROW_SIZE: tl.constexpr,
    MAIN_EPS: tl.constexpr,
    SINGLE_POS_AXIS: tl.constexpr,
    WRITE_BF16_QKV: tl.constexpr,
    FUSE_MAIN_Q: tl.constexpr,
    SCALE_MIN: tl.constexpr,
    HEAD_SIZE: tl.constexpr = QSA_MAIN_HEAD_DIM,
    ROPE_DIM: tl.constexpr = QSA_ROPE_DIM,
    QUANT_MAX: tl.constexpr = QSA_QUANT_MAX,
) -> None:
    """Hardware-double-buffered main Q RMSNorm+MRoPE (+ INT8 C8 quantization) and BF16 Gate split kernel."""
    HALF_ROPE: tl.constexpr = ROPE_DIM // 2
    Q_SIZE: tl.constexpr = NUM_Q_HEADS * HEAD_SIZE
    Q_CHUNK_SIZE: tl.constexpr = Q_CHUNK_HEADS * HEAD_SIZE
    NUM_Q_CHUNKS: tl.constexpr = NUM_Q_HEADS // Q_CHUNK_HEADS

    pid = tl.program_id(0)
    rows_per_prog = tl.cdiv(total_rows, tl.num_programs(0))
    t_start = pid * rows_per_prog
    t_end = tl.minimum(t_start + rows_per_prog, total_rows)
    if t_start >= t_end:
        return

    zero64 = tl.full((), 0, tl.int64)
    q_w = tl.load(q_weight_ptr + tl.arange(0, HEAD_SIZE))
    q_w = (q_w.to(tl.float32) + 1.0).to(q_w.dtype)
    qg_offs = tl.arange(0, 2 * Q_CHUNK_SIZE)
    q_offs = tl.arange(0, Q_CHUNK_SIZE)
    qh_offs = tl.arange(0, Q_CHUNK_HEADS)

    live_end = tl.minimum(t_end, num_live) if FUSE_MAIN_Q else t_end
    for tok in range(t_start, live_end):
        tid = tok + zero64
        pbase = positions_ptr + tid
        p0 = tl.load(pbase)
        p1 = p0 if SINGLE_POS_AXIS else tl.load(pbase + pos_stride_axis)
        p2 = p0 if SINGLE_POS_AXIS else tl.load(pbase + 2 * pos_stride_axis)
        c1d, s1d = _mrope_cos_sin_scalar(
            p0, p1, p2, cos_sin_ptr, rotary_rows, rotary_stride, HALF_ROPE, SINGLE_POS_AXIS
        )
        ch = c1d.reshape(1, HALF_ROPE)
        sh = s1d.reshape(1, HALF_ROPE)
        in_row = in_qkv_ptr + tid * INPUT_ROW_SIZE
        for qc in range(NUM_Q_CHUNKS):
            qg = tl.load(in_row + qc * (2 * Q_CHUNK_SIZE) + qg_offs).reshape(Q_CHUNK_HEADS, 2 * HEAD_SIZE)
            in_gate = extract_slice(qg, offsets=(0, HEAD_SIZE), sizes=(Q_CHUNK_HEADS, HEAD_SIZE), strides=(1, 1))
            out_off = tid * Q_SIZE + qc * Q_CHUNK_SIZE + q_offs
            tl.store(out_gate_ptr + out_off, in_gate.reshape(Q_CHUNK_SIZE))
            if WRITE_BF16_QKV or FUSE_MAIN_Q:
                in_q = extract_slice(qg, offsets=(0, 0), sizes=(Q_CHUNK_HEADS, HEAD_SIZE), strides=(1, 1)).to(
                    tl.float32
                )
                q_norm = _rmsnorm_neox_mrope(in_q, q_w, ch, sh, Q_CHUNK_HEADS, HEAD_SIZE, HALF_ROPE, MAIN_EPS)
                if WRITE_BF16_QKV:
                    tl.store(out_q_ptr + out_off, q_norm.reshape(Q_CHUNK_SIZE))
                if FUSE_MAIN_Q:
                    qv = q_norm.to(tl.bfloat16).to(tl.float32)
                    qsc = tl.maximum(tl.div_rn(tl.max(tl.abs(qv), axis=1), QUANT_MAX), SCALE_MIN)
                    qi8 = tl.minimum(tl.maximum(_round_c8_1d_scale(qv, qsc), -QUANT_MAX), QUANT_MAX).to(tl.int8)
                    tl.store(q_codes_ptr + out_off, qi8.reshape(Q_CHUNK_SIZE))
                    tl.store(q_scales_ptr + tid * NUM_Q_HEADS + qc * Q_CHUNK_HEADS + qh_offs, qsc)

    if FUSE_MAIN_Q:
        for tok in range(tl.maximum(t_start, num_live), t_end):
            tid = tok + zero64
            in_row = in_qkv_ptr + tid * INPUT_ROW_SIZE
            if WRITE_BF16_QKV:
                pbase = positions_ptr + tid
                p0 = tl.load(pbase)
                p1 = p0 if SINGLE_POS_AXIS else tl.load(pbase + pos_stride_axis)
                p2 = p0 if SINGLE_POS_AXIS else tl.load(pbase + 2 * pos_stride_axis)
                c1d, s1d = _mrope_cos_sin_scalar(
                    p0, p1, p2, cos_sin_ptr, rotary_rows, rotary_stride, HALF_ROPE, SINGLE_POS_AXIS
                )
                ch = c1d.reshape(1, HALF_ROPE)
                sh = s1d.reshape(1, HALF_ROPE)
            for qc in range(NUM_Q_CHUNKS):
                qg = tl.load(in_row + qc * (2 * Q_CHUNK_SIZE) + qg_offs).reshape(Q_CHUNK_HEADS, 2 * HEAD_SIZE)
                in_gate = extract_slice(qg, offsets=(0, HEAD_SIZE), sizes=(Q_CHUNK_HEADS, HEAD_SIZE), strides=(1, 1))
                out_off = tid * Q_SIZE + qc * Q_CHUNK_SIZE + q_offs
                tl.store(out_gate_ptr + out_off, in_gate.reshape(Q_CHUNK_SIZE))
                if WRITE_BF16_QKV:
                    in_q = extract_slice(qg, offsets=(0, 0), sizes=(Q_CHUNK_HEADS, HEAD_SIZE), strides=(1, 1)).to(
                        tl.float32
                    )
                    q_norm = _rmsnorm_neox_mrope(in_q, q_w, ch, sh, Q_CHUNK_HEADS, HEAD_SIZE, HALF_ROPE, MAIN_EPS)
                    tl.store(out_q_ptr + out_off, q_norm.reshape(Q_CHUNK_SIZE))


def launch_qsa_main_q_gate(
    projection: torch.Tensor,
    q_weight: torch.Tensor,
    cos_sin: torch.Tensor,
    positions: torch.Tensor,
    out_q: torch.Tensor,
    out_gate: torch.Tensor,
    q_codes: torch.Tensor,
    q_scales: torch.Tensor,
    total_rows: int,
    num_live_tokens: int,
    pos_stride_axis: int,
    num_q_heads: int,
    main_eps: float,
    write_bf16_qkv: bool,
    fuse_main_c8_query: bool,
    core_num: int,
) -> None:
    """Launch ``_qsa_main_q_gate_kernel`` for prefill main Q RMSNorm+MRoPE (+ INT8 C8 quant) and BF16 Gate split."""
    _qsa_main_q_gate_kernel[(min(core_num, max(total_rows, 1)),)](
        projection,
        q_weight,
        cos_sin,
        positions,
        out_q,
        out_gate,
        q_codes,
        q_scales,
        total_rows,
        num_live_tokens,
        pos_stride_axis,
        cos_sin.shape[0],
        cos_sin.stride(0),
        NUM_Q_HEADS=num_q_heads,
        Q_CHUNK_HEADS=pick_q_chunk_heads(num_q_heads, fuse_main_c8_query=fuse_main_c8_query),
        INPUT_ROW_SIZE=projection.shape[1],
        MAIN_EPS=main_eps,
        SINGLE_POS_AXIS=pos_stride_axis == 0,
        WRITE_BF16_QKV=write_bf16_qkv,
        FUSE_MAIN_Q=fuse_main_c8_query,
        SCALE_MIN=INT8_C8_SCALE_MIN,
        num_warps=1,
    )


__all__ = ["get_qsa_c8_vector_cores", "launch_qsa_main_q_gate"]
