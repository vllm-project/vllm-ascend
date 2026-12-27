# SPDX-License-Identifier: Apache-2.0
"""Main Q RMSNorm+MRoPE, BF16 Gate split, and shared MRoPE helpers for Qwen4Exp INT8 C8 QSA."""

from __future__ import annotations

import torch
from vllm.triton_utils import tl, triton

from vllm_ascend.models.qwen4_exp.c8_formats import INT8_C8_QUANT_MAX
from vllm_ascend.ops.triton.qwen4_exp.qsa_layout import (
    GBSA_COMPRESS_RATIO,
    INDEXER_HEAD_DIM,
    MXFP8_HEAD_DIM,
)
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
QSA_MROPE_SECTION_T = 11
QSA_MROPE_SECTION_H = 11
QSA_MROPE_SECTION_W = 10
QSA_MROPE_STRIDE_MOD = 3
QSA_QUANT_MAX = float(INT8_C8_QUANT_MAX)
QSA_VALUE_MIN = -128.0
# Cap Q+Gate per-iteration tile at <= 8 heads (8 x 512 x 2B = 8 KB load, <= 24 KB UB) for 2x double-buffering.
_Q_CHUNK_CANDIDATES = (8, 6, 4, 3, 2, 1)


def get_qsa_c8_vector_cores() -> int:
    """Return active NPU vector-core count, initializing Triton device properties on demand."""
    try:
        return get_vectorcore_num()
    except AssertionError:
        init_device_properties_triton()
        return get_vectorcore_num()


def pick_q_chunk_heads(num_q_heads: int) -> int:
    """Pick the largest head chunk (<= 8 heads = 8 KB Q+Gate) dividing ``num_q_heads``."""
    for chunk in _Q_CHUNK_CANDIDATES:
        if num_q_heads % chunk == 0:
            return chunk
    return 1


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
    var = tl.sum(x * x, axis=1) / HEAD_SIZE
    rstd = (1.0 / tl.sqrt(var + EPS)).reshape(N_ROWS, 1)
    normed = x * rstd * weight
    x1 = extract_slice(normed, offsets=(0, 0), sizes=(N_ROWS, HALF_ROPE_DIM), strides=(1, 1))
    x2 = extract_slice(normed, offsets=(0, HALF_ROPE_DIM), sizes=(N_ROWS, HALF_ROPE_DIM), strides=(1, 1))
    r1 = (-x2) * sin_h + x1 * cos_h
    r2 = x1 * sin_h + x2 * cos_h
    normed = insert_slice(normed, r1, offsets=(0, 0), sizes=(N_ROWS, HALF_ROPE_DIM), strides=(1, 1))
    return insert_slice(normed, r2, offsets=(0, HALF_ROPE_DIM), sizes=(N_ROWS, HALF_ROPE_DIM), strides=(1, 1))


@triton.jit
def _mrope_cos_sin_scalar(
    p0_in,
    p1_in,
    p2_in,
    cos_sin_ptr,
    rotary_cache_rows,
    rotary_cache_stride,
    HALF_ROPE_DIM: tl.constexpr,
    SINGLE_AXIS: tl.constexpr,
    MROPE_H_LIMIT: tl.constexpr = QSA_MROPE_STRIDE_MOD * QSA_MROPE_SECTION_H,
    MROPE_W_LIMIT: tl.constexpr = QSA_MROPE_STRIDE_MOD * QSA_MROPE_SECTION_W,
    MROPE_MOD: tl.constexpr = QSA_MROPE_STRIDE_MOD,
):
    """Load one token's interleaved [11, 11, 10] MRoPE (cos, sin) row."""
    p0 = tl.minimum(tl.maximum(p0_in, 0), rotary_cache_rows - 1).to(tl.int64)
    offs = tl.arange(0, HALF_ROPE_DIM)
    b0 = cos_sin_ptr + p0 * rotary_cache_stride
    if SINGLE_AXIS:
        c = tl.load(b0 + offs)
        s = tl.load(b0 + HALF_ROPE_DIM + offs)
    else:
        p1 = tl.minimum(tl.maximum(p1_in, 0), rotary_cache_rows - 1).to(tl.int64)
        p2 = tl.minimum(tl.maximum(p2_in, 0), rotary_cache_rows - 1).to(tl.int64)
        if (p0 == p1) & (p0 == p2):
            c = tl.load(b0 + offs)
            s = tl.load(b0 + HALF_ROPE_DIM + offs)
        else:
            hm = ((offs % MROPE_MOD) == 1) & (offs <= MROPE_H_LIMIT)
            wm = ((offs % MROPE_MOD) == 2) & (offs <= MROPE_W_LIMIT)
            tm = ~(hm | wm)
            b1 = cos_sin_ptr + p1 * rotary_cache_stride
            b2 = cos_sin_ptr + p2 * rotary_cache_stride
            c = (
                tl.load(b0 + offs, mask=tm, other=0.0)
                + tl.load(b1 + offs, mask=hm, other=0.0)
                + tl.load(b2 + offs, mask=wm, other=0.0)
            )
            s = (
                tl.load(b0 + HALF_ROPE_DIM + offs, mask=tm, other=0.0)
                + tl.load(b1 + HALF_ROPE_DIM + offs, mask=hm, other=0.0)
                + tl.load(b2 + HALF_ROPE_DIM + offs, mask=wm, other=0.0)
            )
    return c.to(tl.float32), s.to(tl.float32)


@triton.jit
def _load_mrope_cos_sin_bm(
    tok_ids,
    tok_mask,
    positions_ptr,
    cos_sin_ptr,
    position_stride_axis,
    rotary_cache_rows,
    rotary_cache_stride,
    HALF_ROPE_DIM: tl.constexpr,
    SINGLE_POS_AXIS: tl.constexpr,
    MROPE_H_LIMIT: tl.constexpr = QSA_MROPE_STRIDE_MOD * QSA_MROPE_SECTION_H,
    MROPE_W_LIMIT: tl.constexpr = QSA_MROPE_STRIDE_MOD * QSA_MROPE_SECTION_W,
    MROPE_MOD: tl.constexpr = QSA_MROPE_STRIDE_MOD,
):
    """Load ``BM`` tokens' interleaved [11, 11, 10] MRoPE (cos, sin) rows."""
    half_offs = tl.arange(0, HALF_ROPE_DIM)
    p0 = tl.minimum(
        tl.maximum(tl.load(positions_ptr + tok_ids, mask=tok_mask, other=0), 0),
        rotary_cache_rows - 1,
    ).to(tl.int64)
    if SINGLE_POS_AXIS:
        c = tl.load(
            cos_sin_ptr + p0[:, None] * rotary_cache_stride + half_offs[None, :],
            mask=tok_mask[:, None],
            other=0.0,
        )
        s = tl.load(
            cos_sin_ptr + p0[:, None] * rotary_cache_stride + HALF_ROPE_DIM + half_offs[None, :],
            mask=tok_mask[:, None],
            other=0.0,
        )
    else:
        p1 = tl.minimum(
            tl.maximum(tl.load(positions_ptr + position_stride_axis + tok_ids, mask=tok_mask, other=0), 0),
            rotary_cache_rows - 1,
        ).to(tl.int64)
        p2 = tl.minimum(
            tl.maximum(tl.load(positions_ptr + 2 * position_stride_axis + tok_ids, mask=tok_mask, other=0), 0),
            rotary_cache_rows - 1,
        ).to(tl.int64)
        same_axis = tl.sum((tok_mask & ((p0 != p1) | (p0 != p2))).to(tl.int32), axis=0) == 0
        if same_axis:
            c = tl.load(
                cos_sin_ptr + p0[:, None] * rotary_cache_stride + half_offs[None, :],
                mask=tok_mask[:, None],
                other=0.0,
            )
            s = tl.load(
                cos_sin_ptr + p0[:, None] * rotary_cache_stride + HALF_ROPE_DIM + half_offs[None, :],
                mask=tok_mask[:, None],
                other=0.0,
            )
        else:
            hm = ((half_offs % MROPE_MOD) == 1) & (half_offs <= MROPE_H_LIMIT)
            wm = ((half_offs % MROPE_MOD) == 2) & (half_offs <= MROPE_W_LIMIT)
            tm = ~(hm | wm)
            b0 = cos_sin_ptr + p0[:, None] * rotary_cache_stride
            b1 = cos_sin_ptr + p1[:, None] * rotary_cache_stride
            b2 = cos_sin_ptr + p2[:, None] * rotary_cache_stride
            c = (
                tl.load(b0 + half_offs[None, :], mask=tok_mask[:, None] & tm[None, :], other=0.0)
                + tl.load(b1 + half_offs[None, :], mask=tok_mask[:, None] & hm[None, :], other=0.0)
                + tl.load(b2 + half_offs[None, :], mask=tok_mask[:, None] & wm[None, :], other=0.0)
            )
            s = (
                tl.load(b0 + HALF_ROPE_DIM + half_offs[None, :], mask=tok_mask[:, None] & tm[None, :], other=0.0)
                + tl.load(b1 + HALF_ROPE_DIM + half_offs[None, :], mask=tok_mask[:, None] & hm[None, :], other=0.0)
                + tl.load(b2 + HALF_ROPE_DIM + half_offs[None, :], mask=tok_mask[:, None] & wm[None, :], other=0.0)
            )
    return c.to(tl.float32), s.to(tl.float32)


@triton.jit(do_not_specialize=("total_rows", "position_stride_axis", "rotary_cache_rows", "rotary_cache_stride"))
def _qsa_main_q_gate_kernel(
    in_qkv_ptr,
    q_weight_ptr,
    cos_sin_ptr,
    positions_ptr,
    out_q_ptr,
    out_gate_ptr,
    total_rows,
    position_stride_axis,
    rotary_cache_rows,
    rotary_cache_stride,
    NUM_Q_HEADS: tl.constexpr,
    Q_CHUNK_HEADS: tl.constexpr,
    INPUT_ROW_SIZE: tl.constexpr,
    MAIN_EPS: tl.constexpr,
    SINGLE_POS_AXIS: tl.constexpr,
    WRITE_BF16_QKV: tl.constexpr,
    HEAD_SIZE: tl.constexpr = QSA_MAIN_HEAD_DIM,
    ROPE_DIM: tl.constexpr = QSA_ROPE_DIM,
) -> None:
    """Hardware-double-buffered main Q RMSNorm+MRoPE and BF16 Gate split kernel (<= 24 KB UB)."""
    HALF_ROPE_DIM: tl.constexpr = ROPE_DIM // 2
    Q_SIZE: tl.constexpr = NUM_Q_HEADS * HEAD_SIZE
    Q_CHUNK_SIZE: tl.constexpr = Q_CHUNK_HEADS * HEAD_SIZE
    NUM_Q_CHUNKS: tl.constexpr = NUM_Q_HEADS // Q_CHUNK_HEADS

    pid = tl.program_id(0)
    nprog = tl.num_programs(0)
    zero64 = tl.full((), 0, tl.int64)

    rows_per_prog = tl.cdiv(total_rows, nprog)
    t_start = pid * rows_per_prog
    t_end = tl.minimum(t_start + rows_per_prog, total_rows)
    if t_start >= t_end:
        return

    q_w = tl.load(q_weight_ptr + tl.arange(0, HEAD_SIZE))
    q_w = (q_w.to(tl.float32) + 1.0).to(q_w.dtype)
    qg_offs = tl.arange(0, 2 * Q_CHUNK_SIZE)
    q_offs = tl.arange(0, Q_CHUNK_SIZE)

    for tok in range(t_start, t_end):
        tid = tok + zero64
        pbase = positions_ptr + tid
        p0 = tl.load(pbase)
        p1 = p0 if SINGLE_POS_AXIS else tl.load(pbase + position_stride_axis)
        p2 = p0 if SINGLE_POS_AXIS else tl.load(pbase + 2 * position_stride_axis)
        c1d, s1d = _mrope_cos_sin_scalar(
            p0, p1, p2, cos_sin_ptr, rotary_cache_rows, rotary_cache_stride, HALF_ROPE_DIM, SINGLE_POS_AXIS
        )
        ch = c1d.reshape(1, HALF_ROPE_DIM)
        sh = s1d.reshape(1, HALF_ROPE_DIM)
        in_row = in_qkv_ptr + tid * INPUT_ROW_SIZE
        for qc in range(NUM_Q_CHUNKS):
            qg_bf16 = tl.load(in_row + qc * (2 * Q_CHUNK_SIZE) + qg_offs).reshape(Q_CHUNK_HEADS, 2 * HEAD_SIZE)
            in_gate = extract_slice(qg_bf16, offsets=(0, HEAD_SIZE), sizes=(Q_CHUNK_HEADS, HEAD_SIZE), strides=(1, 1))
            out_off = tid * Q_SIZE + qc * Q_CHUNK_SIZE + q_offs
            tl.store(out_gate_ptr + out_off, in_gate.reshape(Q_CHUNK_SIZE))
            if WRITE_BF16_QKV:
                in_q = extract_slice(qg_bf16, offsets=(0, 0), sizes=(Q_CHUNK_HEADS, HEAD_SIZE), strides=(1, 1)).to(
                    tl.float32
                )
                q_norm = _rmsnorm_neox_mrope(in_q, q_w, ch, sh, Q_CHUNK_HEADS, HEAD_SIZE, HALF_ROPE_DIM, MAIN_EPS)
                tl.store(out_q_ptr + out_off, q_norm.reshape(Q_CHUNK_SIZE))


def launch_qsa_main_q_gate(
    projection: torch.Tensor,
    q_weight: torch.Tensor,
    cos_sin: torch.Tensor,
    positions: torch.Tensor,
    out_q: torch.Tensor,
    out_gate: torch.Tensor,
    *,
    total_rows: int,
    pos_stride_axis: int,
    num_q_heads: int,
    main_eps: float,
    write_bf16_qkv: bool,
    core_num: int,
) -> None:
    """Launch ``_qsa_main_q_gate_kernel`` for prefill main Q RMSNorm+MRoPE and BF16 Gate split."""
    _qsa_main_q_gate_kernel[(min(core_num, max(total_rows, 1)),)](
        projection,
        q_weight,
        cos_sin,
        positions,
        out_q,
        out_gate,
        total_rows,
        pos_stride_axis,
        cos_sin.shape[0],
        cos_sin.stride(0),
        NUM_Q_HEADS=num_q_heads,
        Q_CHUNK_HEADS=pick_q_chunk_heads(num_q_heads),
        INPUT_ROW_SIZE=projection.shape[1],
        MAIN_EPS=main_eps,
        SINGLE_POS_AXIS=pos_stride_axis == 0,
        WRITE_BF16_QKV=write_bf16_qkv,
        num_warps=1,
    )


__all__ = ["get_qsa_c8_vector_cores", "launch_qsa_main_q_gate"]
