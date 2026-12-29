# SPDX-License-Identifier: Apache-2.0
"""Generalized QLIv2 query optional RMSNorm+MRoPE, INT8/FP8 quantization, and head padding for Qwen4Exp QSA."""

from __future__ import annotations

import math

import torch
from vllm.triton_utils import tl, triton

from vllm_ascend.models.qwen4_exp.c8_formats import INT8_C8_SCALE_MIN
from vllm_ascend.ops.triton.qwen4_exp.c8_utils import (
    QSA_INDEX_HEAD_DIM,
    QSA_QUANT_MAX,
    QSA_ROPE_DIM,
    _load_mrope_cos_sin_bm,
    get_qsa_c8_vector_cores,
    round_c8_symmetric,
)
from vllm_ascend.ops.triton.qwen4_exp.qsa import _qsa_indexer_div
from vllm_ascend.ops.triton.triton_utils import extract_slice, insert_slice

QLI_V2_HEAD_TILES = (4, 8, 16, 32, 64)
QLI_V2_MAX_QUERY_HEADS = 64
QSA_QLI_HEAD_WEIGHT = 1.0 / math.sqrt(QSA_INDEX_HEAD_DIM)
# BM_IQ=4 tokens x <=4 heads x 128 dims keeps single-buffered UB <= 48 KB (< 64 KB 2x threshold).
_QLI_QUERY_TILE_TOKENS = 4


def qli_padded_query_heads(heads: int) -> int:
    """Return the smallest QLI v2 head tile (4/8/16/32/64) covering ``heads``."""
    for tile in QLI_V2_HEAD_TILES:
        if heads <= tile:
            return tile
    return QLI_V2_MAX_QUERY_HEADS


@triton.jit
def _rmsnorm_mrope_quantize_qli_query(
    iq_f32,
    idx_q_w,
    cos_rows,
    sin_rows,
    N_ROWS: tl.constexpr,
    INDEX_HEAD_SIZE: tl.constexpr,
    HALF_ROPE: tl.constexpr,
    INDEX_EPS: tl.constexpr,
    QUANT_MAX: tl.constexpr,
    SCALE_MIN: tl.constexpr,
    FP8_INDEX: tl.constexpr = False,
):
    """Apply Indexer Q RMSNorm, BF16 partial NeoX MRoPE, and symmetric INT8 C8 or FP8 E4M3 quantization."""
    iq_rstd = tl.rsqrt(tl.sum(iq_f32 * iq_f32, axis=1) / INDEX_HEAD_SIZE + INDEX_EPS).reshape(N_ROWS, 1)
    iq_n = (iq_f32 * iq_rstd * idx_q_w).to(tl.bfloat16)
    iq_a = extract_slice(iq_n, offsets=(0, 0), sizes=(N_ROWS, HALF_ROPE), strides=(1, 1))
    iq_b = extract_slice(iq_n, offsets=(0, HALF_ROPE), sizes=(N_ROWS, HALF_ROPE), strides=(1, 1))
    r_lo = ((iq_a * cos_rows).to(tl.bfloat16) - (iq_b * sin_rows).to(tl.bfloat16)).to(tl.bfloat16)
    r_hi = ((iq_b * cos_rows).to(tl.bfloat16) + (iq_a * sin_rows).to(tl.bfloat16)).to(tl.bfloat16)
    iq_n = insert_slice(iq_n, r_lo, offsets=(0, 0), sizes=(N_ROWS, HALF_ROPE), strides=(1, 1))
    iq_vals = insert_slice(iq_n, r_hi, offsets=(0, HALF_ROPE), sizes=(N_ROWS, HALF_ROPE), strides=(1, 1)).to(tl.float32)
    if FP8_INDEX:
        iq_sc = _qsa_indexer_div(tl.max(tl.abs(iq_vals), 1), 448.0)
        iq_sc = tl.where(iq_sc == 0.0, 1.0, iq_sc)
        iq_q = _qsa_indexer_div(iq_vals, iq_sc[:, None]).to(tl.float8e4nv).to(tl.uint8, bitcast=True)
    else:
        iq_sc = tl.maximum(tl.div_rn(tl.max(tl.abs(iq_vals), axis=1), QUANT_MAX), SCALE_MIN)
        iq_q = tl.minimum(tl.maximum(round_c8_symmetric(iq_vals, iq_sc[:, None]), -QUANT_MAX), QUANT_MAX).to(tl.int8)
    return iq_q, iq_sc


@triton.jit(do_not_specialize=("num_live", "pos_stride_axis", "stride_iq_row", "rotary_rows", "rotary_stride"))
def _qsa_qli_query_kernel(
    in_q_ptr,
    index_q_weight_ptr,
    cos_sin_ptr,
    positions_ptr,
    qli_codes_ptr,
    qli_scales_ptr,
    qli_weights_ptr,
    num_live,
    pos_stride_axis,
    stride_iq_row,
    rotary_rows,
    rotary_stride,
    NUM_INDEX_Q_HEADS: tl.constexpr,
    PADDED_HEADS: tl.constexpr,
    INDEX_EPS: tl.constexpr,
    SINGLE_POS_AXIS: tl.constexpr,
    FP8_INDEX: tl.constexpr,
    SCALE_MIN: tl.constexpr,
    APPLY_NORM_ROPE: tl.constexpr = True,
    BM_IQ: tl.constexpr = _QLI_QUERY_TILE_TOKENS,
    INDEX_HEAD_SIZE: tl.constexpr = QSA_INDEX_HEAD_DIM,
    ROPE_DIM: tl.constexpr = QSA_ROPE_DIM,
    QLI_HEAD_WEIGHT: tl.constexpr = QSA_QLI_HEAD_WEIGHT,
    QUANT_MAX: tl.constexpr = QSA_QUANT_MAX,
) -> None:
    """Unified masked Indexer QLIv2 query optional RMSNorm+MRoPE, INT8/FP8 quantization, and head-padding kernel."""
    HALF_ROPE: tl.constexpr = ROPE_DIM // 2
    IQ_SIZE: tl.constexpr = NUM_INDEX_Q_HEADS * INDEX_HEAD_SIZE
    PAD_SIZE: tl.constexpr = PADDED_HEADS * INDEX_HEAD_SIZE
    BM_ROWS: tl.constexpr = BM_IQ * NUM_INDEX_Q_HEADS

    pid = tl.program_id(0)
    nprog = tl.num_programs(0)
    zero64 = tl.full((), 0, tl.int64)

    if APPLY_NORM_ROPE:
        idx_q_w = tl.load(index_q_weight_ptr + tl.arange(0, INDEX_HEAD_SIZE)).to(tl.float32) + 1.0
    m_offs = tl.arange(0, BM_IQ)
    iq_cols = tl.arange(0, IQ_SIZE)
    pheads = tl.arange(0, PADDED_HEADS)
    iheads = tl.arange(0, NUM_INDEX_Q_HEADS)
    w_tile = tl.broadcast_to(
        tl.where(pheads < NUM_INDEX_Q_HEADS, QLI_HEAD_WEIGHT, 0.0).to(tl.float16)[None, :], (BM_IQ, PADDED_HEADS)
    )

    for tile in range(pid, tl.cdiv(num_live, BM_IQ), nprog):
        t_ids = (tile + zero64) * BM_IQ + m_offs
        t_mask = t_ids < num_live
        iq_2d = tl.load(in_q_ptr + t_ids[:, None] * stride_iq_row + iq_cols[None, :], mask=t_mask[:, None], other=0.0)
        iq_f32 = iq_2d.to(tl.float32).reshape(BM_ROWS, INDEX_HEAD_SIZE)
        if APPLY_NORM_ROPE:
            c_m, s_m = _load_mrope_cos_sin_bm(
                t_ids, t_mask, positions_ptr, cos_sin_ptr, pos_stride_axis,
                rotary_rows, rotary_stride, HALF_ROPE, SINGLE_POS_AXIS,
            )
            cos_iq = tl.broadcast_to(c_m[:, None, :], (BM_IQ, NUM_INDEX_Q_HEADS, HALF_ROPE)).reshape(BM_ROWS, HALF_ROPE)
            sin_iq = tl.broadcast_to(s_m[:, None, :], (BM_IQ, NUM_INDEX_Q_HEADS, HALF_ROPE)).reshape(BM_ROWS, HALF_ROPE)
            iq_q_r, iq_sc = _rmsnorm_mrope_quantize_qli_query(
                iq_f32, idx_q_w, cos_iq, sin_iq, BM_ROWS, INDEX_HEAD_SIZE,
                HALF_ROPE, INDEX_EPS, QUANT_MAX, SCALE_MIN, FP8_INDEX,
            )
        else:
            iq_sc = tl.maximum(tl.div_rn(tl.max(tl.abs(iq_f32), axis=1), QUANT_MAX), SCALE_MIN)
            iq_q_r = tl.minimum(tl.maximum(round_c8_symmetric(iq_f32, iq_sc[:, None]), -QUANT_MAX), QUANT_MAX).to(
                tl.int8
            )
        if FP8_INDEX:
            tl.store(
                qli_codes_ptr + t_ids[:, None] * IQ_SIZE + iq_cols[None, :],
                iq_q_r.reshape(BM_IQ, IQ_SIZE),
                mask=t_mask[:, None],
            )
            tl.store(
                qli_scales_ptr + t_ids[:, None] * NUM_INDEX_Q_HEADS + iheads[None, :],
                iq_sc.reshape(BM_IQ, NUM_INDEX_Q_HEADS),
                mask=t_mask[:, None],
            )
        else:
            iq_i8 = iq_q_r.reshape(BM_IQ, IQ_SIZE)
            iq_sc_m = iq_sc.to(tl.float16).reshape(BM_IQ, NUM_INDEX_Q_HEADS)
            if NUM_INDEX_Q_HEADS < PADDED_HEADS:
                out_i8 = insert_slice(
                    tl.zeros((BM_IQ, PAD_SIZE), dtype=tl.int8), iq_i8, (0, 0), (BM_IQ, IQ_SIZE), (1, 1)
                )
                out_sc = insert_slice(
                    tl.full((BM_IQ, PADDED_HEADS), 1.0, dtype=tl.float16),
                    iq_sc_m,
                    (0, 0),
                    (BM_IQ, NUM_INDEX_Q_HEADS),
                    (1, 1),
                )
            else:
                out_i8 = iq_i8
                out_sc = iq_sc_m
            tl.store(
                qli_codes_ptr + t_ids[:, None] * PAD_SIZE + tl.arange(0, PAD_SIZE)[None, :],
                out_i8,
                mask=t_mask[:, None],
            )
            tl.store(qli_scales_ptr + t_ids[:, None] * PADDED_HEADS + pheads[None, :], out_sc, mask=t_mask[:, None])
            tl.store(qli_weights_ptr + t_ids[:, None] * PADDED_HEADS + pheads[None, :], w_tile, mask=t_mask[:, None])


def launch_qsa_qli_query(
    iq_view: torch.Tensor,
    index_q_weight: torch.Tensor,
    cos_sin: torch.Tensor,
    positions: torch.Tensor,
    qli_codes: torch.Tensor,
    qli_scales: torch.Tensor,
    qli_weights: torch.Tensor,
    num_live_tokens: int,
    pos_stride_axis: int,
    index_num_q_heads: int,
    padded_index_heads: int,
    index_q_eps: float,
    fp8_index: bool,
    core_num: int,
    *,
    apply_norm_rope: bool = True,
    index_head_size: int = QSA_INDEX_HEAD_DIM,
) -> None:
    """Launch ``_qsa_qli_query_kernel`` for Indexer QLIv2 query quantization and head padding."""
    bm_iq = min(_QLI_QUERY_TILE_TOKENS, max(1, 16 // padded_index_heads))
    grid = (min(core_num, max(triton.cdiv(num_live_tokens, bm_iq), 1)),)
    _qsa_qli_query_kernel[grid](
        iq_view,
        index_q_weight,
        cos_sin,
        positions,
        qli_codes,
        qli_scales,
        qli_weights,
        num_live_tokens,
        pos_stride_axis,
        iq_view.stride(0),
        cos_sin.shape[0] if apply_norm_rope else 1,
        cos_sin.stride(0) if apply_norm_rope else 1,
        NUM_INDEX_Q_HEADS=index_num_q_heads,
        PADDED_HEADS=padded_index_heads,
        INDEX_EPS=index_q_eps,
        SINGLE_POS_AXIS=pos_stride_axis == 0,
        FP8_INDEX=fp8_index,
        SCALE_MIN=INT8_C8_SCALE_MIN,
        APPLY_NORM_ROPE=apply_norm_rope,
        BM_IQ=bm_iq,
        INDEX_HEAD_SIZE=index_head_size,
        QLI_HEAD_WEIGHT=1.0 / math.sqrt(index_head_size),
        num_warps=1,
    )


def prepare_qli_query(query: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Quantize pre-normalized Q and prepare the 4/8/16/32/64-head layout consumed by QLI v2."""
    if query.ndim != 3:
        raise ValueError("prepare_qli_query expects a 3D [tokens, heads, dim] query tensor")
    tokens, heads, dim = query.shape
    if not (0 < heads <= QLI_V2_MAX_QUERY_HEADS) or dim <= 0 or (dim & (dim - 1)) != 0:
        raise ValueError(f"Unsupported QLI query shape: {tuple(query.shape)}")
    padded_heads = qli_padded_query_heads(heads)
    padded_codes = torch.empty((tokens, padded_heads, dim), dtype=torch.int8, device=query.device)
    padded_scales = torch.empty((tokens, padded_heads), dtype=torch.float16, device=query.device)
    weights = torch.empty_like(padded_scales)
    if tokens == 0:
        return padded_codes, padded_scales, weights
    q_2d = query.contiguous().view(tokens, heads * dim)
    launch_qsa_qli_query(
        q_2d, q_2d, q_2d, q_2d, padded_codes, padded_scales, weights,
        tokens, 0, heads, padded_heads, 0.0, False, get_qsa_c8_vector_cores(),
        apply_norm_rope=False, index_head_size=dim,
    )
    return padded_codes, padded_scales, weights


__all__ = [
    "QLI_V2_HEAD_TILES",
    "QLI_V2_MAX_QUERY_HEADS",
    "QSA_QLI_HEAD_WEIGHT",
    "launch_qsa_qli_query",
    "prepare_qli_query",
    "qli_padded_query_heads",
]
