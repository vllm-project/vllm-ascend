# SPDX-License-Identifier: Apache-2.0
"""Fused Indexer QLIv2 query RMSNorm+MRoPE, INT8 quantization, and head padding for Qwen4Exp QSA."""

from __future__ import annotations

import math

import torch
from vllm.triton_utils import tl, triton

from vllm_ascend.models.qwen4_exp.c8_formats import INT8_C8_SCALE_MIN
from vllm_ascend.ops.triton.qwen4_exp.c8_utils import round_c8_symmetric
from vllm_ascend.ops.triton.qwen4_exp.qsa_c8_main_q_gate import (
    QSA_INDEX_HEAD_DIM,
    QSA_QUANT_MAX,
    QSA_ROPE_DIM,
    _load_mrope_cos_sin_bm,
)
from vllm_ascend.ops.triton.triton_utils import extract_slice, insert_slice

QSA_QLI_HEAD_WEIGHT = 1.0 / math.sqrt(QSA_INDEX_HEAD_DIM)
# BM_IQ=4 tokens x <=4 heads x 128 dims = <=2048 floats keeps single-buffered UB <= 48 KB (< 64 KB 2x threshold).
_QLI_QUERY_TILE_TOKENS = 4


@triton.jit
def _rmsnorm_mrope_quantize_qli_query(
    iq_f32,
    idx_q_w,
    cos_rows,
    sin_rows,
    N_ROWS: tl.constexpr,
    INDEX_HEAD_SIZE: tl.constexpr,
    HALF_ROPE_DIM: tl.constexpr,
    INDEX_EPS: tl.constexpr,
    QUANT_MAX: tl.constexpr,
    SCALE_MIN: tl.constexpr,
):
    """Apply Indexer Q RMSNorm, BF16 partial NeoX MRoPE, and symmetric INT8 C8 quantization."""
    iq_rstd = tl.rsqrt(tl.sum(iq_f32 * iq_f32, axis=1) / INDEX_HEAD_SIZE + INDEX_EPS).reshape(N_ROWS, 1)
    iq_n = (iq_f32 * iq_rstd * idx_q_w).to(tl.bfloat16)
    iq_a = extract_slice(iq_n, offsets=(0, 0), sizes=(N_ROWS, HALF_ROPE_DIM), strides=(1, 1))
    iq_b = extract_slice(iq_n, offsets=(0, HALF_ROPE_DIM), sizes=(N_ROWS, HALF_ROPE_DIM), strides=(1, 1))
    r_lo = ((iq_a * cos_rows).to(tl.bfloat16) - (iq_b * sin_rows).to(tl.bfloat16)).to(tl.bfloat16)
    r_hi = ((iq_b * cos_rows).to(tl.bfloat16) + (iq_a * sin_rows).to(tl.bfloat16)).to(tl.bfloat16)
    iq_n = insert_slice(iq_n, r_lo, offsets=(0, 0), sizes=(N_ROWS, HALF_ROPE_DIM), strides=(1, 1))
    iq_vals = insert_slice(iq_n, r_hi, offsets=(0, HALF_ROPE_DIM), sizes=(N_ROWS, HALF_ROPE_DIM), strides=(1, 1)).to(
        tl.float32
    )
    iq_sc = tl.maximum(tl.div_rn(tl.max(tl.abs(iq_vals), axis=1), QUANT_MAX), SCALE_MIN)
    iq_i8 = tl.minimum(tl.maximum(round_c8_symmetric(iq_vals, iq_sc[:, None]), -QUANT_MAX), QUANT_MAX).to(tl.int8)
    return iq_i8, iq_sc


@triton.jit(
    do_not_specialize=(
        "num_live_tokens",
        "position_stride_axis",
        "stride_iq_row",
        "rotary_cache_rows",
        "rotary_cache_stride",
    )
)
def _qsa_qli_query_kernel(
    in_q_base_ptr,
    index_q_weight_ptr,
    cos_sin_ptr,
    positions_ptr,
    qli_q_codes_ptr,
    qli_q_scales_ptr,
    qli_weights_ptr,
    num_live_tokens,
    position_stride_axis,
    stride_iq_row,
    rotary_cache_rows,
    rotary_cache_stride,
    NUM_INDEX_Q_HEADS: tl.constexpr,
    PADDED_INDEX_Q_HEADS: tl.constexpr,
    INDEX_EPS: tl.constexpr,
    SINGLE_POS_AXIS: tl.constexpr,
    SCALE_MIN: tl.constexpr,
    BM_IQ: tl.constexpr = _QLI_QUERY_TILE_TOKENS,
    INDEX_HEAD_SIZE: tl.constexpr = QSA_INDEX_HEAD_DIM,
    ROPE_DIM: tl.constexpr = QSA_ROPE_DIM,
    QLI_HEAD_WEIGHT: tl.constexpr = QSA_QLI_HEAD_WEIGHT,
    QUANT_MAX: tl.constexpr = QSA_QUANT_MAX,
) -> None:
    """BM=4 unified masked Indexer QLIv2 query RMSNorm+MRoPE+INT8 quantization kernel."""
    HALF_ROPE_DIM: tl.constexpr = ROPE_DIM // 2
    INDEX_Q_SIZE: tl.constexpr = NUM_INDEX_Q_HEADS * INDEX_HEAD_SIZE
    PADDED_INDEX_Q_SIZE: tl.constexpr = PADDED_INDEX_Q_HEADS * INDEX_HEAD_SIZE
    BM_IQ_ROWS: tl.constexpr = BM_IQ * NUM_INDEX_Q_HEADS

    pid = tl.program_id(0)
    nprog = tl.num_programs(0)
    zero64 = tl.full((), 0, tl.int64)

    idx_q_w = tl.load(index_q_weight_ptr + tl.arange(0, INDEX_HEAD_SIZE)).to(tl.float32) + 1.0
    m_offs = tl.arange(0, BM_IQ)
    iq_cols = tl.arange(0, INDEX_Q_SIZE)
    pheads = tl.arange(0, PADDED_INDEX_Q_HEADS)
    w_row = tl.where(pheads < NUM_INDEX_Q_HEADS, QLI_HEAD_WEIGHT, 0.0).to(tl.float16)
    w_tile = tl.broadcast_to(w_row[None, :], (BM_IQ, PADDED_INDEX_Q_HEADS))
    num_tiles = tl.cdiv(num_live_tokens, BM_IQ)

    for tile in range(pid, num_tiles, nprog):
        t_base = (tile + zero64) * BM_IQ
        t_ids = t_base + m_offs
        t_mask = t_ids < num_live_tokens

        c_m, s_m = _load_mrope_cos_sin_bm(
            t_ids,
            t_mask,
            positions_ptr,
            cos_sin_ptr,
            position_stride_axis,
            rotary_cache_rows,
            rotary_cache_stride,
            HALF_ROPE_DIM,
            SINGLE_POS_AXIS,
        )
        cos_iq = tl.broadcast_to(c_m[:, None, :], (BM_IQ, NUM_INDEX_Q_HEADS, HALF_ROPE_DIM)).reshape(
            BM_IQ_ROWS, HALF_ROPE_DIM
        )
        sin_iq = tl.broadcast_to(s_m[:, None, :], (BM_IQ, NUM_INDEX_Q_HEADS, HALF_ROPE_DIM)).reshape(
            BM_IQ_ROWS, HALF_ROPE_DIM
        )

        iq_2d = tl.load(
            in_q_base_ptr + t_ids[:, None] * stride_iq_row + iq_cols[None, :],
            mask=t_mask[:, None],
            other=0.0,
        )
        iq_i8_rows, iq_sc = _rmsnorm_mrope_quantize_qli_query(
            iq_2d.to(tl.float32).reshape(BM_IQ_ROWS, INDEX_HEAD_SIZE),
            idx_q_w,
            cos_iq,
            sin_iq,
            BM_IQ_ROWS,
            INDEX_HEAD_SIZE,
            HALF_ROPE_DIM,
            INDEX_EPS,
            QUANT_MAX,
            SCALE_MIN,
        )
        iq_i8 = iq_i8_rows.reshape(BM_IQ, INDEX_Q_SIZE)
        iq_sc_m = iq_sc.to(tl.float16).reshape(BM_IQ, NUM_INDEX_Q_HEADS)

        if NUM_INDEX_Q_HEADS < PADDED_INDEX_Q_HEADS:
            pad_i8 = tl.zeros((BM_IQ, PADDED_INDEX_Q_SIZE), dtype=tl.int8)
            out_i8 = insert_slice(pad_i8, iq_i8, offsets=(0, 0), sizes=(BM_IQ, INDEX_Q_SIZE), strides=(1, 1))
            pad_sc = tl.full((BM_IQ, PADDED_INDEX_Q_HEADS), 1.0, dtype=tl.float16)
            out_sc = insert_slice(pad_sc, iq_sc_m, offsets=(0, 0), sizes=(BM_IQ, NUM_INDEX_Q_HEADS), strides=(1, 1))
        else:
            out_i8 = iq_i8
            out_sc = iq_sc_m

        tl.store(
            qli_q_codes_ptr + t_ids[:, None] * PADDED_INDEX_Q_SIZE + tl.arange(0, PADDED_INDEX_Q_SIZE)[None, :],
            out_i8,
            mask=t_mask[:, None],
        )
        tl.store(
            qli_q_scales_ptr + t_ids[:, None] * PADDED_INDEX_Q_HEADS + pheads[None, :],
            out_sc,
            mask=t_mask[:, None],
        )
        tl.store(
            qli_weights_ptr + t_ids[:, None] * PADDED_INDEX_Q_HEADS + pheads[None, :],
            w_tile,
            mask=t_mask[:, None],
        )


def launch_qsa_qli_query(
    iq_view: torch.Tensor,
    index_q_weight: torch.Tensor,
    cos_sin: torch.Tensor,
    positions: torch.Tensor,
    qli_codes: torch.Tensor,
    qli_scales: torch.Tensor,
    qli_weights: torch.Tensor,
    *,
    num_live_tokens: int,
    pos_stride_axis: int,
    index_num_q_heads: int,
    padded_index_heads: int,
    index_q_eps: float,
    core_num: int,
) -> None:
    """Launch ``_qsa_qli_query_kernel`` for prefill Indexer QLIv2 query quantization and head padding."""
    grid = (min(core_num, max(triton.cdiv(num_live_tokens, _QLI_QUERY_TILE_TOKENS), 1)),)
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
        cos_sin.shape[0],
        cos_sin.stride(0),
        NUM_INDEX_Q_HEADS=index_num_q_heads,
        PADDED_INDEX_Q_HEADS=padded_index_heads,
        INDEX_EPS=index_q_eps,
        SINGLE_POS_AXIS=pos_stride_axis == 0,
        SCALE_MIN=INT8_C8_SCALE_MIN,
        BM_IQ=_QLI_QUERY_TILE_TOKENS,
        num_warps=1,
    )


__all__ = ["launch_qsa_qli_query"]
