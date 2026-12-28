# SPDX-License-Identifier: Apache-2.0
"""Fused Indexer K 4:1 group compression, INT8 page store, and ring-tail commit for Qwen4Exp QSA."""

from __future__ import annotations

import torch
from vllm.triton_utils import tl, triton

from vllm_ascend.models.qwen4_exp.c8_formats import INT8_C8_SCALE_MIN
from vllm_ascend.ops.triton.qwen4_exp.c8_utils import round_c8_symmetric
from vllm_ascend.ops.triton.qwen4_exp.qsa import _qsa_indexer_div
from vllm_ascend.ops.triton.qwen4_exp.qsa_c8_main_q_gate import (
    QSA_COMPRESS_RATIO,
    QSA_INDEX_HEAD_DIM,
    QSA_QUANT_MAX,
    QSA_ROPE_DIM,
    _clamp_pos,
    _mrope_cos_sin_scalar,
)
from vllm_ascend.ops.triton.triton_utils import extract_slice, insert_slice

# BG_K=8 groups (32 tokens x 128 dims = 1024 pooled floats) keeps UB <= 32 KB (< 64 KB 2x double-buffering).
_IDX_K_TILE_GROUPS = 8
_IDX_K_VECTOR_MIN_WORK = 4 * _IDX_K_TILE_GROUPS


@triton.jit
def _pool_norm_mrope_quantize_idx_k(
    acc_f32,
    idx_k_w,
    k_cos,
    k_sin,
    N_GROUPS: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    HALF_ROPE: tl.constexpr,
    RATIO: tl.constexpr,
    EPS: tl.constexpr,
    QUANT_MAX: tl.constexpr,
    SCALE_MIN: tl.constexpr,
    FP8_INDEX: tl.constexpr = False,
):
    """Mean-pool, RMSNorm, apply FP32-promoted BF16 partial MRoPE, and INT8/FP8 quantize Indexer K groups."""
    pooled = (acc_f32 / RATIO).to(tl.bfloat16).to(tl.float32).reshape(N_GROUPS, HEAD_DIM)
    rstd = tl.rsqrt(tl.sum(pooled * pooled, axis=1) / HEAD_DIM + EPS).reshape(N_GROUPS, 1)
    normed = (pooled * rstd * idx_k_w[None, :]).to(tl.bfloat16)
    n_lo = extract_slice(normed, (0, 0), (N_GROUPS, HALF_ROPE), (1, 1)).to(tl.float32)
    n_hi = extract_slice(normed, (0, HALF_ROPE), (N_GROUPS, HALF_ROPE), (1, 1)).to(tl.float32)
    rot_lo = ((n_lo * k_cos).to(tl.bfloat16).to(tl.float32) - (n_hi * k_sin).to(tl.bfloat16).to(tl.float32)).to(
        tl.bfloat16
    )
    rot_hi = ((n_hi * k_cos).to(tl.bfloat16).to(tl.float32) + (n_lo * k_sin).to(tl.bfloat16).to(tl.float32)).to(
        tl.bfloat16
    )
    normed = insert_slice(normed, rot_lo, (0, 0), (N_GROUPS, HALF_ROPE), (1, 1))
    out_f = insert_slice(normed, rot_hi, (0, HALF_ROPE), (N_GROUPS, HALF_ROPE), (1, 1)).to(tl.float32)
    if FP8_INDEX:
        k_sc = _qsa_indexer_div(tl.max(tl.abs(out_f), axis=1), 448.0)
        k_sc = tl.where(k_sc == 0.0, 1.0, k_sc)
        k_u8 = _qsa_indexer_div(out_f, k_sc[:, None]).to(tl.float8e4nv).to(tl.uint8, bitcast=True)
        return k_u8, k_sc
    k_sc = tl.maximum(tl.div_rn(tl.max(tl.abs(out_f), axis=1), QUANT_MAX), SCALE_MIN)
    k_i8 = tl.minimum(tl.maximum(round_c8_symmetric(out_f, k_sc[:, None]), -QUANT_MAX), QUANT_MAX).to(tl.int8)
    return k_i8, k_sc


@triton.jit
def _compress_and_commit_idx_k_work_item(
    wid64,
    raw_ptr,
    idx_k_w,
    cos_sin_ptr,
    pos_ptr,
    state_ptr,
    rope_ptr,
    state_tbl_ptr,
    raw_slots_ptr,
    qstart_ptr,
    lpos_ptr,
    cslots_ptr,
    kwork_ptr,
    ccache_ptr,
    cscale_ptr,
    num_live,
    num_reqs,
    num_state_blks,
    comp_slots_cap,
    raw_slots_cap,
    pos_stride_axis,
    s_raw,
    s_st_blk,
    s_st_tok,
    s_rp_blk,
    s_rp_tok,
    s_tbl_req,
    rotary_rows,
    rotary_stride,
    s_comp_blk,
    s_cscale_blk,
    s_cscale_tok,
    HEAD_DIM: tl.constexpr,
    HALF_ROPE: tl.constexpr,
    RATIO: tl.constexpr,
    EPS: tl.constexpr,
    STATE_SIZE: tl.constexpr,
    LOAD_ROPE: tl.constexpr,
    SINGLE_AXIS: tl.constexpr,
    COMP_PAGE: tl.constexpr,
    FP8_INDEX: tl.constexpr,
    QUANT_MAX: tl.constexpr,
    SCALE_MIN: tl.constexpr,
) -> None:
    """Pool, normalize, rotate, quantize one Indexer K work item and commit ring-tail state on wir == 0."""
    dims_k = tl.arange(0, HEAD_DIM)
    req = tl.load(kwork_ptr + wid64 * 2).to(tl.int64)
    wir = tl.load(kwork_ptr + wid64 * 2 + 1).to(tl.int64)
    req_ok = (req >= 0) & (req < num_reqs) & (wir >= 0)
    qs = tl.load(qstart_ptr + req, mask=req_ok, other=0).to(tl.int64)
    qe = tl.load(qstart_ptr + req + 1, mask=req_ok, other=0).to(tl.int64)
    qlen = qe - qs
    q_ok = req_ok & (qlen > 0) & (qs >= 0) & (qe <= num_live)
    cend = tl.load(lpos_ptr + qe - 1, mask=q_ok, other=-1).to(tl.int64)
    valid = q_ok & (cend >= 0)
    cstart = cend - qlen + 1
    if valid & (wir < (cend + 1) // RATIO - cstart // RATIO):
        row = qs + (((cstart + RATIO) // RATIO) * RATIO - 1 + wir * RATIO) - cstart
        if (row >= qs) & (row < qe) & (row < num_live):
            cslot = tl.load(cslots_ptr + row).to(tl.int64)
            if (cslot >= 0) & (cslot < comp_slots_cap):
                epos = tl.load(lpos_ptr + row).to(tl.int64)
                if epos >= RATIO - 1:
                    first = epos - RATIO + 1
                    rcs = epos - (row - qs)
                    sblk = tl.load(state_tbl_ptr + req * s_tbl_req, mask=(wir == 0) & (first < rcs), other=-1).to(
                        tl.int64
                    )
                    sok = (wir == 0) & (sblk >= 0) & (sblk < num_state_blks)
                    acc1 = tl.zeros((HEAD_DIM,), dtype=tl.float32)
                    for tap in range(RATIO):
                        pos = first + tap
                        rrow = qs + pos - rcs
                        if pos >= rcs:
                            if (rrow >= qs) & (rrow < qe) & (rrow < num_live):
                                acc1 += tl.load(raw_ptr + rrow * s_raw + dims_k).to(tl.float32)
                        elif sok:
                            acc1 += tl.load(state_ptr + sblk * s_st_blk + (pos % STATE_SIZE) * s_st_tok + dims_k).to(
                                tl.float32
                            )
                    p0 = first
                    p1 = first
                    p2 = first
                    if LOAD_ROPE:
                        if first >= rcs:
                            rrow = qs + first - rcs
                            if (rrow >= qs) & (rrow < qe) & (rrow < num_live):
                                pb = pos_ptr + rrow
                                p0 = tl.load(pb).to(tl.int64)
                                p1 = p0 if SINGLE_AXIS else tl.load(pb + pos_stride_axis).to(tl.int64)
                                p2 = p0 if SINGLE_AXIS else tl.load(pb + 2 * pos_stride_axis).to(tl.int64)
                        elif sok:
                            pb = rope_ptr + sblk * s_rp_blk + (first % STATE_SIZE) * s_rp_tok
                            p0 = tl.load(pb).to(tl.int64)
                            p1 = tl.load(pb + 1).to(tl.int64)
                            p2 = tl.load(pb + 2).to(tl.int64)
                    kc1, ks1 = _mrope_cos_sin_scalar(
                        p0, p1, p2, cos_sin_ptr, rotary_rows, rotary_stride, HALF_ROPE, False
                    )
                    qc1, sc1 = _pool_norm_mrope_quantize_idx_k(
                        acc1,
                        idx_k_w,
                        kc1.reshape(1, HALF_ROPE),
                        ks1.reshape(1, HALF_ROPE),
                        1,
                        HEAD_DIM,
                        HALF_ROPE,
                        RATIO,
                        EPS,
                        QUANT_MAX,
                        SCALE_MIN,
                        FP8_INDEX,
                    )
                else:
                    qc1 = tl.zeros((1, HEAD_DIM), dtype=tl.uint8 if FP8_INDEX else tl.int8)
                    sc1 = tl.full((1,), 1.0 if FP8_INDEX else SCALE_MIN, dtype=tl.float32)
                cb1 = cslot // COMP_PAGE
                ct1 = cslot % COMP_PAGE
                tl.store(ccache_ptr + cb1 * s_comp_blk + ct1 * HEAD_DIM + dims_k, qc1.reshape(HEAD_DIM))
                sb1 = cscale_ptr + cb1 * s_cscale_blk + ct1 * s_cscale_tok
                if FP8_INDEX:
                    tl.store(sb1 + tl.arange(0, 1), sc1)
                else:
                    tl.store(sb1 + tl.arange(0, 1), sc1.to(tl.float16))
                    tl.store(sb1 + COMP_PAGE * s_cscale_tok + tl.arange(0, 1), tl.zeros((1,), dtype=tl.float16))

    if valid & (wir == 0):
        tl.debug_barrier()
        n_st = tl.minimum(qlen, STATE_SIZE)
        for s_off in range(n_st):
            rtok = qe - n_st + s_off
            if (rtok >= qs) & (rtok < qe) & (rtok < num_live):
                rslot = tl.load(raw_slots_ptr + rtok).to(tl.int64)
                if (rslot >= 0) & (rslot < raw_slots_cap):
                    rb = rslot // STATE_SIZE
                    rt = rslot % STATE_SIZE
                    tl.store(
                        state_ptr + rb * s_st_blk + rt * s_st_tok + dims_k,
                        tl.load(raw_ptr + rtok * s_raw + dims_k),
                    )
                    if LOAD_ROPE:
                        psrc = pos_ptr + rtok
                        rdst = rope_ptr + rb * s_rp_blk + rt * s_rp_tok
                        tl.store(rdst, tl.load(psrc).to(tl.int64))
                        tl.store(rdst + 1, tl.load(psrc + pos_stride_axis).to(tl.int64))
                        tl.store(rdst + 2, tl.load(psrc + 2 * pos_stride_axis).to(tl.int64))


@triton.jit(
    do_not_specialize=(
        "num_live",
        "num_k_work",
        "num_reqs",
        "num_state_blks",
        "comp_slots_cap",
        "pos_stride_axis",
        "rotary_rows",
        "rotary_stride",
        "s_raw",
        "s_st_blk",
        "s_st_tok",
        "s_rp_blk",
        "s_rp_tok",
        "s_tbl_req",
        "s_comp_blk",
        "s_cscale_blk",
        "s_cscale_tok",
    )
)
def _qsa_idx_k_compress_kernel(
    raw_ptr,
    index_k_weight_ptr,
    cos_sin_ptr,
    pos_ptr,
    state_ptr,
    rope_ptr,
    state_tbl_ptr,
    raw_slots_ptr,
    qstart_ptr,
    lpos_ptr,
    cslots_ptr,
    kwork_ptr,
    ccache_ptr,
    cscale_ptr,
    num_live,
    num_k_work,
    num_reqs,
    num_state_blks,
    comp_slots_cap,
    pos_stride_axis,
    rotary_rows,
    rotary_stride,
    s_raw,
    s_st_blk,
    s_st_tok,
    s_rp_blk,
    s_rp_tok,
    s_tbl_req,
    s_comp_blk,
    s_cscale_blk,
    s_cscale_tok,
    INDEX_K_EPS: tl.constexpr,
    STATE_SIZE: tl.constexpr,
    LOAD_ROPE: tl.constexpr,
    SINGLE_AXIS: tl.constexpr,
    COMP_PAGE: tl.constexpr,
    FP8_INDEX: tl.constexpr,
    SCALE_MIN: tl.constexpr,
    BG_K: tl.constexpr = _IDX_K_TILE_GROUPS,
    HEAD_DIM: tl.constexpr = QSA_INDEX_HEAD_DIM,
    ROPE_DIM: tl.constexpr = QSA_ROPE_DIM,
    RATIO: tl.constexpr = QSA_COMPRESS_RATIO,
    QUANT_MAX: tl.constexpr = QSA_QUANT_MAX,
) -> None:
    """BG=8 vectorized Indexer K 4:1 group compression, INT8 page store, and ring-tail commit kernel."""
    HALF_ROPE: tl.constexpr = ROPE_DIM // 2
    pid = tl.program_id(0)
    nprog = tl.num_programs(0)
    zero64 = tl.full((), 0, tl.int64)

    idx_k_w = tl.load(index_k_weight_ptr + tl.arange(0, HEAD_DIM)).to(tl.float32) + 1.0
    dims_k = tl.arange(0, HEAD_DIM)
    rope_offs = tl.arange(0, ROPE_DIM)
    bg_offs = tl.arange(0, BG_K)
    raw_slots_cap = num_state_blks.to(tl.int64) * STATE_SIZE

    for g_tile in range(pid, tl.cdiv(num_k_work, BG_K), nprog):
        w_base = (g_tile + zero64) * BG_K
        fast_g = False
        if (BG_K > 1) & (w_base + BG_K <= num_k_work):
            w_ids = w_base + bg_offs
            reqs = tl.load(kwork_ptr + w_ids * 2).to(tl.int64)
            works = tl.load(kwork_ptr + w_ids * 2 + 1).to(tl.int64)
            req0 = tl.load(kwork_ptr + w_base * 2).to(tl.int64)
            work0 = tl.load(kwork_ptr + w_base * 2 + 1).to(tl.int64)
            if (
                (req0 >= 0)
                & (req0 < num_reqs)
                & (work0 >= 1)
                & (tl.sum(((reqs != req0) | (works != (work0 + bg_offs))).to(tl.int32), axis=0) == 0)
            ):
                qs = tl.load(qstart_ptr + req0).to(tl.int64)
                qe = tl.load(qstart_ptr + req0 + 1).to(tl.int64)
                qlen = qe - qs
                if (qlen > 0) & (qs >= 0) & (qe <= num_live):
                    cend = tl.load(lpos_ptr + qe - 1).to(tl.int64)
                    cstart = cend - qlen + 1
                    if (cend >= 0) & (work0 + BG_K <= (cend + 1) // RATIO - cstart // RATIO):
                        erow0 = qs + (((cstart + RATIO) // RATIO) * RATIO - 1 + work0 * RATIO) - cstart
                        fraw0 = erow0 - (RATIO - 1)
                        erows = erow0 + bg_offs * RATIO
                        fraws = fraw0 + bg_offs * RATIO
                        if (fraw0 >= qs) & (erow0 + (BG_K - 1) * RATIO < qe):
                            slot0 = tl.load(cslots_ptr + erow0).to(tl.int64)
                            slots_bg = tl.load(cslots_ptr + erows).to(tl.int64)
                            contig_cp = (
                                (slot0 >= 0)
                                & (slot0 + BG_K <= comp_slots_cap)
                                & ((slot0 // COMP_PAGE) == ((slot0 + BG_K - 1) // COMP_PAGE))
                                & (tl.sum((slots_bg != (slot0 + bg_offs)).to(tl.int32), axis=0) == 0)
                            )
                            if LOAD_ROPE:
                                kp0_0 = _clamp_pos(tl.load(pos_ptr + fraw0), rotary_rows)
                                kp0 = _clamp_pos(tl.load(pos_ptr + fraws), rotary_rows)
                                contig_kp = (kp0_0 + BG_K * RATIO <= rotary_rows) & (
                                    tl.sum((kp0 != (kp0_0 + bg_offs * RATIO)).to(tl.int32), axis=0) == 0
                                )
                                if SINGLE_AXIS:
                                    kunif = contig_kp
                                else:
                                    kp1 = _clamp_pos(tl.load(pos_ptr + pos_stride_axis + fraws), rotary_rows)
                                    kp2 = _clamp_pos(tl.load(pos_ptr + 2 * pos_stride_axis + fraws), rotary_rows)
                                    kunif = contig_kp & (
                                        tl.sum(((kp0 != kp1) | (kp0 != kp2)).to(tl.int32), axis=0) == 0
                                    )
                            else:
                                kp0_0 = _clamp_pos(tl.load(lpos_ptr + erow0).to(tl.int64) - RATIO + 1, rotary_rows)
                                kp0 = _clamp_pos(tl.load(lpos_ptr + erows).to(tl.int64) - RATIO + 1, rotary_rows)
                                kunif = (kp0_0 + BG_K * RATIO <= rotary_rows) & (
                                    tl.sum((kp0 != (kp0_0 + bg_offs * RATIO)).to(tl.int32), axis=0) == 0
                                )
                            if contig_cp & kunif:
                                acc2 = tl.zeros((BG_K, HEAD_DIM), dtype=tl.float32)
                                for tap in range(RATIO):
                                    acc2 += tl.load(
                                        raw_ptr
                                        + (fraw0 + tap) * s_raw
                                        + bg_offs[:, None] * (RATIO * s_raw)
                                        + dims_k[None, :]
                                    ).to(tl.float32)
                                kcs = tl.load(
                                    cos_sin_ptr
                                    + (kp0_0 + bg_offs * RATIO)[:, None] * rotary_stride
                                    + rope_offs[None, :]
                                ).to(tl.float32)
                                kcos = extract_slice(kcs, (0, 0), (BG_K, HALF_ROPE), (1, 1))
                                ksin = extract_slice(kcs, (0, HALF_ROPE), (BG_K, HALF_ROPE), (1, 1))
                                kcd, ksc = _pool_norm_mrope_quantize_idx_k(
                                    acc2,
                                    idx_k_w,
                                    kcos,
                                    ksin,
                                    BG_K,
                                    HEAD_DIM,
                                    HALF_ROPE,
                                    RATIO,
                                    INDEX_K_EPS,
                                    QUANT_MAX,
                                    SCALE_MIN,
                                    FP8_INDEX,
                                )
                                cblk = slot0 // COMP_PAGE
                                ctoks = (slot0 % COMP_PAGE) + bg_offs
                                tl.store(
                                    ccache_ptr + cblk * s_comp_blk + ctoks[:, None] * HEAD_DIM + dims_k[None, :], kcd
                                )
                                sb = cscale_ptr + cblk * s_cscale_blk + ctoks * s_cscale_tok
                                if FP8_INDEX:
                                    tl.store(sb, ksc)
                                else:
                                    tl.store(sb, ksc.to(tl.float16))
                                    tl.store(sb + COMP_PAGE * s_cscale_tok, tl.zeros((BG_K,), dtype=tl.float16))
                                fast_g = True

        if not fast_g:
            for work_id in range(w_base, tl.minimum(w_base + BG_K, num_k_work.to(tl.int64))):
                _compress_and_commit_idx_k_work_item(
                    work_id,
                    raw_ptr,
                    idx_k_w,
                    cos_sin_ptr,
                    pos_ptr,
                    state_ptr,
                    rope_ptr,
                    state_tbl_ptr,
                    raw_slots_ptr,
                    qstart_ptr,
                    lpos_ptr,
                    cslots_ptr,
                    kwork_ptr,
                    ccache_ptr,
                    cscale_ptr,
                    num_live,
                    num_reqs,
                    num_state_blks,
                    comp_slots_cap,
                    raw_slots_cap,
                    pos_stride_axis,
                    s_raw,
                    s_st_blk,
                    s_st_tok,
                    s_rp_blk,
                    s_rp_tok,
                    s_tbl_req,
                    rotary_rows,
                    rotary_stride,
                    s_comp_blk,
                    s_cscale_blk,
                    s_cscale_tok,
                    HEAD_DIM,
                    HALF_ROPE,
                    RATIO,
                    INDEX_K_EPS,
                    STATE_SIZE,
                    LOAD_ROPE,
                    SINGLE_AXIS,
                    COMP_PAGE,
                    FP8_INDEX,
                    QUANT_MAX,
                    SCALE_MIN,
                )


def launch_qsa_idx_k_compress(
    raw_keys_view: torch.Tensor,
    index_k_weight: torch.Tensor,
    cos_sin: torch.Tensor,
    positions: torch.Tensor,
    state_cache: torch.Tensor,
    rope_cache_arg: torch.Tensor,
    state_table: torch.Tensor,
    raw_slots: torch.Tensor,
    query_start_loc: torch.Tensor,
    logical_positions: torch.Tensor,
    compressed_slots: torch.Tensor,
    k_work_contig: torch.Tensor,
    comp_key_cache: torch.Tensor,
    comp_scale_cache: torch.Tensor,
    num_live_tokens: int,
    num_requests: int,
    pos_stride_axis: int,
    index_k_eps: float,
    load_rope_positions: bool,
    fp8_index: bool,
    core_num: int,
) -> None:
    """Launch ``_qsa_idx_k_compress_kernel`` for Indexer K 4:1 group compression and ring-tail commits."""
    num_work = k_work_contig.shape[0]
    bg_k = _IDX_K_TILE_GROUPS if num_work >= _IDX_K_VECTOR_MIN_WORK else 1
    grid = (min(core_num, max(triton.cdiv(num_work, bg_k), 1)),)
    _qsa_idx_k_compress_kernel[grid](
        raw_keys_view,
        index_k_weight,
        cos_sin,
        positions,
        state_cache,
        rope_cache_arg,
        state_table,
        raw_slots,
        query_start_loc,
        logical_positions,
        compressed_slots,
        k_work_contig,
        comp_key_cache,
        comp_scale_cache,
        num_live_tokens,
        num_work,
        num_requests,
        state_cache.shape[0],
        comp_key_cache.shape[0] * comp_key_cache.shape[1],
        pos_stride_axis,
        cos_sin.shape[0],
        cos_sin.stride(0),
        raw_keys_view.stride(0),
        state_cache.stride(0),
        state_cache.stride(1),
        rope_cache_arg.stride(0),
        rope_cache_arg.stride(1),
        state_table.stride(0),
        comp_key_cache.stride(0),
        comp_scale_cache.stride(0),
        comp_scale_cache.stride(1),
        INDEX_K_EPS=index_k_eps,
        STATE_SIZE=state_cache.shape[1],
        LOAD_ROPE=load_rope_positions,
        SINGLE_AXIS=pos_stride_axis == 0,
        COMP_PAGE=comp_key_cache.shape[1],
        FP8_INDEX=fp8_index,
        SCALE_MIN=INT8_C8_SCALE_MIN,
        BG_K=bg_k,
        num_warps=1,
    )


__all__ = ["launch_qsa_idx_k_compress"]
