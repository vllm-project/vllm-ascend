# SPDX-License-Identifier: Apache-2.0
"""Fused Indexer K 4:1 group compression, INT8/FP8 page store, ring-tail commit, and Indexer dispatcher."""

from __future__ import annotations

import torch
from vllm.triton_utils import HAS_TRITON, tl, triton

from vllm_ascend.models.qwen4_exp.c8_formats import (
    INT8_C8_SCALE_BYTES,
    INT8_C8_SCALE_MIN,
    qsa_int8_c8_indexer_cache_views,
)
from vllm_ascend.ops.triton.qwen4_exp.c8_utils import (
    QSA_COMPRESS_RATIO,
    QSA_INDEX_HEAD_DIM,
    QSA_QUANT_MAX,
    QSA_ROPE_DIM,
    _clamp_pos,
    _mrope_cos_sin_scalar,
    get_qsa_c8_vector_cores,
    round_c8_symmetric,
)
from vllm_ascend.ops.triton.qwen4_exp.prepare_qli_query import QLI_V2_MAX_QUERY_HEADS, qli_padded_query_heads
from vllm_ascend.ops.triton.qwen4_exp.qsa import _qsa_indexer_div
from vllm_ascend.ops.triton.qwen4_exp.qsa_c8_qli_query import launch_qsa_qli_query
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
                    if LOAD_ROPE:
                        if first >= rcs:
                            p0 = first
                            p1 = first
                            p2 = first
                            rrow = qs + first - rcs
                            if (rrow >= qs) & (rrow < qe) & (rrow < num_live):
                                pb = pos_ptr + rrow
                                p0 = tl.load(pb).to(tl.int64)
                                p1 = p0 if SINGLE_AXIS else tl.load(pb + pos_stride_axis).to(tl.int64)
                                p2 = p0 if SINGLE_AXIS else tl.load(pb + 2 * pos_stride_axis).to(tl.int64)
                            kc1, ks1 = _mrope_cos_sin_scalar(
                                p0, p1, p2, cos_sin_ptr, rotary_rows, rotary_stride, HALF_ROPE, SINGLE_AXIS
                            )
                        elif sok:
                            # Historical ring-cache entries store all 3 MRoPE axes explicitly.
                            pb = rope_ptr + sblk * s_rp_blk + (first % STATE_SIZE) * s_rp_tok
                            p0 = tl.load(pb).to(tl.int64)
                            p1 = tl.load(pb + 1).to(tl.int64)
                            p2 = tl.load(pb + 2).to(tl.int64)
                            kc1, ks1 = _mrope_cos_sin_scalar(
                                p0, p1, p2, cos_sin_ptr, rotary_rows, rotary_stride, HALF_ROPE, False
                            )
                        else:
                            kc1, ks1 = _mrope_cos_sin_scalar(
                                first, first, first, cos_sin_ptr, rotary_rows, rotary_stride, HALF_ROPE, True
                            )
                    else:
                        kc1, ks1 = _mrope_cos_sin_scalar(
                            first, first, first, cos_sin_ptr, rotary_rows, rotary_stride, HALF_ROPE, True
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
                        p0_st = tl.load(psrc).to(tl.int64)
                        p1_st = p0_st if SINGLE_AXIS else tl.load(psrc + pos_stride_axis).to(tl.int64)
                        p2_st = p0_st if SINGLE_AXIS else tl.load(psrc + 2 * pos_stride_axis).to(tl.int64)
                        tl.store(rdst, p0_st)
                        tl.store(rdst + 1, p1_st)
                        tl.store(rdst + 2, p2_st)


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
    """BG=8 vectorized Indexer K 4:1 group compression, INT8/FP8 page store, and ring-tail commit kernel."""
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
                                    tl.sum((kp0 != (kp0_0 + bg_offs * RATIO)).to(tl.int64), axis=0) == 0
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
    bg_k = _IDX_K_TILE_GROUPS if (num_work >= _IDX_K_VECTOR_MIN_WORK and num_work >= 2 * num_requests) else 1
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


def try_qsa_indexer_prepare(
    index_qk: torch.Tensor,
    *,
    positions: torch.Tensor,
    cos_sin: torch.Tensor,
    index_q_weight: torch.Tensor,
    index_k_weight: torch.Tensor,
    compressor_state_cache: torch.Tensor,
    rope_position_cache: torch.Tensor | None,
    compressor_state_table: torch.Tensor,
    raw_slots: torch.Tensor,
    query_start_loc: torch.Tensor,
    logical_positions: torch.Tensor,
    compressed_slots: torch.Tensor,
    k_work_metadata: torch.Tensor | None,
    compressed_cache: torch.Tensor,
    num_live_tokens: int,
    index_num_q_heads: int,
    index_head_size: int,
    index_q_eps: float,
    index_k_eps: float,
    rope_dim: int,
    compress_ratio: int = QSA_COMPRESS_RATIO,
    fuse_qli_query: bool = True,
    fp8_scale_cache: torch.Tensor | None = None,
) -> tuple[bool, tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None] | None:
    """Validate and launch UB-double-buffered Indexer QLIv2 query preparation and 4:1 key group compression."""
    dev = index_qk.device
    iq_size = index_num_q_heads * index_head_size
    num_reqs = query_start_loc.numel() - 1
    int_dtypes = (torch.int32, torch.int64)
    fp8_index = fp8_scale_cache is not None
    if fp8_scale_cache is not None and (
        fp8_scale_cache.shape != compressed_cache.shape[:3]
        or fp8_scale_cache.dtype != torch.float32
        or fp8_scale_cache.device != dev
        or not fuse_qli_query
    ):
        return None
    if (
        not HAS_TRITON
        or dev.type != "npu"
        or index_qk.ndim != 2
        or not (0 < num_live_tokens <= index_qk.shape[0])
        or (index_head_size, rope_dim, compress_ratio) != (QSA_INDEX_HEAD_DIM, QSA_ROPE_DIM, QSA_COMPRESS_RATIO)
        or num_reqs <= 0
        or not (0 < index_num_q_heads <= QLI_V2_MAX_QUERY_HEADS)
        or index_qk.dtype != torch.bfloat16
        or index_qk.shape[1] != iq_size + index_head_size
        or index_qk.stride(-1) != 1
    ):
        return None
    if (
        positions.device != dev
        or positions.dtype not in int_dtypes
        or positions.ndim not in (1, 2)
        or (positions.ndim == 2 and positions.shape[0] not in (1, 3))
        or positions.shape[-1] < num_live_tokens
        or positions.stride(-1) != 1
        or cos_sin.device != dev
        or cos_sin.dtype != torch.bfloat16
        or cos_sin.ndim != 2
        or not cos_sin.shape[0]
        or cos_sin.shape[1] != rope_dim
        or cos_sin.stride(-1) != 1
        or any(
            w.shape != (index_head_size,) or w.dtype != torch.bfloat16 or w.device != dev or not w.is_contiguous()
            for w in (index_q_weight, index_k_weight)
        )
    ):
        return None
    if (
        k_work_metadata is None
        or k_work_metadata.ndim != 2
        or k_work_metadata.shape[1] != 2
        or not k_work_metadata.shape[0]
        or k_work_metadata.device != dev
        or k_work_metadata.dtype not in int_dtypes
        or compressed_cache.dtype != (torch.float8_e4m3fn if fp8_index else torch.int8)
        or compressed_cache.ndim != 4
        or compressed_cache.shape[2:] != (1, index_head_size + (0 if fp8_index else INT8_C8_SCALE_BYTES))
        or not all(compressed_cache.shape[:2])
        or compressed_cache.device != dev
        or compressed_cache.stride(-1) != 1
        or compressor_state_cache.dtype != torch.bfloat16
        or compressor_state_cache.ndim != 4
        or compressor_state_cache.shape[2:] != (1, index_head_size)
        or compressor_state_cache.shape[1] < compress_ratio - 1
        or not compressor_state_cache.shape[0]
        or compressor_state_cache.device != dev
        or compressor_state_cache.stride(-1) != 1
        or (
            rope_position_cache is not None
            and (
                rope_position_cache.shape != (*compressor_state_cache.shape[:3], 3)
                or rope_position_cache.dtype != torch.int64
                or rope_position_cache.device != dev
                or rope_position_cache.stride(-1) != 1
            )
        )
        or compressor_state_table.ndim != 2
        or compressor_state_table.shape[0] < num_reqs
        or not compressor_state_table.shape[1]
        or compressor_state_table.device != dev
        or compressor_state_table.dtype not in int_dtypes
        or any(
            v.ndim != 1 or v.shape[0] < n or v.stride(0) != 1 or v.device != dev or v.dtype not in int_dtypes
            for v, n in (
                (query_start_loc, num_reqs + 1),
                (logical_positions, num_live_tokens),
                (compressed_slots, num_live_tokens),
                (raw_slots, num_live_tokens),
            )
        )
    ):
        return None

    pad_heads = qli_padded_query_heads(index_num_q_heads)
    if fp8_index:
        qli_c = torch.empty((num_live_tokens, index_num_q_heads, index_head_size), dtype=torch.uint8, device=dev)
        qli_s = torch.empty((num_live_tokens, index_num_q_heads), dtype=torch.float32, device=dev)
        qli_w = index_q_weight
        qli_out: tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None = (
            qli_c.view(torch.float8_e4m3fn),
            qli_s,
            qli_w,
        )
    elif fuse_qli_query:
        qli_c = torch.empty((num_live_tokens, pad_heads, index_head_size), dtype=torch.int8, device=dev)
        qli_s = torch.empty((num_live_tokens, pad_heads), dtype=torch.float16, device=dev)
        qli_w = torch.empty_like(qli_s)
        qli_out = (qli_c, qli_s, qli_w)
    else:
        qli_c = qli_s = qli_w = index_q_weight
        qli_out = None

    iq_view = index_qk[:, :iq_size]
    raw_view = index_qk[:, iq_size : iq_size + index_head_size]
    k_work_c = k_work_metadata.contiguous()
    if fp8_scale_cache is not None:
        comp_k, comp_s = compressed_cache.view(torch.uint8), fp8_scale_cache
    else:
        comp_k, comp_s = qsa_int8_c8_indexer_cache_views(compressed_cache)
    rope_arg = rope_position_cache if rope_position_cache is not None else compressor_state_cache
    pos_s = 0 if (positions.ndim == 1 or positions.shape[0] == 1) else positions.stride(0)
    cores = get_qsa_c8_vector_cores()

    if fuse_qli_query and num_live_tokens > 0:
        launch_qsa_qli_query(
            iq_view,
            index_q_weight,
            cos_sin,
            positions,
            qli_c,
            qli_s,
            qli_w,
            num_live_tokens,
            pos_s,
            index_num_q_heads,
            pad_heads,
            index_q_eps,
            fp8_index,
            cores,
        )
    if k_work_c.shape[0] > 0:
        launch_qsa_idx_k_compress(
            raw_view,
            index_k_weight,
            cos_sin,
            positions,
            compressor_state_cache,
            rope_arg,
            compressor_state_table,
            raw_slots,
            query_start_loc,
            logical_positions,
            compressed_slots,
            k_work_c,
            comp_k,
            comp_s,
            num_live_tokens,
            num_reqs,
            pos_s,
            index_k_eps,
            rope_position_cache is not None,
            fp8_index,
            cores,
        )
    return True, qli_out


__all__ = ["launch_qsa_idx_k_compress", "try_qsa_indexer_prepare"]
