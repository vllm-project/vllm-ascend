# SPDX-License-Identifier: Apache-2.0
"""Fused Indexer K 4:1 group compression, INT8 page store, and ring-tail commit for Qwen4Exp QSA."""

from __future__ import annotations

import torch
from vllm.triton_utils import tl, triton

from vllm_ascend.models.qwen4_exp.c8_formats import INT8_C8_SCALE_MIN
from vllm_ascend.ops.triton.qwen4_exp.c8_utils import round_c8_symmetric
from vllm_ascend.ops.triton.qwen4_exp.qsa_c8_main_q_gate import (
    QSA_COMPRESS_RATIO,
    QSA_INDEX_HEAD_DIM,
    QSA_QUANT_MAX,
    QSA_ROPE_DIM,
    _mrope_cos_sin_scalar,
)
from vllm_ascend.ops.triton.triton_utils import extract_slice, insert_slice

# BG_K=8 groups (32 tokens x 128 dims = 1024 pooled floats) keeps UB <= 32 KB (< 64 KB 2x double-buffering).
_IDX_K_TILE_GROUPS = 8
# Require at least 4 tiles of work before enabling the 8-group fast path.
_IDX_K_VECTOR_MIN_WORK = 4 * _IDX_K_TILE_GROUPS


@triton.jit
def _pool_norm_mrope_quantize_idx_k(
    acc_f32,
    idx_k_w,
    k_cos,
    k_sin,
    N_GROUPS: tl.constexpr,
    INDEX_HEAD_SIZE: tl.constexpr,
    HALF_ROPE_DIM: tl.constexpr,
    COMPRESS_RATIO: tl.constexpr,
    INDEX_K_EPS: tl.constexpr,
    QUANT_MAX: tl.constexpr,
    SCALE_MIN: tl.constexpr,
):
    """Mean-pool, RMSNorm, apply FP32-promoted BF16 partial MRoPE, and symmetric INT8 quantize Indexer K groups."""
    pooled = (acc_f32 / COMPRESS_RATIO).to(tl.bfloat16).to(tl.float32).reshape(N_GROUPS, INDEX_HEAD_SIZE)
    rstd = tl.rsqrt(tl.sum(pooled * pooled, axis=1) / INDEX_HEAD_SIZE + INDEX_K_EPS).reshape(N_GROUPS, 1)
    normed = (pooled * rstd * idx_k_w[None, :]).to(tl.bfloat16)
    n_lo = extract_slice(normed, offsets=(0, 0), sizes=(N_GROUPS, HALF_ROPE_DIM), strides=(1, 1)).to(tl.float32)
    n_hi = extract_slice(normed, offsets=(0, HALF_ROPE_DIM), sizes=(N_GROUPS, HALF_ROPE_DIM), strides=(1, 1)).to(
        tl.float32
    )
    rot_lo = ((n_lo * k_cos).to(tl.bfloat16).to(tl.float32) - (n_hi * k_sin).to(tl.bfloat16).to(tl.float32)).to(
        tl.bfloat16
    )
    rot_hi = ((n_hi * k_cos).to(tl.bfloat16).to(tl.float32) + (n_lo * k_sin).to(tl.bfloat16).to(tl.float32)).to(
        tl.bfloat16
    )
    normed = insert_slice(normed, rot_lo, offsets=(0, 0), sizes=(N_GROUPS, HALF_ROPE_DIM), strides=(1, 1))
    out_f = insert_slice(
        normed, rot_hi, offsets=(0, HALF_ROPE_DIM), sizes=(N_GROUPS, HALF_ROPE_DIM), strides=(1, 1)
    ).to(tl.float32)
    k_sc = tl.maximum(tl.div_rn(tl.max(tl.abs(out_f), axis=1), QUANT_MAX), SCALE_MIN)
    k_i8 = tl.minimum(tl.maximum(round_c8_symmetric(out_f, k_sc[:, None]), -QUANT_MAX), QUANT_MAX).to(tl.int8)
    return k_i8, k_sc


@triton.jit
def _compress_and_commit_idx_k_work_item(
    work_id64,
    raw_keys_ptr,
    idx_k_w,
    cos_sin_ptr,
    positions_ptr,
    compressor_state_cache_ptr,
    rope_cache_ptr,
    compressor_state_table_ptr,
    raw_slots_ptr,
    query_start_loc_ptr,
    logical_positions_ptr,
    compressed_slots_ptr,
    k_work_metadata_ptr,
    compressed_cache_ptr,
    compressed_scale_cache_ptr,
    num_live_tokens,
    num_requests,
    num_compressor_state_blocks,
    compressed_num_slots,
    raw_num_slots,
    position_stride_axis,
    stride_raw_row,
    stride_compressor_state_block,
    stride_compressor_state_token,
    stride_rope_block,
    stride_rope_token,
    stride_compressor_state_table_req,
    rotary_cache_rows,
    rotary_cache_stride,
    compressed_stride_block,
    compressed_stride_token,
    compressed_scale_stride_block,
    compressed_scale_stride_token,
    INDEX_HEAD_SIZE: tl.constexpr,
    HALF_ROPE_DIM: tl.constexpr,
    COMPRESS_RATIO: tl.constexpr,
    INDEX_K_EPS: tl.constexpr,
    COMPRESSOR_STATE_SIZE: tl.constexpr,
    LOAD_ROPE_POSITIONS: tl.constexpr,
    SINGLE_POS_AXIS: tl.constexpr,
    COMPRESSED_PAGE_SIZE: tl.constexpr,
    QUANT_MAX: tl.constexpr,
    SCALE_MIN: tl.constexpr,
) -> None:
    """Pool, normalize, rotate, quantize one Indexer K work item and commit ring-tail state on wir == 0."""
    dims_k = tl.arange(0, INDEX_HEAD_SIZE)
    wptr = k_work_metadata_ptr + work_id64 * 2
    req = tl.load(wptr).to(tl.int64)
    wir = tl.load(wptr + 1).to(tl.int64)
    if (req >= 0) & (req < num_requests) & (wir >= 0):
        qs = tl.load(query_start_loc_ptr + req).to(tl.int64)
        qe = tl.load(query_start_loc_ptr + req + 1).to(tl.int64)
        qlen = qe - qs
        if (qlen > 0) & (qs >= 0) & (qe <= num_live_tokens):
            cend = tl.load(logical_positions_ptr + qe - 1).to(tl.int64)
            if cend >= 0:
                cstart = cend - qlen + 1
                ng = (cend + 1) // COMPRESS_RATIO - cstart // COMPRESS_RATIO
                if wir < ng:
                    fbnd = ((cstart + COMPRESS_RATIO) // COMPRESS_RATIO) * COMPRESS_RATIO - 1
                    row = qs + (fbnd + wir * COMPRESS_RATIO) - cstart
                    if (row >= qs) & (row < qe) & (row < num_live_tokens):
                        cslot = tl.load(compressed_slots_ptr + row).to(tl.int64)
                        if (cslot >= 0) & (cslot < compressed_num_slots):
                            epos = tl.load(logical_positions_ptr + row).to(tl.int64)
                            if epos >= COMPRESS_RATIO - 1:
                                first = epos - COMPRESS_RATIO + 1
                                rcs = epos - (row - qs)
                                sblk = tl.load(
                                    compressor_state_table_ptr + req * stride_compressor_state_table_req,
                                    mask=(wir == 0) & (first < rcs),
                                    other=-1,
                                ).to(tl.int64)
                                sok = (wir == 0) & (sblk >= 0) & (sblk < num_compressor_state_blocks)
                                acc1 = tl.zeros((INDEX_HEAD_SIZE,), dtype=tl.float32)
                                for tap in range(COMPRESS_RATIO):
                                    pos = first + tap
                                    rrow = qs + pos - rcs
                                    if pos >= rcs:
                                        if (rrow >= qs) & (rrow < qe) & (rrow < num_live_tokens):
                                            acc1 += tl.load(raw_keys_ptr + rrow * stride_raw_row + dims_k).to(
                                                tl.float32
                                            )
                                    elif sok:
                                        acc1 += tl.load(
                                            compressor_state_cache_ptr
                                            + sblk * stride_compressor_state_block
                                            + (pos % COMPRESSOR_STATE_SIZE) * stride_compressor_state_token
                                            + dims_k
                                        ).to(tl.float32)
                                p0 = first
                                p1 = first
                                p2 = first
                                if LOAD_ROPE_POSITIONS:
                                    if first >= rcs:
                                        rrow = qs + first - rcs
                                        if (rrow >= qs) & (rrow < qe) & (rrow < num_live_tokens):
                                            pb = positions_ptr + rrow
                                            p0 = tl.load(pb).to(tl.int64)
                                            p1 = (
                                                p0
                                                if SINGLE_POS_AXIS
                                                else tl.load(pb + position_stride_axis).to(tl.int64)
                                            )
                                            p2 = (
                                                p0
                                                if SINGLE_POS_AXIS
                                                else tl.load(pb + 2 * position_stride_axis).to(tl.int64)
                                            )
                                    elif sok:
                                        pb = (
                                            rope_cache_ptr
                                            + sblk * stride_rope_block
                                            + (first % COMPRESSOR_STATE_SIZE) * stride_rope_token
                                        )
                                        p0 = tl.load(pb).to(tl.int64)
                                        p1 = tl.load(pb + 1).to(tl.int64)
                                        p2 = tl.load(pb + 2).to(tl.int64)
                                kc1, ks1 = _mrope_cos_sin_scalar(
                                    p0,
                                    p1,
                                    p2,
                                    cos_sin_ptr,
                                    rotary_cache_rows,
                                    rotary_cache_stride,
                                    HALF_ROPE_DIM,
                                    False,
                                )
                                qc1, sc1 = _pool_norm_mrope_quantize_idx_k(
                                    acc1,
                                    idx_k_w,
                                    kc1.reshape(1, HALF_ROPE_DIM),
                                    ks1.reshape(1, HALF_ROPE_DIM),
                                    1,
                                    INDEX_HEAD_SIZE,
                                    HALF_ROPE_DIM,
                                    COMPRESS_RATIO,
                                    INDEX_K_EPS,
                                    QUANT_MAX,
                                    SCALE_MIN,
                                )
                            else:
                                qc1 = tl.zeros((1, INDEX_HEAD_SIZE), dtype=tl.int8)
                                sc1 = tl.full((1,), SCALE_MIN, dtype=tl.float32)
                            cb1 = cslot // COMPRESSED_PAGE_SIZE
                            ct1 = cslot % COMPRESSED_PAGE_SIZE
                            tl.store(
                                compressed_cache_ptr
                                + cb1 * compressed_stride_block
                                + ct1 * compressed_stride_token
                                + dims_k,
                                qc1.reshape(INDEX_HEAD_SIZE),
                            )
                            sb1 = (
                                compressed_scale_cache_ptr
                                + cb1 * compressed_scale_stride_block
                                + ct1 * compressed_scale_stride_token
                            )
                            tl.store(sb1 + tl.arange(0, 1), sc1.to(tl.float16))
                            tl.store(
                                sb1 + COMPRESSED_PAGE_SIZE * compressed_scale_stride_token + tl.arange(0, 1),
                                tl.zeros((1,), dtype=tl.float16),
                            )

                if wir == 0:
                    tl.debug_barrier()
                    n_state = tl.minimum(qlen, COMPRESSOR_STATE_SIZE)
                    for s_off in range(n_state):
                        rtok = qe - n_state + s_off
                        if (rtok >= qs) & (rtok < qe) & (rtok < num_live_tokens):
                            rslot = tl.load(raw_slots_ptr + rtok).to(tl.int64)
                            if (rslot >= 0) & (rslot < raw_num_slots):
                                rb = rslot // COMPRESSOR_STATE_SIZE
                                rt = rslot % COMPRESSOR_STATE_SIZE
                                tl.store(
                                    compressor_state_cache_ptr
                                    + rb * stride_compressor_state_block
                                    + rt * stride_compressor_state_token
                                    + dims_k,
                                    tl.load(raw_keys_ptr + rtok * stride_raw_row + dims_k),
                                )
                                if LOAD_ROPE_POSITIONS:
                                    psrc = positions_ptr + rtok
                                    rdst = rope_cache_ptr + rb * stride_rope_block + rt * stride_rope_token
                                    tl.store(rdst, tl.load(psrc).to(tl.int64))
                                    tl.store(rdst + 1, tl.load(psrc + position_stride_axis).to(tl.int64))
                                    tl.store(rdst + 2, tl.load(psrc + 2 * position_stride_axis).to(tl.int64))


@triton.jit(
    do_not_specialize=(
        "num_live_tokens",
        "num_k_work",
        "num_requests",
        "num_compressor_state_blocks",
        "compressed_num_slots",
        "position_stride_axis",
        "rotary_cache_rows",
        "rotary_cache_stride",
        "stride_raw_row",
        "stride_compressor_state_block",
        "stride_compressor_state_token",
        "stride_rope_block",
        "stride_rope_token",
        "stride_compressor_state_table_req",
        "compressed_stride_block",
        "compressed_stride_token",
        "compressed_scale_stride_block",
        "compressed_scale_stride_token",
    )
)
def _qsa_idx_k_compress_kernel(
    raw_keys_ptr,
    index_k_weight_ptr,
    cos_sin_ptr,
    positions_ptr,
    compressor_state_cache_ptr,
    rope_cache_ptr,
    compressor_state_table_ptr,
    raw_slots_ptr,
    query_start_loc_ptr,
    logical_positions_ptr,
    compressed_slots_ptr,
    k_work_metadata_ptr,
    compressed_cache_ptr,
    compressed_scale_cache_ptr,
    num_live_tokens,
    num_k_work,
    num_requests,
    num_compressor_state_blocks,
    compressed_num_slots,
    position_stride_axis,
    rotary_cache_rows,
    rotary_cache_stride,
    stride_raw_row,
    stride_compressor_state_block,
    stride_compressor_state_token,
    stride_rope_block,
    stride_rope_token,
    stride_compressor_state_table_req,
    compressed_stride_block,
    compressed_stride_token,
    compressed_scale_stride_block,
    compressed_scale_stride_token,
    INDEX_K_EPS: tl.constexpr,
    COMPRESSOR_STATE_SIZE: tl.constexpr,
    LOAD_ROPE_POSITIONS: tl.constexpr,
    SINGLE_POS_AXIS: tl.constexpr,
    COMPRESSED_PAGE_SIZE: tl.constexpr,
    SCALE_MIN: tl.constexpr,
    BG_K: tl.constexpr = _IDX_K_TILE_GROUPS,
    INDEX_HEAD_SIZE: tl.constexpr = QSA_INDEX_HEAD_DIM,
    ROPE_DIM: tl.constexpr = QSA_ROPE_DIM,
    COMPRESS_RATIO: tl.constexpr = QSA_COMPRESS_RATIO,
    QUANT_MAX: tl.constexpr = QSA_QUANT_MAX,
) -> None:
    """BG=8 vectorized Indexer K 4:1 group compression, INT8 page store, and ring-tail commit kernel."""
    HALF_ROPE_DIM: tl.constexpr = ROPE_DIM // 2
    pid = tl.program_id(0)
    nprog = tl.num_programs(0)
    zero64 = tl.full((), 0, tl.int64)

    idx_k_w = tl.load(index_k_weight_ptr + tl.arange(0, INDEX_HEAD_SIZE)).to(tl.float32) + 1.0
    dims_k = tl.arange(0, INDEX_HEAD_SIZE)
    rope_offs = tl.arange(0, ROPE_DIM)
    bg_offs = tl.arange(0, BG_K)
    raw_num_slots = num_compressor_state_blocks.to(tl.int64) * COMPRESSOR_STATE_SIZE
    num_g_tiles = tl.cdiv(num_k_work, BG_K)

    for g_tile in range(pid, num_g_tiles, nprog):
        w_base = (g_tile + zero64) * BG_K
        fast_g = False
        if (BG_K > 1) & (w_base + BG_K <= num_k_work):
            w_ids = w_base + bg_offs
            reqs = tl.load(k_work_metadata_ptr + w_ids * 2).to(tl.int64)
            works = tl.load(k_work_metadata_ptr + w_ids * 2 + 1).to(tl.int64)
            req0 = tl.load(k_work_metadata_ptr + w_base * 2).to(tl.int64)
            work0 = tl.load(k_work_metadata_ptr + w_base * 2 + 1).to(tl.int64)
            if (
                (req0 >= 0)
                & (req0 < num_requests)
                & (work0 >= 1)
                & (tl.sum(((reqs != req0) | (works != (work0 + bg_offs))).to(tl.int32), axis=0) == 0)
            ):
                qs = tl.load(query_start_loc_ptr + req0).to(tl.int64)
                qe = tl.load(query_start_loc_ptr + req0 + 1).to(tl.int64)
                qlen = qe - qs
                if (qlen > 0) & (qs >= 0) & (qe <= num_live_tokens):
                    cend = tl.load(logical_positions_ptr + qe - 1).to(tl.int64)
                    if cend >= 0:
                        cstart = cend - qlen + 1
                        ng = (cend + 1) // COMPRESS_RATIO - cstart // COMPRESS_RATIO
                        if work0 + BG_K <= ng:
                            fbnd = ((cstart + COMPRESS_RATIO) // COMPRESS_RATIO) * COMPRESS_RATIO - 1
                            erow0 = qs + (fbnd + work0 * COMPRESS_RATIO) - cstart
                            fraw0 = erow0 - (COMPRESS_RATIO - 1)
                            erows = erow0 + bg_offs * COMPRESS_RATIO
                            fraws = fraw0 + bg_offs * COMPRESS_RATIO
                            if (fraw0 >= qs) & (erow0 + (BG_K - 1) * COMPRESS_RATIO < qe):
                                slot0 = tl.load(compressed_slots_ptr + erow0).to(tl.int64)
                                slots_bg = tl.load(compressed_slots_ptr + erows).to(tl.int64)
                                contig_cp = (
                                    (slot0 >= 0)
                                    & (slot0 + BG_K <= compressed_num_slots)
                                    & ((slot0 // COMPRESSED_PAGE_SIZE) == ((slot0 + BG_K - 1) // COMPRESSED_PAGE_SIZE))
                                    & (tl.sum((slots_bg != (slot0 + bg_offs)).to(tl.int32), axis=0) == 0)
                                )
                                if LOAD_ROPE_POSITIONS:
                                    kp0_0 = tl.minimum(
                                        tl.maximum(tl.load(positions_ptr + fraw0), 0), rotary_cache_rows - 1
                                    ).to(tl.int64)
                                    kp0 = tl.minimum(
                                        tl.maximum(tl.load(positions_ptr + fraws), 0), rotary_cache_rows - 1
                                    ).to(tl.int64)
                                    contig_kp = (kp0_0 + BG_K * COMPRESS_RATIO <= rotary_cache_rows) & (
                                        tl.sum((kp0 != (kp0_0 + bg_offs * COMPRESS_RATIO)).to(tl.int32), axis=0) == 0
                                    )
                                    if SINGLE_POS_AXIS:
                                        kunif = contig_kp
                                    else:
                                        kp1 = tl.minimum(
                                            tl.maximum(tl.load(positions_ptr + position_stride_axis + fraws), 0),
                                            rotary_cache_rows - 1,
                                        ).to(tl.int64)
                                        kp2 = tl.minimum(
                                            tl.maximum(tl.load(positions_ptr + 2 * position_stride_axis + fraws), 0),
                                            rotary_cache_rows - 1,
                                        ).to(tl.int64)
                                        kunif = contig_kp & (
                                            tl.sum(((kp0 != kp1) | (kp0 != kp2)).to(tl.int32), axis=0) == 0
                                        )
                                else:
                                    flp0 = tl.load(logical_positions_ptr + erow0).to(tl.int64) - COMPRESS_RATIO + 1
                                    kp0_0 = tl.minimum(tl.maximum(flp0, 0), rotary_cache_rows - 1).to(tl.int64)
                                    flp = tl.load(logical_positions_ptr + erows).to(tl.int64) - COMPRESS_RATIO + 1
                                    kp0 = tl.minimum(tl.maximum(flp, 0), rotary_cache_rows - 1).to(tl.int64)
                                    kunif = (kp0_0 + BG_K * COMPRESS_RATIO <= rotary_cache_rows) & (
                                        tl.sum((kp0 != (kp0_0 + bg_offs * COMPRESS_RATIO)).to(tl.int32), axis=0) == 0
                                    )
                                if contig_cp & kunif:
                                    acc2 = tl.zeros((BG_K, INDEX_HEAD_SIZE), dtype=tl.float32)
                                    for tap in range(COMPRESS_RATIO):
                                        acc2 += tl.load(
                                            raw_keys_ptr
                                            + (fraw0 + tap) * stride_raw_row
                                            + bg_offs[:, None] * (COMPRESS_RATIO * stride_raw_row)
                                            + dims_k[None, :]
                                        ).to(tl.float32)
                                    kcs = tl.load(
                                        cos_sin_ptr
                                        + (kp0_0 + bg_offs * COMPRESS_RATIO)[:, None] * rotary_cache_stride
                                        + rope_offs[None, :]
                                    ).to(tl.float32)
                                    kcos = extract_slice(
                                        kcs, offsets=(0, 0), sizes=(BG_K, HALF_ROPE_DIM), strides=(1, 1)
                                    )
                                    ksin = extract_slice(
                                        kcs, offsets=(0, HALF_ROPE_DIM), sizes=(BG_K, HALF_ROPE_DIM), strides=(1, 1)
                                    )
                                    kcd, ksc = _pool_norm_mrope_quantize_idx_k(
                                        acc2,
                                        idx_k_w,
                                        kcos,
                                        ksin,
                                        BG_K,
                                        INDEX_HEAD_SIZE,
                                        HALF_ROPE_DIM,
                                        COMPRESS_RATIO,
                                        INDEX_K_EPS,
                                        QUANT_MAX,
                                        SCALE_MIN,
                                    )
                                    cblk = slot0 // COMPRESSED_PAGE_SIZE
                                    ctoks = (slot0 % COMPRESSED_PAGE_SIZE) + bg_offs
                                    tl.store(
                                        compressed_cache_ptr
                                        + cblk * compressed_stride_block
                                        + ctoks[:, None] * compressed_stride_token
                                        + dims_k[None, :],
                                        kcd,
                                    )
                                    sb = (
                                        compressed_scale_cache_ptr
                                        + cblk * compressed_scale_stride_block
                                        + ctoks * compressed_scale_stride_token
                                    )
                                    tl.store(sb, ksc.to(tl.float16))
                                    tl.store(
                                        sb + COMPRESSED_PAGE_SIZE * compressed_scale_stride_token,
                                        tl.zeros((BG_K,), dtype=tl.float16),
                                    )
                                    fast_g = True

        if not fast_g:
            w_end = tl.minimum(w_base + BG_K, num_k_work.to(tl.int64))
            for work_id in range(w_base, w_end):
                _compress_and_commit_idx_k_work_item(
                    work_id,
                    raw_keys_ptr,
                    idx_k_w,
                    cos_sin_ptr,
                    positions_ptr,
                    compressor_state_cache_ptr,
                    rope_cache_ptr,
                    compressor_state_table_ptr,
                    raw_slots_ptr,
                    query_start_loc_ptr,
                    logical_positions_ptr,
                    compressed_slots_ptr,
                    k_work_metadata_ptr,
                    compressed_cache_ptr,
                    compressed_scale_cache_ptr,
                    num_live_tokens,
                    num_requests,
                    num_compressor_state_blocks,
                    compressed_num_slots,
                    raw_num_slots,
                    position_stride_axis,
                    stride_raw_row,
                    stride_compressor_state_block,
                    stride_compressor_state_token,
                    stride_rope_block,
                    stride_rope_token,
                    stride_compressor_state_table_req,
                    rotary_cache_rows,
                    rotary_cache_stride,
                    compressed_stride_block,
                    compressed_stride_token,
                    compressed_scale_stride_block,
                    compressed_scale_stride_token,
                    INDEX_HEAD_SIZE,
                    HALF_ROPE_DIM,
                    COMPRESS_RATIO,
                    INDEX_K_EPS,
                    COMPRESSOR_STATE_SIZE,
                    LOAD_ROPE_POSITIONS,
                    SINGLE_POS_AXIS,
                    COMPRESSED_PAGE_SIZE,
                    QUANT_MAX,
                    SCALE_MIN,
                )


def launch_qsa_idx_k_compress(
    raw_keys_view: torch.Tensor,
    index_k_weight: torch.Tensor,
    cos_sin: torch.Tensor,
    positions: torch.Tensor,
    compressor_state_cache: torch.Tensor,
    rope_cache_arg: torch.Tensor,
    compressor_state_table: torch.Tensor,
    raw_slots: torch.Tensor,
    query_start_loc: torch.Tensor,
    logical_positions: torch.Tensor,
    compressed_slots: torch.Tensor,
    k_work_contig: torch.Tensor,
    compressed_key_cache: torch.Tensor,
    compressed_scale_cache: torch.Tensor,
    *,
    num_live_tokens: int,
    num_requests: int,
    pos_stride_axis: int,
    index_k_eps: float,
    load_rope_positions: bool,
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
        compressor_state_cache,
        rope_cache_arg,
        compressor_state_table,
        raw_slots,
        query_start_loc,
        logical_positions,
        compressed_slots,
        k_work_contig,
        compressed_key_cache,
        compressed_scale_cache,
        num_live_tokens,
        num_work,
        num_requests,
        compressor_state_cache.shape[0],
        compressed_key_cache.shape[0] * compressed_key_cache.shape[1],
        pos_stride_axis,
        cos_sin.shape[0],
        cos_sin.stride(0),
        raw_keys_view.stride(0),
        compressor_state_cache.stride(0),
        compressor_state_cache.stride(1),
        rope_cache_arg.stride(0),
        rope_cache_arg.stride(1),
        compressor_state_table.stride(0),
        compressed_key_cache.stride(0),
        compressed_key_cache.stride(1),
        compressed_scale_cache.stride(0),
        compressed_scale_cache.stride(1),
        INDEX_K_EPS=index_k_eps,
        COMPRESSOR_STATE_SIZE=compressor_state_cache.shape[1],
        LOAD_ROPE_POSITIONS=load_rope_positions,
        SINGLE_POS_AXIS=pos_stride_axis == 0,
        COMPRESSED_PAGE_SIZE=compressed_key_cache.shape[1],
        SCALE_MIN=INT8_C8_SCALE_MIN,
        BG_K=bg_k,
        num_warps=1,
    )


__all__ = ["launch_qsa_idx_k_compress"]
