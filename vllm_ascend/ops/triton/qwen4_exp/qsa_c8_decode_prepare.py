# SPDX-License-Identifier: Apache-2.0
"""Fused single-kernel INT8 C8 Decode QSA main Q/Gate/KV + Indexer QLI query/K compress + ring-tail commit."""

from __future__ import annotations

import torch
from vllm.triton_utils import tl, triton

from vllm_ascend.models.qwen4_exp.c8_formats import (
    INT8_C8_SCALE_MIN,
    qsa_int8_c8_indexer_cache_views,
)
from vllm_ascend.ops.triton.qwen4_exp.c8_utils import (
    QSA_COMPRESS_RATIO,
    QSA_INDEX_HEAD_DIM,
    QSA_MAIN_HEAD_DIM,
    QSA_QUANT_MAX,
    QSA_ROPE_DIM,
    QSA_VALUE_MIN,
    _mrope_cos_sin_scalar,
    get_qsa_c8_vector_cores,
)
from vllm_ascend.ops.triton.qwen4_exp.prepare_qli_query import (
    QSA_QLI_HEAD_WEIGHT,
    _apply_qli_norm_mrope,
    _quantize_qli_rows,
    qli_padded_query_heads,
)
from vllm_ascend.ops.triton.qwen4_exp.qsa_c8_idx_k_compress import (
    _load_idx_k_work_mrope,
    _pool_norm_mrope_quantize_idx_k,
    _store_compressed_idx_k_scale,
)
from vllm_ascend.ops.triton.qwen4_exp.qsa_c8_main_kv import (
    _quantize_c8_kv_tile,
    validate_qsa_c8_kv_cache_and_scales,
)
from vllm_ascend.ops.triton.qwen4_exp.qsa_c8_main_q_gate import (
    _rmsnorm_neox_mrope,
    _round_c8_1d_scale,
    pick_q_chunk_heads,
)
from vllm_ascend.ops.triton.qwen4_exp.qsa_layout import GBSA_PAGE_SIZE
from vllm_ascend.ops.triton.triton_utils import extract_slice

QSA_C8_DECODE_MAX_TOKENS = 256


@triton.jit(
    do_not_specialize=(
        "total_rows",
        "num_live",
        "num_reqs",
        "main_cap",
        "num_state_blks",
        "comp_slots_cap",
        "pos_stride_axis",
        "rotary_rows",
        "rotary_stride",
        "s_in_row",
        "s_idx_row",
        "s_kc_p",
        "s_kc_t",
        "s_kc_h",
        "s_vc_p",
        "s_vc_t",
        "s_vc_h",
        "s_ks_p",
        "s_ks_t",
        "s_ks_h",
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
def _qsa_c8_decode_prepare_kernel(
    in_qkv_ptr,
    idx_qk_ptr,
    q_weight_ptr,
    k_weight_ptr,
    index_q_weight_ptr,
    index_k_weight_ptr,
    cos_sin_ptr,
    positions_ptr,
    out_gate_ptr,
    q_codes_ptr,
    q_scales_ptr,
    kc_ptr,
    vc_ptr,
    ks_ptr,
    v_scale_ptr,
    main_slots_ptr,
    qli_codes_ptr,
    qli_scales_ptr,
    qli_weights_ptr,
    state_ptr,
    rope_ptr,
    state_tbl_ptr,
    raw_slots_ptr,
    qstart_ptr,
    lpos_ptr,
    cslots_ptr,
    tok_req_ptr,
    ccache_ptr,
    cscale_ptr,
    total_rows,
    num_live,
    num_reqs,
    main_cap,
    num_state_blks,
    comp_slots_cap,
    pos_stride_axis,
    rotary_rows,
    rotary_stride,
    s_in_row,
    s_idx_row,
    s_kc_p,
    s_kc_t,
    s_kc_h,
    s_vc_p,
    s_vc_t,
    s_vc_h,
    s_ks_p,
    s_ks_t,
    s_ks_h,
    s_st_blk,
    s_st_tok,
    s_rp_blk,
    s_rp_tok,
    s_tbl_req,
    s_comp_blk,
    s_cscale_blk,
    s_cscale_tok,
    NUM_Q_HEADS: tl.constexpr,
    Q_CHUNK_HEADS: tl.constexpr,
    NUM_KV_HEADS: tl.constexpr,
    NUM_IQ_HEADS: tl.constexpr,
    PADDED_IQ_HEADS: tl.constexpr,
    MAIN_EPS: tl.constexpr,
    INDEX_Q_EPS: tl.constexpr,
    INDEX_K_EPS: tl.constexpr,
    MAIN_PAGE_SIZE: tl.constexpr,
    STATE_SIZE: tl.constexpr,
    COMP_PAGE: tl.constexpr,
    LOAD_ROPE: tl.constexpr,
    SINGLE_AXIS: tl.constexpr,
    FUSE_QLI_QUERY: tl.constexpr,
    SCALE_MIN: tl.constexpr,
    HEAD_SIZE: tl.constexpr = QSA_MAIN_HEAD_DIM,
    INDEX_HEAD_SIZE: tl.constexpr = QSA_INDEX_HEAD_DIM,
    ROPE_DIM: tl.constexpr = QSA_ROPE_DIM,
    RATIO: tl.constexpr = QSA_COMPRESS_RATIO,
    QUANT_MAX: tl.constexpr = QSA_QUANT_MAX,
    VALUE_MIN: tl.constexpr = QSA_VALUE_MIN,
    QLI_HEAD_WEIGHT: tl.constexpr = QSA_QLI_HEAD_WEIGHT,
) -> None:
    """Single-kernel Decode INT8 C8 main Q/Gate/KV + Indexer QLI query/K 4:1 compression + ring-tail commit."""
    HALF_ROPE: tl.constexpr = ROPE_DIM // 2
    Q_SIZE: tl.constexpr = NUM_Q_HEADS * HEAD_SIZE
    KV_SIZE: tl.constexpr = NUM_KV_HEADS * HEAD_SIZE
    Q_CHUNK_SIZE: tl.constexpr = Q_CHUNK_HEADS * HEAD_SIZE
    NUM_Q_CHUNKS: tl.constexpr = NUM_Q_HEADS // Q_CHUNK_HEADS
    IQ_SIZE: tl.constexpr = NUM_IQ_HEADS * INDEX_HEAD_SIZE
    NEED_IQ_PAD: tl.constexpr = NUM_IQ_HEADS < PADDED_IQ_HEADS

    pid = tl.program_id(0)
    nprog = tl.num_programs(0)
    zero64 = tl.full((), 0, tl.int64)
    raw_slots_cap = num_state_blks.to(tl.int64) * STATE_SIZE

    d_main = tl.arange(0, HEAD_SIZE)
    d_idx = tl.arange(0, INDEX_HEAD_SIZE)
    qg_offs = tl.arange(0, 2 * Q_CHUNK_SIZE)
    q_offs = tl.arange(0, Q_CHUNK_SIZE)
    qh_offs = tl.arange(0, Q_CHUNK_HEADS)
    iq_cols = tl.arange(0, IQ_SIZE)
    pheads = tl.arange(0, PADDED_IQ_HEADS)
    iheads = tl.arange(0, NUM_IQ_HEADS)
    w_row = tl.where(pheads < NUM_IQ_HEADS, QLI_HEAD_WEIGHT, 0.0).to(tl.float16)

    q_w_raw = tl.load(q_weight_ptr + d_main)
    q_w = (q_w_raw.to(tl.float32) + 1.0).to(q_w_raw.dtype)
    k_w_raw = tl.load(k_weight_ptr + d_main)
    k_w = (k_w_raw.to(tl.float32) + 1.0).to(k_w_raw.dtype)
    vs_all = tl.load(v_scale_ptr + tl.arange(0, KV_SIZE)).to(tl.float32).reshape(NUM_KV_HEADS, HEAD_SIZE)
    if FUSE_QLI_QUERY:
        iq_w = tl.load(index_q_weight_ptr + d_idx).to(tl.float32) + 1.0
    ik_w = tl.load(index_k_weight_ptr + d_idx).to(tl.float32) + 1.0

    for tok in range(pid, total_rows, nprog):
        tid = tok + zero64
        in_row = in_qkv_ptr + tid * s_in_row
        gate_row = out_gate_ptr + tid * Q_SIZE
        if tok >= num_live:
            for qc in range(NUM_Q_CHUNKS):
                qg = tl.load(in_row + qc * (2 * Q_CHUNK_SIZE) + qg_offs).reshape(Q_CHUNK_HEADS, 2 * HEAD_SIZE)
                in_gate = extract_slice(qg, offsets=(0, HEAD_SIZE), sizes=(Q_CHUNK_HEADS, HEAD_SIZE), strides=(1, 1))
                tl.store(gate_row + qc * Q_CHUNK_SIZE + q_offs, in_gate.reshape(Q_CHUNK_SIZE))
        else:
            # 1. Resolve MRoPE cos/sin once for main Q, main K, and Indexer Q.
            pbase = positions_ptr + tid
            p0 = tl.load(pbase)
            p1, p2 = p0, p0
            if not SINGLE_AXIS:
                p1 = tl.load(pbase + pos_stride_axis)
                p2 = tl.load(pbase + 2 * pos_stride_axis)
            c1d, s1d = _mrope_cos_sin_scalar(
                p0, p1, p2, cos_sin_ptr, rotary_rows, rotary_stride, HALF_ROPE, SINGLE_AXIS
            )
            ch, sh = c1d.reshape(1, HALF_ROPE), s1d.reshape(1, HALF_ROPE)

            # 2. Main Q RMSNorm + MRoPE + INT8 C8 quant + BF16 Gate split.
            for qc in range(NUM_Q_CHUNKS):
                qg = tl.load(in_row + qc * (2 * Q_CHUNK_SIZE) + qg_offs).reshape(Q_CHUNK_HEADS, 2 * HEAD_SIZE)
                in_gate = extract_slice(qg, offsets=(0, HEAD_SIZE), sizes=(Q_CHUNK_HEADS, HEAD_SIZE), strides=(1, 1))
                chunk_off = qc * Q_CHUNK_SIZE + q_offs
                tl.store(gate_row + chunk_off, in_gate.reshape(Q_CHUNK_SIZE))
                in_q = extract_slice(qg, offsets=(0, 0), sizes=(Q_CHUNK_HEADS, HEAD_SIZE), strides=(1, 1)).to(
                    tl.float32
                )
                q_norm = _rmsnorm_neox_mrope(in_q, q_w, ch, sh, Q_CHUNK_HEADS, HEAD_SIZE, HALF_ROPE, MAIN_EPS)
                qv = q_norm.to(tl.bfloat16).to(tl.float32)
                qsc = tl.maximum(tl.div_rn(tl.max(tl.abs(qv), axis=1), QUANT_MAX), SCALE_MIN)
                qi8 = tl.minimum(tl.maximum(_round_c8_1d_scale(qv, qsc), -QUANT_MAX), QUANT_MAX).to(tl.int8)
                tl.store(q_codes_ptr + tid * Q_SIZE + chunk_off, qi8.reshape(Q_CHUNK_SIZE))
                tl.store(q_scales_ptr + tid * NUM_Q_HEADS + qc * Q_CHUNK_HEADS + qh_offs, qsc)

            # 3. Main K RMSNorm + MRoPE + INT8 C8 KV page store.
            mslot = tl.load(main_slots_ptr + tid).to(tl.int64)
            if (mslot >= 0) & (mslot < main_cap):
                pg = mslot // MAIN_PAGE_SIZE
                pt = mslot % MAIN_PAGE_SIZE
                for kv_h in range(NUM_KV_HEADS):
                    k_in = tl.load(in_row + 2 * Q_SIZE + kv_h * HEAD_SIZE + d_main).to(tl.float32).reshape(1, HEAD_SIZE)
                    v_in = tl.load(in_row + 2 * Q_SIZE + KV_SIZE + kv_h * HEAD_SIZE + d_main).reshape(1, HEAD_SIZE)
                    k_rot = _rmsnorm_neox_mrope(k_in, k_w, ch, sh, 1, HEAD_SIZE, HALF_ROPE, MAIN_EPS)
                    vs_h = extract_slice(vs_all, (kv_h, 0), (1, HEAD_SIZE), (1, 1))
                    k_q, v_q, k_sc = _quantize_c8_kv_tile(
                        k_rot, v_in, vs_h, QUANT_MAX, VALUE_MIN, SCALE_MIN, ROUND_K_BF16=True
                    )
                    tl.store(kc_ptr + pg * s_kc_p + pt * s_kc_t + kv_h * s_kc_h + d_main, k_q.reshape(HEAD_SIZE))
                    tl.store(vc_ptr + pg * s_vc_p + pt * s_vc_t + kv_h * s_vc_h + d_main, v_q.reshape(HEAD_SIZE))
                    tl.store(ks_ptr + pg * s_ks_p + pt * s_ks_t + kv_h * s_ks_h, k_sc.reshape(()))

            # 4. Indexer QLIv2 query RMSNorm + MRoPE + INT8 quant + head padding.
            idx_row = idx_qk_ptr + tid * s_idx_row
            if FUSE_QLI_QUERY:
                iq_f32 = tl.load(idx_row + iq_cols).to(tl.float32).reshape(NUM_IQ_HEADS, INDEX_HEAD_SIZE)
                iq_vals = _apply_qli_norm_mrope(
                    iq_f32,
                    iq_w,
                    ch,
                    sh,
                    NUM_IQ_HEADS,
                    INDEX_HEAD_SIZE,
                    HALF_ROPE,
                    INDEX_Q_EPS,
                )
                iq_q, iq_sc = _quantize_qli_rows(iq_vals, QUANT_MAX, SCALE_MIN, False)
                tl.store(qli_codes_ptr + tid * (PADDED_IQ_HEADS * INDEX_HEAD_SIZE) + iq_cols, iq_q.reshape(IQ_SIZE))
                tl.store(qli_scales_ptr + tid * PADDED_IQ_HEADS + iheads, iq_sc.to(tl.float16))
                if NEED_IQ_PAD:
                    z_pad = tl.zeros((INDEX_HEAD_SIZE,), dtype=tl.int8)
                    for ph in range(NUM_IQ_HEADS, PADDED_IQ_HEADS):
                        tl.store(
                            qli_codes_ptr + (tid * PADDED_IQ_HEADS + ph) * INDEX_HEAD_SIZE + d_idx,
                            z_pad,
                        )
                        tl.store(qli_scales_ptr + tid * PADDED_IQ_HEADS + ph, tl.full((), 1.0, dtype=tl.float16))
                tl.store(qli_weights_ptr + tid * PADDED_IQ_HEADS + pheads, w_row)

            # 5. Indexer K 4:1 compression + INT8 C8 page store + ring-tail state commit.
            req = tl.load(tok_req_ptr + tid).to(tl.int64)
            req_ok = (req >= 0) & (req < num_reqs)
            qs = tl.load(qstart_ptr + req, mask=req_ok, other=0).to(tl.int64)
            qe = tl.load(qstart_ptr + req + 1, mask=req_ok, other=0).to(tl.int64)
            qlen = qe - qs
            q_ok = req_ok & (qlen > 0) & (qs >= 0) & (qe <= num_live) & (tid >= qs) & (tid < qe)
            cstart = tl.load(lpos_ptr + qs, mask=q_ok, other=-1).to(tl.int64)
            valid = q_ok & (cstart >= 0)
            cslot = tl.load(cslots_ptr + tid, mask=valid, other=-1).to(tl.int64)
            if valid & (cslot >= 0) & (cslot < comp_slots_cap):
                epos = tl.load(lpos_ptr + tid).to(tl.int64)
                qc1 = tl.zeros((1, INDEX_HEAD_SIZE), dtype=tl.int8)
                sc1 = tl.full((1,), SCALE_MIN, dtype=tl.float32)
                if epos >= RATIO - 1:
                    first = epos - RATIO + 1
                    rcs = epos - (tid - qs)
                    sblk = tl.load(state_tbl_ptr + req * s_tbl_req, mask=first < rcs, other=-1).to(tl.int64)
                    sok = (first < rcs) & (sblk >= 0) & (sblk < num_state_blks)
                    acc1 = tl.zeros((INDEX_HEAD_SIZE,), dtype=tl.float32)
                    for tap in range(RATIO):
                        pos = first + tap
                        rrow = qs + pos - rcs
                        if (pos >= rcs) & (rrow >= qs) & (rrow < qe) & (rrow < num_live):
                            acc1 += tl.load(idx_qk_ptr + rrow * s_idx_row + IQ_SIZE + d_idx).to(tl.float32)
                        elif (pos < rcs) & sok:
                            acc1 += tl.load(state_ptr + sblk * s_st_blk + (pos % STATE_SIZE) * s_st_tok + d_idx).to(
                                tl.float32
                            )
                    kc1, ks1 = _load_idx_k_work_mrope(
                        first,
                        rcs,
                        qs,
                        qe,
                        num_live,
                        sok,
                        sblk,
                        positions_ptr,
                        rope_ptr,
                        cos_sin_ptr,
                        pos_stride_axis,
                        s_rp_blk,
                        s_rp_tok,
                        rotary_rows,
                        rotary_stride,
                        HALF_ROPE,
                        STATE_SIZE,
                        LOAD_ROPE,
                        SINGLE_AXIS,
                    )
                    qc1, sc1 = _pool_norm_mrope_quantize_idx_k(
                        acc1,
                        ik_w,
                        kc1.reshape(1, HALF_ROPE),
                        ks1.reshape(1, HALF_ROPE),
                        1,
                        INDEX_HEAD_SIZE,
                        HALF_ROPE,
                        RATIO,
                        INDEX_K_EPS,
                        QUANT_MAX,
                        SCALE_MIN,
                        False,
                    )
                cb1 = cslot // COMP_PAGE
                ct1 = cslot % COMP_PAGE
                tl.store(ccache_ptr + cb1 * s_comp_blk + ct1 * INDEX_HEAD_SIZE + d_idx, qc1.reshape(INDEX_HEAD_SIZE))
                _store_compressed_idx_k_scale(
                    cscale_ptr + cb1 * s_cscale_blk + ct1 * s_cscale_tok, sc1, 1, s_cscale_tok, COMP_PAGE, False
                )

            first_erow = qs + (RATIO - 1) - (cstart % RATIO)
            commit_row = tl.minimum(first_erow, qe - 1)
            if valid & (tid == commit_row):
                tl.debug_barrier()
                n_st = tl.minimum(qlen, STATE_SIZE)
                for s_off in range(n_st):
                    rtok = qe - n_st + s_off
                    rtok_ok = (rtok >= qs) & (rtok < qe) & (rtok < num_live)
                    rslot = tl.load(raw_slots_ptr + rtok, mask=rtok_ok, other=-1).to(tl.int64)
                    if rtok_ok & (rslot >= 0) & (rslot < raw_slots_cap):
                        rb = rslot // STATE_SIZE
                        rt = rslot % STATE_SIZE
                        tl.store(
                            state_ptr + rb * s_st_blk + rt * s_st_tok + d_idx,
                            tl.load(idx_qk_ptr + rtok * s_idx_row + IQ_SIZE + d_idx),
                        )
                        if LOAD_ROPE:
                            psrc = positions_ptr + rtok
                            rdst = rope_ptr + rb * s_rp_blk + rt * s_rp_tok
                            p0_st = tl.load(psrc).to(tl.int64)
                            p1_st = p0_st if SINGLE_AXIS else tl.load(psrc + pos_stride_axis).to(tl.int64)
                            p2_st = p0_st if SINGLE_AXIS else tl.load(psrc + 2 * pos_stride_axis).to(tl.int64)
                            tl.store(rdst, p0_st)
                            tl.store(rdst + 1, p1_st)
                            tl.store(rdst + 2, p2_st)


def _contig(t: torch.Tensor) -> torch.Tensor:
    return t if t.is_contiguous() else t.contiguous()


def qsa_c8_decode_prepare(
    projection: torch.Tensor,
    index_qk: torch.Tensor,
    *,
    positions: torch.Tensor,
    cos_sin: torch.Tensor,
    q_weight: torch.Tensor,
    k_weight: torch.Tensor,
    index_q_weight: torch.Tensor,
    index_k_weight: torch.Tensor,
    gate_output: torch.Tensor,
    main_key_cache: torch.Tensor,
    main_value_cache: torch.Tensor,
    main_key_scale_cache: torch.Tensor,
    main_v_scale: torch.Tensor,
    main_slot_mapping: torch.Tensor,
    compressor_state_cache: torch.Tensor,
    rope_position_cache: torch.Tensor | None,
    compressor_state_table: torch.Tensor,
    raw_slots: torch.Tensor,
    query_start_loc: torch.Tensor,
    logical_positions: torch.Tensor,
    compressed_slots: torch.Tensor,
    token_to_req: torch.Tensor,
    compressed_cache: torch.Tensor,
    num_live_tokens: int,
    num_q_heads: int,
    num_kv_heads: int,
    head_size: int,
    index_num_q_heads: int,
    index_head_size: int,
    main_eps: float,
    index_q_eps: float,
    index_k_eps: float,
    rope_dim: int,
    compress_ratio: int = QSA_COMPRESS_RATIO,
    fuse_qli_query: bool = True,
) -> tuple[tuple[torch.Tensor, torch.Tensor], tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None]:
    """Launch fused single-kernel INT8 C8 Decode main Q/Gate/KV + Indexer QLI query/K compress."""
    if (head_size, index_head_size, rope_dim, compress_ratio) != (
        QSA_MAIN_HEAD_DIM,
        QSA_INDEX_HEAD_DIM,
        QSA_ROPE_DIM,
        QSA_COMPRESS_RATIO,
    ):
        raise ValueError("qsa_c8_decode_prepare requires head_size=256, index_head_size=128, rope_dim=64, ratio=4")
    dev = projection.device
    total_rows = projection.shape[0]
    num_reqs = query_start_loc.numel() - 1

    proj_in = projection if projection.stride(-1) == 1 else projection.contiguous()
    idx_in = index_qk if index_qk.stride(-1) == 1 else index_qk.contiguous()
    pos_in = positions if positions.stride(-1) == 1 else positions.contiguous()
    cs_in = cos_sin if cos_sin.stride(1) == 1 else cos_sin.contiguous()
    kc, vc, ks, vs = validate_qsa_c8_kv_cache_and_scales(
        main_key_cache,
        main_value_cache,
        main_key_scale_cache,
        main_v_scale,
        num_kv_heads=num_kv_heads,
        head_size=head_size,
    )
    comp_k, comp_s = qsa_int8_c8_indexer_cache_views(compressed_cache)
    q_codes = torch.empty((num_live_tokens, num_q_heads, head_size), dtype=torch.int8, device=dev)
    q_scales = torch.empty((num_live_tokens, num_q_heads), dtype=torch.float32, device=dev)

    pad_iq = qli_padded_query_heads(index_num_q_heads)
    qli_c = (
        torch.empty((num_live_tokens, pad_iq, index_head_size), dtype=torch.int8, device=dev)
        if fuse_qli_query
        else q_codes
    )
    qli_s = torch.empty((num_live_tokens, pad_iq), dtype=torch.float16, device=dev) if fuse_qli_query else q_codes
    qli_w = torch.empty_like(qli_s) if fuse_qli_query else q_codes
    qli_out = (qli_c, qli_s, qli_w) if fuse_qli_query else None

    pos_s = 0 if (pos_in.ndim == 1 or pos_in.shape[0] == 1) else pos_in.stride(0)
    rope_arg = rope_position_cache if rope_position_cache is not None else compressor_state_cache
    q_chunk = min(pick_q_chunk_heads(num_q_heads, fuse_main_c8_query=True), 4)
    grid = (min(get_qsa_c8_vector_cores(), max(total_rows, 1)),)
    _qsa_c8_decode_prepare_kernel[grid](
        proj_in,
        idx_in,
        _contig(q_weight),
        _contig(k_weight),
        _contig(index_q_weight),
        _contig(index_k_weight),
        cs_in,
        pos_in,
        gate_output,
        q_codes,
        q_scales,
        kc,
        vc,
        ks,
        vs,
        _contig(main_slot_mapping),
        qli_c,
        qli_s,
        qli_w,
        compressor_state_cache,
        rope_arg,
        compressor_state_table,
        _contig(raw_slots),
        _contig(query_start_loc),
        _contig(logical_positions),
        _contig(compressed_slots),
        _contig(token_to_req),
        comp_k,
        comp_s,
        total_rows,
        num_live_tokens,
        num_reqs,
        kc.shape[0] * kc.shape[1],
        compressor_state_cache.shape[0],
        comp_k.shape[0] * comp_k.shape[1],
        pos_s,
        cs_in.shape[0],
        cs_in.stride(0),
        proj_in.stride(0),
        idx_in.stride(0),
        kc.stride(0),
        kc.stride(1),
        kc.stride(2),
        vc.stride(0),
        vc.stride(1),
        vc.stride(2),
        ks.stride(0),
        ks.stride(1),
        ks.stride(2),
        compressor_state_cache.stride(0),
        compressor_state_cache.stride(1),
        rope_arg.stride(0),
        rope_arg.stride(1),
        compressor_state_table.stride(0),
        comp_k.stride(0),
        comp_s.stride(0),
        comp_s.stride(1),
        NUM_Q_HEADS=num_q_heads,
        Q_CHUNK_HEADS=q_chunk,
        NUM_KV_HEADS=num_kv_heads,
        NUM_IQ_HEADS=index_num_q_heads,
        PADDED_IQ_HEADS=pad_iq,
        MAIN_EPS=main_eps,
        INDEX_Q_EPS=index_q_eps,
        INDEX_K_EPS=index_k_eps,
        MAIN_PAGE_SIZE=GBSA_PAGE_SIZE,
        STATE_SIZE=compressor_state_cache.shape[1],
        COMP_PAGE=comp_k.shape[1],
        LOAD_ROPE=rope_position_cache is not None,
        SINGLE_AXIS=pos_s == 0,
        FUSE_QLI_QUERY=fuse_qli_query,
        SCALE_MIN=INT8_C8_SCALE_MIN,
        num_warps=1,
    )
    return (q_codes, q_scales), qli_out


__all__ = ["QSA_C8_DECODE_MAX_TOKENS", "qsa_c8_decode_prepare"]
