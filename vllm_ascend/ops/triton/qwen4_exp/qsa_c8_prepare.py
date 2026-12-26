# SPDX-License-Identifier: Apache-2.0
"""Fused Qwen4Exp INT8 C8 QSA pre-indexer, main QKV/Gate, and C8 KV cache preparation."""

from __future__ import annotations

import math

import torch
from vllm.triton_utils import HAS_TRITON, tl, triton

from vllm_ascend.models.qwen4_exp.c8_formats import (
    INT8_C8_QUANT_MAX,
    INT8_C8_SCALE_BYTES,
    INT8_C8_SCALE_MIN,
    qsa_int8_c8_indexer_cache_views,
)
from vllm_ascend.ops.triton.qwen4_exp.c8_utils import round_c8_symmetric
from vllm_ascend.ops.triton.qwen4_exp.prepare_qli_query import (
    QLI_V2_MAX_QUERY_HEADS,
    qli_padded_query_heads,
)
from vllm_ascend.ops.triton.qwen4_exp.qsa_layout import (
    GBSA_COMPRESS_RATIO,
    GBSA_PAGE_SIZE,
    INDEXER_HEAD_DIM,
    MXFP8_HEAD_DIM,
    resolve_qsa_kv_layout,
)
from vllm_ascend.ops.triton.triton_utils import (
    extract_slice,
    get_vectorcore_num,
    init_device_properties_triton,
    insert_slice,
)

_COMPRESS_RATIO = GBSA_COMPRESS_RATIO
_MAIN_HEAD_DIM = MXFP8_HEAD_DIM
_INDEX_HEAD_DIM = INDEXER_HEAD_DIM
_ROPE_DIM = 64
_QLI_HEAD_WEIGHT = 1.0 / math.sqrt(_INDEX_HEAD_DIM)
_QUANT_MAX = float(INT8_C8_QUANT_MAX)
_VALUE_MIN = -128.0
_SMALL_BATCH_MAX_ROWS = 256


def _get_qsa_vectorcore_num() -> int:
    """Return active NPU vector-core count, initializing Triton device properties on demand."""
    try:
        return get_vectorcore_num()
    except AssertionError:
        init_device_properties_triton()
        return get_vectorcore_num()


def _pick_q_chunk_heads(num_q_heads: int) -> int:
    """Pick the largest head chunk (<= 8 heads = 8 KB Q+Gate) dividing ``num_q_heads``."""
    for chunk in (8, 6, 4, 3, 2, 1):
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
    ROTARY_CACHE_ROWS: tl.constexpr,
    ROTARY_CACHE_STRIDE: tl.constexpr,
    HALF_ROPE_DIM: tl.constexpr,
    SINGLE_AXIS: tl.constexpr,
):
    """Load one token's interleaved [11, 11, 10] MRoPE (cos, sin) row."""
    p0 = tl.minimum(tl.maximum(p0_in, 0), ROTARY_CACHE_ROWS - 1).to(tl.int64)
    offs = tl.arange(0, HALF_ROPE_DIM)
    b0 = cos_sin_ptr + p0 * ROTARY_CACHE_STRIDE
    if SINGLE_AXIS:
        c = tl.load(b0 + offs)
        s = tl.load(b0 + HALF_ROPE_DIM + offs)
    else:
        p1 = tl.minimum(tl.maximum(p1_in, 0), ROTARY_CACHE_ROWS - 1).to(tl.int64)
        p2 = tl.minimum(tl.maximum(p2_in, 0), ROTARY_CACHE_ROWS - 1).to(tl.int64)
        if (p0 == p1) & (p0 == p2):
            c = tl.load(b0 + offs)
            s = tl.load(b0 + HALF_ROPE_DIM + offs)
        else:
            hm = ((offs % 3) == 1) & (offs <= 3 * 11)
            wm = ((offs % 3) == 2) & (offs <= 3 * 10)
            tm = ~(hm | wm)
            b1 = cos_sin_ptr + p1 * ROTARY_CACHE_STRIDE
            b2 = cos_sin_ptr + p2 * ROTARY_CACHE_STRIDE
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
    ROTARY_CACHE_ROWS: tl.constexpr,
    ROTARY_CACHE_STRIDE: tl.constexpr,
    HALF_ROPE_DIM: tl.constexpr,
    SINGLE_POS_AXIS: tl.constexpr,
):
    """Load ``BM`` tokens' interleaved [11, 11, 10] MRoPE (cos, sin) rows."""
    half_offs = tl.arange(0, HALF_ROPE_DIM)
    p0 = tl.minimum(
        tl.maximum(tl.load(positions_ptr + tok_ids, mask=tok_mask, other=0), 0),
        ROTARY_CACHE_ROWS - 1,
    ).to(tl.int64)
    if SINGLE_POS_AXIS:
        c = tl.load(
            cos_sin_ptr + p0[:, None] * ROTARY_CACHE_STRIDE + half_offs[None, :],
            mask=tok_mask[:, None],
            other=0.0,
        )
        s = tl.load(
            cos_sin_ptr + p0[:, None] * ROTARY_CACHE_STRIDE + HALF_ROPE_DIM + half_offs[None, :],
            mask=tok_mask[:, None],
            other=0.0,
        )
    else:
        p1 = tl.minimum(
            tl.maximum(tl.load(positions_ptr + position_stride_axis + tok_ids, mask=tok_mask, other=0), 0),
            ROTARY_CACHE_ROWS - 1,
        ).to(tl.int64)
        p2 = tl.minimum(
            tl.maximum(tl.load(positions_ptr + 2 * position_stride_axis + tok_ids, mask=tok_mask, other=0), 0),
            ROTARY_CACHE_ROWS - 1,
        ).to(tl.int64)
        same_axis = tl.sum((tok_mask & ((p0 != p1) | (p0 != p2))).to(tl.int32), axis=0) == 0
        if same_axis:
            c = tl.load(
                cos_sin_ptr + p0[:, None] * ROTARY_CACHE_STRIDE + half_offs[None, :],
                mask=tok_mask[:, None],
                other=0.0,
            )
            s = tl.load(
                cos_sin_ptr + p0[:, None] * ROTARY_CACHE_STRIDE + HALF_ROPE_DIM + half_offs[None, :],
                mask=tok_mask[:, None],
                other=0.0,
            )
        else:
            hm = ((half_offs % 3) == 1) & (half_offs <= 3 * 11)
            wm = ((half_offs % 3) == 2) & (half_offs <= 3 * 10)
            tm = ~(hm | wm)
            b0 = cos_sin_ptr + p0[:, None] * ROTARY_CACHE_STRIDE
            b1 = cos_sin_ptr + p1[:, None] * ROTARY_CACHE_STRIDE
            b2 = cos_sin_ptr + p2[:, None] * ROTARY_CACHE_STRIDE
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
    INDEX_HEAD_SIZE: tl.constexpr,
    HALF_ROPE_DIM: tl.constexpr,
    COMPRESS_RATIO: tl.constexpr,
    INDEX_K_EPS: tl.constexpr,
    ROTARY_CACHE_ROWS: tl.constexpr,
    ROTARY_CACHE_STRIDE: tl.constexpr,
    COMPRESSOR_STATE_SIZE: tl.constexpr,
    LOAD_ROPE_POSITIONS: tl.constexpr,
    SINGLE_POS_AXIS: tl.constexpr,
    COMPRESSED_STRIDE_BLOCK: tl.constexpr,
    COMPRESSED_STRIDE_TOKEN: tl.constexpr,
    COMPRESSED_SCALE_STRIDE_BLOCK: tl.constexpr,
    COMPRESSED_SCALE_STRIDE_TOKEN: tl.constexpr,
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
                            val = epos >= COMPRESS_RATIO - 1
                            out1 = tl.zeros((1, INDEX_HEAD_SIZE), dtype=tl.float32)
                            if val:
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
                                p0, p1, p2 = first, first, first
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
                                pl1 = (acc1 / COMPRESS_RATIO).to(tl.bfloat16).to(tl.float32).reshape(1, INDEX_HEAD_SIZE)
                                rs1 = tl.rsqrt(tl.sum(pl1 * pl1, axis=1) / INDEX_HEAD_SIZE + INDEX_K_EPS).reshape(1, 1)
                                nm1 = (pl1 * rs1 * idx_k_w[None, :]).to(tl.bfloat16)
                                kc1, ks1 = _mrope_cos_sin_scalar(
                                    p0,
                                    p1,
                                    p2,
                                    cos_sin_ptr,
                                    ROTARY_CACHE_ROWS,
                                    ROTARY_CACHE_STRIDE,
                                    HALF_ROPE_DIM,
                                    False,
                                )
                                nlo1 = extract_slice(nm1, offsets=(0, 0), sizes=(1, HALF_ROPE_DIM), strides=(1, 1)).to(
                                    tl.float32
                                )
                                nhi1 = extract_slice(
                                    nm1, offsets=(0, HALF_ROPE_DIM), sizes=(1, HALF_ROPE_DIM), strides=(1, 1)
                                ).to(tl.float32)
                                kcr = kc1.reshape(1, HALF_ROPE_DIM)
                                ksr = ks1.reshape(1, HALF_ROPE_DIM)
                                lr1 = (
                                    (nlo1 * kcr).to(tl.bfloat16).to(tl.float32)
                                    - (nhi1 * ksr).to(tl.bfloat16).to(tl.float32)
                                ).to(tl.bfloat16)
                                hr1 = (
                                    (nhi1 * kcr).to(tl.bfloat16).to(tl.float32)
                                    + (nlo1 * ksr).to(tl.bfloat16).to(tl.float32)
                                ).to(tl.bfloat16)
                                nm1 = insert_slice(nm1, lr1, offsets=(0, 0), sizes=(1, HALF_ROPE_DIM), strides=(1, 1))
                                out1 = insert_slice(
                                    nm1, hr1, offsets=(0, HALF_ROPE_DIM), sizes=(1, HALF_ROPE_DIM), strides=(1, 1)
                                ).to(tl.float32)
                            sc1 = tl.maximum(tl.div_rn(tl.max(tl.abs(out1), axis=1), QUANT_MAX), SCALE_MIN)
                            qc1 = tl.minimum(
                                tl.maximum(round_c8_symmetric(out1, sc1[:, None]), -QUANT_MAX), QUANT_MAX
                            ).to(tl.int8)
                            cb1, ct1 = cslot // COMPRESSED_PAGE_SIZE, cslot % COMPRESSED_PAGE_SIZE
                            tl.store(
                                compressed_cache_ptr
                                + cb1 * COMPRESSED_STRIDE_BLOCK
                                + ct1 * COMPRESSED_STRIDE_TOKEN
                                + dims_k,
                                qc1.reshape(INDEX_HEAD_SIZE),
                            )
                            sb1 = (
                                compressed_scale_cache_ptr
                                + cb1 * COMPRESSED_SCALE_STRIDE_BLOCK
                                + ct1 * COMPRESSED_SCALE_STRIDE_TOKEN
                            )
                            tl.store(sb1 + tl.arange(0, 1), sc1.to(tl.float16))
                            tl.store(
                                sb1 + COMPRESSED_PAGE_SIZE * COMPRESSED_SCALE_STRIDE_TOKEN + tl.arange(0, 1),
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
        "total_rows",
        "num_live_tokens",
        "num_store_rows",
        "num_k_work",
        "num_requests",
        "num_compressor_state_blocks",
        "compressed_num_slots",
        "main_capacity",
        "position_stride_axis",
        "stride_iq_row",
        "stride_raw_row",
        "stride_compressor_state_table_req",
    )
)
def _qsa_c8_prepare_small_kernel(
    in_qkv_ptr,
    in_q_base_ptr,
    raw_keys_ptr,
    q_weight_ptr,
    k_weight_ptr,
    index_q_weight_ptr,
    index_k_weight_ptr,
    cos_sin_ptr,
    positions_ptr,
    out_q_ptr,
    out_k_ptr,
    out_v_ptr,
    out_gate_ptr,
    main_q_codes_ptr,
    main_q_scales_ptr,
    main_key_cache_ptr,
    main_value_cache_ptr,
    main_key_scales_ptr,
    main_v_scale_ptr,
    main_slots_ptr,
    qli_q_codes_ptr,
    qli_q_scales_ptr,
    qli_weights_ptr,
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
    total_rows,
    num_live_tokens,
    num_store_rows,
    num_k_work,
    num_requests,
    num_compressor_state_blocks,
    compressed_num_slots,
    main_capacity,
    position_stride_axis,
    stride_iq_row,
    stride_raw_row,
    stride_kc_page,
    stride_kc_token,
    stride_kc_head,
    stride_vc_page,
    stride_vc_token,
    stride_vc_head,
    stride_ks_page,
    stride_ks_token,
    stride_ks_head,
    stride_compressor_state_block,
    stride_compressor_state_token,
    stride_rope_block,
    stride_rope_token,
    stride_compressor_state_table_req,
    NUM_Q_HEADS: tl.constexpr,
    NUM_KV_HEADS: tl.constexpr,
    NUM_INDEX_Q_HEADS: tl.constexpr,
    PADDED_INDEX_Q_HEADS: tl.constexpr,
    INPUT_ROW_SIZE: tl.constexpr,
    MAIN_EPS: tl.constexpr,
    INDEX_EPS: tl.constexpr,
    INDEX_K_EPS: tl.constexpr,
    ROTARY_CACHE_ROWS: tl.constexpr,
    ROTARY_CACHE_STRIDE: tl.constexpr,
    COMPRESSOR_STATE_SIZE: tl.constexpr,
    LOAD_ROPE_POSITIONS: tl.constexpr,
    SINGLE_POS_AXIS: tl.constexpr,
    MAIN_PAGE_SIZE: tl.constexpr,
    COMPRESSED_STRIDE_BLOCK: tl.constexpr,
    COMPRESSED_STRIDE_TOKEN: tl.constexpr,
    COMPRESSED_SCALE_STRIDE_BLOCK: tl.constexpr,
    COMPRESSED_SCALE_STRIDE_TOKEN: tl.constexpr,
    COMPRESSED_PAGE_SIZE: tl.constexpr,
    WRITE_BF16_QKV: tl.constexpr,
    FUSE_QLI_QUERY: tl.constexpr,
    FUSE_MAIN_C8_QUERY: tl.constexpr,
    FUSE_MAIN_C8_KV_STORE: tl.constexpr,
    SCALE_MIN: tl.constexpr,
    HEAD_SIZE: tl.constexpr = _MAIN_HEAD_DIM,
    INDEX_HEAD_SIZE: tl.constexpr = _INDEX_HEAD_DIM,
    ROPE_DIM: tl.constexpr = _ROPE_DIM,
    COMPRESS_RATIO: tl.constexpr = _COMPRESS_RATIO,
    QLI_HEAD_WEIGHT: tl.constexpr = _QLI_HEAD_WEIGHT,
    QUANT_MAX: tl.constexpr = _QUANT_MAX,
    VALUE_MIN: tl.constexpr = _VALUE_MIN,
) -> None:
    """Single-launch fused QSA INT8 C8 preparation kernel for decode and small batches (T <= 256)."""
    HALF_ROPE_DIM: tl.constexpr = ROPE_DIM // 2
    Q_SIZE: tl.constexpr = NUM_Q_HEADS * HEAD_SIZE
    KV_SIZE: tl.constexpr = NUM_KV_HEADS * HEAD_SIZE
    INDEX_Q_SIZE: tl.constexpr = NUM_INDEX_Q_HEADS * INDEX_HEAD_SIZE
    PADDED_INDEX_Q_SIZE: tl.constexpr = PADDED_INDEX_Q_HEADS * INDEX_HEAD_SIZE

    pid = tl.program_id(0)
    nprog = tl.num_programs(0)
    zero64 = tl.full((), 0, tl.int64)

    if total_rows > 0:
        q_w = tl.load(q_weight_ptr + tl.arange(0, HEAD_SIZE))
        q_w = (q_w.to(tl.float32) + 1.0).to(q_w.dtype)
        k_w = tl.load(k_weight_ptr + tl.arange(0, HEAD_SIZE))
        k_w = (k_w.to(tl.float32) + 1.0).to(k_w.dtype)
        idx_q_w = (
            tl.load(index_q_weight_ptr + tl.arange(0, INDEX_HEAD_SIZE)).to(tl.float32) + 1.0
            if FUSE_QLI_QUERY
            else tl.zeros((INDEX_HEAD_SIZE,), dtype=tl.float32)
        )
        vs_1d = (
            tl.load(main_v_scale_ptr + tl.arange(0, KV_SIZE)).to(tl.float32)
            if FUSE_MAIN_C8_KV_STORE
            else tl.zeros((KV_SIZE,), dtype=tl.float32)
        )
        kv_h_offs = tl.arange(0, NUM_KV_HEADS)[:, None]
        kv_d_offs = tl.arange(0, HEAD_SIZE)[None, :]
        pheads = tl.arange(0, PADDED_INDEX_Q_HEADS)
        pw_1d = tl.where(pheads < NUM_INDEX_Q_HEADS, QLI_HEAD_WEIGHT, 0.0).to(tl.float16)

        for tok in range(pid, total_rows, nprog):
            tid = tok + zero64
            in_row = in_qkv_ptr + tid * INPUT_ROW_SIZE
            qg_bf16 = tl.load(in_row + tl.arange(0, 2 * Q_SIZE)).reshape(NUM_Q_HEADS, 2 * HEAD_SIZE)
            in_gate = extract_slice(qg_bf16, offsets=(0, HEAD_SIZE), sizes=(NUM_Q_HEADS, HEAD_SIZE), strides=(1, 1))
            tl.store(out_gate_ptr + tid * Q_SIZE + tl.arange(0, Q_SIZE), in_gate.reshape(Q_SIZE))
            in_q = extract_slice(qg_bf16, offsets=(0, 0), sizes=(NUM_Q_HEADS, HEAD_SIZE), strides=(1, 1)).to(tl.float32)

            in_k_off = in_row + 2 * Q_SIZE
            in_k = tl.load(in_k_off + tl.arange(0, KV_SIZE)).to(tl.float32).reshape(NUM_KV_HEADS, HEAD_SIZE)
            in_v = tl.load(in_k_off + KV_SIZE + tl.arange(0, KV_SIZE))

            pb = positions_ptr + tid
            p0 = tl.load(pb)
            p1 = p0 if SINGLE_POS_AXIS else tl.load(pb + position_stride_axis)
            p2 = p0 if SINGLE_POS_AXIS else tl.load(pb + 2 * position_stride_axis)
            c1d, s1d = _mrope_cos_sin_scalar(
                p0, p1, p2, cos_sin_ptr, ROTARY_CACHE_ROWS, ROTARY_CACHE_STRIDE, HALF_ROPE_DIM, SINGLE_POS_AXIS
            )
            ch = c1d.reshape(1, HALF_ROPE_DIM)
            sh = s1d.reshape(1, HALF_ROPE_DIM)

            q_norm = _rmsnorm_neox_mrope(in_q, q_w, ch, sh, NUM_Q_HEADS, HEAD_SIZE, HALF_ROPE_DIM, MAIN_EPS)
            k_norm = _rmsnorm_neox_mrope(in_k, k_w, ch, sh, NUM_KV_HEADS, HEAD_SIZE, HALF_ROPE_DIM, MAIN_EPS)

            if WRITE_BF16_QKV:
                tl.store(out_q_ptr + tid * Q_SIZE + tl.arange(0, Q_SIZE), q_norm.reshape(Q_SIZE))
                tl.store(out_k_ptr + tid * KV_SIZE + tl.arange(0, KV_SIZE), k_norm.reshape(KV_SIZE))
                tl.store(out_v_ptr + tid * KV_SIZE + tl.arange(0, KV_SIZE), in_v)

            if FUSE_MAIN_C8_QUERY:
                if tid < num_live_tokens:
                    qv = q_norm.to(tl.bfloat16).to(tl.float32)
                    qsc = tl.maximum(tl.div_rn(tl.max(tl.abs(qv), axis=1), QUANT_MAX), SCALE_MIN)
                    qi8 = tl.minimum(tl.maximum(round_c8_symmetric(qv, qsc[:, None]), -QUANT_MAX), QUANT_MAX).to(
                        tl.int8
                    )
                    tl.store(main_q_codes_ptr + tid * Q_SIZE + tl.arange(0, Q_SIZE), qi8.reshape(Q_SIZE))
                    tl.store(main_q_scales_ptr + tid * NUM_Q_HEADS + tl.arange(0, NUM_Q_HEADS), qsc)

            if FUSE_MAIN_C8_KV_STORE:
                if tid < num_store_rows:
                    ms = tl.load(main_slots_ptr + tid).to(tl.int64)
                    if (ms >= 0) & (ms < main_capacity):
                        pg, pt = ms // MAIN_PAGE_SIZE, ms % MAIN_PAGE_SIZE
                        kv1 = k_norm.to(tl.bfloat16).to(tl.float32)
                        ksc1 = tl.maximum(tl.div_rn(tl.max(tl.abs(kv1), axis=1), QUANT_MAX), SCALE_MIN)
                        kq1 = tl.minimum(tl.maximum(round_c8_symmetric(kv1, ksc1[:, None]), -QUANT_MAX), QUANT_MAX).to(
                            tl.int8
                        )
                        vq1 = (
                            tl.minimum(
                                tl.maximum(
                                    tl.extra.cann.libdevice.nearbyint(tl.div_rn(in_v.to(tl.float32), vs_1d)),
                                    VALUE_MIN,
                                ),
                                QUANT_MAX,
                            )
                            .to(tl.int8)
                            .reshape(NUM_KV_HEADS, HEAD_SIZE)
                        )
                        tl.store(
                            main_key_cache_ptr
                            + pg * stride_kc_page
                            + pt * stride_kc_token
                            + kv_h_offs * stride_kc_head
                            + kv_d_offs,
                            kq1,
                        )
                        tl.store(
                            main_value_cache_ptr
                            + pg * stride_vc_page
                            + pt * stride_vc_token
                            + kv_h_offs * stride_vc_head
                            + kv_d_offs,
                            vq1,
                        )
                        tl.store(
                            main_key_scales_ptr
                            + pg * stride_ks_page
                            + pt * stride_ks_token
                            + tl.arange(0, NUM_KV_HEADS) * stride_ks_head,
                            ksc1,
                        )

            if FUSE_QLI_QUERY:
                if tid < num_live_tokens:
                    iq1 = (
                        tl.load(in_q_base_ptr + tid * stride_iq_row + tl.arange(0, INDEX_Q_SIZE))
                        .to(tl.float32)
                        .reshape(NUM_INDEX_Q_HEADS, INDEX_HEAD_SIZE)
                    )
                    iq_r1 = tl.rsqrt(tl.sum(iq1 * iq1, axis=1) / INDEX_HEAD_SIZE + INDEX_EPS).reshape(
                        NUM_INDEX_Q_HEADS, 1
                    )
                    iq_n1 = (iq1 * iq_r1 * idx_q_w).to(tl.bfloat16)
                    iqa1 = extract_slice(
                        iq_n1, offsets=(0, 0), sizes=(NUM_INDEX_Q_HEADS, HALF_ROPE_DIM), strides=(1, 1)
                    )
                    iqb1 = extract_slice(
                        iq_n1, offsets=(0, HALF_ROPE_DIM), sizes=(NUM_INDEX_Q_HEADS, HALF_ROPE_DIM), strides=(1, 1)
                    )
                    rlo1 = ((iqa1 * ch).to(tl.bfloat16) - (iqb1 * sh).to(tl.bfloat16)).to(tl.bfloat16)
                    rhi1 = ((iqb1 * ch).to(tl.bfloat16) + (iqa1 * sh).to(tl.bfloat16)).to(tl.bfloat16)
                    iq_n1 = insert_slice(
                        iq_n1, rlo1, offsets=(0, 0), sizes=(NUM_INDEX_Q_HEADS, HALF_ROPE_DIM), strides=(1, 1)
                    )
                    iqv1 = insert_slice(
                        iq_n1,
                        rhi1,
                        offsets=(0, HALF_ROPE_DIM),
                        sizes=(NUM_INDEX_Q_HEADS, HALF_ROPE_DIM),
                        strides=(1, 1),
                    ).to(tl.float32)
                    iqsc1 = tl.maximum(tl.div_rn(tl.max(tl.abs(iqv1), axis=1), QUANT_MAX), SCALE_MIN)
                    iqi8_1 = tl.minimum(tl.maximum(round_c8_symmetric(iqv1, iqsc1[:, None]), -QUANT_MAX), QUANT_MAX).to(
                        tl.int8
                    )
                    qcb = qli_q_codes_ptr + tid * PADDED_INDEX_Q_SIZE
                    qmb = tid * PADDED_INDEX_Q_HEADS
                    if NUM_INDEX_Q_HEADS < PADDED_INDEX_Q_HEADS:
                        pi8 = tl.zeros((PADDED_INDEX_Q_SIZE,), dtype=tl.int8)
                        pi8 = insert_slice(
                            pi8, iqi8_1.reshape(INDEX_Q_SIZE), offsets=(0,), sizes=(INDEX_Q_SIZE,), strides=(1,)
                        )
                        tl.store(qcb + tl.arange(0, PADDED_INDEX_Q_SIZE), pi8)
                        psc = tl.full((PADDED_INDEX_Q_HEADS,), 1.0, dtype=tl.float16)
                        psc = insert_slice(
                            psc, iqsc1.to(tl.float16), offsets=(0,), sizes=(NUM_INDEX_Q_HEADS,), strides=(1,)
                        )
                        tl.store(qli_q_scales_ptr + qmb + pheads, psc)
                    else:
                        tl.store(qcb + tl.arange(0, INDEX_Q_SIZE), iqi8_1.reshape(INDEX_Q_SIZE))
                        tl.store(qli_q_scales_ptr + qmb + pheads, iqsc1.to(tl.float16))
                    tl.store(qli_weights_ptr + qmb + pheads, pw_1d)

    if num_k_work > 0:
        idx_k_w = tl.load(index_k_weight_ptr + tl.arange(0, INDEX_HEAD_SIZE)).to(tl.float32) + 1.0
        raw_num_slots = num_compressor_state_blocks.to(tl.int64) * COMPRESSOR_STATE_SIZE
        for work_id in range(pid, num_k_work, nprog):
            _compress_and_commit_idx_k_work_item(
                work_id + zero64,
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
                INDEX_HEAD_SIZE,
                HALF_ROPE_DIM,
                COMPRESS_RATIO,
                INDEX_K_EPS,
                ROTARY_CACHE_ROWS,
                ROTARY_CACHE_STRIDE,
                COMPRESSOR_STATE_SIZE,
                LOAD_ROPE_POSITIONS,
                SINGLE_POS_AXIS,
                COMPRESSED_STRIDE_BLOCK,
                COMPRESSED_STRIDE_TOKEN,
                COMPRESSED_SCALE_STRIDE_BLOCK,
                COMPRESSED_SCALE_STRIDE_TOKEN,
                COMPRESSED_PAGE_SIZE,
                QUANT_MAX,
                SCALE_MIN,
            )


@triton.jit(do_not_specialize=("total_rows", "position_stride_axis"))
def _qsa_main_q_gate_kernel(
    in_qkv_ptr,
    q_weight_ptr,
    cos_sin_ptr,
    positions_ptr,
    out_q_ptr,
    out_gate_ptr,
    total_rows,
    position_stride_axis,
    NUM_Q_HEADS: tl.constexpr,
    Q_CHUNK_HEADS: tl.constexpr,
    INPUT_ROW_SIZE: tl.constexpr,
    MAIN_EPS: tl.constexpr,
    ROTARY_CACHE_ROWS: tl.constexpr,
    ROTARY_CACHE_STRIDE: tl.constexpr,
    SINGLE_POS_AXIS: tl.constexpr,
    WRITE_BF16_QKV: tl.constexpr,
    HEAD_SIZE: tl.constexpr = _MAIN_HEAD_DIM,
    ROPE_DIM: tl.constexpr = _ROPE_DIM,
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
            p0, p1, p2, cos_sin_ptr, ROTARY_CACHE_ROWS, ROTARY_CACHE_STRIDE, HALF_ROPE_DIM, SINGLE_POS_AXIS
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


@triton.jit(do_not_specialize=("total_rows", "num_store_rows", "main_capacity", "position_stride_axis"))
def _qsa_main_kv_c8_kernel(
    in_qkv_ptr,
    k_weight_ptr,
    cos_sin_ptr,
    positions_ptr,
    out_k_ptr,
    out_v_ptr,
    main_key_cache_ptr,
    main_value_cache_ptr,
    main_key_scales_ptr,
    main_v_scale_ptr,
    main_slots_ptr,
    total_rows,
    num_store_rows,
    main_capacity,
    position_stride_axis,
    stride_kc_page,
    stride_kc_token,
    stride_kc_head,
    stride_vc_page,
    stride_vc_token,
    stride_vc_head,
    stride_ks_page,
    stride_ks_token,
    stride_ks_head,
    NUM_Q_HEADS: tl.constexpr,
    NUM_KV_HEADS: tl.constexpr,
    INPUT_ROW_SIZE: tl.constexpr,
    MAIN_EPS: tl.constexpr,
    ROTARY_CACHE_ROWS: tl.constexpr,
    ROTARY_CACHE_STRIDE: tl.constexpr,
    SINGLE_POS_AXIS: tl.constexpr,
    MAIN_PAGE_SIZE: tl.constexpr,
    KS_CONTIG_TOKEN: tl.constexpr,
    WRITE_BF16_QKV: tl.constexpr,
    FUSE_MAIN_C8_KV_STORE: tl.constexpr,
    SCALE_MIN: tl.constexpr,
    BM_KV: tl.constexpr = 8,
    HEAD_SIZE: tl.constexpr = _MAIN_HEAD_DIM,
    ROPE_DIM: tl.constexpr = _ROPE_DIM,
    QUANT_MAX: tl.constexpr = _QUANT_MAX,
    VALUE_MIN: tl.constexpr = _VALUE_MIN,
) -> None:
    """BM=8 vectorized main K/V RMSNorm+MRoPE and 32B-aligned INT8 C8 KV cache page writer."""
    HALF_ROPE_DIM: tl.constexpr = ROPE_DIM // 2
    Q_SIZE: tl.constexpr = NUM_Q_HEADS * HEAD_SIZE
    KV_SIZE: tl.constexpr = NUM_KV_HEADS * HEAD_SIZE

    pid = tl.program_id(0)
    nprog = tl.num_programs(0)
    zero64 = tl.full((), 0, tl.int64)
    m_offs = tl.arange(0, BM_KV)
    d_offs = tl.arange(0, HEAD_SIZE)

    k_w = tl.load(k_weight_ptr + d_offs)
    k_w = (k_w.to(tl.float32) + 1.0).to(k_w.dtype)
    vs_0 = (
        tl.load(main_v_scale_ptr + d_offs).to(tl.float32)
        if FUSE_MAIN_C8_KV_STORE
        else tl.zeros((HEAD_SIZE,), dtype=tl.float32)
    )
    vs_1 = (
        tl.load(main_v_scale_ptr + HEAD_SIZE + d_offs).to(tl.float32)
        if FUSE_MAIN_C8_KV_STORE & (NUM_KV_HEADS >= 2)
        else vs_0
    )
    num_tiles = tl.cdiv(total_rows, BM_KV)

    for tile in range(pid, num_tiles, nprog):
        tok_base = (tile + zero64) * BM_KV
        tok_ids = tok_base + m_offs
        tok_mask = tok_ids < total_rows
        c_m, s_m = _load_mrope_cos_sin_bm(
            tok_ids,
            tok_mask,
            positions_ptr,
            cos_sin_ptr,
            position_stride_axis,
            ROTARY_CACHE_ROWS,
            ROTARY_CACHE_STRIDE,
            HALF_ROPE_DIM,
            SINGLE_POS_AXIS,
        )
        if FUSE_MAIN_C8_KV_STORE:
            store_mask = tok_ids < num_store_rows
            slots_m = tl.load(main_slots_ptr + tok_ids, mask=store_mask, other=-1).to(tl.int64)
            slot_valid = store_mask & (slots_m >= 0) & (slots_m < main_capacity)
            slot0 = tl.load(main_slots_ptr + tok_base, mask=tok_base < num_store_rows, other=-1).to(tl.int64)
            same_contig_page = (
                (tok_base + BM_KV <= num_store_rows)
                & (slot0 >= 0)
                & (slot0 + BM_KV <= main_capacity)
                & ((slot0 // MAIN_PAGE_SIZE) == ((slot0 + BM_KV - 1) // MAIN_PAGE_SIZE))
                & (tl.sum((slots_m != (slot0 + m_offs)).to(tl.int32), axis=0) == 0)
            )
            page0 = slot0 // MAIN_PAGE_SIZE
            ptoks_contig = (slot0 % MAIN_PAGE_SIZE) + m_offs
            safe_slots = tl.where(slot_valid, slots_m, 0)
            pages_gen = safe_slots // MAIN_PAGE_SIZE
            ptoks_gen = safe_slots % MAIN_PAGE_SIZE

        for kv_h in range(NUM_KV_HEADS):
            h_off = kv_h * HEAD_SIZE
            in_k_h = tl.load(
                in_qkv_ptr + tok_ids[:, None] * INPUT_ROW_SIZE + (2 * Q_SIZE + h_off) + d_offs[None, :],
                mask=tok_mask[:, None],
                other=0.0,
            ).to(tl.float32)
            in_v_h = tl.load(
                in_qkv_ptr + tok_ids[:, None] * INPUT_ROW_SIZE + (2 * Q_SIZE + KV_SIZE + h_off) + d_offs[None, :],
                mask=tok_mask[:, None],
                other=0.0,
            )
            k_norm_h = _rmsnorm_neox_mrope(in_k_h, k_w, c_m, s_m, BM_KV, HEAD_SIZE, HALF_ROPE_DIM, MAIN_EPS)

            if WRITE_BF16_QKV:
                tl.store(
                    out_k_ptr + tok_ids[:, None] * KV_SIZE + h_off + d_offs[None, :],
                    k_norm_h,
                    mask=tok_mask[:, None],
                )
                tl.store(
                    out_v_ptr + tok_ids[:, None] * KV_SIZE + h_off + d_offs[None, :],
                    in_v_h,
                    mask=tok_mask[:, None],
                )

            if FUSE_MAIN_C8_KV_STORE:
                if NUM_KV_HEADS <= 2:
                    vs_h = vs_0 if kv_h == 0 else vs_1
                else:
                    vs_h = tl.load(main_v_scale_ptr + h_off + d_offs).to(tl.float32)
                kv_f = k_norm_h.to(tl.bfloat16).to(tl.float32)
                k_sc_h = tl.maximum(tl.div_rn(tl.max(tl.abs(kv_f), axis=1), QUANT_MAX), SCALE_MIN)
                k_q_h = tl.minimum(tl.maximum(round_c8_symmetric(kv_f, k_sc_h[:, None]), -QUANT_MAX), QUANT_MAX).to(
                    tl.int8
                )
                v_q_h = tl.minimum(
                    tl.maximum(
                        tl.extra.cann.libdevice.nearbyint(tl.div_rn(in_v_h.to(tl.float32), vs_h[None, :])),
                        VALUE_MIN,
                    ),
                    QUANT_MAX,
                ).to(tl.int8)

                if same_contig_page:
                    tl.store(
                        main_key_cache_ptr
                        + page0 * stride_kc_page
                        + kv_h * stride_kc_head
                        + ptoks_contig[:, None] * stride_kc_token
                        + d_offs[None, :],
                        k_q_h,
                    )
                    tl.store(
                        main_value_cache_ptr
                        + page0 * stride_vc_page
                        + kv_h * stride_vc_head
                        + ptoks_contig[:, None] * stride_vc_token
                        + d_offs[None, :],
                        v_q_h,
                    )
                    if KS_CONTIG_TOKEN:
                        tl.store(
                            main_key_scales_ptr + page0 * stride_ks_page + kv_h * stride_ks_head + ptoks_contig,
                            k_sc_h,
                        )
                    else:
                        tl.store(
                            main_key_scales_ptr
                            + page0 * stride_ks_page
                            + kv_h * stride_ks_head
                            + ptoks_contig * stride_ks_token,
                            k_sc_h,
                        )
                else:
                    kc_rows = pages_gen * stride_kc_page + kv_h * stride_kc_head + ptoks_gen * stride_kc_token
                    vc_rows = pages_gen * stride_vc_page + kv_h * stride_vc_head + ptoks_gen * stride_vc_token
                    ks_offs = pages_gen * stride_ks_page + kv_h * stride_ks_head + ptoks_gen * stride_ks_token
                    tl.store(main_key_cache_ptr + kc_rows[:, None] + d_offs[None, :], k_q_h, mask=slot_valid[:, None])
                    tl.store(main_value_cache_ptr + vc_rows[:, None] + d_offs[None, :], v_q_h, mask=slot_valid[:, None])
                    tl.store(main_key_scales_ptr + ks_offs, k_sc_h, mask=slot_valid)


@triton.jit(do_not_specialize=("num_live_tokens", "position_stride_axis", "stride_iq_row"))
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
    NUM_INDEX_Q_HEADS: tl.constexpr,
    PADDED_INDEX_Q_HEADS: tl.constexpr,
    INDEX_EPS: tl.constexpr,
    ROTARY_CACHE_ROWS: tl.constexpr,
    ROTARY_CACHE_STRIDE: tl.constexpr,
    SINGLE_POS_AXIS: tl.constexpr,
    SCALE_MIN: tl.constexpr,
    BM_IQ: tl.constexpr = 4,
    INDEX_HEAD_SIZE: tl.constexpr = _INDEX_HEAD_DIM,
    ROPE_DIM: tl.constexpr = _ROPE_DIM,
    QLI_HEAD_WEIGHT: tl.constexpr = _QLI_HEAD_WEIGHT,
    QUANT_MAX: tl.constexpr = _QUANT_MAX,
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
            ROTARY_CACHE_ROWS,
            ROTARY_CACHE_STRIDE,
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
        iq_f = iq_2d.to(tl.float32).reshape(BM_IQ_ROWS, INDEX_HEAD_SIZE)
        iq_rstd = tl.rsqrt(tl.sum(iq_f * iq_f, axis=1) / INDEX_HEAD_SIZE + INDEX_EPS).reshape(BM_IQ_ROWS, 1)
        iq_n = (iq_f * iq_rstd * idx_q_w).to(tl.bfloat16)
        iq_a = extract_slice(iq_n, offsets=(0, 0), sizes=(BM_IQ_ROWS, HALF_ROPE_DIM), strides=(1, 1))
        iq_b = extract_slice(iq_n, offsets=(0, HALF_ROPE_DIM), sizes=(BM_IQ_ROWS, HALF_ROPE_DIM), strides=(1, 1))
        r_lo = ((iq_a * cos_iq).to(tl.bfloat16) - (iq_b * sin_iq).to(tl.bfloat16)).to(tl.bfloat16)
        r_hi = ((iq_b * cos_iq).to(tl.bfloat16) + (iq_a * sin_iq).to(tl.bfloat16)).to(tl.bfloat16)
        iq_n = insert_slice(iq_n, r_lo, offsets=(0, 0), sizes=(BM_IQ_ROWS, HALF_ROPE_DIM), strides=(1, 1))
        iq_vals = insert_slice(
            iq_n, r_hi, offsets=(0, HALF_ROPE_DIM), sizes=(BM_IQ_ROWS, HALF_ROPE_DIM), strides=(1, 1)
        ).to(tl.float32)

        iq_sc = tl.maximum(tl.div_rn(tl.max(tl.abs(iq_vals), axis=1), QUANT_MAX), SCALE_MIN)
        iq_i8 = (
            tl.minimum(tl.maximum(round_c8_symmetric(iq_vals, iq_sc[:, None]), -QUANT_MAX), QUANT_MAX)
            .to(tl.int8)
            .reshape(BM_IQ, INDEX_Q_SIZE)
        )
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


@triton.jit(
    do_not_specialize=(
        "num_live_tokens",
        "num_k_work",
        "num_requests",
        "num_compressor_state_blocks",
        "compressed_num_slots",
        "position_stride_axis",
        "stride_raw_row",
        "stride_compressor_state_table_req",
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
    stride_raw_row,
    stride_compressor_state_block,
    stride_compressor_state_token,
    stride_rope_block,
    stride_rope_token,
    stride_compressor_state_table_req,
    INDEX_K_EPS: tl.constexpr,
    ROTARY_CACHE_ROWS: tl.constexpr,
    ROTARY_CACHE_STRIDE: tl.constexpr,
    COMPRESSOR_STATE_SIZE: tl.constexpr,
    LOAD_ROPE_POSITIONS: tl.constexpr,
    SINGLE_POS_AXIS: tl.constexpr,
    COMPRESSED_STRIDE_BLOCK: tl.constexpr,
    COMPRESSED_STRIDE_TOKEN: tl.constexpr,
    COMPRESSED_SCALE_STRIDE_BLOCK: tl.constexpr,
    COMPRESSED_SCALE_STRIDE_TOKEN: tl.constexpr,
    COMPRESSED_PAGE_SIZE: tl.constexpr,
    SCALE_MIN: tl.constexpr,
    BG_K: tl.constexpr = 8,
    INDEX_HEAD_SIZE: tl.constexpr = _INDEX_HEAD_DIM,
    ROPE_DIM: tl.constexpr = _ROPE_DIM,
    COMPRESS_RATIO: tl.constexpr = _COMPRESS_RATIO,
    QUANT_MAX: tl.constexpr = _QUANT_MAX,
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
                                        tl.maximum(tl.load(positions_ptr + fraw0), 0), ROTARY_CACHE_ROWS - 1
                                    ).to(tl.int64)
                                    kp0 = tl.minimum(
                                        tl.maximum(tl.load(positions_ptr + fraws), 0), ROTARY_CACHE_ROWS - 1
                                    ).to(tl.int64)
                                    contig_kp = (kp0_0 + BG_K * COMPRESS_RATIO <= ROTARY_CACHE_ROWS) & (
                                        tl.sum((kp0 != (kp0_0 + bg_offs * COMPRESS_RATIO)).to(tl.int32), axis=0) == 0
                                    )
                                    if SINGLE_POS_AXIS:
                                        kunif = contig_kp
                                    else:
                                        kp1 = tl.minimum(
                                            tl.maximum(tl.load(positions_ptr + position_stride_axis + fraws), 0),
                                            ROTARY_CACHE_ROWS - 1,
                                        ).to(tl.int64)
                                        kp2 = tl.minimum(
                                            tl.maximum(tl.load(positions_ptr + 2 * position_stride_axis + fraws), 0),
                                            ROTARY_CACHE_ROWS - 1,
                                        ).to(tl.int64)
                                        kunif = contig_kp & (
                                            tl.sum(((kp0 != kp1) | (kp0 != kp2)).to(tl.int32), axis=0) == 0
                                        )
                                else:
                                    flp0 = tl.load(logical_positions_ptr + erow0).to(tl.int64) - COMPRESS_RATIO + 1
                                    kp0_0 = tl.minimum(tl.maximum(flp0, 0), ROTARY_CACHE_ROWS - 1).to(tl.int64)
                                    flp = tl.load(logical_positions_ptr + erows).to(tl.int64) - COMPRESS_RATIO + 1
                                    kp0 = tl.minimum(tl.maximum(flp, 0), ROTARY_CACHE_ROWS - 1).to(tl.int64)
                                    kunif = (kp0_0 + BG_K * COMPRESS_RATIO <= ROTARY_CACHE_ROWS) & (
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
                                    pl2 = (acc2 / COMPRESS_RATIO).to(tl.bfloat16).to(tl.float32)
                                    rs2 = tl.rsqrt(tl.sum(pl2 * pl2, axis=1) / INDEX_HEAD_SIZE + INDEX_K_EPS).reshape(
                                        BG_K, 1
                                    )
                                    nm2 = (pl2 * rs2 * idx_k_w[None, :]).to(tl.bfloat16)
                                    kcs = tl.load(
                                        cos_sin_ptr
                                        + (kp0_0 + bg_offs * COMPRESS_RATIO)[:, None] * ROTARY_CACHE_STRIDE
                                        + rope_offs[None, :]
                                    ).to(tl.float32)
                                    kcos = extract_slice(
                                        kcs, offsets=(0, 0), sizes=(BG_K, HALF_ROPE_DIM), strides=(1, 1)
                                    )
                                    ksin = extract_slice(
                                        kcs, offsets=(0, HALF_ROPE_DIM), sizes=(BG_K, HALF_ROPE_DIM), strides=(1, 1)
                                    )
                                    nlo = extract_slice(
                                        nm2, offsets=(0, 0), sizes=(BG_K, HALF_ROPE_DIM), strides=(1, 1)
                                    ).to(tl.float32)
                                    nhi = extract_slice(
                                        nm2, offsets=(0, HALF_ROPE_DIM), sizes=(BG_K, HALF_ROPE_DIM), strides=(1, 1)
                                    ).to(tl.float32)
                                    lr = (
                                        (nlo * kcos).to(tl.bfloat16).to(tl.float32)
                                        - (nhi * ksin).to(tl.bfloat16).to(tl.float32)
                                    ).to(tl.bfloat16)
                                    hr = (
                                        (nhi * kcos).to(tl.bfloat16).to(tl.float32)
                                        + (nlo * ksin).to(tl.bfloat16).to(tl.float32)
                                    ).to(tl.bfloat16)
                                    nm2 = insert_slice(
                                        nm2, lr, offsets=(0, 0), sizes=(BG_K, HALF_ROPE_DIM), strides=(1, 1)
                                    )
                                    out2 = insert_slice(
                                        nm2, hr, offsets=(0, HALF_ROPE_DIM), sizes=(BG_K, HALF_ROPE_DIM), strides=(1, 1)
                                    ).to(tl.float32)
                                    ksc = tl.maximum(tl.div_rn(tl.max(tl.abs(out2), axis=1), QUANT_MAX), SCALE_MIN)
                                    kcd = tl.minimum(
                                        tl.maximum(round_c8_symmetric(out2, ksc[:, None]), -QUANT_MAX), QUANT_MAX
                                    ).to(tl.int8)
                                    cblk = slot0 // COMPRESSED_PAGE_SIZE
                                    ctoks = (slot0 % COMPRESSED_PAGE_SIZE) + bg_offs
                                    tl.store(
                                        compressed_cache_ptr
                                        + cblk * COMPRESSED_STRIDE_BLOCK
                                        + ctoks[:, None] * COMPRESSED_STRIDE_TOKEN
                                        + dims_k[None, :],
                                        kcd,
                                    )
                                    sb = (
                                        compressed_scale_cache_ptr
                                        + cblk * COMPRESSED_SCALE_STRIDE_BLOCK
                                        + ctoks * COMPRESSED_SCALE_STRIDE_TOKEN
                                    )
                                    tl.store(sb, ksc.to(tl.float16))
                                    tl.store(
                                        sb + COMPRESSED_PAGE_SIZE * COMPRESSED_SCALE_STRIDE_TOKEN,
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
                    INDEX_HEAD_SIZE,
                    HALF_ROPE_DIM,
                    COMPRESS_RATIO,
                    INDEX_K_EPS,
                    ROTARY_CACHE_ROWS,
                    ROTARY_CACHE_STRIDE,
                    COMPRESSOR_STATE_SIZE,
                    LOAD_ROPE_POSITIONS,
                    SINGLE_POS_AXIS,
                    COMPRESSED_STRIDE_BLOCK,
                    COMPRESSED_STRIDE_TOKEN,
                    COMPRESSED_SCALE_STRIDE_BLOCK,
                    COMPRESSED_SCALE_STRIDE_TOKEN,
                    COMPRESSED_PAGE_SIZE,
                    QUANT_MAX,
                    SCALE_MIN,
                )


def _is_qsa_c8_prepare_eligible(
    projection: torch.Tensor,
    index_projection: torch.Tensor | None,
    positions: torch.Tensor,
    cos_sin: torch.Tensor,
    q_weight: torch.Tensor,
    k_weight: torch.Tensor,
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
    *,
    num_live_tokens: int,
    num_q_heads: int,
    num_kv_heads: int,
    head_size: int,
    index_num_q_heads: int,
    index_head_size: int,
    rope_dim: int,
    compress_ratio: int,
    expected_w: int,
) -> bool:
    """Validate all input shapes, dtypes, devices, and strides before launching Triton kernels."""
    dev = projection.device
    total_rows = projection.shape[0]
    index_q_size = index_num_q_heads * index_head_size
    num_requests = query_start_loc.numel() - 1
    if (
        not HAS_TRITON
        or dev.type != "npu"
        or not (0 < num_live_tokens <= total_rows)
        or head_size != _MAIN_HEAD_DIM
        or index_head_size != _INDEX_HEAD_DIM
        or rope_dim != _ROPE_DIM
        or compress_ratio != _COMPRESS_RATIO
        or num_q_heads <= 0
        or num_kv_heads <= 0
        or not (0 < index_num_q_heads <= QLI_V2_MAX_QUERY_HEADS)
        or num_requests < 1
    ):
        return False
    if (
        projection.dtype != torch.bfloat16
        or projection.ndim != 2
        or not projection.is_contiguous()
        or projection.shape[1] != expected_w
    ):
        return False
    if index_projection is not None and (
        index_projection.shape != (total_rows, index_q_size + index_head_size)
        or index_projection.dtype != torch.bfloat16
        or index_projection.device != dev
        or not index_projection.is_contiguous()
    ):
        return False
    if (
        positions.device != dev
        or positions.dtype not in (torch.int32, torch.int64)
        or positions.ndim not in (1, 2)
        or (positions.ndim == 2 and positions.shape[0] not in (1, 3))
        or positions.shape[-1] < total_rows
        or positions.stride(-1) != 1
        or cos_sin.device != dev
        or cos_sin.dtype != torch.bfloat16
        or cos_sin.ndim != 2
        or not cos_sin.shape[0]
        or cos_sin.shape[1] != rope_dim
        or cos_sin.stride(-1) != 1
    ):
        return False
    if any(
        w.shape != (d,) or w.dtype != torch.bfloat16 or w.device != dev or not w.is_contiguous()
        for w, d in (
            (q_weight, head_size),
            (k_weight, head_size),
            (index_q_weight, index_head_size),
            (index_k_weight, index_head_size),
        )
    ):
        return False
    if (
        k_work_metadata is None
        or k_work_metadata.ndim != 2
        or k_work_metadata.shape[1] != 2
        or not k_work_metadata.shape[0]
        or k_work_metadata.device != dev
        or k_work_metadata.dtype not in (torch.int32, torch.int64)
        or compressed_cache.dtype != torch.int8
        or compressed_cache.ndim != 4
        or compressed_cache.shape[2:] != (1, index_head_size + INT8_C8_SCALE_BYTES)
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
    ):
        return False
    if rope_position_cache is not None and (
        rope_position_cache.shape != (*compressor_state_cache.shape[:3], 3)
        or rope_position_cache.dtype != torch.int64
        or rope_position_cache.device != dev
        or rope_position_cache.stride(-1) != 1
    ):
        return False
    if (
        compressor_state_table.ndim != 2
        or compressor_state_table.shape[0] < num_requests
        or not compressor_state_table.shape[1]
        or compressor_state_table.device != dev
        or compressor_state_table.dtype not in (torch.int32, torch.int64)
    ):
        return False
    return not any(
        v.ndim != 1
        or v.shape[0] < n
        or v.stride(0) != 1
        or v.device != dev
        or v.dtype not in (torch.int32, torch.int64)
        for v, n in (
            (query_start_loc, num_requests + 1),
            (logical_positions, num_live_tokens),
            (compressed_slots, num_live_tokens),
            (raw_slots, num_live_tokens),
        )
    )


def try_qsa_c8_prepare(
    projection: torch.Tensor,
    *,
    index_projection: torch.Tensor | None,
    positions: torch.Tensor,
    cos_sin: torch.Tensor,
    q_weight: torch.Tensor,
    k_weight: torch.Tensor,
    index_q_weight: torch.Tensor,
    index_k_weight: torch.Tensor,
    gate_output: torch.Tensor,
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
    num_q_heads: int,
    num_kv_heads: int,
    head_size: int,
    index_num_q_heads: int,
    index_head_size: int,
    main_eps: float,
    index_q_eps: float,
    index_k_eps: float,
    rope_dim: int,
    compress_ratio: int = 4,
    write_bf16_qkv: bool = True,
    fuse_qli_query: bool = True,
    fuse_main_c8_query: bool = False,
    main_key_cache: torch.Tensor | None = None,
    main_value_cache: torch.Tensor | None = None,
    main_key_scale_cache: torch.Tensor | None = None,
    main_v_scale: torch.Tensor | None = None,
    main_slot_mapping: torch.Tensor | None = None,
) -> (
    tuple[
        torch.Tensor | None,
        torch.Tensor | None,
        tuple[torch.Tensor, torch.Tensor] | None,
        tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None,
    ]
    | None
):
    """Validate and launch fused INT8 C8 pre-indexer + main QKV/Gate/cache preparation, or return None."""
    dev = projection.device
    total_rows = projection.shape[0]
    q_size, kv_size = num_q_heads * head_size, num_kv_heads * head_size
    index_q_size = index_num_q_heads * index_head_size
    main_width = 2 * q_size + 2 * kv_size
    expected_w = main_width if index_projection is not None else main_width + index_q_size + index_head_size
    num_requests = query_start_loc.numel() - 1
    if not _is_qsa_c8_prepare_eligible(
        projection,
        index_projection,
        positions,
        cos_sin,
        q_weight,
        k_weight,
        index_q_weight,
        index_k_weight,
        compressor_state_cache,
        rope_position_cache,
        compressor_state_table,
        raw_slots,
        query_start_loc,
        logical_positions,
        compressed_slots,
        k_work_metadata,
        compressed_cache,
        num_live_tokens=num_live_tokens,
        num_q_heads=num_q_heads,
        num_kv_heads=num_kv_heads,
        head_size=head_size,
        index_num_q_heads=index_num_q_heads,
        index_head_size=index_head_size,
        rope_dim=rope_dim,
        compress_ratio=compress_ratio,
        expected_w=expected_w,
    ):
        return None
    assert k_work_metadata is not None

    flat_gate = gate_output.view(total_rows, q_size)
    if not flat_gate.is_contiguous():
        return None

    fuse_main_c8_kv = main_key_cache is not None
    ks_contig_token = False
    if main_key_cache is not None:
        if any(x is None for x in (main_value_cache, main_key_scale_cache, main_v_scale, main_slot_mapping)):
            return None
        assert (
            main_value_cache is not None
            and main_key_scale_cache is not None
            and main_v_scale is not None
            and main_slot_mapping is not None
        )
        kc_view, vc_view = main_key_cache, main_value_cache
        kv_heads, kv_layout = resolve_qsa_kv_layout(kc_view)
        if kv_layout == "PA_BNBD":
            kc_view, vc_view = kc_view.transpose(1, 2), vc_view.transpose(1, 2)
        slots_flat = main_slot_mapping.reshape(-1)
        if (
            kv_heads != num_kv_heads
            or kc_view.shape[-1] != head_size
            or kc_view.dtype != torch.int8
            or vc_view.dtype != torch.int8
            or vc_view.shape != kc_view.shape
            or kc_view.stride(-1) != 1
            or vc_view.stride(-1) != 1
            or slots_flat.stride(0) != 1
        ):
            return None
        ks_raw = (
            main_key_scale_cache.squeeze(-1)
            if main_key_scale_cache.ndim == 4 and main_key_scale_cache.shape[-1] == 1
            else main_key_scale_cache
        )
        ks_view = ks_raw.transpose(1, 2)
        ks_contig_token = ks_view.stride(1) == 1
        v_scale_flat = main_v_scale.contiguous().reshape(-1)
        num_store_rows = min(num_live_tokens, slots_flat.shape[0])
        main_page_size = kc_view.shape[1]
        main_capacity = kc_view.shape[0] * main_page_size
        kc_strides, vc_strides, ks_strides = kc_view.stride()[:3], vc_view.stride()[:3], ks_view.stride()
    else:
        kc_view = vc_view = ks_view = v_scale_flat = slots_flat = flat_gate
        num_store_rows, main_page_size, main_capacity = 0, GBSA_PAGE_SIZE, 0
        kc_strides = vc_strides = ks_strides = (0, 0, 0)

    if write_bf16_qkv:
        q_output = torch.empty((total_rows, q_size), dtype=projection.dtype, device=dev)
        kv_output = torch.empty((2, total_rows, kv_size), dtype=projection.dtype, device=dev).transpose(0, 1)
        k_output, v_output = kv_output[:, 0], kv_output[:, 1]
    else:
        q_output = kv_output = None
        k_output = v_output = flat_gate

    if fuse_main_c8_query:
        main_q_codes = torch.empty((num_live_tokens, num_q_heads, head_size), dtype=torch.int8, device=dev)
        main_q_scales = torch.empty((num_live_tokens, num_q_heads), dtype=torch.float32, device=dev)
        c8_query_out: tuple[torch.Tensor, torch.Tensor] | None = (main_q_codes, main_q_scales)
    else:
        main_q_codes = main_q_scales = flat_gate
        c8_query_out = None

    padded_index_heads = qli_padded_query_heads(index_num_q_heads)
    if fuse_qli_query:
        qli_codes = torch.empty((num_live_tokens, padded_index_heads, index_head_size), dtype=torch.int8, device=dev)
        qli_scales = torch.empty((num_live_tokens, padded_index_heads), dtype=torch.float16, device=dev)
        qli_weights = torch.empty_like(qli_scales)
        qli_out: tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None = (qli_codes, qli_scales, qli_weights)
    else:
        qli_codes = qli_scales = qli_weights = flat_gate
        qli_out = None

    iq_view = (
        index_projection[:, :index_q_size]
        if index_projection is not None
        else projection[:, main_width : main_width + index_q_size]
    )
    raw_keys_view = (
        index_projection[:, index_q_size : index_q_size + index_head_size]
        if index_projection is not None
        else projection[:, main_width + index_q_size : main_width + index_q_size + index_head_size]
    )
    k_work_contig = k_work_metadata.contiguous()
    compressed_key_cache, compressed_scale_cache = qsa_int8_c8_indexer_cache_views(compressed_cache)
    rope_cache_arg = rope_position_cache if rope_position_cache is not None else compressor_state_cache
    pos_stride_axis = 0 if (positions.ndim == 1 or positions.shape[0] == 1) else positions.stride(0)
    core_num = _get_qsa_vectorcore_num()

    # Decode and small batches use the single-launch path to avoid multi-kernel launch overhead.
    if total_rows <= _SMALL_BATCH_MAX_ROWS or fuse_main_c8_query:
        grid_small = (min(core_num, max(total_rows, k_work_contig.shape[0], 1)),)
        _qsa_c8_prepare_small_kernel[grid_small](
            projection,
            iq_view,
            raw_keys_view,
            q_weight,
            k_weight,
            index_q_weight,
            index_k_weight,
            cos_sin,
            positions,
            q_output if q_output is not None else flat_gate,
            k_output,
            v_output,
            flat_gate,
            main_q_codes,
            main_q_scales,
            kc_view,
            vc_view,
            ks_view,
            v_scale_flat,
            slots_flat,
            qli_codes,
            qli_scales,
            qli_weights,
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
            total_rows,
            num_live_tokens,
            num_store_rows,
            k_work_contig.shape[0],
            num_requests,
            compressor_state_cache.shape[0],
            compressed_key_cache.shape[0] * compressed_key_cache.shape[1],
            main_capacity,
            pos_stride_axis,
            iq_view.stride(0),
            raw_keys_view.stride(0),
            *kc_strides,
            *vc_strides,
            *ks_strides,
            compressor_state_cache.stride(0),
            compressor_state_cache.stride(1),
            rope_cache_arg.stride(0),
            rope_cache_arg.stride(1),
            compressor_state_table.stride(0),
            NUM_Q_HEADS=num_q_heads,
            NUM_KV_HEADS=num_kv_heads,
            NUM_INDEX_Q_HEADS=index_num_q_heads,
            PADDED_INDEX_Q_HEADS=padded_index_heads,
            INPUT_ROW_SIZE=projection.shape[1],
            MAIN_EPS=main_eps,
            INDEX_EPS=index_q_eps,
            INDEX_K_EPS=index_k_eps,
            ROTARY_CACHE_ROWS=cos_sin.shape[0],
            ROTARY_CACHE_STRIDE=cos_sin.stride(0),
            COMPRESSOR_STATE_SIZE=compressor_state_cache.shape[1],
            LOAD_ROPE_POSITIONS=rope_position_cache is not None,
            SINGLE_POS_AXIS=pos_stride_axis == 0,
            MAIN_PAGE_SIZE=main_page_size,
            COMPRESSED_STRIDE_BLOCK=compressed_key_cache.stride(0),
            COMPRESSED_STRIDE_TOKEN=compressed_key_cache.stride(1),
            COMPRESSED_SCALE_STRIDE_BLOCK=compressed_scale_cache.stride(0),
            COMPRESSED_SCALE_STRIDE_TOKEN=compressed_scale_cache.stride(1),
            COMPRESSED_PAGE_SIZE=compressed_key_cache.shape[1],
            WRITE_BF16_QKV=write_bf16_qkv,
            FUSE_QLI_QUERY=fuse_qli_query,
            FUSE_MAIN_C8_QUERY=fuse_main_c8_query,
            FUSE_MAIN_C8_KV_STORE=fuse_main_c8_kv,
            SCALE_MIN=INT8_C8_SCALE_MIN,
            num_warps=1,
        )
        return q_output, kv_output, c8_query_out, qli_out

    # Large prefill chunks run UB-fitted (< 64 KB) hardware-double-buffered stages on the same stream:
    # 1) 8 KB 1D row bursts for main Q + BF16 Gate (70% MBU);
    # 2) BM=8 32B-cacheline-aligned main K/V + INT8 C8 KV cache page writes;
    # 3) BM=4 unified masked QLIv2 query quantization;
    # 4) BG=8 Indexer K 4:1 group compression + ring-tail state commit.
    _qsa_main_q_gate_kernel[(min(core_num, max(total_rows, 1)),)](
        projection,
        q_weight,
        cos_sin,
        positions,
        q_output if q_output is not None else flat_gate,
        flat_gate,
        total_rows,
        pos_stride_axis,
        NUM_Q_HEADS=num_q_heads,
        Q_CHUNK_HEADS=_pick_q_chunk_heads(num_q_heads),
        INPUT_ROW_SIZE=projection.shape[1],
        MAIN_EPS=main_eps,
        ROTARY_CACHE_ROWS=cos_sin.shape[0],
        ROTARY_CACHE_STRIDE=cos_sin.stride(0),
        SINGLE_POS_AXIS=pos_stride_axis == 0,
        WRITE_BF16_QKV=write_bf16_qkv,
        num_warps=1,
    )

    bm_kv = 8
    _qsa_main_kv_c8_kernel[(min(core_num, max(triton.cdiv(total_rows, bm_kv), 1)),)](
        projection,
        k_weight,
        cos_sin,
        positions,
        k_output,
        v_output,
        kc_view,
        vc_view,
        ks_view,
        v_scale_flat,
        slots_flat,
        total_rows,
        num_store_rows,
        main_capacity,
        pos_stride_axis,
        *kc_strides,
        *vc_strides,
        *ks_strides,
        NUM_Q_HEADS=num_q_heads,
        NUM_KV_HEADS=num_kv_heads,
        INPUT_ROW_SIZE=projection.shape[1],
        MAIN_EPS=main_eps,
        ROTARY_CACHE_ROWS=cos_sin.shape[0],
        ROTARY_CACHE_STRIDE=cos_sin.stride(0),
        SINGLE_POS_AXIS=pos_stride_axis == 0,
        MAIN_PAGE_SIZE=main_page_size,
        KS_CONTIG_TOKEN=ks_contig_token,
        WRITE_BF16_QKV=write_bf16_qkv,
        FUSE_MAIN_C8_KV_STORE=fuse_main_c8_kv,
        SCALE_MIN=INT8_C8_SCALE_MIN,
        BM_KV=bm_kv,
        num_warps=1,
    )

    if fuse_qli_query and num_live_tokens > 0:
        bm_iq = 4
        _qsa_qli_query_kernel[(min(core_num, max(triton.cdiv(num_live_tokens, bm_iq), 1)),)](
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
            NUM_INDEX_Q_HEADS=index_num_q_heads,
            PADDED_INDEX_Q_HEADS=padded_index_heads,
            INDEX_EPS=index_q_eps,
            ROTARY_CACHE_ROWS=cos_sin.shape[0],
            ROTARY_CACHE_STRIDE=cos_sin.stride(0),
            SINGLE_POS_AXIS=pos_stride_axis == 0,
            SCALE_MIN=INT8_C8_SCALE_MIN,
            BM_IQ=bm_iq,
            num_warps=1,
        )

    if k_work_contig.shape[0] > 0:
        bg_k = 8 if k_work_contig.shape[0] >= 32 else 1
        _qsa_idx_k_compress_kernel[(min(core_num, max(triton.cdiv(k_work_contig.shape[0], bg_k), 1)),)](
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
            k_work_contig.shape[0],
            num_requests,
            compressor_state_cache.shape[0],
            compressed_key_cache.shape[0] * compressed_key_cache.shape[1],
            pos_stride_axis,
            raw_keys_view.stride(0),
            compressor_state_cache.stride(0),
            compressor_state_cache.stride(1),
            rope_cache_arg.stride(0),
            rope_cache_arg.stride(1),
            compressor_state_table.stride(0),
            INDEX_K_EPS=index_k_eps,
            ROTARY_CACHE_ROWS=cos_sin.shape[0],
            ROTARY_CACHE_STRIDE=cos_sin.stride(0),
            COMPRESSOR_STATE_SIZE=compressor_state_cache.shape[1],
            LOAD_ROPE_POSITIONS=rope_position_cache is not None,
            SINGLE_POS_AXIS=pos_stride_axis == 0,
            COMPRESSED_STRIDE_BLOCK=compressed_key_cache.stride(0),
            COMPRESSED_STRIDE_TOKEN=compressed_key_cache.stride(1),
            COMPRESSED_SCALE_STRIDE_BLOCK=compressed_scale_cache.stride(0),
            COMPRESSED_SCALE_STRIDE_TOKEN=compressed_scale_cache.stride(1),
            COMPRESSED_PAGE_SIZE=compressed_key_cache.shape[1],
            SCALE_MIN=INT8_C8_SCALE_MIN,
            BG_K=bg_k,
            num_warps=1,
        )

    return q_output, kv_output, c8_query_out, qli_out


__all__ = ["try_qsa_c8_prepare"]
