# SPDX-License-Identifier: Apache-2.0
"""Main K/V RMSNorm+MRoPE and 32B-aligned INT8 C8 KV cache page writer for Qwen4Exp QSA."""

from __future__ import annotations

import torch
from vllm.triton_utils import tl, triton

from vllm_ascend.models.qwen4_exp.c8_formats import INT8_C8_SCALE_MIN
from vllm_ascend.ops.triton.qwen4_exp.c8_utils import round_c8_symmetric
from vllm_ascend.ops.triton.qwen4_exp.qsa_c8_main_q_gate import (
    QSA_MAIN_HEAD_DIM,
    QSA_QUANT_MAX,
    QSA_ROPE_DIM,
    QSA_VALUE_MIN,
    _load_mrope_cos_sin_bm,
    _rmsnorm_neox_mrope,
)

# BM=8 tokens x 256 dims keeps single-buffered UB <= 48 KB (< 64 KB 2x double-buffering threshold)
# while coalescing FP32 key_scales into 8 x 4B = 32B cacheline-aligned MTE3 bursts.
_MAIN_KV_TILE_TOKENS = 8


@triton.jit
def _quantize_c8_kv_tile(
    k_norm_f32,
    in_v,
    v_scale_f32,
    QUANT_MAX: tl.constexpr,
    VALUE_MIN: tl.constexpr,
    SCALE_MIN: tl.constexpr,
):
    """Quantize BF16-rounded K (dynamic per-row FP32 scale) and V (static per-channel FP32 scale) to INT8."""
    kv_f = k_norm_f32.to(tl.bfloat16).to(tl.float32)
    k_sc = tl.maximum(tl.div_rn(tl.max(tl.abs(kv_f), axis=1), QUANT_MAX), SCALE_MIN)
    k_q = tl.minimum(tl.maximum(round_c8_symmetric(kv_f, k_sc[:, None]), -QUANT_MAX), QUANT_MAX).to(tl.int8)
    v_q = tl.minimum(
        tl.maximum(tl.extra.cann.libdevice.nearbyint(tl.div_rn(in_v.to(tl.float32), v_scale_f32)), VALUE_MIN),
        QUANT_MAX,
    ).to(tl.int8)
    return k_q, v_q, k_sc


@triton.jit(
    do_not_specialize=(
        "total_rows",
        "num_store_rows",
        "main_cap",
        "pos_stride_axis",
        "rotary_rows",
        "rotary_stride",
        "s_kc_p",
        "s_kc_t",
        "s_kc_h",
        "s_vc_p",
        "s_vc_t",
        "s_vc_h",
        "s_ks_p",
        "s_ks_t",
        "s_ks_h",
    )
)
def _qsa_main_kv_c8_kernel(
    in_qkv_ptr,
    k_weight_ptr,
    cos_sin_ptr,
    positions_ptr,
    out_k_ptr,
    out_v_ptr,
    kc_ptr,
    vc_ptr,
    ks_ptr,
    v_scale_ptr,
    slots_ptr,
    total_rows,
    num_store_rows,
    main_cap,
    pos_stride_axis,
    rotary_rows,
    rotary_stride,
    s_kc_p,
    s_kc_t,
    s_kc_h,
    s_vc_p,
    s_vc_t,
    s_vc_h,
    s_ks_p,
    s_ks_t,
    s_ks_h,
    NUM_Q_HEADS: tl.constexpr,
    NUM_KV_HEADS: tl.constexpr,
    INPUT_ROW_SIZE: tl.constexpr,
    MAIN_EPS: tl.constexpr,
    SINGLE_POS_AXIS: tl.constexpr,
    MAIN_PAGE_SIZE: tl.constexpr,
    KV_CONTIG_HEAD_PAGE: tl.constexpr,
    KS_CONTIG_TOKEN: tl.constexpr,
    WRITE_BF16_QKV: tl.constexpr,
    FUSE_KV_STORE: tl.constexpr,
    SCALE_MIN: tl.constexpr,
    BM_KV: tl.constexpr = _MAIN_KV_TILE_TOKENS,
    HEAD_SIZE: tl.constexpr = QSA_MAIN_HEAD_DIM,
    ROPE_DIM: tl.constexpr = QSA_ROPE_DIM,
    QUANT_MAX: tl.constexpr = QSA_QUANT_MAX,
    VALUE_MIN: tl.constexpr = QSA_VALUE_MIN,
) -> None:
    """BM=8 vectorized main K/V RMSNorm+MRoPE and 32B-aligned INT8 C8 KV cache page writer."""
    HALF_ROPE: tl.constexpr = ROPE_DIM // 2
    Q_SIZE: tl.constexpr = NUM_Q_HEADS * HEAD_SIZE
    KV_SIZE: tl.constexpr = NUM_KV_HEADS * HEAD_SIZE

    pid = tl.program_id(0)
    nprog = tl.num_programs(0)
    zero64 = tl.full((), 0, tl.int64)
    m_offs = tl.arange(0, BM_KV)
    d_offs = tl.arange(0, HEAD_SIZE)

    k_w = tl.load(k_weight_ptr + d_offs)
    k_w = (k_w.to(tl.float32) + 1.0).to(k_w.dtype)
    vs_0 = tl.load(v_scale_ptr + d_offs).to(tl.float32) if FUSE_KV_STORE else tl.zeros((HEAD_SIZE,), dtype=tl.float32)
    vs_1 = tl.load(v_scale_ptr + HEAD_SIZE + d_offs).to(tl.float32) if FUSE_KV_STORE & (NUM_KV_HEADS >= 2) else vs_0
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
            pos_stride_axis,
            rotary_rows,
            rotary_stride,
            HALF_ROPE,
            SINGLE_POS_AXIS,
        )
        if FUSE_KV_STORE:
            store_mask = tok_ids < num_store_rows
            slots_m = tl.load(slots_ptr + tok_ids, mask=store_mask, other=-1).to(tl.int64)
            slot_valid = store_mask & (slots_m >= 0) & (slots_m < main_cap)
            slot0 = tl.load(slots_ptr + tok_base, mask=tok_base < num_store_rows, other=-1).to(tl.int64)
            same_page = (
                (tok_base + BM_KV <= num_store_rows)
                & (slot0 >= 0)
                & (slot0 + BM_KV <= main_cap)
                & ((slot0 // MAIN_PAGE_SIZE) == ((slot0 + BM_KV - 1) // MAIN_PAGE_SIZE))
                & (tl.sum((slots_m != (slot0 + m_offs)).to(tl.int32), axis=0) == 0)
            )
            page0 = slot0 // MAIN_PAGE_SIZE
            ptoks_c = (slot0 % MAIN_PAGE_SIZE) + m_offs
            safe_slots = tl.where(slot_valid, slots_m, 0)
            pages_g = safe_slots // MAIN_PAGE_SIZE
            ptoks_g = safe_slots % MAIN_PAGE_SIZE

        for kv_h in range(NUM_KV_HEADS):
            h_off = kv_h * HEAD_SIZE
            row_base = tok_ids[:, None] * INPUT_ROW_SIZE + (2 * Q_SIZE + h_off) + d_offs[None, :]
            in_k_h = tl.load(in_qkv_ptr + row_base, mask=tok_mask[:, None], other=0.0).to(tl.float32)
            in_v_h = tl.load(in_qkv_ptr + KV_SIZE + row_base, mask=tok_mask[:, None], other=0.0)
            k_norm_h = _rmsnorm_neox_mrope(in_k_h, k_w, c_m, s_m, BM_KV, HEAD_SIZE, HALF_ROPE, MAIN_EPS)

            if WRITE_BF16_QKV:
                kv_off = tok_ids[:, None] * KV_SIZE + h_off + d_offs[None, :]
                tl.store(out_k_ptr + kv_off, k_norm_h, mask=tok_mask[:, None])
                tl.store(out_v_ptr + kv_off, in_v_h, mask=tok_mask[:, None])

            if FUSE_KV_STORE:
                vs_h = (
                    (vs_0 if kv_h == 0 else vs_1)
                    if NUM_KV_HEADS <= 2
                    else tl.load(v_scale_ptr + h_off + d_offs).to(tl.float32)
                )
                k_q_h, v_q_h, k_sc_h = _quantize_c8_kv_tile(
                    k_norm_h, in_v_h, vs_h[None, :], QUANT_MAX, VALUE_MIN, SCALE_MIN
                )
                if same_page:
                    if KV_CONTIG_HEAD_PAGE:
                        ptok0 = slot0 % MAIN_PAGE_SIZE
                        flat_kv_offs = tl.arange(0, BM_KV * HEAD_SIZE)
                        tl.store(
                            kc_ptr + page0 * s_kc_p + kv_h * s_kc_h + ptok0 * HEAD_SIZE + flat_kv_offs,
                            k_q_h.reshape(BM_KV * HEAD_SIZE),
                        )
                        tl.store(
                            vc_ptr + page0 * s_vc_p + kv_h * s_vc_h + ptok0 * HEAD_SIZE + flat_kv_offs,
                            v_q_h.reshape(BM_KV * HEAD_SIZE),
                        )
                    else:
                        tl.store(
                            kc_ptr + page0 * s_kc_p + kv_h * s_kc_h + ptoks_c[:, None] * s_kc_t + d_offs[None, :],
                            k_q_h,
                        )
                        tl.store(
                            vc_ptr + page0 * s_vc_p + kv_h * s_vc_h + ptoks_c[:, None] * s_vc_t + d_offs[None, :],
                            v_q_h,
                        )
                    if KS_CONTIG_TOKEN:
                        tl.store(ks_ptr + page0 * s_ks_p + kv_h * s_ks_h + ptoks_c, k_sc_h)
                    else:
                        tl.store(ks_ptr + page0 * s_ks_p + kv_h * s_ks_h + ptoks_c * s_ks_t, k_sc_h)
                else:
                    kc_r = pages_g * s_kc_p + kv_h * s_kc_h + ptoks_g * s_kc_t
                    vc_r = pages_g * s_vc_p + kv_h * s_vc_h + ptoks_g * s_vc_t
                    ks_r = pages_g * s_ks_p + kv_h * s_ks_h + ptoks_g * s_ks_t
                    tl.store(kc_ptr + kc_r[:, None] + d_offs[None, :], k_q_h, mask=slot_valid[:, None])
                    tl.store(vc_ptr + vc_r[:, None] + d_offs[None, :], v_q_h, mask=slot_valid[:, None])
                    tl.store(ks_ptr + ks_r, k_sc_h, mask=slot_valid)


def launch_qsa_main_kv_c8(
    projection: torch.Tensor,
    k_weight: torch.Tensor,
    cos_sin: torch.Tensor,
    positions: torch.Tensor,
    out_k: torch.Tensor,
    out_v: torch.Tensor,
    kc_view: torch.Tensor,
    vc_view: torch.Tensor,
    ks_view: torch.Tensor,
    v_scale_flat: torch.Tensor,
    slots_flat: torch.Tensor,
    total_rows: int,
    num_store_rows: int,
    main_cap: int,
    pos_stride_axis: int,
    kc_strides: tuple[int, int, int],
    vc_strides: tuple[int, int, int],
    ks_strides: tuple[int, int, int],
    num_q_heads: int,
    num_kv_heads: int,
    main_eps: float,
    main_page_size: int,
    ks_contig_token: bool,
    write_bf16_qkv: bool,
    fuse_main_c8_kv: bool,
    core_num: int,
) -> None:
    """Launch ``_qsa_main_kv_c8_kernel`` for prefill main K/V and inline INT8 C8 KV cache page writes."""
    grid = (min(core_num, max(triton.cdiv(total_rows, _MAIN_KV_TILE_TOKENS), 1)),)
    _qsa_main_kv_c8_kernel[grid](
        projection,
        k_weight,
        cos_sin,
        positions,
        out_k,
        out_v,
        kc_view,
        vc_view,
        ks_view,
        v_scale_flat,
        slots_flat,
        total_rows,
        num_store_rows,
        main_cap,
        pos_stride_axis,
        cos_sin.shape[0],
        cos_sin.stride(0),
        *kc_strides,
        *vc_strides,
        *ks_strides,
        NUM_Q_HEADS=num_q_heads,
        NUM_KV_HEADS=num_kv_heads,
        INPUT_ROW_SIZE=projection.shape[1],
        MAIN_EPS=main_eps,
        SINGLE_POS_AXIS=pos_stride_axis == 0,
        MAIN_PAGE_SIZE=main_page_size,
        KV_CONTIG_HEAD_PAGE=(kc_strides[1] == QSA_MAIN_HEAD_DIM and vc_strides[1] == QSA_MAIN_HEAD_DIM),
        KS_CONTIG_TOKEN=ks_contig_token,
        WRITE_BF16_QKV=write_bf16_qkv,
        FUSE_KV_STORE=fuse_main_c8_kv,
        SCALE_MIN=INT8_C8_SCALE_MIN,
        BM_KV=_MAIN_KV_TILE_TOKENS,
        num_warps=1,
    )


__all__ = ["launch_qsa_main_kv_c8"]
