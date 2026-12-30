# SPDX-License-Identifier: Apache-2.0
"""Main K/V RMSNorm+MRoPE, paged INT8 C8 KV cache writer, and main C8 QSA dispatcher."""

from __future__ import annotations

import torch
from vllm.triton_utils import tl, triton

from vllm_ascend.models.qwen4_exp.c8_formats import INT8_C8_SCALE_MIN
from vllm_ascend.ops.triton.qwen4_exp.c8_utils import (
    QSA_MAIN_HEAD_DIM,
    QSA_QUANT_MAX,
    QSA_ROPE_DIM,
    QSA_VALUE_MIN,
    _load_mrope_cos_sin_bm,
    _mrope_cos_sin_scalar,
    get_qsa_c8_vector_cores,
    round_c8_symmetric,
)
from vllm_ascend.ops.triton.qwen4_exp.qsa_c8_main_q_gate import _rmsnorm_neox_mrope, launch_qsa_main_q_gate
from vllm_ascend.ops.triton.qwen4_exp.qsa_layout import GBSA_PAGE_SIZE, resolve_qsa_kv_layout

_MAIN_KV_TILE_TOKENS = 8
_MAIN_KV_SMALL_BATCH_ROWS = 256


def validate_qsa_c8_kv_cache_and_scales(
    key_cache: torch.Tensor,
    value_cache: torch.Tensor,
    key_scales: torch.Tensor,
    v_scale: torch.Tensor | None,
    *,
    num_kv_heads: int | None = None,
    head_size: int | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Validate INT8 C8 paged KV cache and FP32 K/V scale contracts, returning normalized views."""
    if (
        any(x is None for x in (key_cache, value_cache, key_scales, v_scale))
        or key_cache.ndim != 4
        or value_cache.ndim != 4
    ):
        raise ValueError("QSA INT8 C8 KV cache requires 4D K/V caches and non-None FP32 K/V scales")
    assert v_scale is not None
    kv_heads, kv_layout = resolve_qsa_kv_layout(key_cache)
    kc_view, vc_view = (
        (key_cache.transpose(1, 2), value_cache.transpose(1, 2)) if kv_layout == "PA_BNBD" else (key_cache, value_cache)
    )
    ks_raw = key_scales.squeeze(-1) if key_scales.ndim == 4 and key_scales.shape[-1] == 1 else key_scales
    exp_heads = kc_view.shape[2] if num_kv_heads is None else num_kv_heads
    exp_dim = kc_view.shape[3] if head_size is None else head_size
    if (
        min(kc_view.shape) <= 0
        or vc_view.shape != kc_view.shape
        or (kc_view.dtype, vc_view.dtype) != (torch.int8, torch.int8)
        or (kc_view.stride(-1), vc_view.stride(-1)) != (1, 1)
        or (kv_heads, kc_view.shape[2], kc_view.shape[3]) != (exp_heads, exp_heads, exp_dim)
        or any(t.device != kc_view.device for t in (vc_view, ks_raw, v_scale))
        or (ks_raw.dtype, v_scale.dtype) != (torch.float32, torch.float32)
        or ks_raw.shape != (kc_view.shape[0], exp_heads, kc_view.shape[1])
        or v_scale.shape != (exp_heads, exp_dim)
    ):
        raise ValueError(
            f"Invalid QSA INT8 C8 KV cache or scale contract: "
            f"key_cache={tuple(key_cache.shape)} ({key_cache.dtype}), "
            f"value_cache={tuple(value_cache.shape)} ({value_cache.dtype}), "
            f"key_scales={tuple(key_scales.shape)} ({key_scales.dtype}), "
            f"v_scale={tuple(v_scale.shape)} ({v_scale.dtype})"
        )
    return kc_view, vc_view, ks_raw.transpose(1, 2), v_scale.contiguous().reshape(-1)


@triton.jit
def _quantize_c8_kv_tile(
    k_src_f32,
    in_v,
    v_scale_f32,
    QUANT_MAX: tl.constexpr,
    VALUE_MIN: tl.constexpr,
    SCALE_MIN: tl.constexpr,
    ROUND_K_BF16: tl.constexpr = True,
):
    """Quantize K (dynamic per-row FP32 scale) and V (static per-channel FP32 scale) to INT8."""
    kv_f = k_src_f32.to(tl.bfloat16).to(tl.float32) if ROUND_K_BF16 else k_src_f32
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
        "s_in_row",
        "s_v_row",
        "s_k_head",
        "s_v_head",
        "s_slot",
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
    in_v_ptr,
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
    s_in_row,
    s_v_row,
    s_k_head,
    s_v_head,
    s_slot,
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
    APPLY_K_NORM_ROPE: tl.constexpr = True,
    ROW_CONTIG: tl.constexpr = True,
    SLOT_CONTIG: tl.constexpr = True,
    BM_KV: tl.constexpr = _MAIN_KV_TILE_TOKENS,
    HEAD_SIZE: tl.constexpr = QSA_MAIN_HEAD_DIM,
    DIM: tl.constexpr = QSA_MAIN_HEAD_DIM,
    ROPE_DIM: tl.constexpr = QSA_ROPE_DIM,
    QUANT_MAX: tl.constexpr = QSA_QUANT_MAX,
    VALUE_MIN: tl.constexpr = QSA_VALUE_MIN,
) -> None:
    """BM=8 vectorized main K/V RMSNorm+MRoPE and generalized paged INT8 C8 KV cache writer."""
    HALF_ROPE: tl.constexpr = ROPE_DIM // 2
    Q_SIZE: tl.constexpr = NUM_Q_HEADS * HEAD_SIZE
    KV_SIZE: tl.constexpr = NUM_KV_HEADS * HEAD_SIZE
    EVEN_DIM: tl.constexpr = DIM == HEAD_SIZE

    pid = tl.program_id(0)
    nprog = tl.num_programs(0)
    zero64 = tl.full((), 0, tl.int64)
    m_offs = tl.arange(0, BM_KV)
    d_offs = tl.arange(0, HEAD_SIZE)
    d_mask = d_offs < DIM
    one_off = tl.arange(0, 1)

    if APPLY_K_NORM_ROPE:
        k_w = tl.load(k_weight_ptr + d_offs)
        k_w = (k_w.to(tl.float32) + 1.0).to(k_w.dtype)
    vs_0 = tl.zeros((HEAD_SIZE,), dtype=tl.float32)
    vs_1 = vs_0
    if FUSE_KV_STORE and EVEN_DIM and NUM_KV_HEADS <= 2:
        vs_0 = tl.load(v_scale_ptr + d_offs).to(tl.float32)
        vs_1 = vs_0
        if NUM_KV_HEADS == 2:
            vs_1 = tl.load(v_scale_ptr + DIM + d_offs).to(tl.float32)
    in_stride = INPUT_ROW_SIZE if ROW_CONTIG else s_in_row
    num_tiles = tl.cdiv(total_rows, BM_KV)

    for tile in range(pid, num_tiles, nprog):
        tok_base = (tile + zero64) * BM_KV
        tok_ids = tok_base + m_offs
        tok_mask = tok_ids < total_rows
        slot0 = zero64
        fast_tile = True
        if FUSE_KV_STORE:
            store_mask = tok_ids < num_store_rows
            slot_offs = tok_ids if SLOT_CONTIG else tok_ids * s_slot
            slot0_off = tok_base if SLOT_CONTIG else tok_base * s_slot
            slots_m = tl.load(slots_ptr + slot_offs, mask=store_mask, other=-1).to(tl.int64)
            slot0 = tl.load(slots_ptr + slot0_off, mask=tok_base < num_store_rows, other=-1).to(tl.int64)
            fast_tile = (
                EVEN_DIM
                & (tok_base + BM_KV <= num_store_rows)
                & (slot0 >= 0)
                & (slot0 + BM_KV <= main_cap)
                & ((slot0 // MAIN_PAGE_SIZE) == ((slot0 + BM_KV - 1) // MAIN_PAGE_SIZE))
                & (tl.sum((slots_m != (slot0 + m_offs)).to(tl.int32), axis=0) == 0)
            )

        if fast_tile:
            if APPLY_K_NORM_ROPE:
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
            page0 = slot0 // MAIN_PAGE_SIZE
            ptoks_c = (slot0 % MAIN_PAGE_SIZE) + m_offs
            for kv_h in range(NUM_KV_HEADS):
                h_off = kv_h * HEAD_SIZE
                if APPLY_K_NORM_ROPE:
                    row_base = tok_ids[:, None] * in_stride + (2 * Q_SIZE + h_off) + d_offs[None, :]
                    in_k_h = tl.load(in_qkv_ptr + row_base, mask=tok_mask[:, None], other=0.0).to(tl.float32)
                    in_v_h = tl.load(in_qkv_ptr + KV_SIZE + row_base, mask=tok_mask[:, None], other=0.0)
                    k_src_h = _rmsnorm_neox_mrope(in_k_h, k_w, c_m, s_m, BM_KV, HEAD_SIZE, HALF_ROPE, MAIN_EPS)
                else:
                    k_base = tok_ids[:, None] * s_in_row + kv_h * s_k_head + d_offs[None, :]
                    v_base = tok_ids[:, None] * s_v_row + kv_h * s_v_head + d_offs[None, :]
                    k_src_h = tl.load(in_qkv_ptr + k_base, mask=tok_mask[:, None], other=0.0).to(tl.float32)
                    in_v_h = tl.load(in_v_ptr + v_base, mask=tok_mask[:, None], other=0.0)

                if WRITE_BF16_QKV:
                    kv_off = tok_ids[:, None] * KV_SIZE + h_off + d_offs[None, :]
                    tl.store(out_k_ptr + kv_off, k_src_h, mask=tok_mask[:, None])
                    tl.store(out_v_ptr + kv_off, in_v_h, mask=tok_mask[:, None])

                if FUSE_KV_STORE:
                    if NUM_KV_HEADS <= 2 and EVEN_DIM:
                        vs_h = vs_0 if kv_h == 0 else vs_1
                    else:
                        vs_h = tl.load(v_scale_ptr + kv_h * DIM + d_offs).to(tl.float32)
                    k_q_h, v_q_h, k_sc_h = _quantize_c8_kv_tile(
                        k_src_h, in_v_h, vs_h[None, :], QUANT_MAX, VALUE_MIN, SCALE_MIN, ROUND_K_BF16=APPLY_K_NORM_ROPE
                    )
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
            t_end = tl.minimum(tok_base + BM_KV, total_rows + zero64)
            for tok in range(tok_base, t_end):
                tid = tok + zero64
                sl_off = tid if SLOT_CONTIG else tid * s_slot
                sl_i = tl.load(slots_ptr + sl_off, mask=tid < num_store_rows, other=-1).to(tl.int64)
                can_store = (tid < num_store_rows) & (sl_i >= 0) & (sl_i < main_cap)
                if WRITE_BF16_QKV or can_store:
                    if APPLY_K_NORM_ROPE:
                        pbase = positions_ptr + tid
                        p0 = tl.load(pbase)
                        p1, p2 = p0, p0
                        if not SINGLE_POS_AXIS:
                            p1 = tl.load(pbase + pos_stride_axis)
                            p2 = tl.load(pbase + 2 * pos_stride_axis)
                        c1d, s1d = _mrope_cos_sin_scalar(
                            p0, p1, p2, cos_sin_ptr, rotary_rows, rotary_stride, HALF_ROPE, SINGLE_POS_AXIS
                        )
                        ch = c1d.reshape(1, HALF_ROPE)
                        sh = s1d.reshape(1, HALF_ROPE)
                    pg_i = sl_i // MAIN_PAGE_SIZE
                    pt_i = sl_i % MAIN_PAGE_SIZE
                    for kv_h in range(NUM_KV_HEADS):
                        h_off = kv_h * HEAD_SIZE
                        if APPLY_K_NORM_ROPE:
                            rb = tid * in_stride + (2 * Q_SIZE + h_off) + d_offs
                            in_k_1 = tl.load(in_qkv_ptr + rb).to(tl.float32).reshape(1, HEAD_SIZE)
                            in_v_1 = tl.load(in_qkv_ptr + KV_SIZE + rb).reshape(1, HEAD_SIZE)
                            k_src_1 = _rmsnorm_neox_mrope(in_k_1, k_w, ch, sh, 1, HEAD_SIZE, HALF_ROPE, MAIN_EPS)
                        else:
                            k_src_1 = (
                                tl.load(in_qkv_ptr + tid * s_in_row + kv_h * s_k_head + d_offs, mask=d_mask, other=0.0)
                                .to(tl.float32)
                                .reshape(1, HEAD_SIZE)
                            )
                            in_v_1 = tl.load(
                                in_v_ptr + tid * s_v_row + kv_h * s_v_head + d_offs, mask=d_mask, other=0.0
                            ).reshape(1, HEAD_SIZE)
                        if WRITE_BF16_QKV:
                            kv_off_1 = tid * KV_SIZE + h_off + d_offs
                            tl.store(out_k_ptr + kv_off_1, k_src_1.reshape(HEAD_SIZE))
                            tl.store(out_v_ptr + kv_off_1, in_v_1.reshape(HEAD_SIZE))
                        if can_store:
                            vs_h = tl.load(v_scale_ptr + kv_h * DIM + d_offs, mask=d_mask, other=1.0).to(tl.float32)
                            kq_1, vq_1, ksc_1 = _quantize_c8_kv_tile(
                                k_src_1,
                                in_v_1,
                                vs_h[None, :],
                                QUANT_MAX,
                                VALUE_MIN,
                                SCALE_MIN,
                                ROUND_K_BF16=APPLY_K_NORM_ROPE,
                            )
                            tl.store(
                                kc_ptr + pg_i * s_kc_p + kv_h * s_kc_h + pt_i * s_kc_t + d_offs,
                                kq_1.reshape(HEAD_SIZE),
                                mask=d_mask,
                            )
                            tl.store(
                                vc_ptr + pg_i * s_vc_p + kv_h * s_vc_h + pt_i * s_vc_t + d_offs,
                                vq_1.reshape(HEAD_SIZE),
                                mask=d_mask,
                            )
                            tl.store(ks_ptr + pg_i * s_ks_p + kv_h * s_ks_h + pt_i * s_ks_t + one_off, ksc_1.reshape(1))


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
    pos_stride_axis: int,
    num_q_heads: int,
    num_kv_heads: int,
    main_eps: float,
    write_bf16_qkv: bool,
    fuse_main_c8_kv: bool,
    core_num: int,
    *,
    apply_k_norm_rope: bool = True,
    values_src: torch.Tensor | None = None,
    dim: int = QSA_MAIN_HEAD_DIM,
) -> None:
    """Launch ``_qsa_main_kv_c8_kernel`` for fused main K/V norm+MRoPE or standalone paged INT8 C8 KV stores."""
    block_dim = max(32, triton.next_power_of_2(dim))
    bm_kv = _MAIN_KV_TILE_TOKENS if (total_rows > _MAIN_KV_SMALL_BATCH_ROWS and dim == block_dim) else 1
    grid = (min(core_num, max(triton.cdiv(total_rows, bm_kv), 1)),)
    v_ptr = projection if values_src is None else values_src
    s_slot = slots_flat.stride(0) if fuse_main_c8_kv else 1
    page_sz = kc_view.shape[1] if fuse_main_c8_kv else GBSA_PAGE_SIZE
    main_cap = kc_view.shape[0] * page_sz if fuse_main_c8_kv else 0
    kc_s = kc_view.stride()[:3] if fuse_main_c8_kv else (0, 0, 0)
    vc_s = vc_view.stride()[:3] if fuse_main_c8_kv else (0, 0, 0)
    ks_s = ks_view.stride()[:3] if fuse_main_c8_kv else (0, 0, 0)
    in_row_w = projection.shape[1] if apply_k_norm_rope else num_kv_heads * dim
    _qsa_main_kv_c8_kernel[grid](
        projection,
        v_ptr,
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
        cos_sin.shape[0] if apply_k_norm_rope else 1,
        cos_sin.stride(0) if apply_k_norm_rope else 1,
        projection.stride(0),
        v_ptr.stride(0),
        projection.stride(1) if not apply_k_norm_rope else dim,
        v_ptr.stride(1) if not apply_k_norm_rope else dim,
        s_slot,
        *kc_s,
        *vc_s,
        *ks_s,
        NUM_Q_HEADS=num_q_heads,
        NUM_KV_HEADS=num_kv_heads,
        INPUT_ROW_SIZE=in_row_w,
        MAIN_EPS=main_eps,
        SINGLE_POS_AXIS=pos_stride_axis == 0,
        MAIN_PAGE_SIZE=page_sz,
        KV_CONTIG_HEAD_PAGE=(fuse_main_c8_kv and dim == block_dim and kc_s[1] == dim and vc_s[1] == dim),
        KS_CONTIG_TOKEN=(fuse_main_c8_kv and ks_s[1] == 1),
        WRITE_BF16_QKV=write_bf16_qkv,
        FUSE_KV_STORE=fuse_main_c8_kv,
        SCALE_MIN=INT8_C8_SCALE_MIN,
        APPLY_K_NORM_ROPE=apply_k_norm_rope,
        ROW_CONTIG=apply_k_norm_rope and (projection.stride(0) == in_row_w),
        SLOT_CONTIG=s_slot == 1,
        BM_KV=bm_kv,
        HEAD_SIZE=block_dim,
        DIM=dim,
        num_warps=1,
    )


def qsa_c8_main_prepare(
    projection: torch.Tensor,
    *,
    positions: torch.Tensor,
    cos_sin: torch.Tensor,
    q_weight: torch.Tensor,
    k_weight: torch.Tensor,
    gate_output: torch.Tensor,
    num_live_tokens: int,
    num_q_heads: int,
    num_kv_heads: int,
    head_size: int,
    main_eps: float,
    rope_dim: int,
    write_bf16_qkv: bool = True,
    fuse_main_c8_query: bool = False,
    main_key_cache: torch.Tensor | None = None,
    main_value_cache: torch.Tensor | None = None,
    main_key_scale_cache: torch.Tensor | None = None,
    main_v_scale: torch.Tensor | None = None,
    main_slot_mapping: torch.Tensor | None = None,
) -> tuple[
    torch.Tensor | None,
    torch.Tensor | None,
    tuple[torch.Tensor, torch.Tensor] | None,
]:
    """Validate and launch UB-double-buffered main Q/Gate split, INT8 C8 query quantization, and C8 KV page writes."""
    dev = projection.device
    total_rows = projection.shape[0] if projection.ndim == 2 else -1
    q_size, kv_size = num_q_heads * head_size, num_kv_heads * head_size
    pos_ok = (positions.ndim == 1 or (positions.ndim == 2 and positions.shape[0] in (1, 3))) and (
        positions.shape[-1] >= total_rows and positions.dtype in (torch.int32, torch.int64)
    )
    bf16_tensors = (projection, gate_output, cos_sin, q_weight, k_weight)
    if (
        dev.type != "npu"
        or not (write_bf16_qkv or fuse_main_c8_query)
        or not (0 < num_live_tokens <= total_rows)
        or (head_size, rope_dim) != (QSA_MAIN_HEAD_DIM, QSA_ROPE_DIM)
        or min(num_q_heads, num_kv_heads) <= 0
        or projection.shape[1] < 2 * (q_size + kv_size)
        or (gate_output.shape[0], gate_output[0].numel()) != (total_rows, q_size)
        or not pos_ok
        or cos_sin.ndim != 2
        or (cos_sin.shape[0] == 0 or cos_sin.shape[1] != rope_dim)
        or (q_weight.shape, k_weight.shape) != ((head_size,), (head_size,))
        or any(t.dtype != torch.bfloat16 for t in bf16_tensors)
        or any(t.device != dev for t in (positions, *bf16_tensors[1:]))
    ):
        raise ValueError("Invalid QSA main C8 prepare tensor shape, dtype, or device contract")

    flat_gate = gate_output.view(total_rows, q_size)
    if flat_gate.stride(1) != 1:
        raise ValueError("QSA gate_output must have unit inner stride")

    proj_in = projection if projection.stride(1) == 1 else projection.contiguous()
    pos_in = positions if positions.stride(-1) == 1 else positions.contiguous()
    cs_in = cos_sin if cos_sin.stride(1) == 1 else cos_sin.contiguous()
    qw_in, kw_in = q_weight.contiguous(), k_weight.contiguous()

    fuse_kv = main_key_cache is not None
    kc_view = vc_view = ks_view = v_scale_flat = slots_flat = flat_gate
    if fuse_kv:
        if main_slot_mapping is None:
            raise ValueError("QSA INT8 C8 main_slot_mapping is required when main_key_cache is provided")
        slots_flat = main_slot_mapping.reshape(-1)
        if slots_flat.device != dev or slots_flat.dtype not in (torch.int32, torch.int64):
            raise ValueError("QSA INT8 C8 main_slot_mapping must be an integer tensor on projection device")
        if slots_flat.shape[0] < num_live_tokens:
            raise ValueError("QSA INT8 C8 slot mapping is shorter than num_live_tokens")
        kc_view, vc_view, ks_view, v_scale_flat = validate_qsa_c8_kv_cache_and_scales(
            main_key_cache,
            main_value_cache,
            main_key_scale_cache,
            main_v_scale,  # type: ignore[arg-type]
            num_kv_heads=num_kv_heads,
            head_size=head_size,
        )
        if kc_view.device != dev:
            raise ValueError("QSA INT8 C8 KV cache must reside on the same device as projection")

    q_out = torch.empty((total_rows, q_size), dtype=projection.dtype, device=dev) if write_bf16_qkv else None
    kv_out = (
        torch.empty((2, total_rows, kv_size), dtype=projection.dtype, device=dev).transpose(0, 1)
        if write_bf16_qkv
        else None
    )
    k_out, v_out = (kv_out[:, 0], kv_out[:, 1]) if kv_out is not None else (flat_gate, flat_gate)
    c8_q_out = (
        (
            torch.empty((num_live_tokens, num_q_heads, head_size), dtype=torch.int8, device=dev),
            torch.empty((num_live_tokens, num_q_heads), dtype=torch.float32, device=dev),
        )
        if fuse_main_c8_query
        else None
    )
    q_codes, q_scales = c8_q_out if c8_q_out is not None else (flat_gate, flat_gate)
    pos_s = 0 if (pos_in.ndim == 1 or pos_in.shape[0] == 1) else pos_in.stride(0)
    cores = get_qsa_c8_vector_cores()

    launch_qsa_main_q_gate(
        proj_in,
        qw_in,
        cs_in,
        pos_in,
        q_out if q_out is not None else flat_gate,
        flat_gate,
        q_codes,
        q_scales,
        total_rows,
        num_live_tokens,
        pos_s,
        num_q_heads,
        main_eps,
        write_bf16_qkv,
        fuse_main_c8_query,
        cores,
    )
    if write_bf16_qkv or fuse_kv:
        launch_qsa_main_kv_c8(
            proj_in,
            kw_in,
            cs_in,
            pos_in,
            k_out,
            v_out,
            kc_view,
            vc_view,
            ks_view,
            v_scale_flat,
            slots_flat,
            total_rows,
            num_live_tokens if fuse_kv else 0,
            pos_s,
            num_q_heads,
            num_kv_heads,
            main_eps,
            write_bf16_qkv,
            fuse_kv,
            cores,
        )
    return q_out, kv_out, c8_q_out


__all__ = ["launch_qsa_main_kv_c8", "qsa_c8_main_prepare", "validate_qsa_c8_kv_cache_and_scales"]
