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
    get_qsa_c8_vector_cores,
    round_c8_symmetric,
)
from vllm_ascend.ops.triton.qwen4_exp.qsa_c8_main_q_gate import _rmsnorm_neox_mrope, launch_qsa_main_q_gate
from vllm_ascend.ops.triton.qwen4_exp.qsa_layout import GBSA_PAGE_SIZE, resolve_qsa_kv_layout
from vllm_ascend.ops.triton.triton_utils import extract_slice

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
    if value_cache is None or key_scales is None or v_scale is None:
        raise ValueError("QSA INT8 C8 KV cache requires non-None value_cache, key_scales, and v_scale")
    kv_heads, kv_layout = resolve_qsa_kv_layout(key_cache)
    kc_view, vc_view = (
        (key_cache.transpose(1, 2), value_cache.transpose(1, 2)) if kv_layout == "PA_BNBD" else (key_cache, value_cache)
    )
    ks_raw = key_scales.squeeze(-1) if key_scales.ndim == 4 and key_scales.shape[-1] == 1 else key_scales
    exp_heads = kc_view.shape[2] if num_kv_heads is None else num_kv_heads
    exp_dim = kc_view.shape[3] if head_size is None else head_size
    if (
        vc_view.shape != kc_view.shape
        or (kc_view.stride(-1), vc_view.stride(-1), ks_raw.stride(-1)) != (1, 1, 1)
        or (kv_heads, kc_view.shape[3]) != (exp_heads, exp_dim)
        or ks_raw.shape != (kc_view.shape[0], exp_heads, kc_view.shape[1])
        or v_scale.shape != (exp_heads, exp_dim)
    ):
        raise ValueError("Invalid QSA INT8 C8 KV cache or scale shape/stride contract")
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
    kv_f = k_src_f32
    if ROUND_K_BF16:
        kv_f = k_src_f32.to(tl.bfloat16).to(tl.float32)
    k_sc = tl.maximum(tl.div_rn(tl.max(tl.abs(kv_f), axis=1), QUANT_MAX), SCALE_MIN)
    k_q = tl.minimum(tl.maximum(round_c8_symmetric(kv_f, k_sc[:, None]), -QUANT_MAX), QUANT_MAX).to(tl.int8)
    v_q = tl.minimum(
        tl.maximum(tl.extra.cann.libdevice.nearbyint(tl.div_rn(in_v.to(tl.float32), v_scale_f32)), VALUE_MIN),
        QUANT_MAX,
    ).to(tl.int8)
    return k_q, v_q, k_sc


@triton.jit
def _preload_v_scales(v_scale_ptr, d_offs, NUM_KV_HEADS: tl.constexpr, HEAD_SIZE: tl.constexpr, PRELOAD: tl.constexpr):
    vs_0 = tl.zeros((HEAD_SIZE,), dtype=tl.float32)
    vs_1 = vs_0
    if PRELOAD:
        vs_0 = tl.load(v_scale_ptr + d_offs).to(tl.float32)
        vs_1 = vs_0
        if NUM_KV_HEADS == 2:
            vs_1 = tl.load(v_scale_ptr + HEAD_SIZE + d_offs).to(tl.float32)
    return vs_0, vs_1


@triton.jit
def _select_v_scale(
    v_scale_ptr, vs_0, vs_1, kv_h, d_offs, d_mask, NUM_KV_HEADS: tl.constexpr, DIM: tl.constexpr, EVEN_DIM: tl.constexpr
):
    if NUM_KV_HEADS == 1 and EVEN_DIM:
        return vs_0
    if NUM_KV_HEADS == 2 and EVEN_DIM:
        return vs_0 if kv_h == 0 else vs_1
    return tl.load(v_scale_ptr + kv_h * DIM + d_offs, mask=d_mask, other=1.0).to(tl.float32)


@triton.jit(
    do_not_specialize=(
        "total_rows",
        "num_store_rows",
        "main_cap",
        "pos_stride_axis",
        "rotary_rows",
        "rotary_stride",
        "s_k_row",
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
        "s_ks_h",
    )
)
def _qsa_main_kv_c8_kernel(
    in_k_ptr,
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
    s_k_row,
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
    s_ks_h,
    NUM_KV_HEADS: tl.constexpr,
    INPUT_ROW_SIZE: tl.constexpr,
    MAIN_EPS: tl.constexpr,
    SINGLE_POS_AXIS: tl.constexpr,
    MAIN_PAGE_SIZE: tl.constexpr,
    KV_CONTIG_HEAD_PAGE: tl.constexpr,
    WRITE_BF16_QKV: tl.constexpr,
    FUSE_KV_STORE: tl.constexpr,
    SCALE_MIN: tl.constexpr,
    APPLY_K_NORM_ROPE: tl.constexpr = True,
    ROW_CONTIG: tl.constexpr = True,
    HEAD_CONTIG: tl.constexpr = True,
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
    KV_SIZE: tl.constexpr = NUM_KV_HEADS * HEAD_SIZE
    EVEN_DIM: tl.constexpr = DIM == HEAD_SIZE

    pid = tl.program_id(0)
    nprog = tl.num_programs(0)
    zero64 = tl.full((), 0, tl.int64)
    m_offs = tl.arange(0, BM_KV)
    d_offs = tl.arange(0, HEAD_SIZE)
    d_mask = d_offs < DIM

    if APPLY_K_NORM_ROPE:
        k_w = tl.load(k_weight_ptr + d_offs)
        k_w = (k_w.to(tl.float32) + 1.0).to(k_w.dtype)
    vs_0, vs_1 = _preload_v_scales(
        v_scale_ptr, d_offs, NUM_KV_HEADS, HEAD_SIZE, FUSE_KV_STORE and EVEN_DIM and NUM_KV_HEADS <= 2
    )
    k_stride, v_stride = s_k_row, s_v_row
    if ROW_CONTIG:
        k_stride, v_stride = INPUT_ROW_SIZE, INPUT_ROW_SIZE
    k_h_stride, v_h_stride = s_k_head, s_v_head
    if HEAD_CONTIG:
        k_h_stride, v_h_stride = HEAD_SIZE, HEAD_SIZE

    num_tiles = tl.cdiv(total_rows, BM_KV)
    for tile in range(pid, num_tiles, nprog):
        tok_base = (tile + zero64) * BM_KV
        tok_ids = tok_base + m_offs
        tok_mask = tok_ids < total_rows
        io_mask = tok_mask[:, None]
        if not EVEN_DIM:
            io_mask = io_mask & d_mask[None, :]

        slot0 = zero64
        fast_tile = True
        run_tile = True
        if FUSE_KV_STORE:
            store_mask = tok_ids < num_store_rows
            slot_offs, slot0_off = tok_ids, tok_base
            if not SLOT_CONTIG:
                slot_offs, slot0_off = tok_ids * s_slot, tok_base * s_slot
            slots_m = tl.load(slots_ptr + slot_offs, mask=store_mask, other=-1).to(tl.int64)
            slot0 = tl.load(slots_ptr + slot0_off, mask=tok_base < num_store_rows, other=-1).to(tl.int64)
            valid_slots = store_mask & (slots_m >= 0) & (slots_m < main_cap)
            fast_tile = (
                EVEN_DIM
                & (tok_base + BM_KV <= num_store_rows)
                & (slot0 >= 0)
                & (slot0 + BM_KV <= main_cap)
                & ((slot0 // MAIN_PAGE_SIZE) == ((slot0 + BM_KV - 1) // MAIN_PAGE_SIZE))
                & (tl.sum((slots_m != (slot0 + m_offs)).to(tl.int32), axis=0) == 0)
            )
            if not WRITE_BF16_QKV:
                run_tile = tl.sum(valid_slots.to(tl.int32), axis=0) > 0

        if run_tile:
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
            for kv_h in range(NUM_KV_HEADS):
                k_src = tl.load(
                    in_k_ptr + tok_ids[:, None] * k_stride + kv_h * k_h_stride + d_offs[None, :],
                    mask=io_mask,
                    other=0.0,
                ).to(tl.float32)
                in_v = tl.load(
                    in_v_ptr + tok_ids[:, None] * v_stride + kv_h * v_h_stride + d_offs[None, :],
                    mask=io_mask,
                    other=0.0,
                )
                if APPLY_K_NORM_ROPE:
                    k_src = _rmsnorm_neox_mrope(k_src, k_w, c_m, s_m, BM_KV, HEAD_SIZE, HALF_ROPE, MAIN_EPS)
                if WRITE_BF16_QKV:
                    kv_off = tok_ids[:, None] * KV_SIZE + kv_h * HEAD_SIZE + d_offs[None, :]
                    tl.store(out_k_ptr + kv_off, k_src, mask=tok_mask[:, None])
                    tl.store(out_v_ptr + kv_off, in_v, mask=tok_mask[:, None])
                if FUSE_KV_STORE:
                    vs_h = _select_v_scale(v_scale_ptr, vs_0, vs_1, kv_h, d_offs, d_mask, NUM_KV_HEADS, DIM, EVEN_DIM)
                    k_q, v_q, k_sc = _quantize_c8_kv_tile(
                        k_src, in_v, vs_h[None, :], QUANT_MAX, VALUE_MIN, SCALE_MIN, ROUND_K_BF16=APPLY_K_NORM_ROPE
                    )
                    if fast_tile:
                        page0, ptok0 = slot0 // MAIN_PAGE_SIZE, slot0 % MAIN_PAGE_SIZE
                        ptoks_c = ptok0 + m_offs
                        kc_base = kc_ptr + page0 * s_kc_p + kv_h * s_kc_h
                        vc_base = vc_ptr + page0 * s_vc_p + kv_h * s_vc_h
                        if KV_CONTIG_HEAD_PAGE:
                            flat_offs = ptok0 * HEAD_SIZE + tl.arange(0, BM_KV * HEAD_SIZE)
                            tl.store(kc_base + flat_offs, k_q.reshape(BM_KV * HEAD_SIZE))
                            tl.store(vc_base + flat_offs, v_q.reshape(BM_KV * HEAD_SIZE))
                        else:
                            tl.store(kc_base + ptoks_c[:, None] * s_kc_t + d_offs[None, :], k_q)
                            tl.store(vc_base + ptoks_c[:, None] * s_vc_t + d_offs[None, :], v_q)
                        tl.store(ks_ptr + page0 * s_ks_p + kv_h * s_ks_h + ptoks_c, k_sc)
                    else:
                        col_m = None
                        if not EVEN_DIM:
                            col_m = d_mask
                        one_off = tl.arange(0, 1)
                        k_sc_2d = k_sc.reshape(BM_KV, 1)
                        for m in range(BM_KV):
                            tid_m = tok_base + m
                            sl_off_m = tid_m
                            if not SLOT_CONTIG:
                                sl_off_m = tid_m * s_slot
                            sl_m = tl.load(slots_ptr + sl_off_m, mask=tid_m < num_store_rows, other=-1).to(tl.int64)
                            if (sl_m >= 0) & (sl_m < main_cap):
                                pg_m, pt_m = sl_m // MAIN_PAGE_SIZE, sl_m % MAIN_PAGE_SIZE
                                k_row = extract_slice(k_q, (m, 0), (1, HEAD_SIZE), (1, 1)).reshape(HEAD_SIZE)
                                v_row = extract_slice(v_q, (m, 0), (1, HEAD_SIZE), (1, 1)).reshape(HEAD_SIZE)
                                ks_row = extract_slice(k_sc_2d, (m, 0), (1, 1), (1, 1)).reshape(1)
                                tl.store(
                                    kc_ptr + pg_m * s_kc_p + kv_h * s_kc_h + pt_m * s_kc_t + d_offs, k_row, mask=col_m
                                )
                                tl.store(
                                    vc_ptr + pg_m * s_vc_p + kv_h * s_vc_h + pt_m * s_vc_t + d_offs, v_row, mask=col_m
                                )
                                tl.store(ks_ptr + pg_m * s_ks_p + kv_h * s_ks_h + pt_m + one_off, ks_row)


def launch_qsa_main_kv_c8(
    k_in: torch.Tensor,
    v_in: torch.Tensor,
    kc_view: torch.Tensor,
    vc_view: torch.Tensor,
    ks_view: torch.Tensor,
    v_scale_flat: torch.Tensor,
    slots_flat: torch.Tensor,
    total_rows: int,
    num_store_rows: int,
    *,
    k_weight: torch.Tensor | None = None,
    cos_sin: torch.Tensor | None = None,
    positions: torch.Tensor | None = None,
    out_k: torch.Tensor | None = None,
    out_v: torch.Tensor | None = None,
    pos_stride_axis: int = 0,
    main_eps: float = 0.0,
    write_bf16_qkv: bool = False,
    fuse_main_c8_kv: bool = True,
    core_num: int | None = None,
    input_row_size: int = 0,
) -> None:
    """Launch ``_qsa_main_kv_c8_kernel`` on normalized 3D ``(rows, num_kv_heads, dim)`` K/V views."""
    apply_k_norm_rope = k_weight is not None
    cores = get_qsa_c8_vector_cores() if core_num is None else core_num
    num_kv_heads, dim = k_in.shape[1], k_in.shape[2]
    block_dim = max(32, triton.next_power_of_2(dim))
    active_rows = total_rows if write_bf16_qkv else num_store_rows
    bm_kv = _MAIN_KV_TILE_TOKENS if (active_rows > _MAIN_KV_SMALL_BATCH_ROWS and dim == block_dim) else 1
    grid = (min(cores, max(triton.cdiv(active_rows, bm_kv), 1)),)
    s_slot = slots_flat.stride(0) if fuse_main_c8_kv else 1
    page_sz = kc_view.shape[1] if fuse_main_c8_kv else GBSA_PAGE_SIZE
    main_cap = kc_view.shape[0] * page_sz if fuse_main_c8_kv else 0
    kc_s = kc_view.stride()[:3] if fuse_main_c8_kv else (0, 0, 0)
    vc_s = vc_view.stride()[:3] if fuse_main_c8_kv else (0, 0, 0)
    ks_s = (ks_view.stride(0), ks_view.stride(2)) if fuse_main_c8_kv else (0, 0)
    row_w = input_row_size if apply_k_norm_rope else num_kv_heads * dim
    row_contig = apply_k_norm_rope and k_in.stride(0) == row_w and v_in.stride(0) == row_w
    head_contig = dim == block_dim and k_in.stride(1) == block_dim and v_in.stride(1) == block_dim
    cs_buf = cos_sin if cos_sin is not None else k_in
    _qsa_main_kv_c8_kernel[grid](
        k_in,
        v_in,
        k_weight if k_weight is not None else k_in,
        cs_buf,
        positions if positions is not None else slots_flat,
        out_k if out_k is not None else k_in,
        out_v if out_v is not None else v_in,
        kc_view,
        vc_view,
        ks_view,
        v_scale_flat,
        slots_flat,
        active_rows,
        num_store_rows,
        main_cap,
        pos_stride_axis,
        cs_buf.shape[0] if apply_k_norm_rope else 1,
        cs_buf.stride(0) if apply_k_norm_rope else 1,
        k_in.stride(0),
        v_in.stride(0),
        k_in.stride(1),
        v_in.stride(1),
        s_slot,
        *kc_s,
        *vc_s,
        *ks_s,
        NUM_KV_HEADS=num_kv_heads,
        INPUT_ROW_SIZE=row_w,
        MAIN_EPS=main_eps,
        SINGLE_POS_AXIS=pos_stride_axis == 0,
        MAIN_PAGE_SIZE=page_sz,
        KV_CONTIG_HEAD_PAGE=(fuse_main_c8_kv and dim == block_dim and kc_s[1] == dim and vc_s[1] == dim),
        WRITE_BF16_QKV=write_bf16_qkv,
        FUSE_KV_STORE=fuse_main_c8_kv,
        SCALE_MIN=INT8_C8_SCALE_MIN,
        APPLY_K_NORM_ROPE=apply_k_norm_rope,
        ROW_CONTIG=row_contig,
        HEAD_CONTIG=head_contig,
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
) -> tuple[torch.Tensor | None, torch.Tensor | None, tuple[torch.Tensor, torch.Tensor] | None]:
    """Launch UB-double-buffered main Q/Gate split, INT8 C8 query quantization, and C8 KV page writes."""
    dev = projection.device
    total_rows = projection.shape[0]
    q_size, kv_size = num_q_heads * head_size, num_kv_heads * head_size
    if (
        not (write_bf16_qkv or fuse_main_c8_query)
        or not (0 < num_live_tokens <= total_rows)
        or (head_size, rope_dim) != (QSA_MAIN_HEAD_DIM, QSA_ROPE_DIM)
    ):
        raise ValueError("Invalid QSA main C8 prepare launch contract")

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
        kv_off = 2 * q_size
        k_in = proj_in[:, kv_off : kv_off + kv_size].view(total_rows, num_kv_heads, head_size)
        v_in = proj_in[:, kv_off + kv_size : kv_off + 2 * kv_size].view(total_rows, num_kv_heads, head_size)
        launch_qsa_main_kv_c8(
            k_in,
            v_in,
            kc_view,
            vc_view,
            ks_view,
            v_scale_flat,
            slots_flat,
            total_rows,
            num_live_tokens if fuse_kv else 0,
            k_weight=kw_in,
            cos_sin=cs_in,
            positions=pos_in,
            out_k=k_out,
            out_v=v_out,
            pos_stride_axis=pos_s,
            main_eps=main_eps,
            write_bf16_qkv=write_bf16_qkv,
            fuse_main_c8_kv=fuse_kv,
            core_num=cores,
            input_row_size=proj_in.shape[1],
        )
    return q_out, kv_out, c8_q_out


__all__ = ["launch_qsa_main_kv_c8", "qsa_c8_main_prepare", "validate_qsa_c8_kv_cache_and_scales"]
