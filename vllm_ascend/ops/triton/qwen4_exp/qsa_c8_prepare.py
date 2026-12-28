# SPDX-License-Identifier: Apache-2.0
"""Fused Qwen4Exp INT8 C8 QSA pre-indexer, main QKV/Gate, and C8 KV cache coordinator."""

from __future__ import annotations

import torch
from vllm.triton_utils import HAS_TRITON, tl, triton

from vllm_ascend.models.qwen4_exp.c8_formats import (
    INT8_C8_SCALE_BYTES,
    INT8_C8_SCALE_MIN,
    qsa_int8_c8_indexer_cache_views,
)
from vllm_ascend.ops.triton.qwen4_exp.c8_utils import round_c8_symmetric
from vllm_ascend.ops.triton.qwen4_exp.prepare_qli_query import QLI_V2_MAX_QUERY_HEADS, qli_padded_query_heads
from vllm_ascend.ops.triton.qwen4_exp.qsa_c8_idx_k_compress import (
    _compress_and_commit_idx_k_work_item,
    launch_qsa_idx_k_compress,
)
from vllm_ascend.ops.triton.qwen4_exp.qsa_c8_main_kv import _quantize_c8_kv_tile, launch_qsa_main_kv_c8
from vllm_ascend.ops.triton.qwen4_exp.qsa_c8_main_q_gate import (
    QSA_COMPRESS_RATIO,
    QSA_INDEX_HEAD_DIM,
    QSA_MAIN_HEAD_DIM,
    QSA_QUANT_MAX,
    QSA_ROPE_DIM,
    QSA_VALUE_MIN,
    _mrope_cos_sin_scalar,
    _rmsnorm_neox_mrope,
    get_qsa_c8_vector_cores,
    launch_qsa_main_q_gate,
)
from vllm_ascend.ops.triton.qwen4_exp.qsa_c8_qli_query import (
    QSA_QLI_HEAD_WEIGHT,
    _rmsnorm_mrope_quantize_qli_query,
    launch_qsa_qli_query,
)
from vllm_ascend.ops.triton.qwen4_exp.qsa_layout import GBSA_PAGE_SIZE, resolve_qsa_kv_layout
from vllm_ascend.ops.triton.triton_utils import extract_slice, insert_slice

# Decode and small batches (<= 256 rows) use a single launch to avoid 4x host/stream launch overhead.
_SMALL_BATCH_MAX_ROWS = 256


@triton.jit(
    do_not_specialize=(
        "total_rows",
        "num_live",
        "num_store",
        "num_k_work",
        "num_reqs",
        "num_state_blks",
        "comp_slots_cap",
        "main_cap",
        "pos_stride_axis",
        "rotary_rows",
        "rotary_stride",
        "s_iq",
        "s_raw",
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
def _qsa_c8_prepare_small_kernel(
    in_qkv_ptr,
    in_iq_ptr,
    raw_ptr,
    q_w_ptr,
    k_w_ptr,
    iq_w_ptr,
    ik_w_ptr,
    cos_sin_ptr,
    pos_ptr,
    out_q_ptr,
    out_k_ptr,
    out_v_ptr,
    out_gate_ptr,
    q_codes_ptr,
    q_scales_ptr,
    kc_ptr,
    vc_ptr,
    ks_ptr,
    vs_ptr,
    slots_ptr,
    qli_c_ptr,
    qli_s_ptr,
    qli_w_ptr,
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
    total_rows,
    num_live,
    num_store,
    num_k_work,
    num_reqs,
    num_state_blks,
    comp_slots_cap,
    main_cap,
    pos_stride_axis,
    rotary_rows,
    rotary_stride,
    s_iq,
    s_raw,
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
    NUM_KV_HEADS: tl.constexpr,
    NUM_INDEX_Q_HEADS: tl.constexpr,
    PADDED_HEADS: tl.constexpr,
    INPUT_ROW_SIZE: tl.constexpr,
    MAIN_EPS: tl.constexpr,
    INDEX_EPS: tl.constexpr,
    INDEX_K_EPS: tl.constexpr,
    STATE_SIZE: tl.constexpr,
    LOAD_ROPE: tl.constexpr,
    SINGLE_AXIS: tl.constexpr,
    MAIN_PAGE: tl.constexpr,
    COMP_PAGE: tl.constexpr,
    WRITE_BF16_QKV: tl.constexpr,
    FUSE_QLI_Q: tl.constexpr,
    FUSE_MAIN_Q: tl.constexpr,
    FUSE_KV_STORE: tl.constexpr,
    FP8_INDEX: tl.constexpr,
    SCALE_MIN: tl.constexpr,
    HEAD_SIZE: tl.constexpr = QSA_MAIN_HEAD_DIM,
    IDX_DIM: tl.constexpr = QSA_INDEX_HEAD_DIM,
    ROPE_DIM: tl.constexpr = QSA_ROPE_DIM,
    RATIO: tl.constexpr = QSA_COMPRESS_RATIO,
    QLI_W: tl.constexpr = QSA_QLI_HEAD_WEIGHT,
    QUANT_MAX: tl.constexpr = QSA_QUANT_MAX,
    VALUE_MIN: tl.constexpr = QSA_VALUE_MIN,
) -> None:
    """Single-launch fused QSA INT8 C8 preparation kernel for decode and small batches (T <= 256)."""
    HALF_ROPE: tl.constexpr = ROPE_DIM // 2
    Q_SIZE: tl.constexpr = NUM_Q_HEADS * HEAD_SIZE
    KV_SIZE: tl.constexpr = NUM_KV_HEADS * HEAD_SIZE
    IQ_SIZE: tl.constexpr = NUM_INDEX_Q_HEADS * IDX_DIM
    PAD_SIZE: tl.constexpr = PADDED_HEADS * IDX_DIM

    pid = tl.program_id(0)
    nprog = tl.num_programs(0)
    zero64 = tl.full((), 0, tl.int64)

    if total_rows > 0:
        q_w = tl.load(q_w_ptr + tl.arange(0, HEAD_SIZE))
        q_w = (q_w.to(tl.float32) + 1.0).to(q_w.dtype)
        k_w = tl.load(k_w_ptr + tl.arange(0, HEAD_SIZE))
        k_w = (k_w.to(tl.float32) + 1.0).to(k_w.dtype)
        iq_w = (
            tl.load(iq_w_ptr + tl.arange(0, IDX_DIM)).to(tl.float32) + 1.0
            if FUSE_QLI_Q
            else tl.zeros((IDX_DIM,), dtype=tl.float32)
        )
        vs_2d = (
            tl.load(vs_ptr + tl.arange(0, KV_SIZE)).to(tl.float32).reshape(NUM_KV_HEADS, HEAD_SIZE)
            if FUSE_KV_STORE
            else tl.zeros((NUM_KV_HEADS, HEAD_SIZE), dtype=tl.float32)
        )
        kv_h = tl.arange(0, NUM_KV_HEADS)[:, None]
        kv_d = tl.arange(0, HEAD_SIZE)[None, :]
        pheads = tl.arange(0, PADDED_HEADS)
        pw_1d = tl.where(pheads < NUM_INDEX_Q_HEADS, QLI_W, 0.0).to(tl.float16)

        for tok in range(pid, total_rows, nprog):
            tid = tok + zero64
            in_row = in_qkv_ptr + tid * INPUT_ROW_SIZE
            qg = tl.load(in_row + tl.arange(0, 2 * Q_SIZE)).reshape(NUM_Q_HEADS, 2 * HEAD_SIZE)
            tl.store(
                out_gate_ptr + tid * Q_SIZE + tl.arange(0, Q_SIZE),
                extract_slice(qg, (0, HEAD_SIZE), (NUM_Q_HEADS, HEAD_SIZE), (1, 1)).reshape(Q_SIZE),
            )
            in_q = extract_slice(qg, (0, 0), (NUM_Q_HEADS, HEAD_SIZE), (1, 1)).to(tl.float32)
            in_k = tl.load(in_row + 2 * Q_SIZE + tl.arange(0, KV_SIZE)).to(tl.float32).reshape(NUM_KV_HEADS, HEAD_SIZE)
            in_v = tl.load(in_row + 2 * Q_SIZE + KV_SIZE + tl.arange(0, KV_SIZE))

            pb = pos_ptr + tid
            p0 = tl.load(pb)
            p1 = p0 if SINGLE_AXIS else tl.load(pb + pos_stride_axis)
            p2 = p0 if SINGLE_AXIS else tl.load(pb + 2 * pos_stride_axis)
            c1d, s1d = _mrope_cos_sin_scalar(
                p0, p1, p2, cos_sin_ptr, rotary_rows, rotary_stride, HALF_ROPE, SINGLE_AXIS
            )
            ch = c1d.reshape(1, HALF_ROPE)
            sh = s1d.reshape(1, HALF_ROPE)

            q_norm = _rmsnorm_neox_mrope(in_q, q_w, ch, sh, NUM_Q_HEADS, HEAD_SIZE, HALF_ROPE, MAIN_EPS)
            k_norm = _rmsnorm_neox_mrope(in_k, k_w, ch, sh, NUM_KV_HEADS, HEAD_SIZE, HALF_ROPE, MAIN_EPS)

            if WRITE_BF16_QKV:
                tl.store(out_q_ptr + tid * Q_SIZE + tl.arange(0, Q_SIZE), q_norm.reshape(Q_SIZE))
                tl.store(out_k_ptr + tid * KV_SIZE + tl.arange(0, KV_SIZE), k_norm.reshape(KV_SIZE))
                tl.store(out_v_ptr + tid * KV_SIZE + tl.arange(0, KV_SIZE), in_v)

            if FUSE_MAIN_Q:
                if tid < num_live:
                    qv = q_norm.to(tl.bfloat16).to(tl.float32)
                    qsc = tl.maximum(tl.div_rn(tl.max(tl.abs(qv), axis=1), QUANT_MAX), SCALE_MIN)
                    qi8 = tl.minimum(tl.maximum(round_c8_symmetric(qv, qsc[:, None]), -QUANT_MAX), QUANT_MAX).to(
                        tl.int8
                    )
                    tl.store(q_codes_ptr + tid * Q_SIZE + tl.arange(0, Q_SIZE), qi8.reshape(Q_SIZE))
                    tl.store(q_scales_ptr + tid * NUM_Q_HEADS + tl.arange(0, NUM_Q_HEADS), qsc)

            if FUSE_KV_STORE:
                if tid < num_store:
                    ms = tl.load(slots_ptr + tid).to(tl.int64)
                    if (ms >= 0) & (ms < main_cap):
                        pg = ms // MAIN_PAGE
                        pt = ms % MAIN_PAGE
                        kq1, vq1, ksc1 = _quantize_c8_kv_tile(
                            k_norm, in_v.reshape(NUM_KV_HEADS, HEAD_SIZE), vs_2d, QUANT_MAX, VALUE_MIN, SCALE_MIN
                        )
                        tl.store(kc_ptr + pg * s_kc_p + pt * s_kc_t + kv_h * s_kc_h + kv_d, kq1)
                        tl.store(vc_ptr + pg * s_vc_p + pt * s_vc_t + kv_h * s_vc_h + kv_d, vq1)
                        tl.store(ks_ptr + pg * s_ks_p + pt * s_ks_t + tl.arange(0, NUM_KV_HEADS) * s_ks_h, ksc1)

            if FUSE_QLI_Q:
                if tid < num_live:
                    iq1 = (
                        tl.load(in_iq_ptr + tid * s_iq + tl.arange(0, IQ_SIZE))
                        .to(tl.float32)
                        .reshape(NUM_INDEX_Q_HEADS, IDX_DIM)
                    )
                    iqq, iqsc = _rmsnorm_mrope_quantize_qli_query(
                        iq1,
                        iq_w,
                        ch,
                        sh,
                        NUM_INDEX_Q_HEADS,
                        IDX_DIM,
                        HALF_ROPE,
                        INDEX_EPS,
                        QUANT_MAX,
                        SCALE_MIN,
                        FP8_INDEX,
                    )
                    if FP8_INDEX:
                        tl.store(qli_c_ptr + tid * IQ_SIZE + tl.arange(0, IQ_SIZE), iqq.reshape(IQ_SIZE))
                        tl.store(
                            qli_s_ptr + tid * NUM_INDEX_Q_HEADS + tl.arange(0, NUM_INDEX_Q_HEADS),
                            iqsc,
                        )
                    else:
                        qcb = qli_c_ptr + tid * PAD_SIZE
                        qmb = tid * PADDED_HEADS
                        if NUM_INDEX_Q_HEADS < PADDED_HEADS:
                            pi8 = insert_slice(
                                tl.zeros((PAD_SIZE,), dtype=tl.int8), iqq.reshape(IQ_SIZE), (0,), (IQ_SIZE,), (1,)
                            )
                            psc = insert_slice(
                                tl.full((PADDED_HEADS,), 1.0, dtype=tl.float16),
                                iqsc.to(tl.float16),
                                (0,),
                                (NUM_INDEX_Q_HEADS,),
                                (1,),
                            )
                            tl.store(qcb + tl.arange(0, PAD_SIZE), pi8)
                            tl.store(qli_s_ptr + qmb + pheads, psc)
                        else:
                            tl.store(qcb + tl.arange(0, IQ_SIZE), iqq.reshape(IQ_SIZE))
                            tl.store(qli_s_ptr + qmb + pheads, iqsc.to(tl.float16))
                        tl.store(qli_w_ptr + qmb + pheads, pw_1d)

    if num_k_work > 0:
        idx_k_w = tl.load(ik_w_ptr + tl.arange(0, IDX_DIM)).to(tl.float32) + 1.0
        raw_slots_cap = num_state_blks.to(tl.int64) * STATE_SIZE
        for wid in range(pid, num_k_work, nprog):
            _compress_and_commit_idx_k_work_item(
                wid + zero64,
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
                IDX_DIM,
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
    compress_ratio: int = QSA_COMPRESS_RATIO,
    write_bf16_qkv: bool = True,
    fuse_qli_query: bool = True,
    fp8_scale_cache: torch.Tensor | None = None,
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
    """Validate and launch single-launch decode (T <= 256) or 4-stage UB-fitted prefill C8/FP8 preparation."""
    dev = projection.device
    total_rows = projection.shape[0]
    q_size, kv_size = num_q_heads * head_size, num_kv_heads * head_size
    iq_size = index_num_q_heads * index_head_size
    main_w = 2 * q_size + 2 * kv_size
    exp_w = main_w if index_projection is not None else main_w + iq_size + index_head_size
    num_reqs = query_start_loc.numel() - 1
    int_dtypes = (torch.int32, torch.int64)
    fp8_index = fp8_scale_cache is not None
    if fp8_scale_cache is not None and (
        fp8_scale_cache.shape != compressed_cache.shape[:3]
        or fp8_scale_cache.dtype != torch.float32
        or fp8_scale_cache.device != dev
        or main_key_cache is not None
        or fuse_main_c8_query
        or not write_bf16_qkv
        or not fuse_qli_query
    ):
        return None

    if (
        not HAS_TRITON
        or dev.type != "npu"
        or not (0 < num_live_tokens <= total_rows)
        or (head_size, index_head_size, rope_dim, compress_ratio)
        != (QSA_MAIN_HEAD_DIM, QSA_INDEX_HEAD_DIM, QSA_ROPE_DIM, QSA_COMPRESS_RATIO)
        or min(num_q_heads, num_kv_heads, num_reqs) <= 0
        or not (0 < index_num_q_heads <= QLI_V2_MAX_QUERY_HEADS)
        or projection.dtype != torch.bfloat16
        or projection.shape != (total_rows, exp_w)
        or not projection.is_contiguous()
    ):
        return None
    if index_projection is not None and (
        index_projection.shape != (total_rows, iq_size + index_head_size)
        or index_projection.dtype != torch.bfloat16
        or index_projection.device != dev
        or not index_projection.is_contiguous()
    ):
        return None
    if (
        positions.device != dev
        or positions.dtype not in int_dtypes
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
        or any(
            w.shape != (d,) or w.dtype != torch.bfloat16 or w.device != dev or not w.is_contiguous()
            for w, d in (
                (q_weight, head_size),
                (k_weight, head_size),
                (index_q_weight, index_head_size),
                (index_k_weight, index_head_size),
            )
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

    flat_gate = gate_output.view(total_rows, q_size)
    if not flat_gate.is_contiguous():
        return None

    fuse_kv = main_key_cache is not None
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
        num_store = min(num_live_tokens, slots_flat.shape[0])
        main_page = kc_view.shape[1]
        main_cap = kc_view.shape[0] * main_page
        kc_s = (kc_view.stride(0), kc_view.stride(1), kc_view.stride(2))
        vc_s = (vc_view.stride(0), vc_view.stride(1), vc_view.stride(2))
        ks_s = (ks_view.stride(0), ks_view.stride(1), ks_view.stride(2))
    else:
        kc_view = vc_view = ks_view = v_scale_flat = slots_flat = flat_gate
        ks_contig_token = False
        num_store, main_page, main_cap = 0, GBSA_PAGE_SIZE, 0
        kc_s = vc_s = ks_s = (0, 0, 0)

    if write_bf16_qkv:
        q_out = torch.empty((total_rows, q_size), dtype=projection.dtype, device=dev)
        kv_out = torch.empty((2, total_rows, kv_size), dtype=projection.dtype, device=dev).transpose(0, 1)
        k_out, v_out = kv_out[:, 0], kv_out[:, 1]
    else:
        q_out = kv_out = None
        k_out = v_out = flat_gate

    if fuse_main_c8_query:
        q_codes = torch.empty((num_live_tokens, num_q_heads, head_size), dtype=torch.int8, device=dev)
        q_scales = torch.empty((num_live_tokens, num_q_heads), dtype=torch.float32, device=dev)
        c8_q_out: tuple[torch.Tensor, torch.Tensor] | None = (q_codes, q_scales)
    else:
        q_codes = q_scales = flat_gate
        c8_q_out = None

    pad_heads = qli_padded_query_heads(index_num_q_heads)
    if fp8_index:
        qli_c = torch.empty((num_live_tokens, index_num_q_heads, index_head_size), dtype=torch.uint8, device=dev)
        qli_s = torch.empty((num_live_tokens, index_num_q_heads), dtype=torch.float32, device=dev)
        qli_w = flat_gate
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
        qli_c = qli_s = qli_w = flat_gate
        qli_out = None

    iq_view = (
        index_projection[:, :iq_size] if index_projection is not None else projection[:, main_w : main_w + iq_size]
    )
    raw_view = (
        index_projection[:, iq_size : iq_size + index_head_size]
        if index_projection is not None
        else projection[:, main_w + iq_size : main_w + iq_size + index_head_size]
    )
    k_work_c = k_work_metadata.contiguous()
    if fp8_scale_cache is not None:
        comp_k, comp_s = compressed_cache.view(torch.uint8), fp8_scale_cache
    else:
        comp_k, comp_s = qsa_int8_c8_indexer_cache_views(compressed_cache)
    rope_arg = rope_position_cache if rope_position_cache is not None else compressor_state_cache
    pos_s = 0 if (positions.ndim == 1 or positions.shape[0] == 1) else positions.stride(0)
    cores = get_qsa_c8_vector_cores()
    q_dst = q_out if q_out is not None else flat_gate

    if total_rows <= _SMALL_BATCH_MAX_ROWS:
        _qsa_c8_prepare_small_kernel[(min(cores, max(total_rows, k_work_c.shape[0], 1)),)](
            projection,
            iq_view,
            raw_view,
            q_weight,
            k_weight,
            index_q_weight,
            index_k_weight,
            cos_sin,
            positions,
            q_dst,
            k_out,
            v_out,
            flat_gate,
            q_codes,
            q_scales,
            kc_view,
            vc_view,
            ks_view,
            v_scale_flat,
            slots_flat,
            qli_c,
            qli_s,
            qli_w,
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
            total_rows,
            num_live_tokens,
            num_store,
            k_work_c.shape[0],
            num_reqs,
            compressor_state_cache.shape[0],
            comp_k.shape[0] * comp_k.shape[1],
            main_cap,
            pos_s,
            cos_sin.shape[0],
            cos_sin.stride(0),
            iq_view.stride(0),
            raw_view.stride(0),
            *kc_s,
            *vc_s,
            *ks_s,
            compressor_state_cache.stride(0),
            compressor_state_cache.stride(1),
            rope_arg.stride(0),
            rope_arg.stride(1),
            compressor_state_table.stride(0),
            comp_k.stride(0),
            comp_s.stride(0),
            comp_s.stride(1),
            NUM_Q_HEADS=num_q_heads,
            NUM_KV_HEADS=num_kv_heads,
            NUM_INDEX_Q_HEADS=index_num_q_heads,
            PADDED_HEADS=pad_heads,
            INPUT_ROW_SIZE=projection.shape[1],
            MAIN_EPS=main_eps,
            INDEX_EPS=index_q_eps,
            INDEX_K_EPS=index_k_eps,
            STATE_SIZE=compressor_state_cache.shape[1],
            LOAD_ROPE=rope_position_cache is not None,
            SINGLE_AXIS=pos_s == 0,
            MAIN_PAGE=main_page,
            COMP_PAGE=comp_k.shape[1],
            WRITE_BF16_QKV=write_bf16_qkv,
            FUSE_QLI_Q=fuse_qli_query,
            FUSE_MAIN_Q=fuse_main_c8_query,
            FUSE_KV_STORE=fuse_kv,
            FP8_INDEX=fp8_index,
            SCALE_MIN=INT8_C8_SCALE_MIN,
            num_warps=1,
        )
        return q_out, kv_out, c8_q_out, qli_out

    launch_qsa_main_q_gate(
        projection,
        q_weight,
        cos_sin,
        positions,
        q_dst,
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
            projection,
            k_weight,
            cos_sin,
            positions,
            k_out,
            v_out,
            kc_view,
            vc_view,
            ks_view,
            v_scale_flat,
            slots_flat,
            total_rows,
            num_store,
            main_cap,
            pos_s,
            kc_s,
            vc_s,
            ks_s,
            num_q_heads,
            num_kv_heads,
            main_eps,
            main_page,
            ks_contig_token,
            write_bf16_qkv,
            fuse_kv,
            cores,
        )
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
    return q_out, kv_out, c8_q_out, qli_out


__all__ = ["try_qsa_c8_prepare"]
