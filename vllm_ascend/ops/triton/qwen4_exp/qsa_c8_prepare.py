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
from vllm_ascend.ops.triton.qwen4_exp.prepare_qli_query import (
    QLI_V2_MAX_QUERY_HEADS,
    qli_padded_query_heads,
)
from vllm_ascend.ops.triton.qwen4_exp.qsa_c8_idx_k_compress import (
    _compress_and_commit_idx_k_work_item,
    launch_qsa_idx_k_compress,
)
from vllm_ascend.ops.triton.qwen4_exp.qsa_c8_main_kv import (
    _quantize_c8_kv_tile,
    launch_qsa_main_kv_c8,
)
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

# Decode and small prefill batches (<= 256 tokens) fit 1-token working sets under 48 KB UB and avoid
# multi-kernel launch overhead by running the single-launch kernel below.
_SMALL_BATCH_MAX_ROWS = 256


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
        "rotary_cache_rows",
        "rotary_cache_stride",
        "stride_iq_row",
        "stride_raw_row",
        "stride_kc_page",
        "stride_kc_token",
        "stride_kc_head",
        "stride_vc_page",
        "stride_vc_token",
        "stride_vc_head",
        "stride_ks_page",
        "stride_ks_token",
        "stride_ks_head",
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
    rotary_cache_rows,
    rotary_cache_stride,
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
    compressed_stride_block,
    compressed_stride_token,
    compressed_scale_stride_block,
    compressed_scale_stride_token,
    NUM_Q_HEADS: tl.constexpr,
    NUM_KV_HEADS: tl.constexpr,
    NUM_INDEX_Q_HEADS: tl.constexpr,
    PADDED_INDEX_Q_HEADS: tl.constexpr,
    INPUT_ROW_SIZE: tl.constexpr,
    MAIN_EPS: tl.constexpr,
    INDEX_EPS: tl.constexpr,
    INDEX_K_EPS: tl.constexpr,
    COMPRESSOR_STATE_SIZE: tl.constexpr,
    LOAD_ROPE_POSITIONS: tl.constexpr,
    SINGLE_POS_AXIS: tl.constexpr,
    MAIN_PAGE_SIZE: tl.constexpr,
    COMPRESSED_PAGE_SIZE: tl.constexpr,
    WRITE_BF16_QKV: tl.constexpr,
    FUSE_QLI_QUERY: tl.constexpr,
    FUSE_MAIN_C8_QUERY: tl.constexpr,
    FUSE_MAIN_C8_KV_STORE: tl.constexpr,
    SCALE_MIN: tl.constexpr,
    HEAD_SIZE: tl.constexpr = QSA_MAIN_HEAD_DIM,
    INDEX_HEAD_SIZE: tl.constexpr = QSA_INDEX_HEAD_DIM,
    ROPE_DIM: tl.constexpr = QSA_ROPE_DIM,
    COMPRESS_RATIO: tl.constexpr = QSA_COMPRESS_RATIO,
    QLI_HEAD_WEIGHT: tl.constexpr = QSA_QLI_HEAD_WEIGHT,
    QUANT_MAX: tl.constexpr = QSA_QUANT_MAX,
    VALUE_MIN: tl.constexpr = QSA_VALUE_MIN,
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
        vs_2d = (
            tl.load(main_v_scale_ptr + tl.arange(0, KV_SIZE)).to(tl.float32).reshape(NUM_KV_HEADS, HEAD_SIZE)
            if FUSE_MAIN_C8_KV_STORE
            else tl.zeros((NUM_KV_HEADS, HEAD_SIZE), dtype=tl.float32)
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
                p0, p1, p2, cos_sin_ptr, rotary_cache_rows, rotary_cache_stride, HALF_ROPE_DIM, SINGLE_POS_AXIS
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
                        pg = ms // MAIN_PAGE_SIZE
                        pt = ms % MAIN_PAGE_SIZE
                        kq1, vq1, ksc1 = _quantize_c8_kv_tile(
                            k_norm,
                            in_v.reshape(NUM_KV_HEADS, HEAD_SIZE),
                            vs_2d,
                            QUANT_MAX,
                            VALUE_MIN,
                            SCALE_MIN,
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
                    iqi8_1, iqsc1 = _rmsnorm_mrope_quantize_qli_query(
                        iq1,
                        idx_q_w,
                        ch,
                        sh,
                        NUM_INDEX_Q_HEADS,
                        INDEX_HEAD_SIZE,
                        HALF_ROPE_DIM,
                        INDEX_EPS,
                        QUANT_MAX,
                        SCALE_MIN,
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
        or head_size != QSA_MAIN_HEAD_DIM
        or index_head_size != QSA_INDEX_HEAD_DIM
        or rope_dim != QSA_ROPE_DIM
        or compress_ratio != QSA_COMPRESS_RATIO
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
    compress_ratio: int = QSA_COMPRESS_RATIO,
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
        kc_strides: tuple[int, int, int] = (kc_view.stride(0), kc_view.stride(1), kc_view.stride(2))
        vc_strides: tuple[int, int, int] = (vc_view.stride(0), vc_view.stride(1), vc_view.stride(2))
        ks_strides: tuple[int, int, int] = (ks_view.stride(0), ks_view.stride(1), ks_view.stride(2))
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
    core_num = get_qsa_c8_vector_cores()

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
            cos_sin.shape[0],
            cos_sin.stride(0),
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
            compressed_key_cache.stride(0),
            compressed_key_cache.stride(1),
            compressed_scale_cache.stride(0),
            compressed_scale_cache.stride(1),
            NUM_Q_HEADS=num_q_heads,
            NUM_KV_HEADS=num_kv_heads,
            NUM_INDEX_Q_HEADS=index_num_q_heads,
            PADDED_INDEX_Q_HEADS=padded_index_heads,
            INPUT_ROW_SIZE=projection.shape[1],
            MAIN_EPS=main_eps,
            INDEX_EPS=index_q_eps,
            INDEX_K_EPS=index_k_eps,
            COMPRESSOR_STATE_SIZE=compressor_state_cache.shape[1],
            LOAD_ROPE_POSITIONS=rope_position_cache is not None,
            SINGLE_POS_AXIS=pos_stride_axis == 0,
            MAIN_PAGE_SIZE=main_page_size,
            COMPRESSED_PAGE_SIZE=compressed_key_cache.shape[1],
            WRITE_BF16_QKV=write_bf16_qkv,
            FUSE_QLI_QUERY=fuse_qli_query,
            FUSE_MAIN_C8_QUERY=fuse_main_c8_query,
            FUSE_MAIN_C8_KV_STORE=fuse_main_c8_kv,
            SCALE_MIN=INT8_C8_SCALE_MIN,
            num_warps=1,
        )
        return q_output, kv_output, c8_query_out, qli_out

    launch_qsa_main_q_gate(
        projection,
        q_weight,
        cos_sin,
        positions,
        q_output if q_output is not None else flat_gate,
        flat_gate,
        total_rows=total_rows,
        pos_stride_axis=pos_stride_axis,
        num_q_heads=num_q_heads,
        main_eps=main_eps,
        write_bf16_qkv=write_bf16_qkv,
        core_num=core_num,
    )
    launch_qsa_main_kv_c8(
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
        total_rows=total_rows,
        num_store_rows=num_store_rows,
        main_capacity=main_capacity,
        pos_stride_axis=pos_stride_axis,
        kc_strides=kc_strides,
        vc_strides=vc_strides,
        ks_strides=ks_strides,
        num_q_heads=num_q_heads,
        num_kv_heads=num_kv_heads,
        main_eps=main_eps,
        main_page_size=main_page_size,
        ks_contig_token=ks_contig_token,
        write_bf16_qkv=write_bf16_qkv,
        fuse_main_c8_kv=fuse_main_c8_kv,
        core_num=core_num,
    )
    if fuse_qli_query and num_live_tokens > 0:
        launch_qsa_qli_query(
            iq_view,
            index_q_weight,
            cos_sin,
            positions,
            qli_codes,
            qli_scales,
            qli_weights,
            num_live_tokens=num_live_tokens,
            pos_stride_axis=pos_stride_axis,
            index_num_q_heads=index_num_q_heads,
            padded_index_heads=padded_index_heads,
            index_q_eps=index_q_eps,
            core_num=core_num,
        )
    if k_work_contig.shape[0] > 0:
        launch_qsa_idx_k_compress(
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
            num_live_tokens=num_live_tokens,
            num_requests=num_requests,
            pos_stride_axis=pos_stride_axis,
            index_k_eps=index_k_eps,
            load_rope_positions=rope_position_cache is not None,
            core_num=core_num,
        )
    return q_output, kv_output, c8_query_out, qli_out


__all__ = ["try_qsa_c8_prepare"]
