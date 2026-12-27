# SPDX-License-Identifier: Apache-2.0
"""Fused Qwen4Exp INT8 C8 QSA pre-indexer, main QKV/Gate, and C8 KV cache coordinator."""

from __future__ import annotations

import torch
from vllm.triton_utils import HAS_TRITON

from vllm_ascend.models.qwen4_exp.c8_formats import INT8_C8_SCALE_BYTES, qsa_int8_c8_indexer_cache_views
from vllm_ascend.ops.triton.qwen4_exp.prepare_qli_query import QLI_V2_MAX_QUERY_HEADS, qli_padded_query_heads
from vllm_ascend.ops.triton.qwen4_exp.qsa_c8_idx_k_compress import launch_qsa_idx_k_compress
from vllm_ascend.ops.triton.qwen4_exp.qsa_c8_main_kv import launch_qsa_main_kv_c8
from vllm_ascend.ops.triton.qwen4_exp.qsa_c8_main_q_gate import (
    QSA_COMPRESS_RATIO,
    QSA_INDEX_HEAD_DIM,
    QSA_MAIN_HEAD_DIM,
    QSA_ROPE_DIM,
    get_qsa_c8_vector_cores,
    launch_qsa_main_q_gate,
)
from vllm_ascend.ops.triton.qwen4_exp.qsa_c8_qli_query import launch_qsa_qli_query
from vllm_ascend.ops.triton.qwen4_exp.qsa_layout import GBSA_PAGE_SIZE, resolve_qsa_kv_layout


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
    """Validate and launch the 4 single-responsibility INT8 C8 QSA preparation operators, or return None."""
    dev = projection.device
    total_rows = projection.shape[0]
    q_size, kv_size = num_q_heads * head_size, num_kv_heads * head_size
    iq_size = index_num_q_heads * index_head_size
    main_w = 2 * q_size + 2 * kv_size
    exp_w = main_w if index_projection is not None else main_w + iq_size + index_head_size
    num_reqs = query_start_loc.numel() - 1
    int_dtypes = (torch.int32, torch.int64)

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
        v_scale_flat = main_v_scale.contiguous().reshape(-1)
        num_store = min(num_live_tokens, slots_flat.shape[0])
        main_page = kc_view.shape[1]
        main_cap = kc_view.shape[0] * main_page
        kc_s = (kc_view.stride(0), kc_view.stride(1), kc_view.stride(2))
        vc_s = (vc_view.stride(0), vc_view.stride(1), vc_view.stride(2))
        ks_s = (ks_view.stride(0), ks_view.stride(1), ks_view.stride(2))
    else:
        kc_view = vc_view = ks_view = v_scale_flat = slots_flat = flat_gate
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
    if fuse_qli_query:
        qli_c = torch.empty((num_live_tokens, pad_heads, index_head_size), dtype=torch.int8, device=dev)
        qli_s = torch.empty((num_live_tokens, pad_heads), dtype=torch.float16, device=dev)
        qli_w = torch.empty_like(qli_s)
        qli_out: tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None = (qli_c, qli_s, qli_w)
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
    comp_k, comp_s = qsa_int8_c8_indexer_cache_views(compressed_cache)
    rope_arg = rope_position_cache if rope_position_cache is not None else compressor_state_cache
    pos_s = 0 if (positions.ndim == 1 or positions.shape[0] == 1) else positions.stride(0)
    cores = get_qsa_c8_vector_cores()
    q_dst = q_out if q_out is not None else flat_gate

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
            cores,
        )
    return q_out, kv_out, c8_q_out, qli_out


__all__ = ["try_qsa_c8_prepare"]
