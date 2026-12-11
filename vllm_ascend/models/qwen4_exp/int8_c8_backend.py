# SPDX-License-Identifier: Apache-2.0
"""A2/A3 INT8 C8 backend implementation for Qwen3.8 QSA.

In the unified 3-layer C8 architecture:
- Format contracts (`QSAInt8C8Spec`, `QSAStaticInt8VParameters`,
  `qsa_int8_c8_indexer_cache_views`) and hybrid slab layout (`cache_config.py`)
  are owned by Layer 1/2.
- This module implements the A2/A3 INT8 C8 cache-store, native INT8 GBSA
  attention (`GBSAQuantMode.INT8_QK_DYNAMIC_V_STATIC`), short-prefill grouping,
  and pre-forward INT8 QLI-v2 schedule preparation.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import torch
from vllm.utils.math_utils import cdiv

from vllm_ascend.device.hardware_profile import HardwareCapability, get_current_hardware_profile
from vllm_ascend.ops.gbsa import (
    GBSAQuantMode,
    generic_block_sparse_attention,
    generic_block_sparse_attention_metadata,
)
from vllm_ascend.ops.triton.qwen4_exp.c8 import (
    qli_padded_query_heads,
    quantize_qsa_query,
    store_qsa_c8_kv_rows,
    store_qsa_c8_rows,
)
from vllm_ascend.ops.triton.qwen4_exp.gbsa_input_preparation import prepare_qsa_gbsa_inputs

from .attention_dispatch import QSARequestPlan
from .gbsa import GBSA_COMPRESS_RATIO, GBSA_PAGE_SIZE

INT8_C8_PROBABILITY_QUANT_SCALE = 127.0
_MIN_GROUPED_QUERY_TOKENS = 512
_MAX_GROUPED_KV_TOKENS = 10 * 1024
_ZERO_SCALARS: dict[tuple[torch.dtype, torch.device], torch.Tensor] = {}


def _zero_scalar(dtype: torch.dtype, device: torch.device) -> torch.Tensor:
    key = (dtype, device)
    zero = _ZERO_SCALARS.get(key)
    if zero is None:
        zero = torch.zeros((), dtype=dtype, device=device)
        _ZERO_SCALARS[key] = zero
    return zero


def _tensor_storage_signature(tensor: torch.Tensor) -> tuple[int, int, tuple[int, ...], tuple[int, ...], torch.dtype]:
    return (
        int(tensor.data_ptr()),
        int(tensor.storage_offset()),
        tuple(tensor.shape),
        tuple(tensor.stride()),
        tensor.dtype,
    )


def int8_c8_prefill_kv_length(
    request_plan: QSARequestPlan | None,
    tokens: int,
    lengths_cpu: torch.Tensor | None,
) -> int | None:
    """Return grouped KV upper bound for A2/A3 short prefill chunks, or None."""
    if (
        request_plan is None
        or len(request_plan.requests) != 1
        or lengths_cpu is None
        or lengths_cpu.device.type != "cpu"
    ):
        return None
    request = request_plan.requests[0]
    kv_length = int(lengths_cpu[request.request_index])
    if (
        request.is_prefill
        and request.query_start == 0
        and request.query_end == tokens
        and _MIN_GROUPED_QUERY_TOKENS <= tokens <= kv_length <= _MAX_GROUPED_KV_TOKENS
    ):
        return kv_length
    return None


def store_qsa_int8_c8_kv_rows(
    key_cache: torch.Tensor,
    value_cache: torch.Tensor,
    key_scales: torch.Tensor,
    slot_mapping: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    v_scale: torch.Tensor,
) -> None:
    """Quantize and store dynamic INT8 K (with FP32 scale) and static per-channel INT8 V."""
    store_qsa_c8_kv_rows(key_cache, value_cache, key_scales, slot_mapping, key, value, v_scale)


def store_qsa_int8_c8_indexer_rows(
    compressed_cache: torch.Tensor,
    slot_mapping: torch.Tensor,
    normalized_keys: torch.Tensor,
) -> None:
    """Quantize and store compressed indexer keys + FP16 scales into an INT8 page."""
    store_qsa_c8_rows(compressed_cache, slot_mapping, normalized_keys)


def qsa_int8_c8_attention(
    query: torch.Tensor,
    key_cache: torch.Tensor,
    value_cache: torch.Tensor,
    compact_indices: torch.Tensor,
    block_table: torch.Tensor,
    token_to_req: torch.Tensor,
    logical_positions: torch.Tensor,
    seq_lens: torch.Tensor,
    output: torch.Tensor,
    v_scale: torch.Tensor,
    p_scale: torch.Tensor,
    *,
    key_scales: torch.Tensor,
    prefill_kv_length: int | None = None,
    prepared_metadata: torch.Tensor | None = None,
    query_start_loc: torch.Tensor | None = None,
    max_query_len: int | None = None,
    saved_row_lengths: bool = False,
    used_q: torch.Tensor | None = None,
    has_visible: torch.Tensor | None = None,
) -> torch.Tensor:
    """Execute A2/A3 native INT8 GBSA (`GBSAQuantMode.INT8_QK_DYNAMIC_V_STATIC`, mode 7)."""
    if query.ndim != 3 or query.dtype != torch.bfloat16 or output.shape != query.shape or output.dtype != query.dtype:
        raise ValueError("QSA C8 attention requires matching BF16 [tokens,heads,dim] query/output")
    if key_cache.ndim != 4 or key_cache.shape != value_cache.shape or key_cache.shape[1] != GBSA_PAGE_SIZE:
        raise ValueError("QSA C8 attention requires matching 128-token K/V pages")
    pages, _, heads, dim = key_cache.shape
    if (
        key_cache.dtype != torch.int8
        or value_cache.dtype != torch.int8
        or key_scales.shape != (pages, heads, GBSA_PAGE_SIZE)
        or key_scales.dtype != torch.float32
        or key_scales.device != key_cache.device
        or not key_scales[0].is_contiguous()
    ):
        raise ValueError("QSA C8 GBSA requires INT8 cache and page-dense FP32 [pages,heads,128] K scales")
    if not heads or query.shape[-1] != dim or query.shape[1] % heads:
        raise ValueError("QSA C8 attention has incompatible query/KV heads")
    if compact_indices.ndim != 2 or not 3 < compact_indices.shape[1] <= 515:
        raise ValueError("QSA C8 requires at most 512 compact groups plus three residual columns")
    if compact_indices.shape[0] != query.shape[0] or token_to_req.shape != (query.shape[0],):
        raise ValueError("QSA C8 selection/request mapping must match query rows")
    if logical_positions.shape != token_to_req.shape or block_table.ndim != 2 or not block_table.shape[1]:
        raise ValueError("QSA C8 requires row positions and a nonempty page table")
    if seq_lens.ndim != 1 or not seq_lens.shape[0] or block_table.shape[0] < seq_lens.shape[0]:
        raise ValueError("QSA C8 sequence lengths must match page table requests")
    if v_scale.shape != (heads, query.shape[-1]) or v_scale.dtype != torch.float32 or not v_scale.is_contiguous():
        raise ValueError("QSA native INT8 GBSA requires dense FP32 [KV heads,dim] V scale")
    if p_scale.shape != (1,) or p_scale.dtype != torch.float32 or not p_scale.is_contiguous():
        raise ValueError("QSA native INT8 GBSA requires one FP32 P quantization factor")
    if not query.shape[0]:
        output.zero_()
        return output
    requests = seq_lens.shape[0]
    block_table = block_table[:requests]
    if prefill_kv_length is not None:
        if requests != 1:
            raise ValueError("Grouped QSA C8 prefill requires one request")
        block_table = block_table[:, : cdiv(prefill_kv_length, GBSA_PAGE_SIZE)].contiguous()
        query_start_loc = None
    request_layout = query_start_loc is not None
    if request_layout:
        if query_start_loc.shape != (requests + 1,):
            raise ValueError("QSA C8 GBSA needs one query boundary per request plus the final offset")
        if query_start_loc.dtype != torch.int64:
            raise ValueError("QSA C8 GBSA query boundaries must be int64")
        if query_start_loc.device != query.device:
            raise ValueError("QSA C8 GBSA query boundaries must match query device")
    groups, counts, visible, cu_q, row_table = prepare_qsa_gbsa_inputs(
        compact_indices,
        logical_positions,
        seq_lens,
        token_to_req,
        block_table,
        heads,
        query_start_loc,
        **({"saved_row_lengths": True} if saved_row_lengths else {}),
    )
    max_seqlen_q = 1
    if prefill_kv_length is not None:
        max_seqlen_q = query.shape[0]
        cu_q = cu_q[::max_seqlen_q].contiguous()
        visible = seq_lens
        row_table = block_table
    elif request_layout:
        max_seqlen_q = max(int(max_query_len), 1) if max_query_len is not None else 1
    if used_q is None and request_layout:
        used_q = torch.minimum(cu_q.diff().to(torch.int32), visible)
    elif not request_layout:
        used_q = None
    common = dict(
        seqused_q=used_q,
        layout_q="TND",
        layout_kv="PA_BBND",
        layout_sparse_pattern=4,
        mask_mode=1,
        quant_mode=GBSAQuantMode.INT8_QK_DYNAMIC_V_STATIC,
        softmax_precision=0,
        residual_block_mode=1,
        is_consistent_topk=False,
    )
    codes_q, scales_q = quantize_qsa_query(query)
    metadata = prepared_metadata if prefill_kv_length is None else None
    if metadata is None:
        metadata = generic_block_sparse_attention_metadata(
            groups,
            counts,
            query.shape[1],
            heads,
            query.shape[-1],
            [1, GBSA_COMPRESS_RATIO],
            max_seqlen_q=max_seqlen_q,
            max_seqlen_kv=row_table.shape[1] * GBSA_PAGE_SIZE,
            cu_seqlens_q=cu_q,
            seqused_kv=visible,
            **common,
        )
    result, _ = generic_block_sparse_attention(
        codes_q,
        key_cache,
        value_cache,
        groups,
        counts,
        [1, GBSA_COMPRESS_RATIO],
        metadata=metadata,
        q_dequant_scale=scales_q,
        k_dequant_scale=key_scales,
        v_dequant_scale=v_scale,
        p_quant_scale=p_scale,
        attention_out_dtype=query.dtype,
        block_table=row_table,
        softmax_scale=query.shape[-1] ** -0.5,
        cu_seqlens_q=cu_q,
        seqused_kv=visible,
        **common,
    )
    if request_layout and has_visible is not None:
        output.copy_(result)
        return output
    if has_visible is not None:
        mask = has_visible
    elif request_layout:
        req_idx = token_to_req.to(torch.int64)
        req_idx = torch.where(req_idx < 0, req_idx + requests, req_idx)
        mask = ((logical_positions >= 0) & (visible[req_idx] > 0)).view(-1, 1, 1)
    else:
        mask = (visible > 0 if prefill_kv_length is None else counts[0] > 0).view(-1, 1, 1)
    torch.where(mask, result, _zero_scalar(result.dtype, result.device), out=output)
    return output


def prepare_int8_qli_schedule(
    layer: Any,
    metadata: Any,
    *,
    full_graph: bool,
    prepared_this_step: dict[tuple[object, ...], Any],
    persist_metadata: Callable[[tuple[object, ...], torch.Tensor], torch.Tensor] | None = None,
) -> None:
    """Pre-build A3 INT8 QuantLightningIndexerV2 metadata outside captured forward."""
    if not get_current_hardware_profile().supports(HardwareCapability.INT8_QLI_V2_REQUEST_BATCHED_DECODE):
        return
    if getattr(metadata, "pcp_context", None) is not None:
        return
    rows = int(metadata.token_to_req.shape[0]) if full_graph else int(metadata.num_actual_tokens)
    if rows <= 0:
        return
    requests = int(metadata.seq_lens.shape[0])
    if requests <= 0 or metadata.block_table.shape[0] < requests:
        return
    key_cache = layer.indexer.compressed_key_cache.kv_cache
    if key_cache.ndim != 4 or not key_cache.numel():
        return
    lengths = metadata.seq_lens[:requests]
    query_start_loc = metadata.query_start_loc[: requests + 1]
    compress_ratio = int(layer.indexer.compress_ratio)
    if compress_ratio != GBSA_COMPRESS_RATIO:
        raise ValueError("QSA prepared INT8 QLI metadata requires compression ratio 4")
    head_dim = int(layer.indexer.index_head_dim)
    block_topk = int(layer.indexer.token_topk // compress_ratio)
    num_heads_q = qli_padded_query_heads(int(layer.indexer.index_n_heads))
    max_seqlen_q = (
        int(getattr(metadata, "decode_query_len", 0) or 0)
        if getattr(metadata, "num_prefills", None) == 0
        else int(getattr(metadata, "max_query_len", 0) or 0)
    )
    if max_seqlen_q < 1:
        max_seqlen_q = min(max(int(getattr(metadata, "max_query_len", 1) or 1), 1), rows)
    # The table addresses physical kernel pages, which may split each manager block.
    max_seqlen_k = int(metadata.block_table.shape[1]) * int(key_cache.shape[1])
    signature = (
        "qsa_int8_qli_v2",
        num_heads_q,
        head_dim,
        block_topk,
        requests,
        rows,
        max_seqlen_q,
        max_seqlen_k,
        _tensor_storage_signature(lengths),
        _tensor_storage_signature(query_start_loc),
    )
    cached = prepared_this_step.get(signature)
    if cached is not None:
        metadata.qsa_lightning_v2_metadata, metadata.qsa_c8_qli_inputs = cached
        return
    cu_q = query_start_loc.clamp_max(rows)
    seq_k = lengths.floor_divide(compress_ratio)
    res_k = lengths.remainder(compress_ratio)
    try:
        import _liv2_4head_ext

        generated = _liv2_4head_ext.npu_quant_lightning_indexer_v2_metadata_4head(
            num_heads_q,
            1,
            head_dim,
            block_topk,
            2,
            cu_q,
            None,
            None,
            seq_k,
            res_k,
            requests,
            max_seqlen_q,
            max_seqlen_k,
            "TND",
            "PA_BBND",
            3,
            compress_ratio,
        )
    except ImportError:
        generated = torch.ops._C_ascend.npu_quant_lightning_indexer_v2_metadata(
            num_heads_q=num_heads_q,
            num_heads_k=1,
            head_dim=head_dim,
            topk=block_topk,
            batch_size=requests,
            max_seqlen_q=max_seqlen_q,
            max_seqlen_k=max_seqlen_k,
            cu_seqlens_q=cu_q,
            seqused_k=seq_k,
            cmp_residual_k=res_k,
            mask_mode=3,
            cmp_ratio=compress_ratio,
            quant_mode=2,
            layout_q="TND",
            layout_k="PA_BBND",
        )
    prepared = persist_metadata(signature, generated) if persist_metadata is not None else generated
    if persist_metadata is not None:
        cu_q = persist_metadata((*signature, "cu_q"), cu_q)
        seq_k = persist_metadata((*signature, "seq_k"), seq_k)
        res_k = persist_metadata((*signature, "res_k"), res_k)
    qli_inputs = (cu_q, seq_k, res_k)
    metadata.qsa_lightning_v2_metadata = prepared
    metadata.qsa_c8_qli_inputs = qli_inputs
    prepared_this_step[signature] = (prepared, qli_inputs)


__all__ = [
    "INT8_C8_PROBABILITY_QUANT_SCALE",
    "int8_c8_prefill_kv_length",
    "prepare_int8_qli_schedule",
    "qsa_int8_c8_attention",
    "store_qsa_int8_c8_indexer_rows",
    "store_qsa_int8_c8_kv_rows",
]
