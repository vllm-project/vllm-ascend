# SPDX-License-Identifier: Apache-2.0
"""QSA INT8 C8 cache-store, GBSA, and QuantLightningIndexerV2 backend for Ascend A2/A3."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import torch

from vllm_ascend.ops.triton.qwen4_exp.c8 import (
    qli_padded_query_heads,
    store_qsa_c8_kv_rows,
    store_qsa_c8_rows,
)

from .attention_dispatch import QSARequestPlan
from .gbsa import GBSA_COMPRESS_RATIO, GBSA_PAGE_SIZE, qsa_gbsa_attention
from .lightning_indexer import _tensor_storage_signature, request_batched_decode_width

INT8_C8_PROBABILITY_QUANT_SCALE = 127.0


def int8_c8_prefill_kv_length(
    request_plan: QSARequestPlan | None,
    tokens: int,
    lengths_cpu: torch.Tensor | None,
) -> int | None:
    """Return grouped KV upper bound for A2/A3 short prefill chunks, or None."""
    if (
        request_plan is None
        or request_plan.decode_spans
        or len(request_plan.requests) != 1
        or not (512 <= tokens <= 10240)
        or lengths_cpu is None
        or lengths_cpu.numel() < 1
    ):
        return None
    kv_len = int(lengths_cpu[0].item())
    return kv_len if tokens <= kv_len <= 10240 else None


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
    store_qsa_c8_rows(compressed_cache, slot_mapping, normalized_keys, indexer=True)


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
    layer: Any = None,
    attn_metadata: Any = None,
) -> torch.Tensor:
    """Execute A2/A3 native INT8 GBSA (`quant_mode=7`)."""
    if attn_metadata is not None and getattr(attn_metadata, "qsa_idle_eager", False):
        return output
    num_tokens = query.shape[0]
    reuse_selection = bool(layer is not None and getattr(getattr(layer, "indexer", None), "skip_topk", False))
    saved_row_lengths = (
        reuse_selection
        and attn_metadata is not None
        and getattr(attn_metadata, "max_query_len", 0) == 1
        and num_tokens == block_table.shape[0]
    )
    prepared = (
        getattr(attn_metadata, "qsa_c8_gbsa_metadata", None)
        if attn_metadata is not None
        and not reuse_selection
        and getattr(attn_metadata, "qsa_c8_gbsa_rows", num_tokens) == num_tokens
        else None
    )
    used_q: torch.Tensor | None = None
    has_vis: torch.Tensor | None = None
    if saved_row_lengths:
        cu_q: torch.Tensor | None = torch.arange(num_tokens + 1, device=query.device, dtype=torch.int64)
        max_q = 1
    elif prepared is not None:
        cu_q = getattr(attn_metadata, "qsa_request_cu_q", None)
        max_q = max(int(getattr(attn_metadata, "max_query_len", 1) or 1), 1) if cu_q is not None else 1
        used_q = getattr(attn_metadata, "qsa_c8_used_q", None) if cu_q is not None else None
        has_vis = getattr(attn_metadata, "qsa_c8_has_visible", None)
        if has_vis is not None:
            has_vis = has_vis[:num_tokens]
    elif not reuse_selection and attn_metadata is not None and getattr(attn_metadata, "qsa_request_cu_q", None) is not None:
        cu_q = attn_metadata.qsa_request_cu_q
        max_q = max(int(getattr(attn_metadata, "max_query_len", 1) or 1), 1)
    elif prefill_kv_length is not None and num_tokens > 0 and seq_lens.shape[0] == 1:
        cu_q = torch.tensor([0, num_tokens], device=query.device, dtype=torch.int64)
        max_q = num_tokens
    else:
        cu_q = None
        max_q = 1

    return qsa_gbsa_attention(
        query,
        key_cache,
        value_cache,
        compact_indices,
        block_table,
        token_to_req,
        logical_positions,
        seq_lens,
        output,
        prepared,
        query_start_loc=cu_q,
        max_query_len=max_q,
        saved_row_lengths=saved_row_lengths,
        k_scale=key_scales,
        v_scale=v_scale,
        p_scale=p_scale,
        used_q=used_q,
        has_visible=has_vis,
    )


def prepare_int8_qli_schedule(
    layer: Any,
    metadata: Any,
    *,
    full_graph: bool,
    prepared_this_step: dict[tuple[object, ...], Any],
    persist_metadata: Callable[[tuple[object, ...], torch.Tensor], torch.Tensor] | None = None,
) -> None:
    """Pre-build A3 INT8 QuantLightningIndexerV2 decode metadata outside captured forward."""
    live_rows = int(getattr(metadata, "num_actual_tokens", 0) or 0)
    token_to_req = getattr(metadata, "token_to_req", None)
    graph_rows = (
        int(token_to_req.shape[0])
        if full_graph and isinstance(token_to_req, torch.Tensor) and token_to_req.ndim >= 1
        else live_rows
    )
    head_dim = int(layer.indexer.index_head_dim)
    if head_dim != 128:
        raise ValueError("QSA INT8 prepared metadata requires head_dim 128")
    if int(layer.indexer.compress_ratio) != GBSA_COMPRESS_RATIO:
        raise ValueError("QSA prepared metadata requires compression ratio 4")
    width = request_batched_decode_width(metadata, live_rows)
    block_table = getattr(metadata, "block_table", None)
    if (
        width < 1
        or not isinstance(block_table, torch.Tensor)
        or block_table.ndim != 2
        or not block_table.shape[1]
    ):
        return
    compressed_cache = getattr(layer.indexer, "compressed_key_cache", None)
    kv_cache = getattr(compressed_cache, "kv_cache", None)
    states = (
        int(kv_cache.shape[1])
        if isinstance(kv_cache, torch.Tensor) and kv_cache.ndim >= 2
        else int(getattr(metadata, "storage_block_size", GBSA_PAGE_SIZE // GBSA_COMPRESS_RATIO))
    )
    max_seqlen_k = int(block_table.shape[1] * states)
    num_heads_q = qli_padded_query_heads(int(layer.indexer.index_n_heads))
    block_topk = int(layer.indexer.token_topk // layer.indexer.compress_ratio)
    requests = int(metadata.seq_lens.shape[0])
    lengths = metadata.seq_lens[:requests]
    query_start_loc = metadata.query_start_loc[: requests + 1]
    field = "qsa_c8_lightning_v2_metadata"
    buf_key: tuple[object, ...] = (
        field,
        num_heads_q,
        head_dim,
        block_topk,
        requests,
        live_rows,
        graph_rows,
        width,
        max_seqlen_k,
    )
    signature = (
        *buf_key,
        _tensor_storage_signature(lengths),
        _tensor_storage_signature(query_start_loc),
    )
    prepared = prepared_this_step.get(signature)
    if prepared is not None:
        setattr(metadata, field, prepared)
        metadata.qsa_c8_qli_inputs = prepared_this_step.get(("qli_inputs", *signature))
        return

    import cann_ops_transformer  # noqa: F401

    cu_q_clamped = query_start_loc.clamp_max(live_rows)
    compressed_lengths = lengths.floor_divide(GBSA_COMPRESS_RATIO)
    residual_lengths = lengths.remainder(GBSA_COMPRESS_RATIO)
    common = dict(
        cu_seqlens_q=cu_q_clamped,
        seqused_k=compressed_lengths,
        cmp_residual_k=residual_lengths,
        layout_q="TND",
        layout_k="PA_BBND",
        mask_mode=3,
        cmp_ratio=GBSA_COMPRESS_RATIO,
    )
    generated = torch.ops.cann_ops_transformer.quant_lightning_indexer_metadata(
        num_heads_q,
        1,
        head_dim,
        block_topk,
        2,
        batch_size=requests,
        max_seqlen_q=width,
        max_seqlen_k=max_seqlen_k,
        **common,
    )
    if persist_metadata is not None and full_graph:
        prepared = persist_metadata(buf_key, generated)
        qli_inputs = (
            persist_metadata(("qli_cu_q", graph_rows, requests), cu_q_clamped),
            persist_metadata(("qli_seq_k", graph_rows, requests), compressed_lengths),
            persist_metadata(("qli_res_k", graph_rows, requests), residual_lengths),
        )
    else:
        prepared = persist_metadata(signature, generated) if persist_metadata is not None else generated
        qli_inputs = (cu_q_clamped, compressed_lengths, residual_lengths)
    setattr(metadata, field, prepared)
    metadata.qsa_c8_qli_inputs = qli_inputs
    prepared_this_step[signature] = prepared
    prepared_this_step[("qli_inputs", *signature)] = qli_inputs


__all__ = [
    "INT8_C8_PROBABILITY_QUANT_SCALE",
    "int8_c8_prefill_kv_length",
    "prepare_int8_qli_schedule",
    "qsa_int8_c8_attention",
    "store_qsa_int8_c8_indexer_rows",
    "store_qsa_int8_c8_kv_rows",
]
