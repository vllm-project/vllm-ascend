# Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
#
"""Unified LightningIndexerV2 adapter for Qwen3.8 QSA (BF16, A5 FP8 E4M3, A2/A3 INT8)."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any, Protocol, cast

import torch
from vllm.config import CUDAGraphMode
from vllm.forward_context import get_forward_context, is_forward_context_available
from vllm.utils.torch_utils import canonicalize_singleton_dim_strides

from vllm_ascend.device.hardware_profile import HardwareCapability, get_current_hardware_profile
from vllm_ascend.models.qwen4_exp.capabilities import use_qsa_hotpath
from vllm_ascend.ops.triton.qwen4_exp.lightning_v2_prepare import prepare_qsa_lightning_v2_inputs
from vllm_ascend.ops.triton.qwen4_exp.prepare_qli_metadata_inputs import prepare_qli_metadata_inputs
from vllm_ascend.ops.triton.qwen4_exp.prepare_qli_query import prepare_qli_query
from vllm_ascend.ops.triton.qwen4_exp.qsa import pack_qsa_group_indices_npu, quantize_qsa_indexer_rows

from .c8_formats import QSAIndexerFormat, qsa_int8_c8_indexer_cache_views

_HEAD_DIM = 128
_QLI_METADATA_CACHE_KEY = "_qsa_int8_qli_v2_metadata_cache"


def _tensor_storage_signature(tensor: torch.Tensor) -> tuple[int, int, tuple[int, ...], tuple[int, ...], torch.dtype]:
    return (
        int(tensor.data_ptr()),
        int(tensor.storage_offset()),
        tuple(tensor.shape),
        tuple(tensor.stride()),
        tensor.dtype,
    )


def quantize_indexer_rows(rows: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """One FP32 dequantization scale per token and index head (A5 FP8 E4M3)."""
    if rows.device.type == "npu" and rows.dtype == torch.bfloat16 and rows.ndim == 3 and rows.shape[-1] == _HEAD_DIM:
        return quantize_qsa_indexer_rows(rows)
    values = rows.float()
    scale = values.abs().amax(dim=-1, keepdim=True) / torch.finfo(torch.float8_e4m3fn).max
    scale = torch.where(scale == 0, 1.0, scale)
    return (values / scale).to(torch.float8_e4m3fn), scale


def indexer_cache_views(
    packet: torch.Tensor | tuple[torch.Tensor, torch.Tensor],
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return E4M3 key and FP32 scale views for planar or page-packed storage."""
    if isinstance(packet, tuple):
        keys, scales = packet
        return keys, scales.squeeze(-1)
    pages, states, heads, width = packet.shape
    if heads != 1 or width != _HEAD_DIM + 4 or packet.dtype != torch.uint8:
        raise ValueError("Invalid FP8 indexer cache packet")
    if packet.storage_offset() % 4 or (pages > 1 and packet.stride(0) % 4):
        raise ValueError("FP8 indexer cache packet must be 4-byte aligned")
    page = packet.view(pages, states * width)
    keys, scales = page.split((states * _HEAD_DIM, states * 4), dim=-1)
    return keys.view(torch.float8_e4m3fn).view(pages, states, 1, _HEAD_DIM), scales.view(torch.float32).view(
        pages, states, 1
    )


class QSAIndexerMetadataProtocol(Protocol):
    """Metadata fields consumed by the Ascend sparse QSA implementation."""

    num_actual_tokens: int
    block_table: torch.Tensor
    slot_mapping: torch.Tensor
    token_to_req: torch.Tensor
    logical_positions: torch.Tensor
    query_start_loc: torch.Tensor
    seq_lens: torch.Tensor


def request_batched_decode_width(metadata: QSAIndexerMetadataProtocol, rows: int) -> int:
    """Return max_seqlen_q for A2/A3 request-batched INT8 QLI (mask_mode=3), or 0 for per-row TND."""
    profile = get_current_hardware_profile()
    # A2/A3 both expose the INT8 sparse-attention stack; A2 reaches the batched
    # QLI kernel through the custom_transformer ops package.
    if (
        not (0 < rows <= metadata.num_actual_tokens)
        or getattr(metadata, "pcp_context", None) is not None
        or not (
            profile.supports(HardwareCapability.NATIVE_INT8_SPARSE)
            or profile.supports(HardwareCapability.MINIMAX_M3_INT8_SPARSE_ATTENTION)
        )
    ):
        return 0
    if getattr(metadata, "num_prefills", None) == 0:
        width = int(getattr(metadata, "decode_query_len", 0) or 0)
        if width >= 1:
            return width
    max_query_len = int(getattr(metadata, "max_query_len", 0) or 0)
    return min(max_query_len, rows) if max_query_len >= 1 else 0


def _select_paged_tokens_int8_per_row(
    query: torch.Tensor,
    compressed_key_cache: torch.Tensor,
    attn_metadata: QSAIndexerMetadataProtocol,
    token_topk: int,
    compress_ratio: int,
    out: torch.Tensor,
) -> torch.Tensor:
    """Fallback per-row TND INT8 QuantLightningIndexerV2 (`mask_mode=0`) when the
    request-batched decode path is unavailable."""
    import cann_ops_transformer  # noqa: F401

    rows = query.shape[0]
    requests = attn_metadata.seq_lens.shape[0]
    lengths = attn_metadata.seq_lens[:requests]
    request_table = attn_metadata.block_table[:requests]
    positions = attn_metadata.logical_positions[:rows]
    token_to_req = attn_metadata.token_to_req[:rows]
    key, key_scales = qsa_int8_c8_indexer_cache_views(compressed_key_cache)
    query_codes, query_scales, weights = prepare_qli_query(query)
    block_topk = token_topk // compress_ratio
    max_seqlen_k = request_table.shape[1] * key.shape[1]
    ops = torch.ops.cann_ops_transformer
    cache_key = (
        _tensor_storage_signature(request_table),
        _tensor_storage_signature(token_to_req),
        _tensor_storage_signature(positions),
        _tensor_storage_signature(lengths),
        int(query_codes.shape[1]),
        block_topk,
        max_seqlen_k,
    )
    context = get_forward_context() if is_forward_context_available() else None
    cache = None
    if context is not None and context.cudagraph_runtime_mode != CUDAGraphMode.PIECEWISE:
        cache = context.additional_kwargs.setdefault(_QLI_METADATA_CACHE_KEY, {})
    cached = cache.get(cache_key) if cache is not None else None
    if cached is not None:
        # All indexer layers in one forward share the same request tables and
        # visible-group geometry, so build the (Triton + CANN metadata) inputs
        # once per forward instead of once per layer.
        common, page_table, metadata = cached
    else:
        cu_query, visible_groups, page_table = prepare_qli_metadata_inputs(
            request_table, token_to_req, positions, lengths, compress_ratio
        )
        common = dict(
            cu_seqlens_q=cu_query,
            seqused_k=visible_groups,
            layout_q="TND",
            layout_k="PA_BBND",
            mask_mode=0,
            cmp_ratio=1,
        )
        metadata = ops.quant_lightning_indexer_metadata(
            query_codes.shape[1],
            1,
            _HEAD_DIM,
            block_topk,
            batch_size=page_table.shape[0],
            quant_mode=2,
            max_seqlen_q=1,
            max_seqlen_k=max_seqlen_k,
            **common,
        )
        if cache is not None:
            cache[cache_key] = (common, page_table, metadata)
    groups, _ = ops.quant_lightning_indexer(
        query_codes,
        key,
        weights,
        query_scales,
        key_scales,
        block_topk,
        quant_mode=2,
        max_seqlen_q=1,
        block_table=page_table,
        metadata=metadata,
        return_value=0,
        **common,
    )
    pack_qsa_group_indices_npu(
        groups.squeeze(1),
        positions,
        lengths,
        token_to_req,
        compress_ratio,
        token_topk,
        out[:rows, : block_topk + compress_ratio - 1],
    )
    return out


def _prepare_request_batched_lightning_v2(
    query: torch.Tensor,
    compressed_key_cache: torch.Tensor | tuple[torch.Tensor, torch.Tensor],
    attn_metadata: QSAIndexerMetadataProtocol,
    lengths: torch.Tensor,
    compress_ratio: int,
    *,
    int8_quantized: bool,
    fp8_quantized: bool,
    decode_width: int,
) -> tuple[
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    tuple[torch.Tensor, ...],
    dict[str, Any],
    dict[str, Any],
    dict[str, Any],
    str,
]:
    rows = query.shape[0]
    requests = lengths.shape[0]
    if int8_quantized:
        assert isinstance(compressed_key_cache, torch.Tensor)
        key_view, key_scale = qsa_int8_c8_indexer_cache_views(compressed_key_cache)
        query_codes, query_scale, weights = prepare_qli_query(query)
        prepared_inputs = (
            getattr(attn_metadata, "qsa_c8_qli_inputs", None) if rows == attn_metadata.num_actual_tokens else None
        )
        if prepared_inputs is not None:
            cu_query, compressed_lengths, residual_lengths = prepared_inputs
        else:
            cu_query = attn_metadata.query_start_loc[: requests + 1].clamp_max(rows)
            compressed_lengths = lengths.floor_divide(compress_ratio)
            residual_lengths = lengths.remainder(compress_ratio)
        max_seqlen_k = attn_metadata.block_table.shape[1] * key_view.shape[1]
        quant_args: tuple[torch.Tensor, ...] = (query_scale, key_scale)
        quant_kwargs: dict[str, Any] = {"quant_mode": 2, "max_seqlen_q": decode_width}
        meta_kwargs: dict[str, Any] = {"quant_mode": 2, "max_seqlen_q": decode_width, "max_seqlen_k": max_seqlen_k}
        field = "qsa_c8_lightning_v2_metadata"
        query, compressed_key_cache = query_codes, key_view
    else:
        # CANN checks even singleton-axis strides strictly. Cache views may have
        # an arbitrary stride on the size-one head axis; normalize metadata only,
        # preserving storage, storage offset and the physical stride between pages.
        if isinstance(compressed_key_cache, torch.Tensor):
            compressed_key_cache = canonicalize_singleton_dim_strides(compressed_key_cache)
        compressed_lengths = getattr(attn_metadata, "qsa_compressed_lengths", None)
        residual_lengths = getattr(attn_metadata, "qsa_residual_lengths", None)
        cu_query = getattr(attn_metadata, "qsa_cu_seqlens_q", None)
        prepared_rows = int(getattr(attn_metadata, "qsa_num_live_tokens", attn_metadata.num_actual_tokens))
        weights = getattr(attn_metadata, "qsa_score_weights", None)
        if (
            compressed_lengths is None
            or residual_lengths is None
            or cu_query is None
            or weights is None
            or rows != prepared_rows
            or weights.shape[1] < query.shape[1]
        ):
            weights, cu_query, compressed_lengths, residual_lengths = prepare_qsa_lightning_v2_inputs(
                query, lengths, attn_metadata.query_start_loc, compress_ratio
            )
        else:
            compressed_lengths = compressed_lengths[:requests]
            residual_lengths = residual_lengths[:requests]
            cu_query = cu_query[: requests + 1]
            weights = weights[:rows, : query.shape[1]]
        if fp8_quantized:
            compressed_key_cache, key_scale = indexer_cache_views(compressed_key_cache)
            query, query_scale = quantize_indexer_rows(query)
            quant_args = (query_scale.squeeze(-1), key_scale)
            quant_kwargs = {"quant_mode": 1}
            meta_kwargs = {"quant_mode": 1}
            field = "qsa_quant_lightning_v2_metadata"
        else:
            assert isinstance(compressed_key_cache, torch.Tensor)
            quant_args = ()
            quant_kwargs = {}
            meta_kwargs = {}
            field = "qsa_lightning_v2_metadata"
    common: dict[str, Any] = dict(
        cu_seqlens_q=cu_query,
        seqused_k=compressed_lengths,
        cmp_residual_k=residual_lengths,
        layout_q="TND",
        layout_k="PA_BBND",
        mask_mode=3,
        cmp_ratio=compress_ratio,
    )
    return query, compressed_key_cache, weights, quant_args, quant_kwargs, meta_kwargs, common, field


def qsa_select_paged_tokens_lightning_v2(
    query: torch.Tensor,
    compressed_key_cache: torch.Tensor | tuple[torch.Tensor, torch.Tensor],
    attn_metadata: QSAIndexerMetadataProtocol,
    token_topk: int,
    compress_ratio: int,
    out: torch.Tensor | None = None,
    *,
    indexer_format: QSAIndexerFormat | None = None,
    main_key: torch.Tensor | None = None,
    main_value: torch.Tensor | None = None,
    main_key_cache: torch.Tensor | None = None,
    main_value_cache: torch.Tensor | None = None,
    main_slot_mapping: torch.Tensor | None = None,
    main_source_row_map: torch.Tensor | None = None,
) -> torch.Tensor:
    """Select QSA groups with native request-batched LightningIndexerV2.

    Preserve the original request batch and page table.
    The QSA producer must provide packed, contiguous query suffixes: local row i
    of request r has logical position seq_lens[r] - query_len[r] + i. The upstream
    QSA builder establishes this relationship. Request boundaries start at zero
    and their final live boundary equals the number of live query rows. Positions
    and token_to_req must describe those same rows; arbitrary reordering is not
    supported. These are value-level preconditions, not host tensor reads here.

    Keep padded request capacity and derive the active ranges from device
    query boundaries. Clamp boundaries to the supplied query rows so padded
    requests have zero query length when the caller trims the query tensor.
    Generate the Liv2 schedule from the same boundaries used by the kernel.

    A3 uses a compact INT32 output buffer. Other profiles preserve the
    established wide layout and clear unused columns before packing. Later MTP
    steps continue to reuse the buffer without invoking selection.
    """
    rows = query.shape[0]
    hotpath = use_qsa_hotpath()
    packed_width = token_topk // compress_ratio + compress_ratio - 1
    output_width = packed_width if hotpath else token_topk + compress_ratio - 1
    if out is None:
        out = torch.empty((rows, output_width), dtype=torch.int32, device=query.device)
    elif out.ndim != 2 or out.shape[0] < rows or out.shape[1] != output_width:
        raise ValueError("QSA selection output does not match the hardware buffer layout")
    if not hotpath:
        out.fill_(-1)
    if not rows:
        return out

    int8_quantized = indexer_format is QSAIndexerFormat.INT8_DYNAMIC or (
        isinstance(compressed_key_cache, torch.Tensor) and compressed_key_cache.dtype == torch.int8
    )
    decode_width = request_batched_decode_width(attn_metadata, rows) if int8_quantized else 0
    if int8_quantized and not decode_width:
        assert isinstance(compressed_key_cache, torch.Tensor)
        return _select_paged_tokens_int8_per_row(
            query, compressed_key_cache, attn_metadata, token_topk, compress_ratio, out
        )

    # Register CANN Torch operators lazily in the executing worker.
    import cann_ops_transformer  # noqa: F401

    requests = attn_metadata.seq_lens.shape[0]
    lengths = attn_metadata.seq_lens[:requests]
    fp8_quantized = not int8_quantized and (
        indexer_format is QSAIndexerFormat.FP8_E4M3
        or isinstance(compressed_key_cache, tuple)
        or compressed_key_cache.dtype == torch.uint8
    )
    (
        q_in,
        k_in,
        weights,
        quant_args,
        quant_kwargs,
        meta_kwargs,
        common,
        field,
    ) = _prepare_request_batched_lightning_v2(
        query,
        compressed_key_cache,
        attn_metadata,
        lengths,
        compress_ratio,
        int8_quantized=int8_quantized,
        fp8_quantized=fp8_quantized,
        decode_width=decode_width,
    )
    block_topk = token_topk // compress_ratio
    ops = torch.ops.cann_ops_transformer
    is_quant = int8_quantized or fp8_quantized
    metadata_op = ops.quant_lightning_indexer_metadata if is_quant else ops.lightning_indexer_metadata
    indexer_op = ops.quant_lightning_indexer if is_quant else ops.lightning_indexer

    metadata = getattr(attn_metadata, field, None)
    prepared_rows = (
        attn_metadata.num_actual_tokens
        if int8_quantized
        else int(getattr(attn_metadata, "qsa_num_live_tokens", attn_metadata.num_actual_tokens))
    )
    async_li = getattr(attn_metadata, "_async_li_meta", None) if not is_quant else None
    if async_li is not None:
        attn_metadata._async_li_meta = None
        async_meta, async_evt = async_li
        torch.npu.current_stream().wait_event(async_evt)
        if metadata is None and rows == prepared_rows:
            metadata = async_meta
    if metadata is None or rows != prepared_rows:
        metadata = metadata_op(q_in.shape[1], 1, _HEAD_DIM, block_topk, batch_size=requests, **meta_kwargs, **common)
    groups, _ = indexer_op(
        q_in,
        k_in,
        weights,
        *quant_args,
        block_topk,
        **quant_kwargs,
        block_table=attn_metadata.block_table[:requests],
        metadata=metadata,
        return_value=0,
        **common,
    )
    pack_args = (
        groups.squeeze(1),
        attn_metadata.logical_positions[:rows],
        lengths,
        attn_metadata.token_to_req[:rows],
        compress_ratio,
        token_topk,
        out[:rows, :packed_width],
    )
    if main_key is None or not hotpath:
        pack_qsa_group_indices_npu(*pack_args)
    else:
        # Only the capability-gated companion wrapper accepts main-KV storage.
        joint_pack = cast(Callable[..., torch.Tensor], pack_qsa_group_indices_npu)
        joint_pack(
            *pack_args,
            key=main_key,
            value=main_value,
            key_cache=main_key_cache,
            value_cache=main_value_cache,
            slot_mapping=main_slot_mapping,
            source_row_map=main_source_row_map,
        )
    return out
