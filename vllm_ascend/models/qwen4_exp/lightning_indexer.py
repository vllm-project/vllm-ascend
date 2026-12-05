# Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
#
"""Unified LightningIndexerV2 adapter for Qwen3.8 QSA (BF16, A5 FP8 E4M3, A2/A3 INT8)."""

from __future__ import annotations

from typing import Any, Protocol

import torch
from vllm.config import CUDAGraphMode
from vllm.forward_context import get_forward_context, is_forward_context_available
from vllm.utils.torch_utils import canonicalize_singleton_dim_strides

from vllm_ascend.device.hardware_profile import HardwareCapability, get_current_hardware_profile
from vllm_ascend.ops.triton.qwen4_exp.c8 import (
    QLI_V2_MAX_QUERY_HEADS,
    prepare_qli_metadata_inputs,
    prepare_qli_query,
)
from vllm_ascend.ops.triton.qwen4_exp.lightning_v2_prepare import prepare_qsa_lightning_v2_inputs
from vllm_ascend.ops.triton.qwen4_exp.qsa import pack_qsa_group_indices_npu, quantize_qsa_indexer_rows

from .c8_formats import QSAIndexerFormat, qsa_int8_c8_indexer_cache_views

_HEAD_DIM = 128
_TOKEN_TOPK = 2048
_COMPRESS_RATIO = 4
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


def _validate_request_boundaries(
    query: torch.Tensor,
    query_start_loc: torch.Tensor,
    token_to_req: torch.Tensor,
    sequence_lengths: torch.Tensor,
) -> None:
    """Validate structural request metadata without synchronizing the NPU."""
    if sequence_lengths.ndim != 1 or not sequence_lengths.shape[0]:
        raise ValueError("QSA sequence_lengths must be a nonempty one-dimensional tensor")
    if query_start_loc.ndim != 1:
        raise ValueError("QSA query_start_loc must be one-dimensional")
    if query_start_loc.shape[0] < sequence_lengths.shape[0] + 1:
        raise ValueError("QSA query_start_loc must have one boundary per request")
    if token_to_req.shape != (query.shape[0],):
        raise ValueError("QSA request mapping must match query rows")


def request_batched_decode_width(metadata: QSAIndexerMetadataProtocol, rows: int) -> int:
    """Return max_seqlen_q for A3 request-batched INT8 QLI (mask_mode=3), or 0 to flatten."""
    if (
        not (0 < rows <= metadata.num_actual_tokens)
        or getattr(metadata, "pcp_context", None) is not None
        or not get_current_hardware_profile().supports(HardwareCapability.INT8_QLI_V2_REQUEST_BATCHED_DECODE)
    ):
        return 0
    if getattr(metadata, "num_prefills", None) == 0:
        width = int(getattr(metadata, "decode_query_len", 0) or 0)
        if width >= 1:
            return width
    max_query_len = int(getattr(metadata, "max_query_len", 0) or 0)
    return min(max_query_len, rows) if max_query_len >= 1 else 0


def _prepare_quantized_indexer_metadata(
    block_table: torch.Tensor,
    token_to_req: torch.Tensor,
    query_positions: torch.Tensor,
    sequence_lengths: torch.Tensor,
    group_topk: int,
    compress_ratio: int,
    max_seqlen_k: int,
    query_start_loc: torch.Tensor,
    decode_width: int,
    num_heads_q: int,
    *,
    prepared_metadata: torch.Tensor | None = None,
    prepared_inputs: tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None = None,
) -> tuple[dict[str, Any], torch.Tensor, torch.Tensor]:
    requests = sequence_lengths.shape[0]
    request_table = block_table[:requests]
    boundaries = query_start_loc[: requests + 1]
    rows = query_positions.shape[0]
    if decode_width and prepared_metadata is not None:
        if prepared_inputs is not None:
            cu_q, seq_k, res_k = prepared_inputs
        else:
            cu_q = boundaries.clamp_max(rows)
            seq_k = sequence_lengths.floor_divide(compress_ratio)
            res_k = sequence_lengths.remainder(compress_ratio)
        common = dict(
            cu_seqlens_q=cu_q,
            seqused_k=seq_k,
            cmp_residual_k=res_k,
            mask_mode=3,
            cmp_ratio=compress_ratio,
            quant_mode=2,
            layout_q="TND",
            layout_k="PA_BBND",
        )
        return common, request_table, prepared_metadata

    cache = None
    cache_key = (
        _tensor_storage_signature(request_table),
        _tensor_storage_signature(token_to_req),
        _tensor_storage_signature(query_positions),
        _tensor_storage_signature(sequence_lengths),
        _tensor_storage_signature(boundaries),
        decode_width,
        num_heads_q,
        group_topk,
        compress_ratio,
        max_seqlen_k,
    )
    context = get_forward_context() if is_forward_context_available() else None
    if context is not None and context.cudagraph_runtime_mode != CUDAGraphMode.PIECEWISE:
        cache = context.additional_kwargs.setdefault(_QLI_METADATA_CACHE_KEY, {})
        cached = cache.get(cache_key)
        if cached is not None:
            return cached
    if decode_width:
        common = dict(
            cu_seqlens_q=boundaries.clamp_max(rows),
            seqused_k=sequence_lengths.floor_divide(compress_ratio),
            cmp_residual_k=sequence_lengths.remainder(compress_ratio),
            mask_mode=3,
            cmp_ratio=compress_ratio,
        )
        page_table = request_table
    else:
        cu_query, visible_groups, page_table = prepare_qli_metadata_inputs(
            request_table, token_to_req, query_positions, sequence_lengths, compress_ratio
        )
        common = dict(cu_seqlens_q=cu_query, seqused_k=visible_groups, mask_mode=0, cmp_ratio=1)
    common.update(quant_mode=2, layout_q="TND", layout_k="PA_BBND")
    try:
        import _liv2_4head_ext

        metadata = _liv2_4head_ext.npu_quant_lightning_indexer_v2_metadata_4head(
            num_heads_q,
            1,
            _HEAD_DIM,
            group_topk,
            common["quant_mode"],
            common.get("cu_seqlens_q"),
            common.get("cu_seqlens_k"),
            common.get("seqused_q"),
            common.get("seqused_k"),
            common.get("cmp_residual_k"),
            page_table.shape[0],
            decode_width or 1,
            max_seqlen_k,
            common["layout_q"],
            common["layout_k"],
            common["mask_mode"],
            common["cmp_ratio"],
        )
    except ImportError:
        metadata = torch.ops._C_ascend.npu_quant_lightning_indexer_v2_metadata(
            num_heads_q=num_heads_q,
            num_heads_k=1,
            head_dim=_HEAD_DIM,
            topk=group_topk,
            batch_size=page_table.shape[0],
            max_seqlen_q=decode_width or 1,
            max_seqlen_k=max_seqlen_k,
            **common,
        )
    inputs = common, page_table, metadata
    if cache is not None:
        cache[cache_key] = inputs
    return inputs


def qsa_select_paged_tokens_int8_v2(
    query: torch.Tensor,
    compressed_key_cache: torch.Tensor,
    attn_metadata: QSAIndexerMetadataProtocol,
    token_topk: int,
    compress_ratio: int,
    out: torch.Tensor | None = None,
) -> torch.Tensor:
    """Select QSA groups with A2/A3 dynamic INT8 QuantLightningIndexerV2 (`quant_mode=2`)."""
    rows = query.shape[0]
    token_to_req = attn_metadata.token_to_req[:rows]
    query_positions = attn_metadata.logical_positions[:rows]
    sequence_lengths = attn_metadata.seq_lens
    query_start_loc = attn_metadata.query_start_loc
    block_table = attn_metadata.block_table
    _validate_request_boundaries(query, query_start_loc, token_to_req, sequence_lengths)
    if query.ndim != 3 or query.dtype != torch.bfloat16 or query.shape[-1] != _HEAD_DIM:
        raise ValueError("QSA INT8 indexer requires BF16 queries with width 128")
    if (
        not 0 < query.shape[1] <= QLI_V2_MAX_QUERY_HEADS
        or token_topk != _TOKEN_TOPK
        or compress_ratio != _COMPRESS_RATIO
    ):
        raise ValueError("QSA INT8 indexer requires 1..64 heads, topk=2048 and ratio=4")
    if block_table.ndim != 2 or not block_table.shape[1] or block_table.shape[0] < sequence_lengths.shape[0]:
        raise ValueError("QSA INT8 indexer requires request page tables and sequence lengths")
    if query_positions.shape != (rows,):
        raise ValueError("QSA INT8 indexer positions must match query rows")
    key, key_scales = qsa_int8_c8_indexer_cache_views(compressed_key_cache)
    if key.shape[2:] != (1, _HEAD_DIM):
        raise ValueError("QSA INT8 indexer requires one KV head of width 128")
    output_width = token_topk + compress_ratio - 1
    if out is None:
        out = torch.empty((rows, output_width), dtype=torch.int32, device=query.device)
    if out.shape != (rows, output_width) or out.dtype != torch.int32:
        raise ValueError("QSA INT8 indexer output must match the packed INT32 ABI")
    if not rows:
        return out
    decode_width = request_batched_decode_width(attn_metadata, rows)
    prepared_metadata = getattr(attn_metadata, "qsa_lightning_v2_metadata", None)
    prepared_inputs = getattr(attn_metadata, "qsa_c8_qli_inputs", None)
    if prepared_metadata is not None and rows != attn_metadata.num_actual_tokens:
        prepared_metadata = None
        prepared_inputs = None
    query_codes, query_scales, weights = prepare_qli_query(query)
    group_topk = token_topk // compress_ratio
    common, page_table, metadata = _prepare_quantized_indexer_metadata(
        block_table,
        token_to_req,
        query_positions,
        sequence_lengths,
        group_topk,
        compress_ratio,
        block_table.shape[1] * key.shape[1],
        query_start_loc,
        decode_width,
        query_codes.shape[1],
        prepared_metadata=prepared_metadata,
        prepared_inputs=prepared_inputs,
    )
    try:
        import _liv2_4head_ext

        groups, _ = _liv2_4head_ext.npu_quant_lightning_indexer_v2_4head(
            query_codes,
            key,
            weights,
            query_scales,
            key_scales,
            group_topk,
            common["quant_mode"],
            common.get("cu_seqlens_q"),
            common.get("cu_seqlens_k"),
            common.get("seqused_q"),
            common.get("seqused_k"),
            common.get("cmp_residual_k"),
            page_table,
            None,
            metadata,
            decode_width or 1,
            common["layout_q"],
            common["layout_k"],
            common["mask_mode"],
            common["cmp_ratio"],
            0,
        )
    except ImportError:
        groups, _ = torch.ops._C_ascend.npu_quant_lightning_indexer_v2(
            query=query_codes,
            key=key,
            weights=weights,
            query_dequant_scale=query_scales,
            key_dequant_scale=key_scales,
            topk=group_topk,
            block_table=page_table,
            metadata=metadata,
            return_value=0,
            **common,
        )
    pack_qsa_group_indices_npu(
        groups.squeeze(1),
        query_positions,
        sequence_lengths,
        token_to_req,
        compress_ratio,
        token_topk,
        out[:, : group_topk + compress_ratio - 1],
    )
    return out


def qsa_select_paged_tokens_lightning_v2(
    query: torch.Tensor,
    compressed_key_cache: torch.Tensor | tuple[torch.Tensor, torch.Tensor],
    attn_metadata: QSAIndexerMetadataProtocol,
    token_topk: int,
    compress_ratio: int,
    out: torch.Tensor | None = None,
    *,
    indexer_format: QSAIndexerFormat | None = None,
) -> torch.Tensor:
    """Select QSA groups with native request-batched LightningIndexerV2.

    Supports unified format/hardware dispatch:
    - BF16 (A2/A3/A5): `cann_ops_transformer.lightning_indexer` (with A2 paged key-offset capability)
    - FP8 E4M3 (A5): `cann_ops_transformer.quant_lightning_indexer` (`quant_mode=1`, FP32 per-token scales)
    - INT8 Dynamic (A2/A3): routes to `qsa_select_paged_tokens_int8_v2`
    """
    if indexer_format is QSAIndexerFormat.INT8_DYNAMIC or (
        isinstance(compressed_key_cache, torch.Tensor) and compressed_key_cache.dtype == torch.int8
    ):
        assert isinstance(compressed_key_cache, torch.Tensor)
        return qsa_select_paged_tokens_int8_v2(
            query, compressed_key_cache, attn_metadata, token_topk, compress_ratio, out
        )

    # CANN checks even singleton-axis strides strictly. Cache views may have
    # an arbitrary stride on the size-one head axis; normalize metadata only,
    # preserving storage, storage offset and the physical stride between pages.
    if isinstance(compressed_key_cache, torch.Tensor):
        compressed_key_cache = canonicalize_singleton_dim_strides(compressed_key_cache)
    rows = query.shape[0]
    requests = attn_metadata.seq_lens.shape[0]
    output_width = token_topk + compress_ratio - 1
    if out is None:
        out = torch.empty((rows, output_width), dtype=torch.int32, device=query.device)
    out.fill_(-1)
    if not rows:
        return out

    # Register CANN Torch operators lazily in the executing worker.
    import cann_ops_transformer  # noqa: F401

    lengths = attn_metadata.seq_lens[:requests]
    weights, cu_query, compressed_lengths, residual_lengths = prepare_qsa_lightning_v2_inputs(
        query, lengths, attn_metadata.query_start_loc, compress_ratio
    )
    common: dict[str, Any] = dict(
        cu_seqlens_q=cu_query,
        seqused_k=compressed_lengths,
        cmp_residual_k=residual_lengths,
        layout_q="TND",
        layout_k="PA_BBND",
        mask_mode=3,
        cmp_ratio=compress_ratio,
    )
    block_topk = token_topk // compress_ratio
    fp8_quantized = (
        indexer_format is QSAIndexerFormat.FP8_E4M3
        or isinstance(compressed_key_cache, tuple)
        or compressed_key_cache.dtype == torch.uint8
    )
    quant_args: tuple[torch.Tensor, ...] = ()
    quant_kwargs: dict[str, Any] = {}
    ops = torch.ops.cann_ops_transformer
    if fp8_quantized:
        compressed_key_cache, key_scale = indexer_cache_views(compressed_key_cache)
        query, query_scale = quantize_indexer_rows(query)
        quant_args = (query_scale.squeeze(-1), key_scale)
        quant_kwargs = {"quant_mode": 1}
        metadata_op = ops.quant_lightning_indexer_metadata
        indexer_op = ops.quant_lightning_indexer
    else:
        metadata_op = ops.lightning_indexer_metadata
        indexer_op = ops.lightning_indexer
        if get_current_hardware_profile().supports(HardwareCapability.LIGHTNING_INDEXER_V2_PAGED_KEY_OFFSETS):
            # A2 CANN 9.3 TND BF16 kernel reads a key prefix for requests after the
            # first even when K is paged; supply zero base offsets so block_table
            # resolves addresses and seqused_k holds lengths.
            quant_kwargs["cu_seqlens_k"] = torch.zeros_like(cu_query)

    field = "qsa_quant_lightning_v2_metadata" if fp8_quantized else "qsa_lightning_v2_metadata"
    metadata = getattr(attn_metadata, field, None)
    if metadata is None or rows != attn_metadata.num_actual_tokens:
        meta_kwargs = {"quant_mode": 1} if fp8_quantized else {}
        metadata = metadata_op(query.shape[1], 1, _HEAD_DIM, block_topk, batch_size=requests, **meta_kwargs, **common)
    groups, _ = indexer_op(
        query,
        compressed_key_cache,
        weights,
        *quant_args,
        block_topk,
        **quant_kwargs,
        block_table=attn_metadata.block_table[:requests],
        metadata=metadata,
        return_value=0,
        **common,
    )
    packed_width = block_topk + compress_ratio - 1
    pack_qsa_group_indices_npu(
        groups.squeeze(1),
        attn_metadata.logical_positions[:rows],
        lengths,
        attn_metadata.token_to_req[:rows],
        compress_ratio,
        token_topk,
        out[:rows, :packed_width],
    )
    return out
