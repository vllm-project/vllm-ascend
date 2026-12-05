# Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
#
"""Unified LightningIndexerV2 adapter for Qwen3.8 QSA (BF16, A5 FP8 E4M3, A2/A3 INT8)."""

from __future__ import annotations

from typing import Any, Protocol

import torch
from vllm.utils.torch_utils import canonicalize_singleton_dim_strides

from vllm_ascend.device.hardware_profile import HardwareCapability, get_current_hardware_profile
from vllm_ascend.ops.triton.qwen4_exp.lightning_v2_prepare import prepare_qsa_lightning_v2_inputs
from vllm_ascend.ops.triton.qwen4_exp.qsa import pack_qsa_group_indices_npu, quantize_qsa_indexer_rows

from .c8_formats import QSAIndexerFormat

_HEAD_DIM = 128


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


def qsa_select_paged_tokens_int8_v2(
    query: torch.Tensor,
    compressed_key_cache: torch.Tensor,
    attn_metadata: QSAIndexerMetadataProtocol,
    token_topk: int,
    compress_ratio: int,
    out: torch.Tensor | None = None,
) -> torch.Tensor:
    """Select QSA groups with A2/A3 dynamic INT8 QuantLightningIndexerV2 (`quant_mode=2`)."""
    del query, compressed_key_cache, attn_metadata, token_topk, compress_ratio, out
    # TODO(A2/A3): Fill INT8 QLI-v2 query padding/quantization (`prepare_qli_query` to
    # 32/64 heads) and `torch.ops._C_ascend.npu_quant_lightning_indexer_v2` dispatch:
    # - A3 (`request_batched_decode_width` > 0): request-batched causal decode (`mask_mode=3`),
    #   consuming pre-built `qsa_lightning_v2_metadata` and `qsa_c8_qli_inputs`
    # - A2: per-row TND explicit visibility (`prepare_qli_metadata_inputs`, `mask_mode=0`)
    # See #22278 and #23497.
    raise NotImplementedError("TODO(A2/A3): INT8 QuantLightningIndexerV2 selection is pending implementation.")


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
    - INT8 Dynamic (A2/A3): routes to `qsa_select_paged_tokens_int8_v2` (TODO)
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
