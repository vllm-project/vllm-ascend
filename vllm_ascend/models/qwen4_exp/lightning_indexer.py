# Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
#
"""Unified LightningIndexerV2 adapter for Qwen3.8 QSA (BF16 and A5 FP8 E4M3)."""

from __future__ import annotations

import math
from typing import Any, Protocol

import torch
from vllm.utils.torch_utils import canonicalize_singleton_dim_strides

from vllm_ascend.device.device_config import get_ascend_device_type
from vllm_ascend.device.hardware import AscendDeviceType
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


def _remap_bf16_indexer_pages(
    cache: torch.Tensor,
    block_table: torch.Tensor,
    remapped_tables: dict[tuple[int, int, int, int], torch.Tensor] | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Expose dense kernel pages in the BF16 slab without moving cache data."""
    if cache.shape[2:] != (1, _HEAD_DIM) or cache.stride(1) != _HEAD_DIM or cache.stride(3) != 1:
        return cache, block_table
    num_pages, page_rows, _, width = cache.shape
    row_stride, misalignment = divmod(cache.stride(0), width)
    kernel_rows = math.gcd(page_rows, row_stride)
    if misalignment or row_stride < page_rows or kernel_rows < 16 or kernel_rows % 16:
        return cache, block_table
    subpages_per_page = page_rows // kernel_rows
    kernel_page_stride = row_stride // kernel_rows
    dense_pages = (num_pages - 1) * kernel_page_stride + subpages_per_page
    if dense_pages >= 2**31:
        return cache, block_table
    dense = cache.as_strided((dense_pages, kernel_rows, 1, width), (kernel_rows * width, width, width, 1))
    # Each layer has its own K storage. Only the remapped table is shared.
    layout = (num_pages, subpages_per_page, kernel_page_stride, block_table.size(0))
    if remapped_tables is not None and layout in remapped_tables:
        return dense, remapped_tables[layout]
    offsets = torch.arange(subpages_per_page, dtype=block_table.dtype, device=cache.device)
    local_pages = block_table[..., None] * kernel_page_stride + offsets
    valid = (block_table >= 0) & (block_table < num_pages)
    remapped = local_pages.masked_fill_(~valid[..., None], -1).flatten(1)
    if remapped_tables is not None:
        remapped_tables[layout] = remapped
    return dense, remapped


def qsa_select_paged_tokens_lightning_v2(
    query: torch.Tensor,
    compressed_key_cache: torch.Tensor | tuple[torch.Tensor, torch.Tensor],
    attn_metadata: QSAIndexerMetadataProtocol,
    token_topk: int,
    compress_ratio: int,
    out: torch.Tensor | None = None,
    *,
    indexer_format: QSAIndexerFormat | None = None,
    hisparse_enabled: bool = False,
) -> torch.Tensor:
    """Select QSA groups with BF16 LightningIndexerV2 or FP8 QuantLightningIndexerV2."""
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
    block_table = attn_metadata.block_table[:requests]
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
        if (
            hisparse_enabled
            and compressed_key_cache.dtype == torch.bfloat16
            and compressed_key_cache.device.type == "npu"
            and not compressed_key_cache.is_contiguous()
            and block_table.dtype == torch.int32
            and block_table.numel() > 0
            and get_ascend_device_type() == AscendDeviceType.A3
        ):
            compressed_key_cache, block_table = _remap_bf16_indexer_pages(
                compressed_key_cache, block_table, getattr(attn_metadata, "qsa_bf16_remapped_page_tables", None)
            )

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
        block_table=block_table,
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
