# Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
#
"""CANN Torch LightningIndexerV2 adapter for Qwen3.8 QSA."""

from __future__ import annotations

from typing import Any, Protocol

import torch
from vllm.utils.torch_utils import canonicalize_singleton_dim_strides

from vllm_ascend.models.qwen4_exp.qsa_quantization import INDEXER_HEAD_DIM as _HEAD_DIM
from vllm_ascend.models.qwen4_exp.qsa_quantization import (
    INDEXER_MXFP4_PACKET_BYTES,
    indexer_metadata_field,
    indexer_quant_mode,
)
from vllm_ascend.ops.triton.qwen4_exp.lightning_v2_prepare import prepare_qsa_lightning_v2_inputs
from vllm_ascend.ops.triton.qwen4_exp.qsa import pack_qsa_group_indices_npu, quantize_qsa_indexer_rows

_MXFP4_KEY_BYTES = _HEAD_DIM // 2
_MXFP4_SCALE_BYTES = _HEAD_DIM // 32


def quantize_indexer_rows(rows: torch.Tensor, quant_mode: int = 1) -> tuple[torch.Tensor, torch.Tensor]:
    if quant_mode == 5:
        if rows.shape[-1] != _HEAD_DIM:
            raise ValueError("QSA MXFP4 LightningIndexer requires D128")
        import torch_npu

        keys, scales = torch_npu.npu_dynamic_mx_quant(
            rows.reshape(-1, _HEAD_DIM).contiguous(),
            dst_type=torch_npu.float4_e2m1fn_x2,
            scale_alg=0,
            round_mode="rint",
        )
        return (
            keys.view(torch.uint8).view(*rows.shape[:-1], _MXFP4_KEY_BYTES),
            scales.view(torch.float8_e8m0fnu).view(*rows.shape[:-1], _MXFP4_SCALE_BYTES // 2, 2),
        )
    # E4M3 uses one FP32 dequantization scale per token and index head.
    if rows.device.type == "npu" and rows.dtype == torch.bfloat16 and rows.ndim == 3 and rows.shape[-1] == _HEAD_DIM:
        return quantize_qsa_indexer_rows(rows)
    values = rows.float()
    scale = values.abs().amax(dim=-1, keepdim=True) / torch.finfo(torch.float8_e4m3fn).max
    scale = torch.where(scale == 0, 1.0, scale)
    return (values / scale).to(torch.float8_e4m3fn), scale


def indexer_cache_views(packet: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Split each page into keys and scales without losing its physical stride."""
    pages, states, heads, width = packet.shape
    if heads == 1 and width == INDEXER_MXFP4_PACKET_BYTES and packet.dtype == torch.uint8:
        if packet.storage_offset() % 2 or (pages > 1 and packet.stride(0) % 2):
            raise ValueError("MXFP4 indexer cache packet must be 2-byte aligned")
        page = packet.view(pages, states * width)
        keys, scales = page.split((states * _MXFP4_KEY_BYTES, states * _MXFP4_SCALE_BYTES), dim=-1)
        return keys.view(pages, states, 1, _MXFP4_KEY_BYTES), scales.view(torch.float8_e8m0fnu).view(
            pages, states, 1, _MXFP4_SCALE_BYTES // 2, 2
        )
    if heads != 1 or width != _HEAD_DIM + 4 or packet.dtype != torch.uint8:
        raise ValueError("Invalid FP8 indexer cache packet")
    if packet.storage_offset() % 4 or (pages > 1 and packet.stride(0) % 4):
        raise ValueError("FP8 indexer cache packet must be 4-byte aligned")
    page = packet.view(pages, states * width)
    keys, scales = page.split((states * _HEAD_DIM, states * 4), dim=-1)
    return keys.view(torch.float8_e4m3fn).view(pages, states, 1, _HEAD_DIM), scales.view(torch.float32).view(
        pages, states, 1
    )


def store_quantized_indexer_rows(packet: torch.Tensor, slots: torch.Tensor, rows: torch.Tensor) -> None:
    from vllm_ascend.ops.triton.qwen4_exp.qsa import qsa_store_cache_rows

    mode = indexer_quant_mode(packet.dtype, packet.shape[-1])
    keys, scales = indexer_cache_views(packet)
    key_rows, scale_rows = quantize_indexer_rows(rows, mode)
    # The Triton store takes one fixed-width row per token. Copy encoded bytes
    # for sub-byte keys and for E8M0 scales, preserving gaps between pages.
    qsa_store_cache_rows(keys.view(torch.uint8), slots, key_rows.view(torch.uint8))
    if mode == 5:
        qsa_store_cache_rows(scales.view(torch.uint8).flatten(-2), slots, scale_rows.view(torch.uint8).flatten(-2))
    else:
        qsa_store_cache_rows(scales.unsqueeze(-1), slots, scale_rows)


class QSAIndexerMetadataProtocol(Protocol):
    """Metadata fields consumed by the Ascend sparse QSA implementation."""

    num_actual_tokens: int
    block_table: torch.Tensor
    slot_mapping: torch.Tensor
    token_to_req: torch.Tensor
    logical_positions: torch.Tensor
    query_start_loc: torch.Tensor
    seq_lens: torch.Tensor


def qsa_select_paged_tokens_lightning_v2(
    query: torch.Tensor,
    compressed_key_cache: torch.Tensor,
    attn_metadata: QSAIndexerMetadataProtocol,
    token_topk: int,
    compress_ratio: int,
    out: torch.Tensor | None = None,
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

    Preserve the caller's INT32 output buffer and fill unused entries with -1.
    For Qwen3.8 (token_topk=2048, compress_ratio=4), each 2051-column row
    stores 512 logical group IDs and up to three original-token tail IDs
    in its first 515 columns.
    Later MTP steps must continue to reuse the buffer without invoking selection.
    """
    # CANN checks even singleton-axis strides strictly. Cache views may have
    # an arbitrary stride on the size-one head axis; normalize metadata only,
    # preserving storage, storage offset and the physical stride between pages.
    compressed_key_cache = canonicalize_singleton_dim_strides(compressed_key_cache)
    # Request counts and packing buffers follow the QSA builder contract.
    # Leave operator input and tiling validation to the upstream implementation.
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

    # Metadata uses original-token lengths. Only request-sized arrays are
    # materialized; there is no token-wise length or page-table gather.
    lengths = attn_metadata.seq_lens[:requests]
    weights, cu_query, compressed_lengths, residual_lengths = prepare_qsa_lightning_v2_inputs(
        query, lengths, attn_metadata.query_start_loc, compress_ratio
    )
    common = dict(
        cu_seqlens_q=cu_query,
        seqused_k=compressed_lengths,
        cmp_residual_k=residual_lengths,
        layout_q="TND",
        layout_k="PA_BBND",
        mask_mode=3,
        cmp_ratio=compress_ratio,
    )
    block_topk = token_topk // compress_ratio
    quant_mode = indexer_quant_mode(compressed_key_cache.dtype, compressed_key_cache.shape[-1])
    quant_args: tuple[torch.Tensor, ...] = ()
    quant_kwargs: dict[str, Any] = {}
    ops = torch.ops.cann_ops_transformer
    if quant_mode:
        compressed_key_cache, key_scale = indexer_cache_views(compressed_key_cache)
        query, query_scale = quantize_indexer_rows(query, quant_mode)
        quant_args = (query_scale.squeeze(-1) if quant_mode == 1 else query_scale, key_scale)
        quant_kwargs = {"quant_mode": quant_mode}
        metadata_op = ops.quant_lightning_indexer_metadata
        indexer_op = ops.quant_lightning_indexer
    else:
        metadata_op = ops.lightning_indexer_metadata
        indexer_op = ops.lightning_indexer
    field = indexer_metadata_field(quant_mode)
    metadata = getattr(attn_metadata, field, None)
    if metadata is None or rows != attn_metadata.num_actual_tokens:
        metadata = metadata_op(query.shape[1], 1, _HEAD_DIM, block_topk, batch_size=requests, **quant_kwargs, **common)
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
