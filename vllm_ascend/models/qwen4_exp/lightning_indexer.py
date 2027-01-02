# Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
#
"""Unified LightningIndexerV2 adapter for Qwen3.8 QSA (BF16, A5 FP8 E4M3/MXFP4, A2/A3 INT8)."""

from __future__ import annotations

import math
from collections.abc import Callable
from typing import Any, Protocol, TypeAlias, cast

import torch
from vllm.config import CUDAGraphMode
from vllm.forward_context import get_forward_context, is_forward_context_available
from vllm.logger import logger
from vllm.utils.torch_utils import canonicalize_singleton_dim_strides

from vllm_ascend.device.device_config import get_ascend_device_type
from vllm_ascend.device.hardware import AscendDeviceType
from vllm_ascend.device.hardware_profile import HardwareCapability, get_current_hardware_profile
from vllm_ascend.models.qwen4_exp.capabilities import use_qsa_hotpath
from vllm_ascend.ops.triton.qwen4_exp.lightning_v2_prepare import prepare_qsa_lightning_v2_inputs
from vllm_ascend.ops.triton.qwen4_exp.mxfp4 import quantize_qsa_mxfp4, store_mxfp4_indexer_keys
from vllm_ascend.ops.triton.qwen4_exp.prepare_qli_metadata_inputs import prepare_qli_metadata_inputs
from vllm_ascend.ops.triton.qwen4_exp.prepare_qli_query import prepare_qli_query
from vllm_ascend.ops.triton.qwen4_exp.qsa import (
    pack_qsa_group_indices_npu,
    qsa_store_kv_rows,
    quantize_qsa_indexer_rows,
)
from vllm_ascend.ops.triton.qwen4_exp.qsa_layout import INDEXER_MXFP4_KEY_BYTES, INDEXER_MXFP4_SCALE_BYTES

from .c8_formats import QSAIndexerFormat, qsa_int8_c8_indexer_cache_views
from .qsa_quantization import INDEXER_HEAD_DIM as _HEAD_DIM
from .qsa_quantization import INDEXER_METADATA_FIELDS, INDEXER_MXFP4_PACKET_BYTES, indexer_quant_mode

_MAX_INDEXER_PAGE_ROWS = 1024
_QLI_SMALL_PAGE_STATES = 32
QSAIndexerCache: TypeAlias = torch.Tensor | tuple[torch.Tensor, torch.Tensor]
_QLI_METADATA_CACHE_KEY = "_qsa_int8_qli_v2_metadata_cache"


def _tensor_storage_signature(tensor: torch.Tensor) -> tuple[int, int, tuple[int, ...], tuple[int, ...], torch.dtype]:
    return (
        int(tensor.data_ptr()),
        int(tensor.storage_offset()),
        tuple(tensor.shape),
        tuple(tensor.stride()),
        tensor.dtype,
    )


def _cache_quant_mode(cache: QSAIndexerCache) -> int:
    if isinstance(cache, tuple):
        return 5 if cache[0].dtype == torch.uint8 else 1
    return indexer_quant_mode(cache.dtype, cache.shape[-1])


def quantize_indexer_rows(rows: torch.Tensor, quant_mode: int = 1) -> tuple[torch.Tensor, torch.Tensor]:
    if quant_mode == 5:
        if rows.shape[-1] != _HEAD_DIM:
            raise ValueError("QSA MXFP4 LightningIndexer requires D128")
        return quantize_qsa_mxfp4(rows)
    # E4M3 uses one FP32 dequantization scale per token and index head.
    if rows.device.type == "npu" and rows.dtype == torch.bfloat16 and rows.ndim == 3 and rows.shape[-1] == _HEAD_DIM:
        return quantize_qsa_indexer_rows(rows)
    values = rows.float()
    scale = values.abs().amax(dim=-1, keepdim=True) / torch.finfo(torch.float8_e4m3fn).max
    scale = torch.where(scale == 0, 1.0, scale)
    return (values / scale).to(torch.float8_e4m3fn), scale


def indexer_cache_views(packet: QSAIndexerCache) -> tuple[torch.Tensor, torch.Tensor]:
    """Expose key and scale tensors for either cache allocation layout."""
    if isinstance(packet, tuple):
        keys, scales = packet
        return keys, scales if keys.dtype == torch.uint8 else scales.squeeze(-1)
    pages, states, heads, width = packet.shape
    mxfp4 = width == INDEXER_MXFP4_PACKET_BYTES
    if heads != 1 or packet.dtype != torch.uint8 or (not mxfp4 and width != _HEAD_DIM + 4):
        raise ValueError("Invalid FP8 indexer cache packet")
    alignment = 2 if mxfp4 else 4
    if packet.storage_offset() % alignment or (pages > 1 and packet.stride(0) % alignment):
        kind = "MXFP4" if mxfp4 else "FP8"
        raise ValueError(f"{kind} indexer cache packet must be {alignment}-byte aligned")
    key_width = INDEXER_MXFP4_KEY_BYTES if mxfp4 else _HEAD_DIM
    keys, scales = packet.view(pages, states * width).split((states * key_width, states * (width - key_width)), dim=-1)
    keys = keys.view(pages, states, 1, key_width)
    if mxfp4:
        return keys, scales.view(torch.float8_e8m0fnu).view(pages, states, 1, INDEXER_MXFP4_SCALE_BYTES // 2, 2)
    return keys.view(torch.float8_e4m3fn), scales.view(torch.float32).view(pages, states, 1)


def can_pair_mxfp4_indexer_pages(cache: QSAIndexerCache) -> bool:
    """Only adjacent, contiguous K and E8M0 planes can alias 64-state pages."""
    if not isinstance(cache, tuple) or len(cache) != 2:
        return False
    keys, scales = cache
    return (
        keys.ndim == 4
        and keys.shape[0] > 0
        and keys.shape[0] % 2 == 0
        and keys.shape[1:] == (_QLI_SMALL_PAGE_STATES, 1, INDEXER_MXFP4_KEY_BYTES)
        and scales.shape == (*keys.shape[:3], INDEXER_MXFP4_SCALE_BYTES // 2, 2)
        and keys.dtype == torch.uint8
        and scales.dtype == torch.float8_e8m0fnu
        and keys.device == scales.device
        and keys.is_contiguous()
        and scales.is_contiguous()
    )


def store_quantized_indexer_rows(packet: QSAIndexerCache, slots: torch.Tensor, rows: torch.Tensor) -> None:
    from vllm_ascend.ops.triton.qwen4_exp.qsa import qsa_store_cache_rows

    keys, scales = indexer_cache_views(packet)
    if keys.dtype == torch.uint8:
        store_mxfp4_indexer_keys(rows, keys, scales, slots)
        return

    key_rows, scale_rows = quantize_indexer_rows(rows)
    slots = slots.contiguous()
    qsa_store_cache_rows(keys.view(torch.uint8), slots, key_rows.view(torch.uint8))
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


def _remap_bf16_indexer_pages(
    cache: torch.Tensor,
    block_table: torch.Tensor,
    remapped_tables: dict[tuple[object, ...], torch.Tensor],
) -> tuple[torch.Tensor, torch.Tensor]:
    """Expose dense kernel pages in the BF16 slab without moving cache data."""
    num_pages, page_rows = cache.shape[:2]
    width = _HEAD_DIM
    row_stride, misalignment = divmod(cache.stride(0), width)
    kernel_rows = math.gcd(page_rows, row_stride)
    if kernel_rows > _MAX_INDEXER_PAGE_ROWS:
        # HiSparse can pack 1,088 rows at TP1. Split only the operator view.
        kernel_rows = math.gcd(kernel_rows, _MAX_INDEXER_PAGE_ROWS)
    if (
        cache.shape[2:] != (1, width)
        or cache.stride(1) != width
        or cache.stride(3) != 1
        or misalignment
        or row_stride < page_rows
        or kernel_rows < 16
        or kernel_rows % 16
        or (num_pages - 1) * row_stride + page_rows >= (2**31) * kernel_rows
    ):
        if page_rows > _MAX_INDEXER_PAGE_ROWS:
            raise ValueError(
                f"Cannot split oversized BF16 LightningIndexerV2 pages (limit {_MAX_INDEXER_PAGE_ROWS} rows): "
                f"shape={tuple(cache.shape)}, stride={cache.stride()}"
            )
        return cache, block_table
    subpages_per_page = page_rows // kernel_rows
    kernel_page_stride = row_stride // kernel_rows
    dense_pages = (num_pages - 1) * kernel_page_stride + subpages_per_page
    dense = cache.as_strided((dense_pages, kernel_rows, 1, width), (kernel_rows * width, width, width, 1))
    # Each layer has its own K storage. Only the remapped table is shared.
    table_view = (block_table.data_ptr(), block_table.shape, block_table.stride())
    layout = (num_pages, subpages_per_page, kernel_page_stride, table_view)
    if layout in remapped_tables:
        return dense, remapped_tables[layout]
    offsets = torch.arange(subpages_per_page, dtype=block_table.dtype, device=cache.device)
    local_pages = block_table[..., None] * kernel_page_stride + offsets
    valid = (block_table >= 0) & (block_table < num_pages)
    remapped = local_pages.masked_fill_(~valid[..., None], -1).flatten(1)
    remapped_tables[layout] = remapped
    return dense, remapped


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
    *,
    union_only: bool,
    prequantized_qli_query: tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None = None,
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
    query_codes, query_scales, weights = (
        prequantized_qli_query if prequantized_qli_query is not None else prepare_qli_query(query)
    )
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
    groups = groups.squeeze(1)
    if union_only:
        return groups
    pack_args = (groups, positions, lengths, token_to_req, compress_ratio, token_topk)
    pack_qsa_group_indices_npu(*pack_args, out[:rows, : block_topk + compress_ratio - 1])
    return out


def _prepare_request_batched_lightning_v2(
    query: torch.Tensor,
    compressed_key_cache: QSAIndexerCache,
    attn_metadata: QSAIndexerMetadataProtocol,
    lengths: torch.Tensor,
    compress_ratio: int,
    *,
    quant_mode: int,
    decode_width: int,
    prequantized_qli_query: tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None = None,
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
    if quant_mode == QSAIndexerFormat.INT8_DYNAMIC.quant_mode:
        assert isinstance(compressed_key_cache, torch.Tensor)
        key_view, key_scale = qsa_int8_c8_indexer_cache_views(compressed_key_cache)
        query_codes, query_scale, weights = (
            prequantized_qli_query if prequantized_qli_query is not None else prepare_qli_query(query)
        )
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
        quant_kwargs: dict[str, Any] = {"quant_mode": quant_mode, "max_seqlen_q": decode_width}
        meta_kwargs: dict[str, Any] = {
            "quant_mode": quant_mode,
            "max_seqlen_q": decode_width,
            "max_seqlen_k": max_seqlen_k,
        }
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
        if quant_mode:
            compressed_key_cache, key_scale = indexer_cache_views(compressed_key_cache)
            if prequantized_qli_query is not None and quant_mode == QSAIndexerFormat.FP8_E4M3.quant_mode:
                query, query_scale, _ = prequantized_qli_query
            else:
                query, query_scale = quantize_indexer_rows(query, quant_mode)
            quant_args = (
                query_scale.squeeze(-1) if quant_mode == QSAIndexerFormat.FP8_E4M3.quant_mode else query_scale,
                key_scale,
            )
            quant_kwargs = {"quant_mode": quant_mode}
            meta_kwargs = {"quant_mode": quant_mode}
        else:
            assert isinstance(compressed_key_cache, torch.Tensor)
            quant_args = ()
            quant_kwargs = {}
            meta_kwargs = {}
    field = INDEXER_METADATA_FIELDS[quant_mode]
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


# The indexer key cache and query heads are replicated across TP ranks, so
# scoring all prefill rows on every rank is redundant work. Score per-rank row
# slices in parallel and all-gather the selected group ids instead.
_TP_SHARD_MIN_ROWS = 2048
_TP_SHARD_SCALARS: dict = {}


def _tp_shard_scalar(value: int, device, stream_key):
    key = ("scalar", stream_key, value)
    t = _TP_SHARD_SCALARS.get(key)
    if t is None:
        t = torch.tensor(value, dtype=torch.int32, device=device)
        _TP_SHARD_SCALARS[key] = t
    return t


def _tp_shard_lightning(
    indexer_op,
    metadata_op,
    q_in,
    k_in,
    weights,
    block_topk,
    block_table,
    common,
    meta_kwargs,
    attn_metadata,
    compress_ratio,
    rows,
):
    """Score bf16 LightningIndexerV2 rows in per-rank pieces and all-gather.

    Each (rank, request) piece is scored as a mini-request whose visible context
    ends at the piece's last row: seqused_k = ceil(P_end/ratio) and
    cmp_residual = P_end % ratio, with P_end = logical_positions[piece_last] + 1.
    Everything is derived on device (no host sync). Row scores are independent,
    so the result is quality-equivalent; bf16 score ties only make the top-k
    tie-breaking order-dependent, matching the accepted A5 shard_prefill_li
    behaviour. Returns None (caller falls back to full scoring) when TP is
    disabled or the piece metadata cannot be built.
    """
    try:
        from vllm.distributed import get_tp_group

        tp = get_tp_group()
        tp_size = tp.world_size
        if tp_size <= 1 or tp.device_group is None:
            return None
        rank = tp.rank_in_group
        shard = (rows + tp_size - 1) // tp_size
        if shard >= rows:
            return None
        lo = shard * rank
        hi = min(lo + shard, rows)
        device = q_in.device
        stream_key = torch.npu.current_stream(device).npu_stream
        lo_t = _tp_shard_scalar(lo, device, stream_key)
        hi_t = _tp_shard_scalar(hi, device, stream_key)

        qsl = attn_metadata.query_start_loc
        starts = qsl[:-1].to(torch.int32)
        ends = qsl[1:].to(torch.int32)
        piece_len = ends.clamp(lo_t, hi_t) - starts.clamp(lo_t, hi_t)
        local_cu = torch.cat([piece_len.new_zeros(1), piece_len.cumsum(0)]).to(torch.int32)

        positions = attn_metadata.logical_positions
        last_row = (ends.clamp(lo_t, hi_t) - 1).clamp_min(0)
        p_end = positions[last_row].to(torch.int32) + 1
        base_seqk = common["seqused_k"].to(torch.int32)
        p_end = torch.where(piece_len > 0, p_end, base_seqk * compress_ratio)
        seqk_piece = (p_end + compress_ratio - 1) // compress_ratio
        res_piece = p_end % compress_ratio

        common_s = dict(common)
        common_s["cu_seqlens_q"] = local_cu
        common_s["seqused_k"] = seqk_piece
        common_s["cmp_residual_k"] = res_piece
        metadata = metadata_op(
            q_in.shape[1],
            1,
            _HEAD_DIM,
            block_topk,
            batch_size=seqk_piece.shape[0],
            **meta_kwargs,
            **common_s,
        )
        local_groups, _ = indexer_op(
            q_in[lo:hi],
            k_in,
            weights[lo:hi],
            block_topk,
            block_table=block_table,
            metadata=metadata,
            return_value=0,
            **common_s,
        )
        local_groups = local_groups.reshape(hi - lo, block_topk)
        pad = torch.zeros(shard, block_topk, dtype=local_groups.dtype, device=device)
        pad[: hi - lo] = local_groups
        gathered = torch.empty(tp_size * shard, block_topk, dtype=local_groups.dtype, device=device)
        torch.distributed.all_gather_into_tensor(gathered, pad.contiguous(), group=tp.device_group)
        logger.info_once("QSA TP-shard LightningIndexerV2: rows=%d shard=%d tp=%d", rows, shard, tp_size)
        return gathered[:rows].unsqueeze(1)
    except Exception:
        logger.exception("QSA TP-shard LightningIndexerV2 failed; falling back to full scoring")
        return None


def qsa_select_paged_tokens_lightning_v2(
    query: torch.Tensor,
    compressed_key_cache: QSAIndexerCache,
    attn_metadata: QSAIndexerMetadataProtocol,
    token_topk: int,
    compress_ratio: int,
    out: torch.Tensor | None = None,
    *,
    indexer_format: QSAIndexerFormat | None = None,
    hisparse_page_tables: dict[tuple[object, ...], torch.Tensor] | None = None,
    read_block_table: torch.Tensor | None = None,
    out_prefilled: bool = False,
    main_key: torch.Tensor | None = None,
    main_value: torch.Tensor | None = None,
    main_key_cache: torch.Tensor | None = None,
    main_value_cache: torch.Tensor | None = None,
    main_slot_mapping: torch.Tensor | None = None,
    main_source_row_map: torch.Tensor | None = None,
    union_only: bool = False,
    prequantized_qli_query: tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None = None,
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

    Union-only prefill reuses LI output, including its -1 padding, and leaves
    the packed buffer untouched. Store main K/V directly when supplied.
    A3 uses a compact INT32 output buffer. Other profiles preserve the
    established wide layout and clear unused columns before packing. Later MTP
    steps continue to reuse the buffer without invoking selection. DCP can
    pass slices of a buffer prefilled with -1 once for the entire plan.
    """
    rows = query.shape[0]
    hotpath = use_qsa_hotpath()
    packed_width = token_topk // compress_ratio + compress_ratio - 1
    output_width = packed_width if hotpath else token_topk + compress_ratio - 1
    if out is None:
        out = torch.empty((rows, output_width), dtype=torch.int32, device=query.device)
        out_prefilled = False
    elif out.ndim != 2 or out.shape[0] < rows or out.shape[1] != output_width:
        raise ValueError("QSA selection output does not match the hardware buffer layout")
    if not hotpath and not out_prefilled:
        out.fill_(-1)
    if not rows:
        return out

    quant_mode = _cache_quant_mode(compressed_key_cache)
    if indexer_format is not None and indexer_format.quant_mode not in (0, quant_mode):
        raise ValueError(f"QSA {indexer_format.value} indexer format does not match the compressed key cache")
    int8_quantized = quant_mode == QSAIndexerFormat.INT8_DYNAMIC.quant_mode
    decode_width = request_batched_decode_width(attn_metadata, rows) if int8_quantized else 0
    if int8_quantized and not decode_width:
        assert isinstance(compressed_key_cache, torch.Tensor)
        return _select_paged_tokens_int8_per_row(
            query,
            compressed_key_cache,
            attn_metadata,
            token_topk,
            compress_ratio,
            out,
            union_only=union_only,
            prequantized_qli_query=prequantized_qli_query,
        )

    # Register CANN Torch operators lazily in the executing worker.
    import cann_ops_transformer  # noqa: F401

    requests = attn_metadata.seq_lens.shape[0]
    lengths = attn_metadata.seq_lens[:requests]
    block_table = attn_metadata.block_table
    if read_block_table is not None and can_pair_mxfp4_indexer_pages(compressed_key_cache):
        keys, scales = compressed_key_cache
        states = 2 * _QLI_SMALL_PAGE_STATES
        compressed_key_cache = (keys.view(-1, states, *keys.shape[2:]), scales.view(-1, states, *scales.shape[2:]))
        block_table = read_block_table
        logger.info_once("QSA C4 QLI uses 64 compressed entries per read page (mode 5).")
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
        quant_mode=quant_mode,
        decode_width=decode_width,
        prequantized_qli_query=prequantized_qli_query,
    )
    block_topk = token_topk // compress_ratio
    ops = torch.ops.cann_ops_transformer
    metadata_op = ops.quant_lightning_indexer_metadata if quant_mode else ops.lightning_indexer_metadata
    indexer_op = ops.quant_lightning_indexer if quant_mode else ops.lightning_indexer

    metadata = getattr(attn_metadata, field, None)
    prepared_rows = (
        attn_metadata.num_actual_tokens
        if int8_quantized
        else int(getattr(attn_metadata, "qsa_num_live_tokens", attn_metadata.num_actual_tokens))
    )
    if metadata is None or rows != prepared_rows:
        metadata = metadata_op(q_in.shape[1], 1, _HEAD_DIM, block_topk, batch_size=requests, **meta_kwargs, **common)
    if (
        not quant_mode
        and hisparse_page_tables is not None
        and k_in.dtype == torch.bfloat16
        and k_in.device.type == "npu"
        and block_table.dtype == torch.int32
        and block_table.numel() > 0
        and (
            k_in.shape[1] > _MAX_INDEXER_PAGE_ROWS
            or (get_ascend_device_type() == AscendDeviceType.A3 and not k_in.is_contiguous())
        )
    ):
        k_in, block_table = _remap_bf16_indexer_pages(k_in, block_table[:requests], hisparse_page_tables)
    groups = None
    if quant_mode == 0 and rows >= _TP_SHARD_MIN_ROWS:
        groups = _tp_shard_lightning(
            indexer_op,
            metadata_op,
            q_in,
            k_in,
            weights,
            block_topk,
            block_table[:requests],
            common,
            meta_kwargs,
            attn_metadata,
            compress_ratio,
            rows,
        )
    if groups is None:
        groups, _ = indexer_op(
            q_in,
            k_in,
            weights,
            *quant_args,
            block_topk,
            **quant_kwargs,
            block_table=block_table[:requests],
            metadata=metadata,
            return_value=0,
            **common,
        )
    groups = groups.squeeze(1)
    if union_only:
        if main_key is not None:
            assert main_value is not None and main_slot_mapping is not None
            assert main_key_cache is not None and main_value_cache is not None
            assert main_source_row_map is None
            qsa_store_kv_rows(main_key_cache, main_value_cache, main_slot_mapping, main_key, main_value)
        return groups

    pack_args = (
        groups,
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
