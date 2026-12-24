# SPDX-License-Identifier: Apache-2.0
"""Encode QSA C8 HiSparse rows and run native GBSA on resolved pages."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import torch
import torch_npu

from vllm_ascend.ops.triton.qwen4_exp.mxfp4 import quantize_qsa_mxfp4, store_qsa_mxfp4_kv
from vllm_ascend.ops.triton.qwen4_exp.qsa import store_qsa_mxfp8_kv
from vllm_ascend.ops.triton.qwen4_exp.store_qsa_c8_kv_rows import store_qsa_c8_kv_rows

from .c8_formats import QSAKVCacheFormat, qsa_c8_key_scale_bytes, qsa_c8_row_width
from .gbsa import GBSA_COMPRESS_RATIO, GBSA_PAGE_SIZE, GBSA_RESIDUAL_TOKENS, qsa_gbsa_attention
from .qsa import AscendQwen4ExpQSAAttention, _quantize_qsa_mxfp8_kv

if TYPE_CHECKING:
    from .hisparse import AscendQSAHiSparseMetadata
    from .lightning_indexer import QSAIndexerMetadataProtocol

_DECODE_QUERY_CHUNK = 32
_INT8_C8_DECODE_QUERY_CHUNK = 64
_MXFP8_C8_DECODE_QUERY_CHUNK = 128


@dataclass(frozen=True)
class ResidentQsaC8:
    """Non-owning views of the HiSparse device group, indexed by physical block ID."""

    key: torch.Tensor
    value: torch.Tensor
    key_scale: torch.Tensor
    value_scale: torch.Tensor
    pages: torch.Tensor
    max_seq_len: int


@dataclass(frozen=True)
class ResidentQsaBatch:
    """Device-side addressing shared by layers with the same resident geometry."""

    slots: torch.Tensor
    table: torch.Tensor
    token_to_req: torch.Tensor
    positions: torch.Tensor
    seq_lens: torch.Tensor
    group_map: tuple[int, torch.Tensor] | None = None


def bind_resident_qsa_c8(
    layer: AscendQwen4ExpQSAAttention, storage: torch.Tensor, pages: torch.Tensor, max_seq_len: int
) -> ResidentQsaC8:
    """Split each device region into native K, V and scale planes without copying."""
    if not layer.qsa_kv_format.is_mx or layer.head_dim != 256 or layer.num_kv_heads != 1:
        raise ValueError("Resident QSA requires MXFP8 or MXFP4, D256 and a single local KV head")
    c4 = layer.qsa_kv_format is QSAKVCacheFormat.MXFP4_C4
    width = 272 if c4 else 544
    raw = storage.view(torch.uint8)
    if c4 and not getattr(layer, "_qsa_cold_range", None):
        # For each of the two halves, the same twelve layers occupy
        # consecutive page regions. GBSA sees two pages per physical block.
        pitch, rem = divmod(raw.stride(0), 2)
        if rem or raw.storage_offset() + GBSA_PAGE_SIZE * width > pitch:
            raise ValueError("Two C4 layer banks must fit in a single device block")
        raw = raw.as_strided((2 * raw.size(0), *raw.shape[1:]), (pitch, *raw.stride()[1:]))
    if raw.ndim != 3 or raw.shape[1:] != (GBSA_PAGE_SIZE, width) or raw.stride()[1:] != (width, 1):
        raise ValueError("Resident QSA requires contiguous 128-token physical page interiors")
    if raw.stride(0) < GBSA_PAGE_SIZE * width or raw.stride(0) % 512:
        raise ValueError("Incompatible resident QSA block stride")
    if pages.ndim != 2 or pages.shape[1] * GBSA_PAGE_SIZE < max_seq_len or pages.device != storage.device:
        raise ValueError("HiSparse device table does not cover the configured context")
    flat = raw.flatten(1)
    channels = layer.head_dim // 2 if c4 else layer.head_dim
    size = GBSA_PAGE_SIZE * channels
    scale = GBSA_PAGE_SIZE * layer.head_dim // 32
    shape = (GBSA_PAGE_SIZE, 1, channels)
    dtype = torch.uint8 if c4 else torch.float8_e4m3fn
    key = flat[:, :size].unflatten(1, shape).view(dtype)
    value = flat[:, size : 2 * size].unflatten(1, shape).view(dtype)
    k_scale = flat[:, 2 * size : 2 * size + scale].unflatten(1, (GBSA_PAGE_SIZE, 1, 8))
    v_scale = flat[:, 2 * size + scale : 2 * size + 2 * scale].unflatten(1, (2, 1, 256, 2))
    return ResidentQsaC8(key, value, k_scale, v_scale.view(torch.float8_e8m0fnu), pages, max_seq_len)


def prepare_resident_qsa_c8(
    native: ResidentQsaC8,
    metadata: AscendQSAHiSparseMetadata,
    indexer_metadata: QSAIndexerMetadataProtocol,
    state_indices: torch.Tensor,
    slot_mapping: torch.Tensor,
    *,
    request_offset: int = 0,
) -> ResidentQsaBatch:
    """Use HiSparse physical write slots and the current request-to-state permutation."""
    num_states = native.pages.shape[0]
    if request_offset < 0 or request_offset + metadata.num_reqs > num_states or num_states != state_indices.numel():
        raise ValueError("Resident QSA cache must cover all HiSparse request states")
    n = metadata.num_actual_tokens
    states = state_indices[request_offset : request_offset + metadata.num_reqs]
    requests = metadata.req_id_per_token[:n]
    positions = indexer_metadata.logical_positions[:n]
    invalid = (states < 0) | (states >= num_states)
    table = native.pages.index_select(0, states.clamp(0, num_states - 1))
    lengths = indexer_metadata.seq_lens[: metadata.num_reqs].masked_fill(invalid, 0)
    # Slots come from the device group, never from the Host source. Graph
    # padding is -1. Do not let an invalid request write a live page.
    rows = min(n, metadata.slot_mapping.shape[0], slot_mapping.numel())
    reqs = requests[:rows]
    valid = (reqs >= 0) & (reqs < metadata.num_reqs)
    valid &= ~invalid.index_select(0, reqs.clamp(0, metadata.num_reqs - 1))
    valid &= (positions[:rows] >= 0) & (positions[:rows] < native.max_seq_len)
    if native.key.dtype == torch.uint8:
        # Device storage is charged in pairs. Host pages and GBSA positions
        # remain in 128-token units, including partial and speculative rows.
        p = torch.arange(table.shape[1], dtype=torch.int32, device=table.device)
        pool = table.index_select(1, p // 2)
        table = (pool * 2 + p % 2).masked_fill_(pool <= 0, 0)
        seq = reqs.clamp(0, metadata.num_reqs - 1)
        pos = positions[:rows]
        index = seq * table.shape[1] + (pos // GBSA_PAGE_SIZE).clamp(0, table.shape[1] - 1)
        page = table.flatten().index_select(0, index.long())
        valid &= (page > 0) & (metadata.slot_mapping[:rows] >= 0) & (pos < lengths.index_select(0, seq))
        slots = (page * GBSA_PAGE_SIZE + pos % GBSA_PAGE_SIZE).masked_fill_(~valid, -1)
    else:
        slots = slot_mapping[:rows].masked_fill(~valid, -1)
    return ResidentQsaBatch(slots, table, requests, positions, lengths)


def store_resident_qsa_c8(
    layer: AscendQwen4ExpQSAAttention,
    native: ResidentQsaC8,
    slots: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
) -> None:
    """Quantize and store once. A block reassigned from another pool user needs fresh V scales."""
    rows = slots.numel()
    if not rows:
        return
    if native.key.dtype == torch.uint8:
        store_qsa_mxfp4_kv(
            key[:rows],
            value[:rows],
            layer.v_cache_scale_reciprocal,
            native.key,
            native.value,
            native.key_scale,
            slots,
            is_hnd=False,
            v_scale=layer.attn.v_cache_scale,
            v_scale_cache=native.value_scale,
        )
        return
    key_codes, value_codes, key_scale = _quantize_qsa_mxfp8_kv(key[:rows], value[:rows], layer.v_cache_scale_reciprocal)
    store_qsa_mxfp8_kv(
        key_codes,
        value_codes,
        key_scale,
        native.key,
        native.value,
        native.key_scale,
        slots,
        v_scale=layer.attn.v_cache_scale,
        v_scale_cache=native.value_scale,
    )


def attend_resident_qsa_c8(
    layer: AscendQwen4ExpQSAAttention,
    native: ResidentQsaC8,
    batch: ResidentQsaBatch,
    compact: torch.Tensor,
    query: torch.Tensor,
    output: torch.Tensor,
) -> torch.Tensor:
    """Use logical LI-v2 indices and the dense GBSA sorting and causal mask path."""
    if native.key.dtype == torch.uint8:
        query, q_scale = quantize_qsa_mxfp4(query)
    else:
        query, q_scale = torch_npu.npu_dynamic_mx_quant(query.contiguous(), dst_type=torch.float8_e4m3fn)
    return qsa_gbsa_attention(
        query,
        native.key,
        native.value,
        compact,
        batch.table,
        batch.token_to_req,
        batch.positions,
        batch.seq_lens,
        output,
        q_scale=q_scale.view(torch.float8_e8m0fnu),
        k_scale=native.key_scale.view(torch.float8_e8m0fnu).unflatten(-1, (layer.head_dim // 64, 2)),
        v_scale=native.value_scale,
        **({"group_map": batch.group_map} if batch.group_map is not None else {}),
    )


def _pack_c8_components(
    kv_format: QSAKVCacheFormat, key_codes: torch.Tensor, value_codes: torch.Tensor, key_scale: torch.Tensor
) -> torch.Tensor:
    rows, heads, head_dim = key_codes.shape
    head_scale_bytes = qsa_c8_key_scale_bytes(kv_format, head_dim)
    payload_bytes = heads * (2 * head_dim + head_scale_bytes)
    row_width = qsa_c8_row_width(kv_format, heads, head_dim)
    packed = key_codes.new_zeros((rows, row_width), dtype=torch.uint8)
    kv_bytes = heads * head_dim
    packed[:, :kv_bytes].copy_(key_codes.contiguous().view(torch.uint8).reshape(rows, kv_bytes))
    packed[:, kv_bytes : 2 * kv_bytes].copy_(value_codes.contiguous().view(torch.uint8).reshape(rows, kv_bytes))
    # A single local KV head can retain a non-unit singleton stride after
    # contiguous(); dtype views require a unit stride even on that axis.
    flat_scale = key_scale.contiguous().as_strided((key_scale.numel(),), (1,))
    packed[:, 2 * kv_bytes : payload_bytes].copy_(flat_scale.view(torch.uint8).reshape(rows, heads * head_scale_bytes))
    return packed


def pack_qsa_c8_rows(
    layer: AscendQwen4ExpQSAAttention,
    key: torch.Tensor,
    value: torch.Tensor,
) -> torch.Tensor:
    """Reuse the dense QSA quantizers and serialize current rows before Host mirroring."""
    kv_format = layer.qsa_kv_format
    rows, heads, head_dim = key.shape
    if not rows:
        return key.new_empty((0, qsa_c8_row_width(kv_format, heads, head_dim)), dtype=torch.uint8)
    if kv_format is QSAKVCacheFormat.INT8_C8:
        pages = (rows + GBSA_PAGE_SIZE - 1) // GBSA_PAGE_SIZE
        key_codes = key.new_empty((pages, GBSA_PAGE_SIZE, heads, head_dim), dtype=torch.int8)
        value_codes = torch.empty_like(key_codes)
        key_scale = key.new_empty((pages, heads, GBSA_PAGE_SIZE), dtype=torch.float32)
        slots = torch.arange(rows, dtype=torch.int64, device=key.device)
        store_qsa_c8_kv_rows(key_codes, value_codes, key_scale, slots, key, value, layer.fa_v.scale)
        return _pack_c8_components(
            kv_format,
            key_codes.flatten(0, 1)[:rows],
            value_codes.flatten(0, 1)[:rows],
            key_scale.transpose(1, 2).reshape(-1, heads)[:rows],
        )

    if kv_format is not QSAKVCacheFormat.MXFP8_C8:
        raise ValueError("QSA C8 HiSparse requires INT8 or MXFP8 main KV")
    key_codes, value_codes, key_scale = _quantize_qsa_mxfp8_kv(key, value, layer.v_cache_scale_reciprocal)
    return _pack_c8_components(kv_format, key_codes, value_codes, key_scale)


def _unpack_c8_pages(
    kv_format: QSAKVCacheFormat,
    packed: torch.Tensor,
    heads: int,
    head_dim: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Return native K/V pages and dynamic K scales without changing their bits."""
    row_width = qsa_c8_row_width(kv_format, heads, head_dim)
    if packed.ndim != 3 or packed.shape[1] != GBSA_PAGE_SIZE or packed.stride(-1) != 1:
        raise ValueError("QSA C8 HiSparse requires densely packed 128-token kernel pages")
    if packed.dtype not in (torch.bfloat16, torch.uint8) or packed.shape[-1] * packed.element_size() != row_width:
        raise ValueError("QSA C8 HiSparse cache has an incompatible opaque row width")
    raw = packed.view(torch.uint8)
    kv_bytes = heads * head_dim
    head_scale_bytes = qsa_c8_key_scale_bytes(kv_format, head_dim)
    scale_end = 2 * kv_bytes + heads * head_scale_bytes
    dtype = torch.int8 if kv_format is QSAKVCacheFormat.INT8_C8 else torch.float8_e4m3fn
    keys = raw[..., :kv_bytes].contiguous().view(dtype).unflatten(-1, (heads, head_dim))
    values = raw[..., kv_bytes : 2 * kv_bytes].contiguous().view(dtype).unflatten(-1, (heads, head_dim))
    scale = raw[..., 2 * kv_bytes : scale_end].contiguous()
    if kv_format is QSAKVCacheFormat.INT8_C8:
        return keys, values, scale.view(torch.float32).transpose(1, 2).contiguous()
    return keys, values, scale.view(torch.float8_e8m0fnu).unflatten(-1, (heads, head_dim // 64, 2))


def _resolved_qsa_c8_layout(
    physical: torch.Tensor, cache_pages: int, page_tokens: int, page_stride_rows: int
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Keep complete groups and valid tail tokens, then map strided IDs to virtual rows."""
    if (
        physical.ndim != 2
        or physical.shape[1] <= GBSA_RESIDUAL_TOKENS
        or (physical.shape[1] - GBSA_RESIDUAL_TOKENS) % GBSA_COMPRESS_RATIO
    ):
        raise ValueError("QSA C8 HiSparse requires four resolved rows per group and a separate tail")
    pages = physical.div(page_stride_rows, rounding_mode="floor")
    offsets = physical.remainder(page_stride_rows)
    valid = (physical >= 0) & (pages < cache_pages) & (offsets < page_tokens)
    groups = valid[:, :-GBSA_RESIDUAL_TOKENS].unflatten(-1, (-1, GBSA_COMPRESS_RATIO)).all(-1)
    tails = valid[:, -GBSA_RESIDUAL_TOKENS:]
    keep = torch.cat((groups.repeat_interleave(GBSA_COMPRESS_RATIO, dim=-1), tails), dim=-1)
    virtual = (pages * page_tokens + offsets).masked_fill(~keep, -1)
    lanes = torch.arange(physical.shape[1], dtype=torch.float32, device=physical.device)
    order = torch.where(keep, lanes, lanes + physical.shape[1]).argsort(dim=-1)
    virtual = virtual.gather(1, order)
    group_counts = groups.sum(dim=-1, dtype=torch.int32)
    tail_counts = tails.sum(dim=-1, dtype=torch.int32)
    tail_starts = group_counts * GBSA_COMPRESS_RATIO
    lengths = tail_starts + tail_counts
    group_ids = torch.arange(groups.shape[-1], dtype=torch.int32, device=physical.device)
    tail_ids = torch.arange(GBSA_RESIDUAL_TOKENS, dtype=torch.int32, device=physical.device)
    compact = torch.cat(
        (
            group_ids.expand(groups.shape).masked_fill(group_ids >= group_counts[:, None], -1),
            (tail_starts[:, None] + tail_ids).masked_fill(tail_ids >= tail_counts[:, None], -1),
        ),
        dim=-1,
    )
    pages_per_query = (physical.shape[1] + GBSA_PAGE_SIZE - 1) // GBSA_PAGE_SIZE
    table = torch.arange(physical.shape[0] * pages_per_query, dtype=torch.int32, device=physical.device).reshape(
        physical.shape[0], pages_per_query
    )
    return virtual, compact, lengths, table


def _attend_qsa_c8_pages(
    layer: AscendQwen4ExpQSAAttention,
    query: torch.Tensor,
    pages: tuple[torch.Tensor, torch.Tensor, torch.Tensor],
    compact: torch.Tensor,
    table: torch.Tensor,
    req_ids: torch.Tensor,
    positions: torch.Tensor,
    seq_lens: torch.Tensor,
    output: torch.Tensor,
    query_start_loc: torch.Tensor | None,
) -> torch.Tensor:
    keys, values, k_scale = pages
    if layer.qsa_kv_format is QSAKVCacheFormat.INT8_C8:
        q_scale, v_scale, p_scale = None, layer.fa_v.scale, layer.c8_p_scale
    else:
        query, q_scale = torch_npu.npu_dynamic_mx_quant(query.contiguous(), dst_type=torch.float8_e4m3fn)
        q_scale = q_scale.view(torch.float8_e8m0fnu)
        heads, head_dim = layer.num_kv_heads, layer.head_dim
        v_scale = layer.attn.v_cache_scale.view(torch.uint8).reshape(1, 1, heads, head_dim, 1)
        v_scale = v_scale.expand(keys.shape[0], 2, heads, head_dim, 2).contiguous().view(torch.float8_e8m0fnu)
        p_scale = None
    # Private pages have query boundaries independent of the original batch.
    return qsa_gbsa_attention(
        query,
        keys,
        values,
        compact,
        table,
        req_ids,
        positions,
        seq_lens,
        output,
        query_start_loc=query_start_loc,
        max_query_len=1,
        q_scale=q_scale,
        k_scale=k_scale,
        v_scale=v_scale,
        p_scale=p_scale,
    )


def _gather_resolved_qsa_c8_pages(
    layer: AscendQwen4ExpQSAAttention,
    packed: torch.Tensor,
    virtual: torch.Tensor,
    pages_per_query: int,
    allow_fused_gather: bool,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    kv_format, heads, head_dim = layer.qsa_kv_format, layer.num_kv_heads, layer.head_dim
    if allow_fused_gather and heads == 1 and packed.device.type == "npu":
        from vllm_ascend.ops.triton.qwen4_exp.qsa_int8_c8_gather import try_gather_qsa_c8_pages

        pages = try_gather_qsa_c8_pages(packed, virtual, pages_per_query, head_dim, kv_format)
        if pages is not None:
            return pages

    from vllm_ascend.hisparse.cache_ops import gather_resident_rows

    num_queries = virtual.shape[0]
    padded_width = pages_per_query * GBSA_PAGE_SIZE
    # The gather kernel substitutes row zero for -1. GBSA uses the selected
    # lengths, so those fixed-shape padding rows are never visible.
    gather_ids = virtual.new_full((num_queries, padded_width), -1)
    gather_ids[:, : virtual.shape[1]].copy_(virtual)
    native = packed.new_empty((num_queries * pages_per_query, GBSA_PAGE_SIZE, packed.shape[-1]))
    gather_resident_rows(packed, native, gather_ids.flatten())
    return _unpack_c8_pages(kv_format, native, heads, head_dim)


def _attend_resolved_qsa_c8_chunk(
    layer: AscendQwen4ExpQSAAttention,
    query: torch.Tensor,
    packed: torch.Tensor,
    physical: torch.Tensor,
    output: torch.Tensor,
    lengths: torch.Tensor,
    page_stride_rows: int,
    allow_fused_gather: bool,
) -> None:
    num_queries = query.shape[0]
    cache_pages, page_tokens, _ = packed.shape
    layout = None
    if allow_fused_gather and layer.num_kv_heads == 1 and layer.head_dim == 256 and physical.device.type == "npu":
        from vllm_ascend.ops.triton.qwen4_exp.qsa_int8_c8_gather import try_prepare_qsa_c8_decode_layout

        layout = try_prepare_qsa_c8_decode_layout(physical, lengths, cache_pages, page_tokens, page_stride_rows)
    if layout is None:
        virtual, compact, selected_lengths, table = _resolved_qsa_c8_layout(
            physical, cache_pages, page_tokens, page_stride_rows
        )
        positions = selected_lengths - 1
        req_ids = torch.arange(num_queries, dtype=torch.int32, device=query.device)
        cu_q = torch.arange(num_queries + 1, dtype=torch.int64, device=query.device)
    else:
        virtual, compact, table, req_ids, positions, cu_q = layout
        selected_lengths = lengths
    pages = _gather_resolved_qsa_c8_pages(layer, packed, virtual, table.shape[1], allow_fused_gather)
    _attend_qsa_c8_pages(layer, query, pages, compact, table, req_ids, positions, selected_lengths, output, cu_q)
    if layout is None:
        lengths.copy_(selected_lengths)


def _resolved_qsa_c8_chunk_size(
    layer: AscendQwen4ExpQSAAttention,
    packed: torch.Tensor,
    physical: torch.Tensor,
    page_stride_rows: int,
    allow_fused_gather: bool,
) -> int:
    if (
        physical.shape[0] <= _DECODE_QUERY_CHUNK
        or not allow_fused_gather
        or layer.num_kv_heads != 1
        or layer.head_dim != 256
        or physical.device.type != "npu"
        or packed.device != physical.device
    ):
        return _DECODE_QUERY_CHUNK

    from vllm_ascend.device.hardware_profile import HardwareCapability, get_current_hardware_profile
    from vllm_ascend.ops.triton.qwen4_exp.qsa_int8_c8_gather import (
        supports_qsa_c8_decode_layout,
        supports_qsa_c8_packed_pages,
    )

    fmt = layer.qsa_kv_format
    if not supports_qsa_c8_packed_pages(packed, layer.head_dim, fmt) or not supports_qsa_c8_decode_layout(
        physical, packed.shape[0], packed.shape[1], page_stride_rows
    ):
        return _DECODE_QUERY_CHUNK
    # One MXFP8 tile spans 42 MTP2 requests, with at most 139 MiB of private K/V and scales.
    if fmt is QSAKVCacheFormat.MXFP8_C8:
        return _MXFP8_C8_DECODE_QUERY_CHUNK
    if get_current_hardware_profile().supports(HardwareCapability.QSA_INT8_C8_DECODE_CHUNK64):
        return _INT8_C8_DECODE_QUERY_CHUNK
    return _DECODE_QUERY_CHUNK


def attend_resolved_qsa_c8(
    layer: AscendQwen4ExpQSAAttention,
    query: torch.Tensor,
    packed: torch.Tensor,
    physical: torch.Tensor,
    output: torch.Tensor,
    *,
    allow_fused_gather: bool = False,
) -> torch.Tensor:
    """Use bounded private native pages and return valid selected lengths."""
    num_queries = query.shape[0]
    if physical.shape[0] != num_queries:
        raise ValueError("QSA C8 HiSparse requires selected rows for every query")
    lengths = physical.new_empty((num_queries,), dtype=torch.int32)
    if not num_queries:
        return lengths
    token_stride = packed.stride(1)
    if token_stride <= 0 or packed.stride(0) % token_stride:
        raise ValueError("QSA C8 HiSparse page strides must be a multiple of one packed row")
    page_stride_rows = packed.stride(0) // token_stride
    chunk_size = _resolved_qsa_c8_chunk_size(layer, packed, physical, page_stride_rows, allow_fused_gather)
    # Query counts and chunk bounds are fixed for each captured graph shape.
    # Intermediate page storage is released before advancing to the next chunk.
    for start in range(0, num_queries, chunk_size):
        chunk = slice(start, start + chunk_size)
        _attend_resolved_qsa_c8_chunk(
            layer,
            query[chunk],
            packed,
            physical[chunk],
            output[chunk],
            lengths[chunk],
            page_stride_rows,
            allow_fused_gather,
        )
    return lengths


def attend_staged_qsa_c8(
    layer: AscendQwen4ExpQSAAttention,
    query: torch.Tensor,
    packed: torch.Tensor,
    compact: torch.Tensor,
    table: torch.Tensor,
    req_ids: torch.Tensor,
    positions: torch.Tensor,
    seq_lens: torch.Tensor,
    output: torch.Tensor,
) -> torch.Tensor:
    """Run native C8 attention over connector-remapped prefill staging pages."""
    if not query.shape[0]:
        return output
    pages = _unpack_c8_pages(layer.qsa_kv_format, packed, layer.num_kv_heads, layer.head_dim)
    return _attend_qsa_c8_pages(layer, query, pages, compact, table, req_ids, positions, seq_lens, output, None)
