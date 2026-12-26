# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project
"""Bind, write and attend to native MXFP4 and MXFP8 HiSparse pages."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

import torch
import torch_npu

from vllm_ascend.ops.triton.qwen4_exp.mxfp4 import quantize_qsa_mxfp4, store_qsa_mxfp4_kv
from vllm_ascend.ops.triton.qwen4_exp.qsa import store_qsa_mxfp8_kv
from vllm_ascend.ops.triton.qwen4_exp.qsa_layout import (
    GBSA_PAGE_SIZE,
    GBSA_V_SCALE_ALIGNMENT_BYTES,
    MX_SCALE_PACK_SIZE,
    MX_V_SCALE_TILES,
    MXFP4_VALUES_PER_BYTE,
)

from .c8_formats import QSAKVCacheFormat, qsa_c8_key_scale_bytes, qsa_c8_row_width
from .gbsa import qsa_gbsa_attention
from .qsa import AscendQwen4ExpQSAAttention, _quantize_qsa_mxfp8_kv

if TYPE_CHECKING:
    from vllm.v1.hisparse.runtime import HiSparseCacheHandle

    from .hisparse import AscendQSAHiSparseMetadata
    from .lightning_indexer import QSAIndexerMetadataProtocol

# The uniform target fast path covers the current row plus up to three
# speculative rows. Wider and nonuniform batches use row-wise GBSA.
_MAX_PACKED_QUERY_ROWS = 4


@dataclass(frozen=True)
class ResidentQsaPages:
    """Non-owning views of the HiSparse device group, indexed by physical block ID."""

    kv_format: QSAKVCacheFormat
    storage: torch.Tensor
    key: torch.Tensor
    value: torch.Tensor
    key_scale: torch.Tensor
    value_scale: torch.Tensor
    pages: torch.Tensor
    max_seq_len: int


@dataclass(frozen=True)
class _PackedDecode:
    """Uniform target queries. The first layer builds the schedule inside the graph."""

    cu_q: torch.Tensor
    used_q: torch.Tensor
    width: int
    metadata: dict[tuple[object, ...], torch.Tensor] = field(default_factory=dict)


@dataclass(frozen=True)
class ResidentQsaBatch:
    """Device-side addressing shared by layers with the same resident geometry."""

    slots: torch.Tensor
    table: torch.Tensor
    token_to_req: torch.Tensor
    positions: torch.Tensor
    seq_lens: torch.Tensor
    group_map: tuple[int, torch.Tensor] | None = None
    packed: _PackedDecode | None = None


def resident_qsa_pages(
    layer: AscendQwen4ExpQSAAttention, storage: torch.Tensor, *, expand_banks: bool = True
) -> torch.Tensor:
    """Expose the same physical pages to GBSA and decode-side KV import."""
    fmt = layer.qsa_kv_format
    width = qsa_c8_row_width(fmt, layer.num_kv_heads, layer.head_dim)
    raw = storage.view(torch.uint8)
    if raw.ndim != 3 or raw.shape[1:] != (GBSA_PAGE_SIZE, width) or raw.stride()[1:] != (width, 1):
        raise ValueError(f"Resident QSA requires contiguous {GBSA_PAGE_SIZE}-token physical page interiors")
    packing = fmt.resident_packing
    if expand_banks and packing > 1:
        # Each physical block repeats the same layer layout in each bank.
        # Keep the layer offset and step between banks with the shorter pitch.
        pitch, rem = divmod(raw.stride(0), packing)
        if rem or raw.storage_offset() + GBSA_PAGE_SIZE * width > pitch:
            raise ValueError("Packed QSA layer banks must fit in a single device block")
        raw = raw.as_strided((packing * raw.size(0), *raw.shape[1:]), (pitch, *raw.stride()[1:]))
    if raw.stride(0) < GBSA_PAGE_SIZE * width or raw.stride(0) % GBSA_V_SCALE_ALIGNMENT_BYTES:
        raise ValueError("Incompatible resident QSA block stride")
    return raw


def bind_resident_qsa(
    layer: AscendQwen4ExpQSAAttention,
    storage: torch.Tensor,
    pages: torch.Tensor,
    max_seq_len: int,
    *,
    expand_banks: bool = True,
) -> ResidentQsaPages:
    """Split each device region into native K, V and scale planes without copying."""
    raw = resident_qsa_pages(layer, storage, expand_banks=expand_banks)
    if (
        pages.ndim != 2
        or not pages.shape[0]
        or pages.shape[1] * GBSA_PAGE_SIZE < max_seq_len
        or pages.device != storage.device
    ):
        raise ValueError("HiSparse device table does not cover the configured context")
    fmt, heads, dim = layer.qsa_kv_format, layer.num_kv_heads, layer.head_dim
    c4 = fmt is QSAKVCacheFormat.MXFP4_C4
    channels = dim // MXFP4_VALUES_PER_BYTE if c4 else dim
    dtype = torch.uint8 if c4 else torch.float8_e4m3fn
    scale_bytes = qsa_c8_key_scale_bytes(fmt, dim)
    plane_size = GBSA_PAGE_SIZE * heads * channels
    scale_size = GBSA_PAGE_SIZE * heads * scale_bytes
    # Both scale planes have the same byte count but different logical axes.
    # Any alignment padding belongs at the end of the page, after V scales.
    payload = raw.flatten(1)[:, : 2 * (plane_size + scale_size)]
    key, value, k_scale, v_scale = payload.split((plane_size, plane_size, scale_size, scale_size), dim=1)
    shape = (GBSA_PAGE_SIZE, heads, channels)
    return ResidentQsaPages(
        fmt,
        storage,
        key.unflatten(1, shape).view(dtype),
        value.unflatten(1, shape).view(dtype),
        k_scale.unflatten(1, (GBSA_PAGE_SIZE, heads, scale_bytes)),
        v_scale.unflatten(1, (MX_V_SCALE_TILES, heads, dim, MX_SCALE_PACK_SIZE)).view(torch.float8_e8m0fnu),
        pages,
        max_seq_len,
    )


def qsa_request_states(indices: torch.Tensor | None, offset: int, count: int) -> torch.Tensor:
    """Slice the current microbatch. Request slots and device states have independent capacities."""
    if indices is None or offset < 0 or offset + count > indices.numel():
        raise ValueError("HiSparse state indices must cover all requests in the current batch")
    return indices[offset : offset + count]


def prepare_resident_qsa(
    native: ResidentQsaPages,
    metadata: AscendQSAHiSparseMetadata,
    indexer_metadata: QSAIndexerMetadataProtocol,
    state_indices: torch.Tensor | None,
    slot_mapping: torch.Tensor,
    *,
    request_offset: int = 0,
) -> ResidentQsaBatch:
    """Use HiSparse physical write slots and the current request-to-state permutation."""
    num_states = native.pages.shape[0]
    n = metadata.num_actual_tokens
    states = qsa_request_states(state_indices, request_offset, metadata.num_reqs)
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
    packing = native.kv_format.resident_packing
    if packing > 1:
        # The connector counts packed blocks, but Host and GBSA positions
        # address individual pages, including speculative rows.
        p = torch.arange(table.shape[1], dtype=torch.int32, device=table.device)
        pool = table.index_select(1, p // packing)
        table = (pool * packing + p % packing).masked_fill_(pool <= 0, 0)
        seq = reqs.clamp(0, metadata.num_reqs - 1)
        pos = positions[:rows]
        index = seq * table.shape[1] + (pos // GBSA_PAGE_SIZE).clamp(0, table.shape[1] - 1)
        page = table.flatten().index_select(0, index.long())
        valid &= (page > 0) & (metadata.slot_mapping[:rows] >= 0) & (pos < lengths.index_select(0, seq))
        slots = (page * GBSA_PAGE_SIZE + pos % GBSA_PAGE_SIZE).masked_fill_(~valid, -1)
    else:
        slots = slot_mapping[:rows].masked_fill(~valid, -1)
    # Both native formats use logical query rows after resolving their physical slots.
    packed = None
    width = getattr(metadata, "max_query_len", 0)
    if (
        1 < width <= _MAX_PACKED_QUERY_ROWS
        and metadata.num_reqs > 0
        and metadata.num_decodes == metadata.num_reqs
        and metadata.num_decode_tokens == n == rows == metadata.num_reqs * width
    ):
        # UNIFORM_BATCH reserves the capture width even for graph padding.
        # Physical query offsets stay fixed. Only the live KV suffix can
        # contribute, including zero-length requests masked by the connector.
        cu_q = torch.arange(0, n + 1, width, dtype=torch.int64, device=lengths.device)
        packed = _PackedDecode(cu_q, lengths.clamp_max(width).to(torch.int32), width)
    return ResidentQsaBatch(slots, table, requests, positions, lengths, packed=packed)


def store_resident_qsa(
    layer: AscendQwen4ExpQSAAttention,
    native: ResidentQsaPages,
    slots: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
) -> None:
    """Quantize and store once. A block reassigned from another pool user needs fresh V scales."""
    rows = slots.numel()
    if not rows:
        return
    if native.kv_format is QSAKVCacheFormat.MXFP4_C4:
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


def attend_resident_qsa(
    layer: AscendQwen4ExpQSAAttention,
    native: ResidentQsaPages,
    batch: ResidentQsaBatch,
    compact: torch.Tensor,
    query: torch.Tensor,
    output: torch.Tensor,
) -> torch.Tensor:
    """Use logical LI-v2 indices and the dense GBSA sorting and causal mask path."""
    if native.kv_format is QSAKVCacheFormat.MXFP4_C4:
        query, q_scale = quantize_qsa_mxfp4(query)
    else:
        query, q_scale = torch_npu.npu_dynamic_mx_quant(query.contiguous(), dst_type=torch.float8_e4m3fn)
    extra: dict[str, Any] = {}
    if batch.group_map is not None:
        extra["group_map"] = batch.group_map
    elif (
        batch.packed is not None
        and not getattr(layer.indexer, "skip_topk", False)
        and not getattr(layer, "is_mtp_qsa", False)
    ):
        # A draft can reuse an earlier top-k whose tail differs from the
        # current causal suffix. Keep those steps on the row-wise path.
        packed = batch.packed
        extra.update(
            query_start_loc=packed.cu_q,
            max_query_len=packed.width,
            used_q=packed.used_q,
            step_metadata=packed.metadata,
        )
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
        k_scale=native.key_scale.view(torch.float8_e8m0fnu).unflatten(-1, (-1, MX_SCALE_PACK_SIZE)),
        v_scale=native.value_scale,
        **extra,
    )


def run_resident(
    layer: AscendQwen4ExpQSAAttention,
    cache: HiSparseCacheHandle,
    metadata: AscendQSAHiSparseMetadata,
    indexer: QSAIndexerMetadataProtocol,
    compact: torch.Tensor,
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    output: torch.Tensor,
) -> None:
    """Reuse the layer views across steps and the current address map across layers."""
    if cache.view is None or cache.block_table is None or cache.slot_mapping is None:
        raise RuntimeError("Resident QSA needs a bound HiSparse device group")
    native = getattr(layer, "_resident_qsa", None)
    if native is None or native.pages is not cache.block_table or native.storage is not cache.view.cache:
        native = bind_resident_qsa(layer, cache.view.cache, cache.block_table, layer._resident_qsa_limit)
        layer._resident_qsa = native
    if metadata.resident_batch is None:
        forward = getattr(cache, "forward", None)
        metadata.resident_batch = prepare_resident_qsa(
            native,
            metadata,
            indexer,
            cache.runtime.request_state_indices,
            cache.slot_mapping[getattr(forward, "token_offset", 0) :],
            request_offset=getattr(forward, "request_offset", 0),
        )
    batch = metadata.resident_batch
    store_resident_qsa(layer, native, batch.slots, key, value)
    attend_resident_qsa(layer, native, batch, compact, query, output)
