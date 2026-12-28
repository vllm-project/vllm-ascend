# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project
"""Host-backed native MX pages for QSA decode and chunked prefill."""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import TYPE_CHECKING

import torch
from vllm.utils.math_utils import cdiv

from vllm_ascend.hisparse.ascend_hisparse_cache_handle import get_host_block_table
from vllm_ascend.ops.triton.qwen4_exp.qsa_layout import (
    GBSA_GROUPS_PER_PAGE,
    GBSA_PAGE_SIZE,
    GBSA_RESIDUAL_TOKENS,
    LRU_MAX_ROWS,
    LRU_STATS_SIZE,
    REFILL_STATS_SIZE,
)
from vllm_ascend.ops.triton.qwen4_exp.qsa_lru import qsa_lru_refill
from vllm_ascend.ops.triton.qwen4_exp.qsa_residency import qsa_refill_groups, qsa_refill_pages

from .c8_formats import qsa_c8_row_width
from .cache_config import QSA_COLD_PAGES_PER_BLOCK as LANES
from .hisparse_resident import (
    ResidentQsaBatch,
    ResidentQsaPages,
    attend_resident_qsa,
    bind_resident_qsa,
    qsa_request_states,
    store_resident_qsa,
)

if TYPE_CHECKING:
    from vllm.v1.hisparse.runtime import HiSparseCacheHandle

    from .hisparse import AscendQSAHiSparseMetadata
    from .lightning_indexer import QSAIndexerMetadataProtocol
    from .qsa import AscendQwen4ExpQSAAttention


@dataclass
class OffloadViews:
    native: ResidentQsaPages
    storage: torch.Tensor
    device: torch.Tensor
    host: torch.Tensor
    lane: int
    stats: torch.Tensor
    queue: torch.Tensor | None = None


def mapped_qsa_pages(cache: HiSparseCacheHandle, width: int) -> torch.Tensor:
    cpu = cache.runtime.host_cache.view(torch.int8)
    address = cache.runtime.cache_ops.host_mapping.address_of(cpu)
    return torch.ops._C_ascend.hisparse_mapped_host_view(cpu, address).view(torch.uint8).view(-1, GBSA_PAGE_SIZE, width)


def bind_offload(layer: AscendQwen4ExpQSAAttention, cache: HiSparseCacheHandle) -> OffloadViews:
    """Use the same strided GBSA view for permanent KV and shared scratch blocks."""
    if cache.view is None or cache.block_table is None:
        raise RuntimeError("QSA offload needs a bound HiSparse device group")
    storage = cache.view.cache
    raw = storage.view(torch.uint8)
    packing = layer.qsa_kv_format.resident_packing
    width = qsa_c8_row_width(layer.qsa_kv_format, layer.num_kv_heads, layer.head_dim)
    page_bytes = GBSA_PAGE_SIZE * width
    # Each scratch block is split into LANES equal slices. Within a slice,
    # different layers can share the same page only for scratch. Permanent
    # pages get distinct (lane, region) pairs in each packed bank.
    index, remainder = divmod(raw.storage_offset(), page_bytes)
    pitch, extra = divmod(raw.stride(0), LANES)
    regions = pitch // page_bytes
    lanes_per_bank, leftover = divmod(LANES, packing)
    if remainder or extra or leftover or index >= lanes_per_bank * regions:
        raise ValueError(f"Incompatible native HiSparse pool offset/stride {raw.storage_offset()}, {raw.stride()}")
    lane, region = divmod(index, regions)
    device = raw.as_strided(
        (raw.size(0) * LANES, GBSA_PAGE_SIZE, width), (pitch, width, 1), storage_offset=region * page_bytes
    )
    native = bind_resident_qsa(layer, device, cache.block_table, layer._resident_qsa_limit, expand_banks=False)
    host = mapped_qsa_pages(cache, width)
    pool = cache.runtime.host_pool
    stats = getattr(pool, "_qsa_offload_stats", None)
    capacity = getattr(layer, "_qsa_lru_groups", 0)
    queue = None
    if capacity:
        # Queue storage must outlive each graph's temporary bindings. Device
        # groups share a Host pool but can reuse the same region index.
        queues = getattr(pool, "_qsa_lru_queues", None)
        if queues is None:
            queues = pool._qsa_lru_queues = {}
        key = (cache.runtime.device_group_index, index)
        queue = queues.get(key)
        if queue is None:
            queue = queues[key] = torch.zeros(
                (cache.block_table.size(0), capacity), device=device.device, dtype=torch.int32
            )
    if stats is None:
        stats = pool._qsa_offload_stats = torch.zeros(
            LRU_STATS_SIZE if capacity else REFILL_STATS_SIZE, device=device.device, dtype=torch.int64
        )
    return OffloadViews(native, storage, device, host, lane, stats, queue)


@dataclass
class OffloadBatch:
    states: torch.Tensor
    batches: list[ResidentQsaBatch]
    host: torch.Tensor
    restore: torch.Tensor
    write_host: torch.Tensor
    write_device: torch.Tensor
    partial: torch.Tensor
    decode_ids: torch.Tensor
    persistent: torch.Tensor | None = None
    read_tables: torch.Tensor | None = None


def prepare_offload(
    cache: HiSparseCacheHandle,
    metadata: AscendQSAHiSparseMetadata,
    indexer: QSAIndexerMetadataProtocol,
    start: int,
    end: int,
    limit: int,
    *,
    cache_groups: bool = False,
    packing: int = 1,
) -> OffloadBatch:
    """Translate logical pages to device lanes and select the cold pages touched this step."""
    # All tables follow the current input order except the connector's
    # persistent device table, which is indexed by scheduler state.
    b, n, d = metadata.num_reqs, metadata.num_actual_tokens, metadata.num_decodes
    first = getattr(getattr(cache, "forward", None), "request_offset", 0)
    if cache.block_table is None:
        raise RuntimeError("QSA offload requires a bound HiSparse block table")
    states = qsa_request_states(cache.runtime.request_state_indices, first, b)
    valid = (states >= 0) & (states < cache.block_table.size(0))
    lengths = indexer.seq_lens[:b].masked_fill(~valid, 0)
    positions = indexer.logical_positions[:n]
    requests = metadata.req_id_per_token[:n]
    cols = cdiv(limit, GBSA_PAGE_SIZE)
    p = torch.arange(cols, dtype=torch.int32, device=states.device)
    cold = (p >= start) & (p < end)
    distance = (p - start).clamp(0, end - start)
    # Cold scratch always uses the whole block. Only resident pages
    # are split into packed banks, so the cold range must be bank-aligned.
    virtual = (p - distance) // packing + distance // LANES
    blocks = cache.block_table.index_select(0, states.masked_fill(~valid, 0)).index_select(1, virtual)
    live = (p * GBSA_PAGE_SIZE < lengths[:, None]) & (blocks > 0)
    host = get_host_block_table(cache)[first : first + b, :cols]
    host = host.masked_fill(~live | (host <= 0), -1)
    base = blocks * LANES + distance % LANES
    lanes_per_bank = LANES // packing
    if packing > 1:
        base = base + ((p - distance) % packing) * lanes_per_bank
    # Padding rows do not own pages. Keep page zero as the GBSA sentinel.
    tables = (base[None] + p[:LANES, None, None] * (~cold).int()).masked_fill_(~live, 0)
    rows = min(n, metadata.slot_mapping.shape[0])
    ids = requests[:rows]
    pos = positions[:rows]
    safe = ids.clamp(0, b - 1)
    row_index = safe * cols + (pos // GBSA_PAGE_SIZE).clamp(0, cols - 1)
    pages = tables.flatten(1).index_select(1, row_index.long())
    good = (ids >= 0) & (ids < b) & (pos >= 0) & (pos < lengths.index_select(0, safe))
    good &= metadata.slot_mapping[:rows] >= 0
    slots = (pages * GBSA_PAGE_SIZE + pos % GBSA_PAGE_SIZE).masked_fill((pages == 0) | ~good, -1)
    batches = [ResidentQsaBatch(slots[i], tables[i], requests, positions, lengths) for i in range(lanes_per_bank)]
    dec = metadata.num_decode_tokens
    # Graph padding owns no selection. A live query with a missing device
    # page still requires a refill and must reach the failure check.
    decode_ids = ids[:dec].masked_fill(~good[:dec] | (ids[:dec] >= d), -1)
    if rows < dec:
        decode_ids = torch.nn.functional.pad(decode_ids, (0, dec - rows), value=-1)

    # A chunk can start inside the last saved page. Restore it before
    # writing, preserving prior tokens even if MTP later rejects a suffix.
    starts = metadata.query_start_loc[: b + 1]
    done = (lengths - (starts[1:] - starts[:-1])).clamp_min(0)
    restore = host[d:].masked_fill(p * GBSA_PAGE_SIZE >= done[d:, None], -1)
    # A query can start at the final token of a page. Bound the number of
    # changed columns by the decode width (or the total mixed-batch size).
    query_bound = metadata.max_query_len if d == b else n
    width = min(end - start, cdiv(query_bound + GBSA_PAGE_SIZE - 1, GBSA_PAGE_SIZE))
    changed = (done[:, None] // GBSA_PAGE_SIZE).clamp_min(start) + p[:width]
    used = (changed < end) & (changed * GBSA_PAGE_SIZE < lengths[:, None]) & (done < lengths)[:, None]
    which = changed.clamp_max(cols - 1).long()
    write_host = host.gather(1, which).masked_fill(~used, -1)
    write_device = tables[0].gather(1, which)
    partial = write_host[:d, :1].masked_fill(done[:d, None] <= changed[:d, :1] * GBSA_PAGE_SIZE, -1)
    plan = OffloadBatch(states, batches, host, restore, write_host, write_device, partial, decode_ids)
    if cache_groups and d == b and dec == n and 0 < metadata.max_query_len <= LRU_MAX_ROWS:
        # While writing the cold interval, all lanes are still needed
        # for temporary pages. Only immutable cold KV can become persistent.
        plan.persistent = valid & (done >= end * GBSA_PAGE_SIZE)
        plan.read_tables = tables.clone()
        count = (end - start) // LANES
        pages = tables[0, :, start:end:LANES].unsqueeze(0) + p[:LANES, None, None]
        plan.read_tables[:, :, start : start + count] = torch.where(
            plan.persistent[None, :, None], pages, tables[:, :, start : start + count]
        )
    return plan


def get_offload_views(layer: AscendQwen4ExpQSAAttention, cache: HiSparseCacheHandle) -> OffloadViews:
    views = getattr(layer, "_qsa_offload_views", None)
    if (
        views is None
        or cache.view is None
        or views.storage is not cache.view.cache
        or views.native.pages is not cache.block_table
    ):
        views = layer._qsa_offload_views = bind_offload(layer, cache)
    return views


def run_offload(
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
    """Restore partial pages, publish the new rows, then refill the selected decode groups."""
    views = get_offload_views(layer, cache)
    start, end = layer._qsa_cold_range
    if metadata.offload_batch is None:
        metadata.offload_batch = prepare_offload(
            cache,
            metadata,
            indexer,
            start,
            end,
            layer._resident_qsa_limit,
            cache_groups=views.queue is not None,
            packing=layer.qsa_kv_format.resident_packing,
        )
    plan = metadata.offload_batch
    batch = plan.batches[views.lane]
    d, dec = metadata.num_decodes, metadata.num_decode_tokens
    host, device, stats = views.host, views.device, views.stats[:REFILL_STATS_SIZE]
    if views.queue is not None:
        if plan.persistent is None:
            # Mixed batches and prefill may reuse any lane, including after a
            # scheduler slot is reassigned. Never retain stale physical addresses.
            views.queue.zero_()
        else:
            # Only the disjoint prefix of the read table belongs to this
            # layer. Even transient misses must fit before the next lane.
            slots = (end - start) // LANES * GBSA_GROUPS_PER_PAGE
            demand = metadata.max_query_len * (compact.shape[1] - GBSA_RESIDUAL_TOKENS)
            if max(views.queue.size(1), demand) > slots:
                raise ValueError("QSA LRU decode exceeds the per-layer cold slots")
    if d < metadata.num_reqs:
        qsa_refill_pages(host, device, plan.restore, batch.table[d:], start, end, stats)
    if d:
        qsa_refill_pages(host, device, plan.partial, plan.write_device[:d, :1], 0, 1, stats)
    store_resident_qsa(layer, views.native, batch.slots, key, value)
    qsa_refill_pages(host, device, plan.write_host, plan.write_device, 0, plan.write_host.size(1), stats, offload=True)
    if dec:
        failed = cache.runtime.host_pool._qsa_refill_failed
        if views.queue is not None and plan.persistent is not None:
            assert plan.read_tables is not None
            table = plan.read_tables[views.lane]
            addresses = qsa_lru_refill(
                host,
                device,
                plan.host,
                table,
                compact,
                plan.decode_ids,
                metadata.query_start_loc,
                plan.states,
                plan.persistent,
                start,
                end,
                views.queue,
                views.stats,
                layer.attn.v_cache_scale,
                failed,
            )
            batch = replace(batch, table=table, group_map=(start * GBSA_GROUPS_PER_PAGE, addresses))
        else:
            missing = qsa_refill_groups(
                host,
                device,
                plan.host[:d],
                batch.table[:d],
                compact[:dec],
                plan.decode_ids,
                start,
                end,
                stats,
                layer.attn.v_cache_scale,
                failed,
            )
            if d < metadata.num_reqs:
                missing = torch.nn.functional.pad(missing, (0, metadata.num_reqs - d))
            batch = replace(
                batch,
                table=batch.table.masked_fill(missing[:, None], 0),
                seq_lens=batch.seq_lens.masked_fill(missing, 0),
            )
    attend_resident_qsa(layer, views.native, batch, compact, query, output)
