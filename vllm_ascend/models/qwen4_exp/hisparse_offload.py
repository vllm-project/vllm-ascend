# SPDX-License-Identifier: Apache-2.0
"""Host-backed MXFP8 pages for local QSA decode and chunked prefill."""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Any

import torch

from vllm_ascend.ops.triton.qwen4_exp.qsa_lru import qsa_lru_refill
from vllm_ascend.ops.triton.qwen4_exp.qsa_residency import qsa_refill_groups, qsa_refill_pages

from .c8_formats import QSAKVCacheFormat
from .cache_config import QSA_COLD_PAGES_PER_BLOCK as LANES
from .gbsa import GBSA_COMPRESS_RATIO, GBSA_PAGE_SIZE, GBSA_RESIDUAL_TOKENS
from .hisparse_c8 import (
    ResidentQsaBatch,
    ResidentQsaC8,
    attend_resident_qsa_c8,
    bind_resident_qsa_c8,
    store_resident_qsa_c8,
)

# An optional worker extension installs this observer before graph capture.
# No trace buffers or graph operations are created during ordinary serving.
trace_hook: Any = None


@dataclass
class OffloadViews:
    native: ResidentQsaC8
    storage: torch.Tensor
    device: torch.Tensor
    host: torch.Tensor
    lane: int
    stats: torch.Tensor
    queue: torch.Tensor | None = None


def bind_offload(layer, cache) -> OffloadViews:
    # One HMA block holds twelve MXFP8 layer regions. Re-pitch them as
    # six pairs so the SAME strided GBSA view can address permanent KV
    # (one region per layer) and scratch (six regions per layer, reused
    # by successive layers). The two kinds never share a physical block.
    storage = cache.view.cache
    raw = storage.view(torch.uint8)
    packing = 2 if layer.qsa_kv_format is QSAKVCacheFormat.MXFP4_C4 else 1
    width = 544 // packing
    page_bytes = GBSA_PAGE_SIZE * width
    regions = 2 * packing
    index, remainder = divmod(raw.storage_offset(), page_bytes)
    pitch, extra = divmod(raw.stride(0), LANES)
    if remainder or index >= 2 * LANES or extra or pitch < regions * page_bytes:
        raise ValueError(f"Incompatible native HiSparse pool offset/stride {raw.storage_offset()}, {raw.stride()}")
    device = raw.as_strided(
        (raw.size(0) * LANES, GBSA_PAGE_SIZE, width), (pitch, width, 1), storage_offset=index % regions * page_bytes
    )
    native = bind_resident_qsa_c8(layer, device, cache.block_table, layer._resident_qsa_limit)
    runtime = cache.runtime
    cpu = runtime.host_cache.view(torch.int8)
    address = runtime.cache_ops.host_mapping.address_of(cpu)
    host = torch.ops._C_ascend.hisparse_mapped_host_view(cpu, address).view(torch.uint8).view(-1, GBSA_PAGE_SIZE, width)
    pool = runtime.host_pool
    stats = getattr(pool, "_qsa_offload_stats", None)
    capacity = getattr(layer, "_qsa_lru_groups", 0)
    queue = None
    if capacity:
        # Queue storage must outlive each graph's temporary bindings. The
        # native region index uniquely identifies this layer in the pool.
        queues = getattr(pool, "_qsa_lru_queues", None)
        if queues is None:
            queues = pool._qsa_lru_queues = {}
        queue = queues.get(index)
        if queue is None:
            queue = queues[index] = torch.zeros(
                (cache.block_table.size(0), capacity), device=device.device, dtype=torch.int32
            )
    if stats is None:
        stats = pool._qsa_offload_stats = torch.zeros(6 if capacity else 4, device=device.device, dtype=torch.int64)
    if trace_hook is not None:
        trace_hook.bind(layer, pool, index, device.device)
    layer._resident_qsa_c8 = native
    layer._qsa_offload_stats = stats
    return OffloadViews(native, storage, device, host, index // regions, stats, queue)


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


def prepare_offload(cache, metadata, indexer, start, end, limit, *, cache_groups=False, packing=1) -> OffloadBatch:
    # All tables follow the current input order except the connector's
    # persistent device table, which is indexed by scheduler state.
    b, n, d = metadata.num_reqs, metadata.num_actual_tokens, metadata.num_decodes
    first = getattr(getattr(cache, "forward", None), "request_offset", 0)
    states = cache.runtime.request_state_indices[first : first + b]
    valid = (states >= 0) & (states < cache.block_table.size(0))
    lengths = indexer.seq_lens[:b].masked_fill(~valid, 0)
    positions = indexer.logical_positions[:n]
    requests = metadata.req_id_per_token[:n]
    cols = (limit + GBSA_PAGE_SIZE - 1) // GBSA_PAGE_SIZE
    p = torch.arange(cols, dtype=torch.int32, device=states.device)
    cold = (p >= start) & (p < end)
    distance = (p - start).clamp(0, end - start)
    # A C4 block has two resident banks of three lanes. Cold scratch
    # remains six-way. The even cold boundaries prevent bank aliasing.
    virtual = (p - distance) // packing + distance // LANES
    blocks = cache.block_table.index_select(0, states.masked_fill(~valid, 0)).index_select(1, virtual)
    live = (p * GBSA_PAGE_SIZE < lengths[:, None]) & (blocks > 0)
    host = cache.host_block_table[first : first + b, :cols]
    host = host.masked_fill(~live | (host <= 0), -1)
    base = blocks * LANES + distance % LANES
    if packing == 2:
        base = base + ((p - distance) % 2) * (LANES // 2)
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
    batches = [ResidentQsaBatch(slots[i], tables[i], requests, positions, lengths) for i in range(LANES // packing)]
    dec = metadata.num_decode_tokens
    decode_ids = ids[:dec].masked_fill(slots[0, :dec] < 0, -1)

    # A chunk can start inside the last saved page. Restore it before
    # writing, preserving prior tokens even if MTP later rejects a suffix.
    starts = metadata.query_start_loc[: b + 1]
    done = (lengths - (starts[1:] - starts[:-1])).clamp_min(0)
    restore = host[d:].masked_fill(p * GBSA_PAGE_SIZE >= done[d:, None], -1)
    # Only pages touched by this query may be written back. Decode uses
    # at most two columns for MTP2, independent of the context length.
    width = min(end - start, (n + GBSA_PAGE_SIZE - 2) // GBSA_PAGE_SIZE + 1) if d < b else 2
    changed = (done[:, None] // GBSA_PAGE_SIZE).clamp_min(start) + p[:width]
    used = (changed < end) & (changed * GBSA_PAGE_SIZE < lengths[:, None]) & (done < lengths)[:, None]
    which = changed.clamp_max(cols - 1).long()
    write_host = host.gather(1, which).masked_fill(~used, -1)
    write_device = tables[0].gather(1, which)
    partial = write_host[:d, :1].masked_fill(done[:d, None] <= changed[:d, :1] * GBSA_PAGE_SIZE, -1)
    plan = OffloadBatch(states, batches, host, restore, write_host, write_device, partial, decode_ids)
    if cache_groups and d == b and dec == n and metadata.max_query_len <= 3:
        # While writing the cold interval, all six lanes are still needed
        # for temporary pages. Only immutable cold KV can become persistent.
        plan.persistent = valid & (done >= end * GBSA_PAGE_SIZE)
        plan.read_tables = tables.clone()
        count = (end - start) // LANES
        pages = tables[0, :, start:end:LANES].unsqueeze(0) + p[:LANES, None, None]
        plan.read_tables[:, :, start : start + count] = torch.where(
            plan.persistent[None, :, None], pages, tables[:, :, start : start + count]
        )
    return plan


def run_offload(layer, cache, metadata, indexer, selected, query, key, value, output):
    views = getattr(layer, "_qsa_offload_views", None)
    if views is None or views.storage is not cache.view.cache or views.native.pages is not cache.block_table:
        views = layer._qsa_offload_views = bind_offload(layer, cache)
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
            packing=2 if layer.qsa_kv_format is QSAKVCacheFormat.MXFP4_C4 else 1,
        )
    plan = metadata.offload_batch
    batch = plan.batches[views.lane]
    n, d, dec = metadata.num_actual_tokens, metadata.num_decodes, metadata.num_decode_tokens
    width = layer.indexer.token_topk // GBSA_COMPRESS_RATIO + GBSA_RESIDUAL_TOKENS
    compact = selected[:n, :width]
    host, device, stats = views.host, views.device, views.stats[:4]
    if views.queue is not None and plan.persistent is None:
        # Mixed batches and prefill may reuse any lane, including after a
        # scheduler slot is reassigned. Never retain stale physical addresses.
        views.queue.zero_()
    if d < metadata.num_reqs:
        qsa_refill_pages(host, device, plan.restore, batch.table[d:], start, end, stats)
    if d:
        qsa_refill_pages(host, device, plan.partial, plan.write_device[:d, :1], 0, 1, stats)
    store_resident_qsa_c8(layer, views.native, batch.slots, key, value)
    qsa_refill_pages(host, device, plan.write_host, plan.write_device, 0, plan.write_host.size(1), stats, offload=True)
    if dec:
        trace = None
        if trace_hook is not None:
            trace = trace_hook.record(layer, plan.states, plan.decode_ids, batch.positions, compact[:dec], stats, d)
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
            )
            batch = replace(batch, table=table, group_map=(start * (GBSA_PAGE_SIZE // GBSA_COMPRESS_RATIO), addresses))
        else:
            qsa_refill_groups(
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
            )
        if trace is not None:
            trace.copy_(stats.view(torch.int32))
    attend_resident_qsa_c8(layer, views.native, batch, compact, query[:n], output[:n])
