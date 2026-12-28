# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Request-owned SWA rings for the public FlashMLA adapter.

The transferred packed C8 cache remains authoritative. Only active requests'
recent quantized values are materialized as dense BF16 rows for FlashMLA.
"""

from dataclasses import dataclass, replace
from functools import partial

import torch
from vllm.forward_context import get_forward_context

from vllm_ascend.attention.attention_mask import AttentionMaskBuilder
from vllm_ascend.attention.flashmla import FLASHMLA_BLOCK_SIZE, FLASHMLA_QK_DIM, FlashMLAConfig, FlashMLAImpl
from vllm_ascend.ops.triton.hy_v4_flash.attention_geometry import BATCH_VERIFY_MAX_QUERIES
from vllm_ascend.ops.triton.hy_v4_flash.c8_sparse_attention import copy_c8_rows_to_bf16, gather_compact_c8_packed_rows
from vllm_ascend.ops.triton.hy_v4_flash.mla_utils import dequantize_c8_rows
from vllm_ascend.ops.triton.hy_v4_flash.write_c8_rows import write_packed_cache_rows


@dataclass
class WindowPlan:
    cu: torch.Tensor
    used_q: torch.Tensor
    cache_lens: torch.Tensor
    block_table: torch.Tensor
    write_slots: torch.Tensor
    seed_positions: torch.Tensor | None = None
    seed_slots: torch.Tensor | None = None
    schedule: torch.Tensor | None = None


def _attention_with_sink(layer, attention_op, query, cache, **kwargs):
    """Bind HY4's learned sink through the public adapter's operator callable."""
    sink = layer.learnable_sink_param
    if sink.shape != (layer.local_heads,) or sink.dtype != torch.float32 or sink.device != query.device:
        raise ValueError("HY4 FlashMLA sinks must be per-head FP32 values on the query device")
    return attention_op(query, cache, sinks=sink, **kwargs)


def initialize_cache(layer, max_num_reqs, device):
    """Reserve bounded rings inside the model weight-loading memory profile.

    Request-state slots survive batch reorder. Separate layer rings cannot
    alias even when their authoritative C8 pools overlay physical pages.
    Keep addresses across weight reloads, as captured graphs retain them.
    """
    if getattr(layer, "flashmla_cache", None) is not None:
        return
    # The public BF16 adapter uses 128-token pages, independently of the
    # authoritative C8 pool's 64/128-token pages.
    page = FLASHMLA_BLOCK_SIZE
    ring_pages = (layer.window + BATCH_VERIFY_MAX_QUERIES - 2) // page + 2
    layer.flashmla_cache = torch.zeros(
        (1 + max_num_reqs * ring_pages, page, 1, FLASHMLA_QK_DIM), dtype=torch.bfloat16, device=device
    )
    layer.flashmla_ring_pages = ring_pages
    adapter = FlashMLAImpl.load(
        FlashMLAConfig(layer.local_heads, layer.scale, mask_mode=4, sliding_window=layer.window)
    )
    layer.flashmla_adapter = replace(adapter, attention_op=partial(_attention_with_sink, layer, adapter.attention_op))
    layer.flashmla_mask = AttentionMaskBuilder(device).get_splitfuse_attn_mask()
    layer.flashmla_plans = {}


def prepare_request_slots(metadata, input_batch, slots, *, eager=False, seeded_requests=(), seed_flags=None):
    """Bind shared admission flags and copy the stable request-slot mapping."""
    slots.fill_(-1)
    count = input_batch.num_reqs
    slots[:count].copy_(input_batch.idx_mapping[:count], non_blocking=True)
    host_slots = tuple(int(slot) for slot in input_batch.idx_mapping_np[:count])
    # Adaptive verification can distribute a partial draft budget differently
    # on device. Right-align each request in its scheduled width, once per step.
    query_rows: tuple[tuple[torch.Tensor, torch.Tensor], ...] = ()
    progress = tuple(map(int, input_batch.num_computed_prefill_tokens_np[:count])) if eager else ()
    drafts = getattr(input_batch, "num_draft_tokens_per_req", None) if eager else None
    if drafts is not None and 0 < input_batch.num_draft_tokens < drafts.sum():
        starts = input_batch.query_start_loc.long()
        rows = []
        # Only verification requests (the leading rows) can move.
        for i, width in enumerate(input_batch.num_scheduled_tokens[:count]):
            if not drafts[i]:
                break
            size = min(int(width), input_batch.num_tokens)
            token = starts[i + 1 : i + 2] + torch.arange(-size, 0, device=starts.device)
            # Distinct indices even for leading padding. Masked writes preserve
            # any neighboring request's rows at those indices.
            rows.append((token.remainder(input_batch.num_tokens), token >= starts[i : i + 1]))
        query_rows = tuple(rows)
    entries = {id(m): m for m in metadata.values()}.values() if eager else metadata.values()
    for meta in entries:
        if hasattr(meta, "flashmla_request_slots"):
            batch = len(meta.seq_lens)
            meta.flashmla_request_slots = slots[:batch]
            meta.flashmla_request_slots_cpu = host_slots + (-1,) * (batch - count)
            meta.flashmla_seed_flags = seed_flags[:batch] if seed_flags is not None else None
            prefill = meta.prefill_reqs or (False,) * batch
            meta.flashmla_seed_reqs = tuple(
                prefill[i] or req not in seeded_requests for i, req in enumerate(input_batch.req_ids)
            ) + (False,) * (batch - count)
            if eager:
                # The builder already bound flashmla_seq_lens and query_start_loc_device.
                # Prompt progress is exact. Decode lengths on the host are only bounds.
                meta.prefill_reqs = prefill
                meta.eager_prompt_tokens_cpu = progress
                meta.eager_query_rows = query_rows
                meta.eager_geometry = None
                meta.eager_window = None
                meta.eager_flags = None
                if any(prefill):
                    loc = meta.query_start_loc
                    meta.seq_lens = tuple(
                        progress[i] + loc[i + 1] - loc[i] if prefill[i] else bound
                        for i, bound in enumerate(meta.seq_lens)
                    )


def window_plan(layer, meta, num_tokens, device):
    """Share ring geometry and, lazily, one schedule across all SWA layers.

    Captured device operations refresh mapping, lengths and tables on replay.
    A rebased table needs only ring_pages entries even for very long prefixes.
    """
    batch = meta.decode_seq_lens.shape[0]
    queries = num_tokens // batch
    stream = torch.npu.current_stream(device).npu_stream
    requests = meta.flashmla_request_slots[:batch]
    page = layer.flashmla_cache.shape[1]
    ring_pages = layer.flashmla_ring_pages
    key = (
        meta.query_start_loc,
        meta.seq_lens,
        batch,
        queries,
        layer.local_heads,
        layer.window,
        page,
        requests.data_ptr(),
        device,
        stream,
    )
    shared = get_forward_context().additional_kwargs.setdefault("hy4_flashmla_window", {})
    plan = shared.get(key)
    if plan is None:
        live = (meta.slot_mapping[:num_tokens].view(batch, queries) >= 0) & (requests[:, None] >= 0)
        lengths = meta.decode_seq_lens.to(torch.int64)
        logical = lengths[:, None] - queries + torch.arange(queries, device=device)
        base = 1 + requests.to(torch.int64) * ring_pages
        write_slots = (base[:, None] * page + logical % (ring_pages * page)).masked_fill(~live, -1).flatten()
        # Include the first query's complete window and its leading partial
        # page. The extra page prevents new Q6 rows overwriting visible history.
        origin = (lengths - queries - layer.window + 1).clamp_min(0) // page
        table = base[:, None] + (origin[:, None] + torch.arange(ring_pages, device=device)) % ring_pages
        table = table.to(torch.int32).masked_fill(~live[:, :1], 0)
        cu = torch.arange(batch + 1, device=device, dtype=torch.int32) * queries
        used = live.sum(-1, dtype=torch.int32)
        # A clipped Q6 prefix keeps the original query positions.
        cache_lens = (lengths - origin * page - queries + used).to(torch.int32).clamp_min(0)
        cache_lens.masked_fill_(used == 0, 0)
        plan = shared[key] = WindowPlan(cu, used, cache_lens, table, write_slots)
        if getattr(meta, "flashmla_seed_flags", None) is not None:
            # Import history before Q1..Q6: the current writer supplies the
            # whole query group, including the first query's longer history.
            end = lengths - queries
            history = end[:, None] - layer.window + torch.arange(layer.window, device=device)
            history.masked_fill_(
                (history < 0) | (meta.flashmla_seed_flags[:batch, None] == 0) | (used[:, None] == 0), -1
            )
            plan.seed_positions = history
            plan.seed_slots = (base[:, None] * page + history % (ring_pages * page)).masked_fill(history < 0, -1)
    if torch.npu.is_current_stream_capturing():
        layer.flashmla_plans[(batch, queries, stream)] = plan
    return plan


def write_cache(layer, meta, payload, rope, scales):
    """Preserve the original C8 quantizer's values before BF16 attention."""
    plan = window_plan(layer, meta, payload.shape[0], payload.device)
    seed_decode_cache(layer, meta, plan)
    slots = plan.write_slots
    latent = payload.reshape(-1, scales.shape[-1], 128).float() * scales.reshape(-1, scales.shape[-1], 1)
    rows = torch.cat((latent.flatten(1).bfloat16(), rope.reshape(-1, 64)), dim=-1)
    write_packed_cache_rows(layer.flashmla_cache.view(-1, FLASHMLA_QK_DIM), slots, rows, None, None)


def write_packed(layer, meta, packed):
    """Keep the generic writer fallback consistent with the fused C8 writer."""
    plan = window_plan(layer, meta, packed.shape[0], packed.device)
    seed_decode_cache(layer, meta, plan)
    slots = plan.write_slots
    rows = dequantize_c8_rows(packed).bfloat16()
    write_packed_cache_rows(layer.flashmla_cache.view(-1, FLASHMLA_QK_DIM), slots, rows, None, None)


def seed_decode_cache(layer, meta, plan):
    """Conditionally import new request windows inside the existing Decode graph."""
    if plan.seed_positions is not None:
        # Hybrid KV groups can split scheduler blocks into smaller kernel pages.
        cache = layer.kv_cache
        copy_c8_rows_to_bf16(
            cache.view(-1, cache.shape[-1]),
            meta.block_table,
            cache.shape[2],
            plan.seed_positions,
            plan.seed_slots,
            layer.flashmla_cache.view(-1, FLASHMLA_QK_DIM),
        )


def _copy_plan_indices(values, device):
    # The pinned allocator tracks the async copy. Do not overwrite a shared
    # host buffer while the preceding decode step may still be reading it.
    host = torch.tensor(values, dtype=torch.int64, device="cpu", pin_memory=device.type == "npu")
    return host.to(device, non_blocking=True)


def seed_cache(layer, cache, meta, block_size):
    """Refresh each admitted/resumed request's last window from authoritative C8.

    Slot reuse and PD import always overwrite the valid window. Short requests
    cannot read older rows outside their sequence lengths; page zero is reserved
    for inactive graph padding. No long prefix is expanded into BF16.
    """
    batch = len(meta.seq_lens)
    seed = getattr(meta, "flashmla_seed_reqs", ()) or (True,) * batch
    stream = torch.npu.current_stream(cache.device).npu_stream
    key = (
        meta.query_start_loc,
        meta.seq_lens,
        meta.flashmla_request_slots_cpu,
        seed,
        layer.window,
        layer.flashmla_ring_pages,
        block_size,
        cache.device,
        stream,
    )
    shared = get_forward_context().additional_kwargs.setdefault("hy4_flashmla_seed", {})
    plan = shared.get(key)
    if plan is None:
        queries = tuple(b - a for a, b in zip(meta.query_start_loc, meta.query_start_loc[1:]))
        adaptive = getattr(meta, "eager_query_rows", ())
        if adaptive:
            queries = tuple(ids.numel() for ids, _ in adaptive) + queries[len(adaptive) :]
        counts = tuple(layer.window if cold else min(q, layer.window) for cold, q in zip(seed, queries))
        width = max(counts, default=0)
        if not width:
            return
        device = cache.device
        starts = getattr(meta, "query_start_loc_device", None)
        cu = starts[: batch + 1].long() if starts is not None else _copy_plan_indices(meta.query_start_loc, device)
        valid = (meta.slot_mapping[: meta.query_start_loc[-1]] >= 0).to(torch.int64)
        prefix = torch.cat((valid.new_zeros(1), valid.cumsum(0)))
        used = prefix[cu[1:]] - prefix[cu[:-1]]
        end = meta.flashmla_seq_lens[:batch].long() - (cu[1:] - cu[:-1]) + used
        owners = meta.flashmla_request_slots[:batch].long()
        if all(n == width for n in counts):
            count = end.clamp(0, width)
        else:
            count = torch.minimum(_copy_plan_indices(counts, device), end.clamp_min(0))
        count.masked_fill_((owners < 0) | (used == 0), 0)
        column = torch.arange(width, device=device)
        # Valid rows precede padding, so the common compact reader preserves
        # their order. Warm eager requests must refresh their current C8 writes
        # too; otherwise their next graph replay would read stale BF16 rows.
        positions = (end[:, None] - count[:, None] + column).masked_fill(column >= count[:, None], -1)
        page = layer.flashmla_cache.shape[1]
        base = (1 + owners * layer.flashmla_ring_pages) * page
        slots = (base[:, None] + positions % (layer.flashmla_ring_pages * page)).masked_fill(positions < 0, -1)
        plan = shared[key] = (positions, slots.flatten())
    positions, slots = plan
    rows, _ = gather_compact_c8_packed_rows(cache, meta.block_table, block_size, positions, queries_per_request=1)
    write_packed_cache_rows(layer.flashmla_cache.view(-1, FLASHMLA_QK_DIM), slots, rows.flatten(0, 1), None, None)


def attend_window(layer, meta, query, *, plan=None):
    """Invoke the public BAND adapter with the persistent request rings."""
    if plan is None:
        plan = window_plan(layer, meta, query.shape[0], query.device)
    if plan.schedule is None:
        plan.schedule = layer.flashmla_adapter.build_metadata(plan.cache_lens, plan.cu, plan.used_q)
    output, _ = layer.flashmla_adapter.attention(
        query,
        layer.flashmla_cache,
        block_table=plan.block_table,
        cache_seqlens=plan.cache_lens,
        cu_seqlens_q=plan.cu,
        seqused_q=plan.used_q,
        metadata=plan.schedule,
        attn_mask=layer.flashmla_mask,
    )
    return output.transpose(0, 1)
