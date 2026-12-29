# SPDX-License-Identifier: Apache-2.0
"""310P native QSA for eager execution and ACLGraph decode."""

import torch
from vllm.logger import logger
from vllm.utils.torch_utils import canonicalize_singleton_dim_strides

from vllm_ascend.models.qwen4_exp.attention_dispatch import QSAUnionPreparedBatch
from vllm_ascend.models.qwen4_exp.gbsa import run_gbsa
from vllm_ascend.models.qwen4_exp.gbsa_union import _cann_union_inputs, _run_union_gbsa
from vllm_ascend.models.qwen4_exp.lightning_indexer import run_li
from vllm_ascend.ops import gbsa
from vllm_ascend.ops.triton.qwen4_exp.qsa_layout import resolve_qsa_kv_layout

from .native_decode_schedule import (
    GBSA_PAGE,
    GROUP_SIZE,
    INDEXER_HEAD_DIM,
    INDEXER_WEIGHT,
    NativeDecodeSchedule,
    prepare_gbsa,
    prepare_li,
    split_page_table,
)
from .qsa_cache import (
    _page_major_index_cache,
    _supports_direct_main_pages,
    _write_graph_slots,
    write_main_kv,
)
from .qsa_metadata import validate_index_pages


def select_groups(query, cache, table, cu_q, lengths, topk):
    """Run one packed LI call with independent request boundaries."""
    weights = torch.full(query.shape[:2], INDEXER_WEIGHT, device=query.device, dtype=torch.float32)
    args, metadata = prepare_li(weights, topk, cu_q.to(torch.int32), lengths)
    groups = run_li(
        query.contiguous(),
        canonicalize_singleton_dim_strides(cache),
        weights,
        topk,
        table.to(torch.int32).contiguous(),
        args,
        metadata,
    )
    logger.info_once("310P native QSA ran LightningIndexerV2")
    return groups.squeeze(1)


def _gbsa_pages(cache):
    """The runner owns NHD manager blocks. A3 and 310P use the same kernel pages."""
    if not _supports_direct_main_pages(cache, GBSA_PAGE):
        raise ValueError("QSA manager blocks must split into 128-token kernel pages")
    if cache[0].stride(1) < cache[0].stride(2) and cache[0].shape[2] > 1:
        return tuple(t.transpose(1, 2) for t in cache)
    return tuple(canonicalize_singleton_dim_strides(t.view(-1, GBSA_PAGE, *t.shape[2:])) for t in cache)


def validate_pages(qkv, cache, output, scale, projection, group_cache):
    """Validate both cache layouts before the first ring, group or main KV write."""
    query, key, value = qkv
    index_query, token_key = projection
    rows = query.shape[0]
    if (
        query.ndim != 3
        or output.shape != query.shape
        or index_query.ndim != 3
        or index_query.shape[0] != rows
        or index_query.shape[-1] != INDEXER_HEAD_DIM
        or token_key.shape != (rows, 1, INDEXER_HEAD_DIM)
        or key.shape != (rows, *cache[0].shape[2:])
        or value.shape != key.shape
        or group_cache.shape[-1] != INDEXER_HEAD_DIM
        or query.shape[-1] != key.shape[-1]
        or any(x.dtype != torch.float16 for x in (*qkv, *cache, *projection, group_cache, output))
        or not query.shape[1]
        or not key.shape[1]
        or query.shape[1] % key.shape[1]
        or key.shape[-1] == 0
        or scale != key.shape[-1] ** -0.5
    ):
        raise ValueError("Invalid FP16 QSA projections, request boundaries or paged KV layout")
    key_pages, value_pages = _gbsa_pages(cache)
    heads, layout = resolve_qsa_kv_layout(key_pages)
    return key_pages, value_pages, heads, layout, cache[0].shape[1] // GBSA_PAGE


def native_attention(query, pages, page_table, groups, visible, scale, batch, output, *, save=None):
    """Route Prefill to Union and packed verification/decode to standard GBSA."""
    cu_q, seq_kv = batch.cu_q, batch.seq_kv
    rows, num_heads, head_dim = query.shape
    key, value, num_kv_heads, layout, page_ratio = pages
    table = split_page_table(page_table, page_ratio)
    max_query, fixed_q, fixed_kv = batch.lengths
    groups = groups.to(torch.int32).contiguous()
    # LI returns a valid prefix followed by -1 padding for each query.
    live = (groups >= 0) & (groups < (visible // GROUP_SIZE)[:, None])
    groups = torch.where(live, groups, -1)
    if save is not None:
        save.copy_(groups)
    sparse = groups.unsqueeze(0)
    counts = live.sum(dim=-1, dtype=torch.int32).view(1, rows)
    if batch.prefill:
        prepared = QSAUnionPreparedBatch(
            cu_q=cu_q,
            seq_lens=seq_kv,
            block_table=table,
            cu_q_cpu=batch.cu_q_cpu,
            seq_lens_cpu=batch.seq_kv_cpu,
            max_query_length=max_query,
            fixed_q_length=fixed_q,
            fixed_kv_length=fixed_kv,
            candidate_slots=groups.shape[1],
            sparse_counts=counts,
        )
        union = _cann_union_inputs(groups, prepared)
        return _run_union_gbsa(gbsa, query, key, value, union, cu_q, seq_kv, table, output, max_query_length=max_query)
    if num_kv_heads > 1:
        sparse = sparse.expand(num_kv_heads, -1, -1).contiguous()
        counts = counts.expand(num_kv_heads, -1).contiguous()
    args, metadata = prepare_gbsa(
        sparse, counts, num_heads, head_dim, max_query, table.shape[1] * GBSA_PAGE, cu_q, seq_kv, layout
    )
    result = run_gbsa(query.contiguous(), key, value, sparse, counts, table, scale, args, metadata)
    logger.info_once("310P native QSA ran eager GBSA")
    return output.copy_(result)


def native_decode(indexer, inputs, projection, axes, slot, qkv, cache, output, scale, group_update, topk, saved=None):
    query, key, value = qkv
    index_query, token_key = projection
    native_schedules, query_len = inputs.schedules, inputs.query_len
    pos = inputs.positions
    kv_rows, group_rows = inputs.kv_rows, inputs.group_rows
    physical_groups = _page_major_index_cache(indexer.compressed_key_cache.kv_cache)
    batch = pos.numel()
    if not batch or batch % query_len or batch != query.shape[0]:
        raise ValueError("QSA requires complete, uniform query spans")
    pages = validate_pages(qkv, cache, output, scale, projection, physical_groups)
    cache_k, cache_v, kv_heads, layout, page_ratio = pages
    head_dim = query.shape[-1]
    # Only layers with matching projections can reuse LI weights and metadata.
    schema = (query.shape[1:], index_query.shape[1:], kv_heads, layout, page_ratio, topk, saved is not None)
    if schema not in native_schedules:
        validate_index_pages(physical_groups.shape[1], group_rows.shape[1])

        # Only the last query sees every page needed by its request.
        def request_pages(rows):
            return rows[query_len - 1 :: query_len].to(torch.int32).contiguous()

        index_table = None if saved is not None else request_pages(group_rows)
        table = split_page_table(request_pages(kv_rows), page_ratio)
        schedule = NativeDecodeSchedule.allocate(
            query.shape[1],
            kv_heads,
            table.shape[1] * GBSA_PAGE,
            query.device,
            batch // query_len,
            query_len=query_len,
            topk=topk,
            index_heads=index_query.shape[1],
            head_dim=head_dim,
            layout=layout,
        )
        prepared = schedule.prepare(pos + 1) if saved is None else schedule.prepare(saved[1], indices=saved[0])
        native_schedules[schema] = schedule, prepared, index_table, table
    rope_cache = indexer.raw_key_cache.rope_position_cache
    packed = None
    if rope_cache is not None:
        raw_key_cache = indexer.raw_key_cache
        storage = _page_major_index_cache(raw_key_cache.kv_cache)
        if (
            storage.is_contiguous()
            and storage.dtype == token_key.dtype
            and storage.dtype in (torch.float16, torch.bfloat16)
            and raw_key_cache.rope_position_offset == token_key.shape[-1]
            and storage.shape[-1] == token_key.shape[-1] + 12
        ):
            packed = storage.view(-1, 1, storage.shape[-1])
    if packed is not None:
        # Preserve the three int64 MRoPE positions as bytes in the packed row.
        rope_bytes = axes[:, None, :].to(torch.int64).contiguous().view(packed.dtype)
        packed.index_copy_(0, slot, torch.cat((token_key, rope_bytes), dim=-1))
    else:
        _write_graph_slots(_page_major_index_cache(indexer.raw_key_cache.key_cache), slot, token_key)
        if rope_cache is not None:
            _write_graph_slots(_page_major_index_cache(rope_cache), slot, axes[:, None, :].to(rope_cache.dtype))

    _write_graph_slots(physical_groups, *group_update)
    write_main_kv(cache, inputs.main_slots, key, value)
    schedule, prepared, index_table, table = native_schedules[schema]
    result = schedule.run_layer(
        prepared,
        index_query.contiguous(),
        canonicalize_singleton_dim_strides(physical_groups),
        index_table,
        query.contiguous(),
        cache_k,
        cache_v,
        table,
        indices=None if saved is None else saved[0].contiguous(),
    )
    output.copy_(result)
