# SPDX-License-Identifier: Apache-2.0
"""310P native QSA for eager execution and ACLGraph decode."""

from functools import cache

import torch
from vllm.logger import logger
from vllm.utils.torch_utils import canonicalize_singleton_dim_strides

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
    run_gbsa,
    run_li,
    split_page_table,
    supports_native_heads,
)
from .qsa_cache import (
    _page_major_index_cache,
    _supports_direct_main_pages,
    _write_graph_slots,
    write_main_kv,
)


@cache
def is_available() -> bool:
    """Resolve the LI and GBSA bindings before allocating the cache."""
    try:
        import cann_ops_transformer  # noqa: F401
        from cann_ops_transformer.ops.attention.generic_block_sparse_attention import generic_block_sparse_attention

        ops = torch.ops.cann_ops_transformer
        return (
            callable(ops.lightning_indexer)
            and callable(ops.lightning_indexer_metadata)
            and callable(generic_block_sparse_attention)
            and callable(gbsa._gbsa_metadata_op())
        )
    except (ImportError, AttributeError, OSError, RuntimeError) as exc:
        logger.warning_once("CANN QSA unavailable: %s", exc)
        return False


@cache
def _union_op():
    try:
        from cann_ops_nn import union_sparse_gen
    except (ImportError, AttributeError, OSError, RuntimeError) as exc:
        logger.warning_once("CANN UnionSparseGen unavailable, using standard GBSA: %s", exc)
        return None
    return union_sparse_gen


def supports_layout(query, cache, index_query, scale):
    return (
        query.dtype == index_query.dtype == cache[0].dtype == cache[1].dtype == torch.float16
        and query.shape[-1] == cache[0].shape[-1]
        and index_query.shape[-1] == INDEXER_HEAD_DIM
        and supports_native_heads(query.shape[1], cache[0].shape[2], cache[0].shape[-1], scale)
    )


def _check_index_pages(cache, table_width):
    if cache.shape[1] not in (96, 128, 160) or not 1 <= table_width <= 512:
        raise ValueError("310P LightningIndexer requires 96/128/160 groups per page and 1-512 logical pages")


def select_groups(query, cache, table, cu_q, lengths, topk):
    """Run one packed LI call with independent request boundaries."""
    _check_index_pages(cache, table.shape[1])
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


def native_attention(query, cache, page_table, groups, visible, scale, cu_q, seq_kv, offsets, lengths, *, prefill):
    """Route Prefill to Union and packed verification/decode to standard GBSA."""
    rows, num_heads, head_dim = query.shape
    key, value = _gbsa_pages(cache)
    num_kv_heads, layout = resolve_qsa_kv_layout(key)
    table = split_page_table(page_table, cache[0].shape[1] // GBSA_PAGE)
    widths = [end - start for start, end in zip(offsets, offsets[1:])]
    max_query = max(widths)
    groups = groups.to(torch.int32).contiguous()
    # LI returns a valid prefix followed by -1 padding for each query.
    live = (groups >= 0) & (groups < (visible // GROUP_SIZE)[:, None])
    groups = torch.where(live, groups, -1)
    sparse = groups.unsqueeze(0)
    counts = live.sum(dim=-1, dtype=torch.int32).view(1, rows)
    if prefill and _union_op() is not None:
        from vllm_ascend.models.qwen4_exp.attention_dispatch import QSAUnionPreparedBatch
        from vllm_ascend.models.qwen4_exp.gbsa_union import _cann_union_inputs, _run_union_gbsa

        prepared = QSAUnionPreparedBatch(
            cu_q=cu_q,
            seq_lens=seq_kv,
            block_table=table,
            cu_q_cpu=torch.tensor(offsets, dtype=torch.int64, device="cpu"),
            seq_lens_cpu=torch.tensor(lengths, dtype=torch.int32, device="cpu"),
            max_query_length=max_query,
            fixed_q_length=max_query if len(set(widths)) == 1 else None,
            fixed_kv_length=lengths[0] if len(set(lengths)) == 1 else None,
            candidate_slots=groups.shape[1],
            sparse_counts=counts,
        )
        return _run_union_gbsa(
            gbsa,
            query,
            key,
            value,
            _cann_union_inputs(groups, prepared),
            cu_q,
            seq_kv,
            table,
            None,
            max_query_length=max_query,
        )
    if num_kv_heads > 1:
        sparse = sparse.expand(num_kv_heads, -1, -1).contiguous()
        counts = counts.expand(num_kv_heads, -1).contiguous()
    args, metadata = prepare_gbsa(
        sparse, counts, num_heads, head_dim, max_query, table.shape[1] * GBSA_PAGE, cu_q, seq_kv, layout
    )
    result = run_gbsa(query.contiguous(), key, value, sparse, counts, table, scale, args, metadata)
    logger.info_once("310P native QSA ran eager GBSA")
    return result


def native_decode(
    indexer,
    inputs,
    native_schedules,
    index_query,
    token_key,
    position_row,
    raw_slot,
    query,
    key,
    value,
    cache,
    output,
    scale,
    *,
    group_update,
    query_len=1,
    topk=512,
    saved=None,
):
    pos = inputs.positions
    main_slot, kv_rows, group_rows = inputs.main_slots, inputs.kv_rows, inputs.group_rows
    physical_groups = _page_major_index_cache(indexer.compressed_key_cache.kv_cache)
    main_page, kv_heads, head_dim = cache[0].shape[1:]
    cache_k, cache_v = _gbsa_pages(cache)
    _, layout = resolve_qsa_kv_layout(cache_k)
    group_page = physical_groups.shape[1]
    batch = pos.numel()
    if (
        index_query.ndim != 3
        or index_query.shape[0] != batch
        or token_key.shape != (batch, 1, INDEXER_HEAD_DIM)
        or query.ndim != 3
        or query.shape[0] != batch
        or output.shape != query.shape
        or not supports_layout(query, cache, index_query, scale)
        or physical_groups.shape[-1] != INDEXER_HEAD_DIM
        or key.shape != (batch, kv_heads, head_dim)
        or value.shape != key.shape
        or batch % query_len
    ):
        raise ValueError("Invalid FP16 QSA projections, request boundaries or paged KV layout")
    schema = (
        query.shape[1],
        kv_heads,
        head_dim,
        layout,
        group_page,
        main_page,
        topk,
        index_query.shape[1],
        saved is not None,
    )
    if schema not in native_schedules:
        # Only the last query sees every page needed by its request.
        def request_pages(rows):
            return rows.view(batch, -1)[query_len - 1 :: query_len].to(torch.int32).contiguous()

        index_table = None if saved is not None else request_pages(group_rows)
        if index_table is not None:
            _check_index_pages(physical_groups, index_table.shape[1])
        table = split_page_table(request_pages(kv_rows), main_page // GBSA_PAGE)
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
    schedule, prepared, index_table, table = native_schedules[schema]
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
        rope_bytes = position_row[:, None, :].to(torch.int64).contiguous().view(packed.dtype)
        packed.index_copy_(0, raw_slot, torch.cat((token_key, rope_bytes), dim=-1))
    else:
        _write_graph_slots(_page_major_index_cache(indexer.raw_key_cache.key_cache), raw_slot, token_key)
        if rope_cache is not None:
            _write_graph_slots(
                _page_major_index_cache(rope_cache), raw_slot, position_row[:, None, :].to(rope_cache.dtype)
            )

    _write_graph_slots(physical_groups, *group_update)
    write_main_kv(cache, main_slot, key, value)
    _, result = schedule.run_layer(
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
