# SPDX-License-Identifier: Apache-2.0
"""Opt-in 310P QSA Eager and ACLGraph decode."""

import torch
from vllm.logger import logger
from vllm.utils.torch_utils import canonicalize_singleton_dim_strides

from .native_decode_schedule import (
    GBSA_PAGE,
    GROUP_SIZE,
    INDEXER_HEAD_DIM,
    INDEXER_PAGE,
    INDEXER_Q_HEADS,
    INDEXER_WEIGHT,
    MAIN_HEAD_DIM,
    MAX_NATIVE_CONTEXT,
    TOPK,
    split_page_table,
    supports_native_heads,
)
from .native_ops import union_op
from .qsa_cache import (
    _page_major_index_cache,
    _supports_direct_group_pages,
    _supports_direct_main_pages,
    _write_graph_slots,
)

UNION_SIZE = 8


def prepare_index_pages(cache, table, final_length):
    """Make one request's compressed keys addressable by LI."""
    page = cache.shape[1]
    compressed_length = final_length // GROUP_SIZE
    pages = (compressed_length + page - 1) // page
    table = table[:pages].to(torch.int32).contiguous()
    # The existing 310P cache can use smaller kernel pages. Repage only
    # this request's live indices and keep the final padded rows invisible.
    if not _supports_direct_group_pages(cache):
        native_page = INDEXER_PAGE
        rows = cache.index_select(0, table.long()).flatten(0, 1)[:compressed_length]
        padding = -compressed_length % native_page
        cache = torch.nn.functional.pad(rows, (0, 0, 0, 0, 0, padding)).view(
            -1,
            native_page,
            1,
            INDEXER_HEAD_DIM,
        )
        table = torch.arange(cache.shape[0], device=cache.device, dtype=torch.int32)
    return cache, table


def select_groups(query, cache, table, visible, final_length):
    """Select full groups for a packed suffix of one request."""
    lengths = visible[-1:].to(torch.int32).contiguous()
    offsets = torch.arange(2, device=query.device, dtype=torch.int32) * query.shape[0]
    weights = torch.full(
        query.shape[:2],
        INDEXER_WEIGHT,
        device=query.device,
        dtype=torch.float32,
    )
    common = dict(
        cu_seqlens_q=offsets,
        seqused_k=lengths // GROUP_SIZE,
        cmp_residual_k=lengths % GROUP_SIZE,
        layout_q="TND",
        layout_k="PA_BBND",
        mask_mode=3,
        cmp_ratio=GROUP_SIZE,
    )
    ops = torch.ops.cann_ops_transformer
    cache, table = prepare_index_pages(cache, table, final_length)
    metadata = ops.lightning_indexer_metadata(
        query.shape[1],
        1,
        INDEXER_HEAD_DIM,
        TOPK,
        batch_size=1,
        **common,
    )
    groups, _ = ops.lightning_indexer(
        query.contiguous(),
        canonicalize_singleton_dim_strides(cache.contiguous()),
        weights,
        TOPK,
        block_table=table.view(1, -1),
        metadata=metadata,
        return_value=0,
        **common,
    )
    logger.info_once("310P native QSA ran LightningIndexerV2")
    return groups.squeeze(1)


def native_attention(
    query,
    key,
    value,
    page_table,
    groups,
    visible,
    scale,
    final_length,
    *,
    union=False,
):
    """Run GBSA for a contiguous suffix of one request."""
    rows, num_heads, head_dim = query.shape
    if not 1 <= rows <= 1024 or visible.numel() != rows or groups.shape[0] != rows:
        raise ValueError("310P eager GBSA requires 1..1024 aligned query rows")
    union = union and rows > 1
    page_size = key.shape[1]
    num_kv_heads = key.shape[2]
    if page_size % GBSA_PAGE:
        raise ValueError(f"QSA cache page size {page_size} is incompatible with GBSA")
    ratio = page_size // GBSA_PAGE
    table = split_page_table(page_table.view(1, -1), ratio)
    if ratio > 1:
        key = key.view(-1, GBSA_PAGE, num_kv_heads, head_dim)
        value = value.view_as(key)
    used_pages = (final_length + GBSA_PAGE - 1) // GBSA_PAGE
    table = table[:, :used_pages].contiguous()
    cu_q = torch.arange(2, dtype=torch.int64, device=query.device) * rows
    seq_kv = visible[-1:].to(torch.int32).contiguous()
    groups = groups.to(torch.int32).contiguous()
    # LI returns a valid prefix followed by -1 padding for each query.
    live = (groups >= 0) & (groups < (visible // GROUP_SIZE)[:, None])
    groups = torch.where(live, groups, -1)
    sparse = groups.unsqueeze(0)
    counts = live.sum(dim=-1, dtype=torch.int32).view(1, rows)
    mask = None
    if union:
        # One request per tile. Fixed lengths avoid two host tensor uploads.
        sparse, counts, mask = union_op()(
            sparse,
            counts,
            max_q_seqlen=rows,
            max_kv_seqlen=final_length,
            block_shape=(1, GROUP_SIZE),
            union_size=UNION_SIZE,
            mask_type=1,
            is_input_idx_sorted=False,
            residual_block_mode=1,
        )
    # All KV heads share the same selection and exact mask.
    if num_kv_heads > 1:
        sparse = sparse.expand(num_kv_heads, -1, -1).contiguous()
        counts = counts.expand(num_kv_heads, -1).contiguous()
        if mask is not None:
            mask = mask.expand(num_kv_heads, -1, -1).contiguous()
    common = dict(
        cu_seqlens_q=cu_q,
        seqused_kv=seq_kv,
        layout_q="TND",
        layout_kv="PA_BBND",
        layout_sparse_pattern=4,
        mask_mode=3 if union else 1,
        quant_mode=0,
        softmax_precision=0,
        residual_block_mode=0 if union else 1,
        is_consistent_topk=False,
    )
    ops = torch.ops.cann_ops_transformer
    shape = [UNION_SIZE if union else 1, GROUP_SIZE]
    metadata = ops.generic_block_sparse_attention_metadata(
        sparse,
        counts,
        num_heads,
        num_kv_heads,
        head_dim,
        shape,
        max_seqlen_q=rows,
        max_seqlen_kv=used_pages * GBSA_PAGE,
        **common,
    )
    result, _ = ops.generic_block_sparse_attention(
        query.contiguous(),
        canonicalize_singleton_dim_strides(key),
        canonicalize_singleton_dim_strides(value),
        sparse,
        counts,
        shape,
        metadata=metadata,
        block_table=table,
        attn_mask=mask,
        softmax_scale=scale,
        **common,
    )
    logger.info_once("310P native QSA ran eager GBSA")
    return result


def expand_group_pages(pages, positions, capacity, width):
    """Repage once per shard, sharing the gather map across all matching layers."""
    columns = torch.arange(capacity // GROUP_SIZE, device=pages.device)
    last = ((positions.view(-1, 1) + 1) // GROUP_SIZE - 1).clamp_min(0)
    columns = torch.minimum(columns, last)
    return pages.gather(1, columns // width) * width + columns % width


def repacked_page_map(pages, width, capacity):
    """Pad each request independently to a whole number of LI pages."""
    from math import gcd

    pad = -pages.shape[1] % (INDEXER_PAGE // gcd(width, INDEXER_PAGE))
    if pad:
        pages = torch.cat((pages, pages[:, -1:].expand(-1, pad)), dim=1)
    count = pages.numel() * width // INDEXER_PAGE
    table = torch.arange(count, dtype=torch.int32, device=pages.device)
    # The request stride includes alignment pages, but the LI table must
    # expose only logical pages (at most 128 even at 65537 tokens).
    live_pages = (capacity // GROUP_SIZE + INDEXER_PAGE - 1) // INDEXER_PAGE
    return pages.flatten(), table.view(pages.shape[0], -1)[:, :live_pages].contiguous()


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
    group_update=None,
):
    from .native_decode_schedule import NativeDecodeSchedule, batch_pages

    pos = inputs.positions
    main_slot, kv_rows, group_rows = inputs.main_slots, inputs.kv_rows, inputs.group_rows
    physical_groups = _page_major_index_cache(indexer.compressed_key_cache.kv_cache)
    main_page, kv_heads, head_dim = cache[0].shape[1:]
    group_page = physical_groups.shape[1]
    batch = pos.numel()
    capacity = inputs.context_capacity or kv_rows.numel() // batch
    if (
        index_query.shape != (batch, INDEXER_Q_HEADS, INDEXER_HEAD_DIM)
        or token_key.shape != (batch, 1, INDEXER_HEAD_DIM)
        or query.ndim != 3
        or query.shape[0] != batch
        or query.shape[-1] != MAIN_HEAD_DIM
        or output.shape != query.shape
        or not supports_native_heads(query.shape[1], kv_heads, head_dim, scale)
        or query.dtype != index_query.dtype
        or query.dtype != cache[0].dtype
        or query.dtype != cache[1].dtype
        or query.dtype != torch.float16
        or physical_groups.shape[-1] != INDEXER_HEAD_DIM
        or key.shape != (batch, kv_heads, MAIN_HEAD_DIM)
        or value.shape != key.shape
        or cache[1].shape != cache[0].shape
        or capacity > MAX_NATIVE_CONTEXT
    ):
        raise ValueError(
            "310P native QSA requires one query per request, four index heads, FP16 D256, "
            "1-16 query heads per KV head and context <= 65537"
        )
    # LI and GBSA have independent page contracts. A 384-token page is three
    # GBSA pages even though its 96 compressed groups need repacking for LI.
    direct_index = _supports_direct_group_pages(physical_groups)
    # Copy whole physical pages when possible. LI masks all rows beyond
    # seqused_k, including the repeated final page of a partial request.
    gather_pages = (
        not direct_index and inputs.group_page_size is not None and group_page == 96 and physical_groups.is_contiguous()
    )
    direct_kv = _supports_direct_main_pages(cache, GBSA_PAGE)
    if inputs.main_page_table and not direct_kv:
        raise ValueError("Compact QSA page tables require a direct main KV layout")
    schema = (
        query.shape[1],
        kv_heads,
        capacity,
        main_page,
        group_page,
        query.device,
        direct_index,
        gather_pages,
        direct_kv,
        inputs.group_page_size,
        inputs.main_page_table,
    )
    if schema not in native_schedules:
        schedule = NativeDecodeSchedule.allocate(query.shape[1], kv_heads, capacity, query.device, batch)
        if direct_index:
            pages = group_rows.view(batch, -1)
            if inputs.group_page_size is None:
                pages = pages[:, ::group_page] // group_page
            index_table = pages.to(torch.int32).contiguous()
            gather_rows = None
        elif gather_pages:
            gather_rows, index_table = repacked_page_map(group_rows.view(batch, -1), group_page, capacity)
        else:
            if inputs.group_page_size is not None:
                group_rows = expand_group_pages(group_rows.view(batch, -1), pos, capacity, group_page)
            gather_rows, index_table = batch_pages(group_rows, batch, INDEXER_PAGE)
        if direct_kv:
            pages = kv_rows.view(batch, -1)
            if not inputs.main_page_table:
                pages = pages[:, ::main_page] // main_page
            table = split_page_table(pages, main_page // GBSA_PAGE)
            table = table[:, : (capacity + GBSA_PAGE - 1) // GBSA_PAGE].contiguous()
            gather_kv = None
        else:
            gather_kv, table = batch_pages(kv_rows, batch, GBSA_PAGE)
        native_schedules[schema] = schedule, schedule.prepare(pos + 1), index_table, table, gather_rows, gather_kv
    schedule, prepared, index_table, table, gather_rows, gather_kv = native_schedules[schema]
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

    if group_update is not None:
        _write_graph_slots(physical_groups, *group_update)
    _write_graph_slots(cache[0], main_slot, key)
    _write_graph_slots(cache[1], main_slot, value)
    cache_k, cache_v = (t.flatten(0, 1) for t in cache)
    index_keys = physical_groups
    if gather_rows is not None:
        source = physical_groups if gather_pages else physical_groups.flatten(0, 1)
        index_keys = source.index_select(0, gather_rows).view(-1, INDEXER_PAGE, 1, index_query.shape[-1])
    if gather_kv is not None:
        cache_k = cache_k.index_select(0, gather_kv)
        cache_v = cache_v.index_select(0, gather_kv)
    _, result = schedule.run_layer(
        prepared,
        index_query.contiguous(),
        canonicalize_singleton_dim_strides(index_keys),
        index_table,
        query.contiguous(),
        cache_k.view(-1, GBSA_PAGE, kv_heads, head_dim),
        cache_v.view(-1, GBSA_PAGE, kv_heads, head_dim),
        table,
    )
    output.copy_(result)
