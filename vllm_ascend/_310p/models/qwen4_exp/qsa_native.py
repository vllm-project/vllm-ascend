# SPDX-License-Identifier: Apache-2.0
"""Opt-in 310P QSA sparse prefill and single-query ACLGraph decode."""

import math

import cann_ops_transformer_qwen4_transformer  # noqa: F401
import torch
from vllm.logger import logger
from vllm.utils.torch_utils import canonicalize_singleton_dim_strides

_INDEXER_HEAD_DIM = 128
_GROUP_SIZE = 4
_TOPK = 512
_UNION_ROWS = 8
_GBSA_PAGE = 128


def select_groups(query, cache, table, visible, final_length):
    """Select full groups for a packed suffix of one request."""
    lengths = visible[-1:].to(torch.int32).contiguous()
    offsets = torch.arange(2, device=query.device, dtype=torch.int32) * query.shape[0]
    weights = torch.full(
        query.shape[:2],
        round(2048 / math.sqrt(_INDEXER_HEAD_DIM)) / 2048,
        device=query.device,
        dtype=torch.float32,
    )
    common = dict(
        cu_seqlens_q=offsets,
        seqused_k=lengths // _GROUP_SIZE,
        cmp_residual_k=lengths % _GROUP_SIZE,
        layout_q="TND",
        layout_k="PA_BBND",
        mask_mode=3,
        cmp_ratio=_GROUP_SIZE,
    )
    ops = torch.ops.cann_ops_transformer
    page = cache.shape[1]
    compressed_length = final_length // _GROUP_SIZE
    pages = (compressed_length + page - 1) // page
    table = table[:pages].to(torch.int32).contiguous()
    # The existing 310P cache can use smaller kernel pages. Repage only
    # this request's live indices and keep the final padded rows invisible.
    if page not in (128, 160) or not cache.is_contiguous():
        native_page = 128
        rows = cache.index_select(0, table.long()).flatten(0, 1)[:compressed_length]
        padding = -compressed_length % native_page
        cache = torch.nn.functional.pad(rows, (0, 0, 0, 0, 0, padding)).view(
            -1,
            native_page,
            1,
            _INDEXER_HEAD_DIM,
        )
        table = torch.arange(cache.shape[0], device=query.device, dtype=torch.int32)
    metadata = ops.lightning_indexer_metadata(
        query.shape[1],
        1,
        _INDEXER_HEAD_DIM,
        _TOPK,
        batch_size=1,
        **common,
    )
    groups, _ = ops.lightning_indexer(
        query.contiguous(),
        canonicalize_singleton_dim_strides(cache.contiguous()),
        weights,
        _TOPK,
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
):
    """Use union for a packed prefill suffix and ordinary GBSA for decode."""
    rows, num_heads, head_dim = query.shape
    page_size = key.shape[1]
    num_kv_heads = key.shape[2]
    if page_size % _GBSA_PAGE:
        raise ValueError(f"QSA cache page size {page_size} is incompatible with GBSA")
    ratio = page_size // _GBSA_PAGE
    table = page_table.to(torch.int32).view(1, -1).contiguous()
    if ratio > 1:
        base = table[..., None] * ratio
        table = torch.where(base >= 0, base + torch.arange(ratio, device=key.device), -1)
        table = table.to(torch.int32).flatten(1)
        key = key.view(-1, _GBSA_PAGE, num_kv_heads, head_dim)
        value = value.view_as(key)
    used_pages = (final_length + _GBSA_PAGE - 1) // _GBSA_PAGE
    table = table[:, :used_pages].contiguous()
    cu_q = torch.arange(2, dtype=torch.int64, device=query.device) * rows
    seq_kv = visible[-1:].to(torch.int32).contiguous()
    groups = groups.to(torch.int32).contiguous()
    live = (groups >= 0) & (groups < (visible // _GROUP_SIZE)[:, None])
    groups = torch.where(live, groups, -1)
    if rows > 1:
        compact = torch.nn.functional.pad(groups, (0, _GROUP_SIZE - 1), value=-1)
        padded_rows = (rows + _UNION_ROWS - 1) // _UNION_ROWS * _UNION_ROWS
        row_map = torch.arange(padded_rows, dtype=torch.int32, device=query.device)
        row_map = torch.where(row_map < rows, row_map, -1).view(-1, _UNION_ROWS)
        sparse, counts, mask = torch.ops._C_ascend.qsa_union_inputs(
            compact,
            visible.to(torch.int32).contiguous(),
            row_map,
        )
        if num_kv_heads > 1:
            sparse, counts, mask = (torch.cat([t] * num_kv_heads, dim=0) for t in (sparse, counts, mask))
        block_q, mask_mode, residual = _UNION_ROWS, 3, 0
    else:
        sparse = groups.unsqueeze(0).expand(num_kv_heads, -1, -1).contiguous()
        counts = live.sum(dim=-1, dtype=torch.int32).view(1, rows).expand(num_kv_heads, -1).contiguous()
        mask = None
        block_q, mask_mode, residual = 1, 1, 1
    common = dict(
        cu_seqlens_q=cu_q,
        seqused_kv=seq_kv,
        layout_q="TND",
        layout_kv="PA_BBND",
        layout_sparse_pattern=4,
        mask_mode=mask_mode,
        quant_mode=0,
        softmax_precision=0,
        residual_block_mode=residual,
        is_consistent_topk=False,
    )
    ops = torch.ops.cann_ops_transformer
    shape = [block_q, _GROUP_SIZE]
    metadata = ops.generic_block_sparse_attention_metadata(
        sparse,
        counts,
        num_heads,
        num_kv_heads,
        head_dim,
        shape,
        max_seqlen_q=rows,
        max_seqlen_kv=used_pages * _GBSA_PAGE,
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
    if rows > 1:
        logger.info_once("310P native QSA ran Union GBSA prefill")
    else:
        logger.info_once("310P native QSA ran GBSA decode")
    return result


def native_decode(
    indexer,
    inputs,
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
):
    from .native_decode_schedule import NativeDecodeSchedule, padded_gather_rows, split_page_table
    from .qsa_long import _page_major_index_cache, _write_graph_slots

    pos, _, main_slot, kv_rows, group_rows, native_schedules = inputs
    physical_groups = _page_major_index_cache(indexer.compressed_key_cache.kv_cache)
    groups = physical_groups.flatten(0, 1)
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

    main_page, kv_heads, head_dim = cache[0].shape[1:]
    group_page = physical_groups.shape[1]
    capacity = kv_rows.numel()
    if index_query.shape != (1, 4, 128) or capacity > 65537 or head_dim != 256 or scale != 1 / 16:
        raise ValueError("310P native QSA requires one query, four index heads, D256 and context <= 65537")
    # LI and GBSA have independent page contracts. A 384-token page is three
    # GBSA pages even though its 96 compressed groups need repacking for LI.
    direct_index = group_page in (128, 160) and physical_groups.is_contiguous()
    direct_kv = main_page % _GBSA_PAGE == 0 and all(t.is_contiguous() and t.shape == cache[0].shape for t in cache)
    schema = (query.shape[1], kv_heads, capacity, main_page, group_page, query.device, direct_index, direct_kv)
    if schema not in native_schedules:
        schedule = NativeDecodeSchedule.allocate(query.shape[1], kv_heads, capacity, query.device)
        if direct_index:
            index_table = (group_rows[::group_page] // group_page).to(torch.int32).view(1, -1)
            gather_rows = None
        else:
            gather_rows = padded_gather_rows(group_rows, 128)
            index_table = torch.arange(gather_rows.numel() // 128, device=pos.device, dtype=torch.int32).view(1, -1)
        if direct_kv:
            table = split_page_table((kv_rows[::main_page] // main_page).view(1, -1), main_page // _GBSA_PAGE)
            table = table[:, : (capacity + _GBSA_PAGE - 1) // _GBSA_PAGE].contiguous()
            gather_kv = None
        else:
            gather_kv = padded_gather_rows(kv_rows, _GBSA_PAGE)
            table = torch.arange(gather_kv.numel() // _GBSA_PAGE, device=pos.device, dtype=torch.int32).view(1, -1)
        native_schedules[schema] = schedule, schedule.prepare(pos + 1), index_table, table, gather_rows, gather_kv
    schedule, prepared, index_table, table, gather_rows, gather_kv = native_schedules[schema]
    _write_graph_slots(cache[0], main_slot, key)
    _write_graph_slots(cache[1], main_slot, value)
    cache_k, cache_v = (t.flatten(0, 1) for t in cache)
    index_keys = physical_groups
    if gather_rows is not None:
        index_keys = groups.index_select(0, gather_rows).view(-1, 128, 1, index_query.shape[-1])
    if gather_kv is not None:
        cache_k = cache_k.index_select(0, gather_kv)
        cache_v = cache_v.index_select(0, gather_kv)
    _, result = schedule.run_layer(
        prepared,
        index_query.contiguous(),
        index_keys,
        index_table,
        query.contiguous(),
        cache_k.view(-1, _GBSA_PAGE, kv_heads, head_dim),
        cache_v.view(-1, _GBSA_PAGE, kv_heads, head_dim),
        table,
    )
    output.copy_(result)
