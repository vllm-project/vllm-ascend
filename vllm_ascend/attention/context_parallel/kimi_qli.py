# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Official QLI entry points for Kimi's rank-local cache selection."""

from functools import cache

import torch


def official_qli_ops():
    from vllm_ascend.device.device_op import BaseDeviceAdaptor

    return BaseDeviceAdaptor._get_dsa_cann_qli_ops()


@cache
def official_qli_dcp_ops():
    official_qli_ops()
    ops = torch.ops.cann_ops_transformer
    return ops.quant_lightning_indexer_metadata.dcp, ops.quant_lightning_indexer.dcp


def _query_requests(rows: torch.Tensor, query_start_loc: torch.Tensor) -> torch.Tensor:
    # The request bounds may contain duplicate offsets for empty requests.
    # Upper bound handles these and keeps token-to-request mapping on-device.
    ends = query_start_loc[1:]
    return (rows[:, None] >= ends).sum(dim=-1).clamp_max(ends.numel() - 1)


def dcp_visible_lengths(
    rows: int,
    query_start_loc: torch.Tensor,
    local_lengths: torch.Tensor,
    global_lengths: torch.Tensor,
    world: int,
    rank: int,
    interleave: int,
) -> torch.Tensor:
    if global_lengths.numel() == 0:
        return global_lengths.new_zeros(rows)
    tokens = torch.arange(rows, dtype=torch.int32, device=query_start_loc.device)
    request = _query_requests(tokens, query_start_loc)
    ends = query_start_loc[1:].index_select(0, request)
    global_prefix = (global_lengths.index_select(0, request) - ends + tokens + 1).clamp_min(0)
    cycle = world * interleave
    local_prefix = global_prefix // cycle * interleave
    local_prefix = local_prefix + (global_prefix % cycle - rank * interleave).clamp(0, interleave)
    return torch.where(tokens < ends, local_prefix.minimum(local_lengths.index_select(0, request)), 0)


def mask_dcp_candidates(
    indices: torch.Tensor, scores: torch.Tensor, visible_lengths: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    lengths = visible_lengths.reshape(-1, 1, 1)
    columns = torch.arange(indices.shape[-1], dtype=torch.int32, device=indices.device)
    # Some kernels leave the entire empty row or the unwritten tail uninitialized.
    # A stale index that happens to be in bounds must still be dropped from that tail.
    valid = (columns < lengths) & (indices >= 0) & (indices < lengths) & torch.isfinite(scores)
    return indices.masked_fill(~valid, -1), scores.masked_fill(~valid, -torch.inf)


def _empty_candidates(query, key, topk):
    shape = (query.shape[0], key.shape[2], topk)
    return (
        torch.full(shape, -1, device=query.device, dtype=torch.int32),
        torch.full(shape, -torch.inf, device=query.device, dtype=torch.bfloat16),
    )


def build_dcp_metadata(
    query_start_loc,
    seq_lens,
    *,
    num_heads_q,
    head_dim,
    topk,
    quant_mode,
    global_seq_lens,
    cp_world,
    cp_rank,
    cp_interleave,
):
    metadata, _ = official_qli_dcp_ops()
    return metadata(
        num_heads_q,
        1,
        head_dim,
        topk,
        quant_mode,
        cu_seqlens_q=query_start_loc,
        seqused_k=seq_lens,
        batch_size=seq_lens.shape[0],
        max_seqlen_q=-1,
        max_seqlen_k=-1,
        layout_q="TND",
        layout_k="PA_BBND",
        mask_mode=3,
        cmp_ratio=1,
        causal_seqlens_kv_global=global_seq_lens.to(torch.int32),
        cp_world=cp_world,
        cp_rank=cp_rank,
        cp_kv_cache_interleave_size=cp_interleave,
    )


def select_dcp_candidates(
    query,
    key,
    weights,
    query_scale,
    key_scale,
    block_table,
    query_start_loc,
    seq_lens,
    *,
    quant_mode,
    global_seq_lens,
    cp_world,
    cp_rank,
    cp_interleave,
    metadata,
    visible_lengths,
    topk,
):
    if query.shape[0] == 0 or key.numel() == 0 or seq_lens.numel() == 0:
        return _empty_candidates(query, key, topk)
    _, select = official_qli_dcp_ops()
    indices, scores = select(
        query,
        key,
        weights,
        query_scale,
        key_scale,
        topk,
        quant_mode,
        cu_seqlens_q=query_start_loc,
        seqused_k=seq_lens,
        block_table=block_table,
        metadata=metadata,
        layout_q="TND",
        layout_k="PA_BBND",
        mask_mode=3,
        cmp_ratio=1,
        return_value=1,
        causal_seqlens_kv_global=global_seq_lens.to(torch.int32),
        cp_world=cp_world,
        cp_rank=cp_rank,
        cp_kv_cache_interleave_size=cp_interleave,
    )
    if visible_lengths is None:
        visible_lengths = dcp_visible_lengths(
            query.shape[0],
            query_start_loc,
            seq_lens,
            global_seq_lens,
            cp_world,
            cp_rank,
            cp_interleave,
        )
    return mask_dcp_candidates(indices, scores, visible_lengths)


def select_local_prefix_candidates(
    query,
    key,
    weights,
    query_scale,
    key_scale,
    block_table,
    query_start_loc,
    visible_lengths,
    *,
    quant_mode,
    topk,
):
    if query.shape[0] == 0 or key.numel() == 0 or block_table.numel() == 0:
        return _empty_candidates(query, key, topk)
    metadata_op, select = official_qli_ops()
    # Ordinary V2 can select from an owner-local causal prefix if each query
    # is presented as a one-token request. A small static tile bounds the
    # duplicated page-table metadata without copying key or scale storage.
    tile_rows = 64
    out_indices, out_scores = [], []
    for offset in range(0, query.shape[0], tile_rows):
        count = min(tile_rows, query.shape[0] - offset)
        row_slice = slice(offset, offset + count)
        visible = visible_lengths[row_slice].reshape(-1)
        starts = torch.arange(count + 1, dtype=torch.int32, device=query.device)
        request = _query_requests(starts[:-1] + offset, query_start_loc)
        pages = block_table.index_select(0, request)
        # An empty row uses one dummy key so no launch reads an invalid page
        # table entry or depends on V2's handling of a zero-length request.
        pages = torch.where(visible[:, None] > 0, pages, 0)
        lengths = visible.clamp_min(1).to(torch.int32)
        common = dict(cu_seqlens_q=starts, seqused_k=lengths, layout_q="TND", layout_k="PA_BBND", mask_mode=0)
        metadata = metadata_op(
            query.shape[1],
            key.shape[2],
            query.shape[2],
            topk,
            quant_mode,
            batch_size=count,
            max_seqlen_q=1,
            **common,
        )
        indices, scores = select(
            query[row_slice],
            key,
            weights[row_slice],
            query_scale[row_slice],
            key_scale,
            topk,
            quant_mode,
            block_table=pages,
            metadata=metadata,
            max_seqlen_q=1,
            return_value=1,
            **common,
        )
        indices, scores = mask_dcp_candidates(indices, scores, visible)
        out_indices.append(indices)
        out_scores.append(scores)
    return torch.cat(out_indices), torch.cat(out_scores)
