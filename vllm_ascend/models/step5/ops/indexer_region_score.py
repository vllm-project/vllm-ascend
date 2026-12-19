# SPDX-License-Identifier: Apache-2.0
"""Step5 region selection with fused FP8 and decomposed INT8 paths.

The INT8 path uses bounded NPU matmul/gather/reduction/selection operations.
Its FP16 summary scales travel with the paged summary; query scales have
already been folded into the signed FP32 head weights by the producer.

The FP8 path calls the fused ``npu_indexer_region_score.ids_out`` operator.
Both paths select only visible history and return ascending logical region
IDs with ``-1`` padding. GBSA appends the current region before attention.
"""

from __future__ import annotations

import torch
import torch_npu

_QUERY_CHUNK = 32
# Bound paged gather storage while amortizing the small-op launch sequence.
# With the 32-query limit, the INT8 key tile is at most 32 MiB for D=256.
_REGION_CHUNK = 4096
_INVALID_ID = torch.iinfo(torch.int32).max


def _merge_region_topk(
    scores: torch.Tensor,
    ids: torch.Tensor,
    new_scores: torch.Tensor,
    new_ids: torch.Tensor,
    topk: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Merge in logical-ID order, breaking equal scores toward smaller IDs.

    Carry IDs are ascending and every new ID belongs to a later region
    chunk. The first TopK supplies only a score threshold: its unspecified
    tie ordering is never used. A cumulative tie count then keeps the first
    logical IDs at that threshold. The second TopK sorts unique selected
    IDs; padding ties cannot affect any live output.
    """
    values = torch.cat((scores, new_scores), dim=-1)
    candidates = torch.cat((ids, new_ids), dim=-1)
    valid = candidates >= 0
    threshold = torch.topk(values, topk, dim=-1, sorted=True).values[..., -1:]
    greater = valid & (values > threshold)
    equal = valid & (values == threshold)
    tie_rank = equal.to(torch.int32).cumsum(dim=-1, dtype=torch.int32)
    remaining = topk - greater.sum(dim=-1, keepdim=True)
    keep = greater | (equal & (tie_rank <= remaining))
    sortable = torch.where(keep, candidates, _INVALID_ID)
    selected, offsets = torch.topk(sortable, topk, dim=-1, largest=False, sorted=True)
    live = selected != _INVALID_ID
    selected_scores = torch.where(live, values.gather(-1, offsets), -float("inf"))
    selected_ids = torch.where(live, selected, -1)
    return selected_scores, selected_ids


def _indexer_score_topk_int8(
    index_q: torch.Tensor,
    weights: torch.Tensor,
    mean_cache: torch.Tensor,
    summary_scale: torch.Tensor,
    block_table: torch.Tensor,
    cu_seq_lens: torch.Tensor,
    actual_kv_lengths: torch.Tensor,
    *,
    max_region_len: int,
    topk: int,
    region_size: int,
    head_scale: float,
    is_prefill: bool,
) -> torch.Tensor:
    """INT32 dot -> FP32 ReLU/weighted sum -> summary scale -> causal IDs.

    Only tensor metadata and fixed chunk bounds control Python execution.
    Lengths, page IDs and visibility remain device values during graph
    capture/replay. No CPU execution or device-to-host fallback is used.
    The input scales must be finite and nonnegative, as produced by dynamic
    symmetric INT8 quantization; all-zero summaries may have scale zero.
    """
    if index_q.dtype != torch.int8 or mean_cache.dtype != torch.int8:
        raise TypeError("Step5 INT8 region selection requires both INT8 queries and INT8 summaries.")
    if index_q.ndim != 4 or mean_cache.ndim != 4 or mean_cache.shape[2] != 1:
        raise ValueError("Expected queries [T,G,H,D] and summaries [P,S,1,D].")
    tokens, groups, heads, dim = index_q.shape
    pages, summaries_per_page = mean_cache.shape[:2]
    if dim != 256 or mean_cache.shape[-1] != dim or groups <= 0 or heads <= 0 or summaries_per_page <= 0:
        raise ValueError("Step5 INT8 region selection requires D=256 and positive G, H and S.")
    if weights.shape != (tokens, groups, heads) or weights.dtype != torch.float32:
        raise ValueError("Step5 INT8 weights must be FP32 [T,G,H], including query scales.")
    if summary_scale.dtype != torch.float16 or summary_scale.shape not in (
        (pages, summaries_per_page),
        (pages, summaries_per_page, 1),
    ):
        raise ValueError("Step5 INT8 summary scales must be FP16 [P,S] or [P,S,1].")
    if block_table.ndim != 2:
        raise ValueError("Step5 block table must have shape [N,C].")
    requests, columns = block_table.shape
    if cu_seq_lens.shape != (requests + 1,) or actual_kv_lengths.shape != (requests,):
        raise ValueError("Step5 request lengths must match the block-table request count.")
    if any(tensor.dtype not in (torch.int32, torch.int64) for tensor in (block_table, cu_seq_lens, actual_kv_lengths)):
        raise TypeError("Step5 page tables and request lengths must be INT32 or INT64.")
    if max_region_len < 0 or max_region_len >= _INVALID_ID or topk < 0 or region_size <= 0:
        raise ValueError("Invalid Step5 region bounds, TopK or region size.")
    inputs = (weights, mean_cache, summary_scale, block_table, cu_seq_lens, actual_kv_lengths)
    if any(tensor.device != index_q.device for tensor in inputs):
        raise ValueError("All Step5 INT8 region-selection tensors must share a device.")

    # Token-major storage makes each bounded query chunk a contiguous output
    # slice. The final permutation preserves the public group-major ABI.
    output = torch.full((tokens, groups, topk), -1, dtype=torch.int32, device=index_q.device)
    if tokens == 0 or requests == 0 or max_region_len == 0 or topk == 0:
        return output.permute(1, 0, 2).reshape(groups * tokens, topk)
    scales = summary_scale.reshape(pages, summaries_per_page)
    # Reuse token slices and one region tile across all query chunks. Keep
    # the base offsets immutable so each query chunk starts at region zero.
    all_token_ids = torch.arange(tokens, device=index_q.device, dtype=torch.int64)
    tile_size = min(max_region_len, _REGION_CHUNK)
    region_offsets = torch.arange(tile_size, device=index_q.device, dtype=torch.int64)
    region_buffer = torch.empty_like(region_offsets) if max_region_len > tile_size else None
    matmul_scale = (
        torch.ones(tile_size, dtype=torch.float32, device=index_q.device) if pages > 0 and columns > 0 else None
    )
    share_keys = is_prefill and requests == 1
    for query_start in range(0, tokens, _QUERY_CHUNK):
        query_end = min(query_start + _QUERY_CHUNK, tokens)
        count = query_end - query_start
        token_ids = all_token_ids[query_start:query_end]
        # Right-boundary ownership skips zero-length requests without reading
        # cu_seq_lens on the host. This temporary is bounded by 32 x N.
        owners = (token_ids[:, None] >= cu_seq_lens[None, 1:]).sum(dim=-1)
        safe_owners = owners.clamp(max=requests - 1)
        begin = cu_seq_lens[safe_owners].to(torch.int64)
        end = cu_seq_lens[safe_owners + 1].to(torch.int64)
        valid_request = (owners < requests) & (token_ids >= begin) & (token_ids < end)
        positions = actual_kv_lengths[safe_owners].to(torch.int64) - (end - begin) + token_ids - begin
        visible = torch.div(positions, region_size, rounding_mode="floor").clamp(min=0, max=max_region_len)
        visible = torch.where(valid_request, visible, 0)
        query = index_q[query_start:query_end].reshape(count, groups * heads, dim).contiguous()
        # A single prefill request has one page table. Flatten its query
        # heads for a 2D matmul, but keep visibility per token for TopK.
        page_owners = safe_owners[:1] if share_keys else safe_owners
        if share_keys:
            query = query.flatten(0, 1)
        head_weights = weights[query_start:query_end].unsqueeze(-1)
        carry_scores = torch.full((count, groups, topk), -float("inf"), dtype=torch.float32, device=index_q.device)
        carry_ids = torch.full((count, groups, topk), -1, dtype=torch.int32, device=index_q.device)
        for region_start in range(0, max_region_len, _REGION_CHUNK):
            width = min(_REGION_CHUNK, max_region_len - region_start)
            regions = region_offsets[:width]
            if region_start:
                assert region_buffer is not None
                regions = torch.add(regions, region_start, out=region_buffer[:width])
            causal = regions[None, :] < visible[:, None]
            logical_pages = torch.div(regions, summaries_per_page, rounding_mode="floor")
            offsets = regions % summaries_per_page
            if matmul_scale is not None:
                physical = block_table[page_owners[:, None], logical_pages.clamp(max=columns - 1)[None, :]]
                mapped = (logical_pages[None, :] < columns) & (physical >= 0) & (physical < pages)
                mapped = mapped & (causal.any(dim=0, keepdim=True) if share_keys else causal)
                safe_pages = torch.where(mapped, physical, 0).to(torch.int64)
                # Each dot is independent. Invalid mappings read page zero
                # safely and have their scores zeroed below.
                keys = mean_cache[safe_pages, offsets[None, :], 0, :]
                if share_keys:
                    keys = keys.squeeze(0)
                key_scales = scales[safe_pages, offsets[None, :]].to(torch.float32)
                key_scales = torch.where(mapped, key_scales, 0.0)
                # INT32 output bypasses quant/dequant scaling in the NPU API;
                # pass the required scale argument but apply real scales in
                # FP32 ourselves. D=256 keeps the signed INT8 dot in INT32.
                dot = torch_npu.npu_quant_matmul(
                    query,
                    keys.transpose(-1, -2).contiguous(),
                    matmul_scale[:width],
                    output_dtype=torch.int32,
                )
                dot = dot.reshape(count, groups, heads, width).to(torch.float32)
                scores = (dot.relu() * head_weights * head_scale).sum(dim=2)
                scores = scores * key_scales[:, None, :]
                # Unmapped visible pages have score zero, matching the fused
                # operator; they remain eligible history candidates.
                scores = torch.where(mapped[:, None, :], scores, 0.0)
            else:
                scores = torch.zeros((count, groups, width), dtype=torch.float32, device=index_q.device)
            scores = torch.where(causal[:, None, :], scores, -float("inf"))
            new_ids = torch.where(causal, regions[None, :], -1).to(torch.int32)
            new_ids = new_ids[:, None, :].expand(-1, groups, -1)
            carry_scores, carry_ids = _merge_region_topk(carry_scores, carry_ids, scores, new_ids, topk)
        output[query_start:query_end] = carry_ids
    return output.permute(1, 0, 2).contiguous().view(groups * tokens, topk)


def indexer_score_topk(
    index_q: torch.Tensor,
    weights: torch.Tensor,
    mean_cache: torch.Tensor,
    block_table: torch.Tensor,
    cu_seq_lens: torch.Tensor,
    actual_kv_lengths: torch.Tensor,
    *,
    max_region_len: int,
    topk: int,
    region_size: int = 8,
    # Weights arrive pre-scaled by H**-0.5 (model.py scales them before the
    # attention call), so no extra scaling is applied here.
    head_scale: float = 1.0,
    summary_scale: torch.Tensor | None = None,
    is_prefill: bool = False,
) -> torch.Tensor:
    """Select causal history regions, preserving the group-major ID ABI.

    FP8 uses aclnnIndexerRegionScore. INT8 uses bounded NPU operations and
    requires an explicit summary-scale cache.

    Args:
        index_q: [T,G,H,D] — INT8 for the decomposed path, or E4M3FN
            for the original fused path. Only the original path casts
            a BF16 fallback query to FP8 here.
        weights:  [T, G, H] fp32 — signed per-head weights. For INT8,
            the producer has also multiplied each head by its query scale.
        mean_cache: [P,S,1,D] INT8 or E4M3FN paged summary cache.
        block_table: [N, C] int32 — logical-to-physical page map.
        cu_seq_lens: [N+1] int32 — cumulative packed query lengths.
        actual_kv_lengths: [N] int32 — effective KV sequence lengths
            including the current queries. Given the first query position
            ``ctx = actual_kv_lengths[n] - q_len``, query ``j`` selects only
            regions below ``floor((ctx + j) / region_size)``.
        max_region_len: number of logical regions to score.
        topk: history candidate count.
        region_size: tokens per region (8).
        summary_scale: INT8-only FP16 [P,S] or [P,S,1] dequantization
            scales; query and cache must both be INT8 when supplied.
        is_prefill: Allow a single INT8 prefill request to share one
            gathered summary tile across all queries in a chunk.

    Returns:
        INT32 ``[G*T, topk]`` logical region IDs in ascending order with
        ``-1`` tail padding. Both paths exclude the current region.
    """
    if index_q.dtype == torch.int8 or mean_cache.dtype == torch.int8:
        if summary_scale is None:
            raise ValueError("Step5 INT8 summaries require explicit summary_scale.")
        return _indexer_score_topk_int8(
            index_q,
            weights,
            mean_cache,
            summary_scale,
            block_table,
            cu_seq_lens,
            actual_kv_lengths,
            max_region_len=max_region_len,
            topk=topk,
            region_size=region_size,
            head_scale=head_scale,
            is_prefill=is_prefill,
        )
    if summary_scale is not None:
        raise ValueError("summary_scale is only supported for the Step5 INT8 path.")
    tokens, groups = index_q.shape[:2]
    ids = index_q.new_empty((groups, tokens, topk), dtype=torch.int32)
    torch.ops._C_ascend.npu_indexer_region_score.ids_out(
        index_q.to(torch.float8_e4m3fn),
        weights,
        mean_cache,
        actual_kv_lengths,
        block_table,
        cu_seq_lens,
        max_region_len=max_region_len,
        top_k=topk,
        region_size=region_size,
        head_scale=head_scale,
        cache_mode=1,
        mask_mode=3,
        sort_mode=1,
        selected_region_ids=ids,
    )

    return ids.reshape(groups * tokens, topk)
