# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""HY4 Flash indexpool scores."""

import torch
from vllm.triton_utils import tl, triton

from vllm_ascend.ops.triton.hy_v4_flash.attention_geometry import INDEX_DIM
from vllm_ascend.ops.triton.hy_v4_flash.indexpool_cache import pool_key_addresses

_QUERIES = 6

_GROUP_TILE = 128

_GROUP_MAJOR_TILE = 64

_GROUP_MAJOR_HEADS = 16

_GROUP_MAJOR_INDEX_DIM = 128

_GROUP_MAJOR_RATIO = 4

_GROUP_MAJOR_BUDGET = 511


@triton.jit
def _score_query_block(
    query,
    head_weight,
    visible,
    scores,
    key,
    group,
    QUERY_START: tl.constexpr,
    QUERY_BLOCK: tl.constexpr,
    MAX_GROUPS: tl.constexpr,
    WIDTH: tl.constexpr,
    HEADS: tl.constexpr,
    RATIO: tl.constexpr,
    BUDGET: tl.constexpr,
    GROUP_TILE: tl.constexpr,
    GROUP_MAJOR: tl.constexpr,
):
    qid = QUERY_START + tl.arange(0, QUERY_BLOCK)
    q_head = QUERY_START * HEADS + tl.arange(0, QUERY_BLOCK * HEADS)
    lane = tl.arange(0, WIDTH)
    # IndexPool encodes E4M3 values with power-of-two row scales. The
    # reconstructed query values, like the pooled keys, fit in BF16.
    q = tl.load(query + q_head[:, None] * WIDTH + lane[None, :]).to(tl.bfloat16)
    weight = tl.load(head_weight + q_head)
    if GROUP_MAJOR:
        # Keep the head axis contiguous through the vector epilogue. Only the
        # reduced [group, query] tensor is transposed for query-major stores.
        qk = tl.dot(key, tl.trans(q), out_dtype=tl.float32)
        weighted = tl.maximum(qk, 0.0) * weight[None, :]
        score = tl.trans(tl.sum(weighted.reshape((GROUP_TILE, QUERY_BLOCK, HEADS)), axis=2))
    else:
        qk = tl.dot(q, tl.trans(key), out_dtype=tl.float32)
        weighted = tl.maximum(qk, 0.0) * weight[:, None]
        score = tl.sum(weighted.reshape((QUERY_BLOCK, HEADS, GROUP_TILE)), axis=1)
    end_group = tl.load(visible + qid) // RATIO
    recall = (end_group[:, None] > BUDGET) & (group[None, :] < end_group[:, None])
    tl.store(
        scores + qid[:, None] * MAX_GROUPS + group[None, :],
        tl.where(recall, score, float("-inf")),
        group[None, :] < MAX_GROUPS,
    )


@triton.jit
def _score_paged_pool(
    query,
    head_weight,
    cache,
    block_table,
    visible,
    scores,
    MAX_GROUPS: tl.constexpr,
    WIDTH: tl.constexpr,
    HEADS: tl.constexpr,
    ROW_WIDTH: tl.constexpr,
    PAGE_SIZE: tl.constexpr,
    RATIO: tl.constexpr,
    BUDGET: tl.constexpr,
    GROUP_TILE: tl.constexpr,
    QUERIES: tl.constexpr,
    QUERY_TILE: tl.constexpr,
    GROUP_MAJOR: tl.constexpr,
    TABLE_STRIDE: tl.constexpr = 0,
):
    # Each request owns an independent logical table and six score rows.
    request = tl.program_id(1)
    query = query + request * QUERIES * HEADS * WIDTH
    head_weight = head_weight + request * QUERIES * HEADS
    visible = visible + request * QUERIES
    scores = scores + request * QUERIES * MAX_GROUPS
    block_table = block_table + request * TABLE_STRIDE
    first = tl.program_id(0) * GROUP_TILE
    qid = tl.arange(0, QUERY_TILE)
    end_group = tl.load(visible + qid, qid < QUERIES, -1) // RATIO
    recall = (end_group > BUDGET) & (qid < QUERIES)
    max_visible = tl.max(tl.where(recall, end_group, 0), axis=0)
    # Persistent workers stride over live tiles only. The single-request
    # caller still needs a full row because it uses a dense torch.topk.
    stop = tl.minimum(max_visible, MAX_GROUPS).to(tl.int32)
    if not TABLE_STRIDE:
        if first >= stop:
            unused = first + tl.arange(0, GROUP_TILE)
            tl.store(
                scores + qid[:, None] * MAX_GROUPS + unused[None, :],
                float("-inf"),
                (qid[:, None] < QUERIES) & (unused[None, :] < MAX_GROUPS),
            )
    for start in range(first, stop, tl.num_programs(0) * GROUP_TILE):
        group = start + tl.arange(0, GROUP_TILE)
        lane = tl.arange(0, WIDTH)
        live = (group < max_visible) & (group < MAX_GROUPS)
        address = pool_key_addresses(block_table, group, lane, live, ROW_WIDTH, PAGE_SIZE, RATIO, WIDTH // RATIO)
        key = tl.load(cache + address, live[:, None], 0)
        # Both layouts share one key tile across the same 4+2 query split.
        _score_query_block(
            query,
            head_weight,
            visible,
            scores,
            key,
            group,
            0,
            4,
            MAX_GROUPS,
            WIDTH,
            HEADS,
            RATIO,
            BUDGET,
            GROUP_TILE,
            GROUP_MAJOR,
        )
        _score_query_block(
            query,
            head_weight,
            visible,
            scores,
            key,
            group,
            4,
            2,
            MAX_GROUPS,
            WIDTH,
            HEADS,
            RATIO,
            BUDGET,
            GROUP_TILE,
            GROUP_MAJOR,
        )


def write_pool_scores(query, weights, cache, table, visible, page_size, max_groups, ratio, budget, scores):
    """Write one request's scores into a contiguous FP32 destination."""
    if (
        query.ndim != 3
        or query.shape[0] != _QUERIES
        or query.shape[2] != INDEX_DIM
        or query.shape[1] <= 0
        or query.shape[1] & (query.shape[1] - 1)
        or query.dtype not in (torch.bfloat16, torch.float32)
        or weights.dtype not in (torch.bfloat16, torch.float32)
        or weights.shape != query.shape[:2]
        or visible.shape != (_QUERIES,)
        or visible.dtype not in (torch.int32, torch.int64)
        or scores.shape != (_QUERIES, max_groups)
        or scores.dtype != torch.float32
        or cache.ndim != 2
        or cache.dtype not in (torch.uint8, torch.bfloat16)
        or table.ndim != 1
        or table.dtype not in (torch.int32, torch.int64)
        or max_groups <= 0
        or page_size <= 0
        or ratio <= 0
        or page_size % ratio
        or INDEX_DIM % ratio
        or any(not tensor.is_contiguous() for tensor in (query, weights, cache, table, visible, scores))
        or any(tensor.device != query.device for tensor in (weights, cache, table, visible, scores))
    ):
        raise ValueError("IndexPool scoring requires six dense queries and matching contiguous input/output layouts")
    cache = cache.view(torch.bfloat16)
    # Specialize the measured six-query/16-head path. Other shapes retain the
    # original query-major layout and 128-group tile. The smaller group-major
    # tile limits live key/accumulator storage without padding extra queries.
    group_major = (
        query.device.type == "npu"
        and query.shape == (_QUERIES, _GROUP_MAJOR_HEADS, INDEX_DIM)
        and weights.shape == (_QUERIES, _GROUP_MAJOR_HEADS)
        and visible.shape == (_QUERIES,)
        and INDEX_DIM == _GROUP_MAJOR_INDEX_DIM
        and ratio == _GROUP_MAJOR_RATIO
        and budget == _GROUP_MAJOR_BUDGET
    )
    group_tile = _GROUP_MAJOR_TILE if group_major else _GROUP_TILE
    _score_paged_pool[(triton.cdiv(max_groups, group_tile), 1)](
        query,
        weights,
        cache,
        table,
        visible,
        scores,
        max_groups,
        INDEX_DIM,
        query.shape[1],
        cache.shape[-1],
        page_size,
        ratio,
        budget,
        group_tile,
        _QUERIES,
        triton.next_power_of_2(_QUERIES),
        group_major,
        num_warps=1,
        enable_fp_fusion=False,
        multibuffer=False,
    )


def select_pool_candidates(scores, visible, max_groups, ratio, budget):
    cutoff = visible // ratio
    offsets = torch.arange(ratio, device=visible.device)
    values, selected = scores.topk(budget, dim=-1)
    selected = selected.masked_fill(values == -torch.inf, max_groups).sort(dim=-1).values.unsqueeze(-1)
    history = selected * ratio + offsets
    history = history.masked_fill(selected >= cutoff[:, None, None], -1).flatten(1)
    tail = cutoff[:, None] * ratio + offsets
    sparse = torch.cat((history, tail.masked_fill(tail > visible[:, None], -1)), dim=-1)
    # Short rows have no sparse scores, but still need their complete history.
    dense = torch.arange(sparse.shape[-1], device=visible.device).expand_as(sparse)
    dense = dense.masked_fill(dense > visible[:, None], -1)
    return torch.where((cutoff > budget)[:, None], sparse, dense)


@triton.jit
def _stable_pool_ids(scores, visible, ordered, GROUPS: tl.constexpr, TILE: tl.constexpr):
    # TopK supplies only the FP32 threshold. Its choice among ties is irrelevant.
    row = tl.program_id(0)
    stop = tl.minimum(tl.load(visible + row) // 4, GROUPS).to(tl.int32)
    if stop > 511:
        lane = tl.arange(0, 512)
        # Retain the best 512 values after each merge. Only the 511th
        # threshold is needed; a second pass resolves ties in logical order.
        best = tl.full((512,), float("-inf"), tl.float32)
        for offset in range(0, stop, 1536):
            col = offset + tl.arange(0, 2048)
            chunk = tl.load(scores + row * GROUPS + col, (col < stop) & (col < offset + 1536), float("-inf"))
            merged = tl.extra.cann.extension.insert_slice(chunk, best, [1536], [512], [1])
            ranked = tl.extra.cann.extension.sort(merged, dim=0, descending=True)
            best = tl.extra.cann.extension.extract_slice(ranked, [0], [512], [1])
        threshold = tl.min(tl.where(lane < 511, best, float("inf")), 0)
        remaining = 511 - tl.sum(((lane < 511) & (best > threshold)).to(tl.int32), 0)
        written = 0
        for start in range(0, stop, TILE):
            group = start + tl.arange(0, TILE)
            valid = group < stop
            score = tl.load(scores + row * GROUPS + group, valid, float("-inf"))
            tied = (valid & (score == threshold)).to(tl.int32)
            keep = valid & ((score > threshold) | ((tied != 0) & (tl.cumsum(tied, 0) <= remaining)))
            rank = written + tl.cumsum(keep.to(tl.int32), 0)
            tl.store(ordered + row * 511 + rank - 1, group, keep & (rank <= 511))
            remaining -= tl.sum(tied, 0)
            written += tl.sum(keep.to(tl.int32), 0)


def select_batched_pool(query, weights, cache, tables, visible, page_size, max_groups):
    "Score the authoritative BF16 sidecar without repacking or rounding scores."
    from vllm_ascend.ops.triton.hy_v4_flash.select_indexpool import expand_ordered_c8_candidates

    batch, queries = visible.shape
    assert queries == 6 and query.shape == (batch * 6, 16, 128) and weights.shape == query.shape[:2]
    assert tables.shape[0] == batch and tables.stride(1) == 1 and page_size % 4 == 0
    assert query.is_contiguous() and weights.is_contiguous() and cache.is_contiguous()
    visible = visible.contiguous()
    cache = cache.view(torch.bfloat16)
    scores = torch.empty((batch * queries, max_groups), device=query.device, dtype=torch.float32)
    _score_paged_pool[(4, batch)](
        query,
        weights,
        cache,
        tables,
        visible,
        scores,
        max_groups,
        128,
        16,
        cache.shape[-1],
        page_size,
        4,
        511,
        64,
        6,
        8,
        True,
        tables.stride(0),
        num_warps=1,
        enable_fp_fusion=False,
        multibuffer=False,
    )
    ordered = torch.full((batch * queries, 511), -1, dtype=torch.int32, device=query.device)
    _stable_pool_ids[(visible.numel(),)](scores, visible, ordered, max_groups, 2048, num_warps=1)
    return expand_ordered_c8_candidates(ordered, visible, 4, 511)
