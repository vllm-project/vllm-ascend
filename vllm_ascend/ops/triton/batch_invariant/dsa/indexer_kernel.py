# SPDX-License-Identifier: Apache-2.0
"""Paged DSA index selection: one score path for all supported head counts."""

import torch
from vllm.triton_utils import tl, triton

from vllm_ascend.ops.triton.triton_utils import get_aicore_num, init_device_properties_triton

from . import _TOPK, _packed_metadata_ok
from .metadata import prepare_query_metadata

# Limit FP32 scores to 128 MiB per chunk at 128K capacity. KV tiling is independent.
_QUERY_CHUNK = 256
_SCORE_TILE = 256
_STORE_TILE = 1024  # Two stores per full top-k row, no tail.
_PLAN_ROWS = 64  # _plan_intervals scans one vector of row costs.
_MIN_PLAN_TILES = 32  # Below 8K keys, avoid the extra launch.
_PLAN_PAGE = 128  # _balanced_scores reads a single contiguous page per tile.
_MAX_PLAN_CAPACITY = 1 << 20  # Bound the weighted scan and grid products in int32.


@triton.jit
def _sharded_scores(
    Q,
    K,
    W,
    TABLE,
    OWNERS,
    LENGTHS,
    out_ptr,
    N,
    PAGES,
    PAGE_SIZE: tl.constexpr,
    TABLE_ROW: tl.constexpr,
    TABLE_COL: tl.constexpr,
    K_PAGE: tl.constexpr,
    K_TOKEN: tl.constexpr,
    K_DIM: tl.constexpr,
    H: tl.constexpr,
    D: tl.constexpr,
    BN: tl.constexpr,
    SINGLE_QUERY: tl.constexpr,
    SHARDS: tl.constexpr,
):
    token = tl.program_id(0)
    owner = token
    if not SINGLE_QUERY:
        owner = tl.load(OWNERS + token)
    live = tl.minimum(tl.maximum(tl.load(LENGTHS + token), 0), N)
    hs = tl.arange(0, H)
    ds = tl.arange(0, D)
    offsets = tl.arange(0, BN)
    q = tl.load(Q + token * H * D + hs[:, None] * D + ds[None, :])
    w = tl.load(W + token * H + hs)
    for block in range(tl.program_id(1), tl.cdiv(live, BN), SHARDS):
        ns = block * BN + offsets
        valid = ns < live
        if PAGE_SIZE == 128 and BN == 256:
            # Two logical pages per score tile. A final half tile can have
            # a single column: redirect the second lookup to the known live page.
            col = 2 * block
            col1 = col + (block * BN + PAGE_SIZE < live).to(tl.int32)
            start = TABLE + owner * TABLE_ROW
            first = tl.load(start + col * TABLE_COL).to(tl.int64)
            second = tl.load(start + col1 * TABLE_COL).to(tl.int64)
            first = tl.minimum(tl.maximum(first, 0), PAGES - 1)
            second = tl.minimum(tl.maximum(second, 0), PAGES - 1)
            page = tl.where(offsets < PAGE_SIZE, first, second)
        else:
            page = tl.load(TABLE + owner * TABLE_ROW + (ns // PAGE_SIZE) * TABLE_COL, mask=valid, other=0).to(tl.int64)
            page = tl.minimum(tl.maximum(page, 0), PAGES - 1)
        base = page * K_PAGE + (ns % PAGE_SIZE) * K_TOKEN
        keys = tl.load(K + base[:, None] + ds[None, :] * K_DIM, mask=valid[:, None], other=0.0)
        scores = tl.sum(tl.maximum(tl.dot(q, tl.trans(keys)), 0.0) * w[:, None], axis=0)
        tl.store(out_ptr + token.to(tl.int64) * N + ns, scores, mask=valid)


@triton.jit
def _plan_intervals(LENGTHS, PLAN, N, BN: tl.constexpr, ROWS: tl.constexpr, GRID: tl.constexpr):
    # Device-only partition. Give each program a contiguous interval of live
    # score tiles, not a fixed number of requests. Empty rows consume no tiles.
    pid = tl.program_id(0)
    rows = tl.arange(0, 64)
    sizes = tl.load(LENGTHS + rows, mask=rows < ROWS, other=0)
    sizes = tl.minimum(tl.maximum(sizes, 0), N).to(tl.int32)
    tiles = tl.cdiv(sizes, BN)
    # Charge two virtual tiles per nonempty query to spread Q reloads
    # and row changes. Translate back before handing work to the score kernel.
    cost = tiles + tl.where(tiles > 0, 2, 0)
    # A single exclusive scan of the weighted row costs. No triangular
    # materialization or separate scan for real tile counts.
    starts = tl.cumsum(cost, axis=0) - cost
    total = tl.sum(cost, axis=0)
    weighted_lo = pid * total // GRID
    weighted_hi = (pid + 1) * total // GRID
    # Use weighted coordinates throughout. A row owns the first tile iff
    # its real (not charged) end exceeds the low cut, skipping empty rows.
    # The high cut is exclusive, so use the last non-empty start below it.
    future = (tiles > 0) & (starts + tiles > weighted_lo)
    started = (tiles > 0) & (starts < weighted_hi)
    first_row = tl.min(tl.where(future, rows, 64), axis=0)
    stop_row = tl.max(tl.where(started, rows, 0), axis=0) + 1
    # Store offsets relative to the first row; virtual work contributes no tile.
    remaining = tl.where(future, tiles, 0)
    lo = tl.sum(tl.minimum(tl.maximum(weighted_lo - starts, 0), remaining), axis=0)
    hi = tl.sum(tl.minimum(tl.maximum(weighted_hi - starts, 0), remaining), axis=0)
    # An aligned 32-byte row per program. All writes are private to this call.
    base = PLAN + pid * 8
    tl.store(base, first_row)
    tl.store(base + 1, stop_row)
    tl.store(base + 2, lo)
    tl.store(base + 3, hi)


@triton.jit
def _balanced_scores(
    Q,
    K,
    W,
    TABLE,
    PLAN,
    LENGTHS,
    out_ptr,
    N,
    PAGES,
    PAGE_SIZE: tl.constexpr,
    TABLE_ROW: tl.constexpr,
    TABLE_COL: tl.constexpr,
    K_PAGE: tl.constexpr,
    K_TOKEN: tl.constexpr,
    K_DIM: tl.constexpr,
    H: tl.constexpr,
    D: tl.constexpr,
    BN: tl.constexpr,
    SINGLE_QUERY: tl.constexpr,
    ROWS: tl.constexpr,
    GRID: tl.constexpr,
):
    plan_row = PLAN + tl.program_id(0) * 8
    first_row = tl.load(plan_row)
    stop_row = tl.load(plan_row + 1)
    lo = tl.load(plan_row + 2)
    hi = tl.load(plan_row + 3)
    prefix = 0
    for token in range(first_row, stop_row):
        owner = token
        live = tl.minimum(tl.maximum(tl.load(LENGTHS + token), 0), N).to(tl.int32)
        count = tl.cdiv(live, BN)
        start_block = tl.maximum(lo - prefix, 0)
        end_block = tl.minimum(hi - prefix, count)
        prefix += count
        hs = tl.arange(0, H)
        ds = tl.arange(0, D)
        offsets = tl.arange(0, BN)
        q = tl.load(Q + token * H * D + hs[:, None] * D + ds[None, :])
        w = tl.load(W + token * H + hs)
        for block in range(start_block, end_block):
            ns = block * BN + offsets
            valid = ns < live
            # One contiguous D128 page per matrix; keep D and head reductions unchanged.
            page = tl.load(TABLE + owner * TABLE_ROW + block * TABLE_COL).to(tl.int64)
            page = tl.minimum(tl.maximum(page, 0), PAGES - 1)
            keys = tl.load(
                K + page * K_PAGE + offsets[:, None] * K_TOKEN + ds[None, :] * K_DIM, mask=valid[:, None], other=0.0
            )
            scores = tl.sum(tl.maximum(tl.dot(q, tl.trans(keys)), 0.0) * w[:, None], axis=0)
            tl.store(out_ptr + tl.cast(token, tl.int64) * N + ns, scores, mask=valid)


def _use_balanced_scores(tokens, capacity, page_size, cores):
    if not (cores < tokens <= _PLAN_ROWS and page_size == _PLAN_PAGE and capacity <= _MAX_PLAN_CAPACITY):
        return False
    tiles = triton.cdiv(capacity, _SCORE_TILE)
    # Planning only pays off on long keys and partially occupied final waves.
    if tiles < _MIN_PLAN_TILES or tokens % cores == 0:
        return False
    # Charge two tiles per Q/weight reload, as in _plan_intervals. Require
    # at least 7% lower estimated cost before launching a separate planner.
    baseline = triton.cdiv(tokens, cores) * (tiles + 2)
    for stride in (2, 3, 4, 5):
        cost = triton.cdiv(tokens * stride, cores) * (triton.cdiv(tiles, stride) + 2)
        if cost * 100 <= baseline * 93:
            return True
    return False


def _score_chunk(query, cache, weights, table, owners, lengths, single_query):
    tokens, heads, dim = query.shape
    capacity = table.shape[1] * cache.shape[1]
    scores = torch.full((tokens, capacity), -float("inf"), device=query.device, dtype=torch.float32)
    lengths = lengths.contiguous()
    # Use the local Cube count, not the TP size. Packed queries always use one shard.
    init_device_properties_triton()
    cores = get_aicore_num()
    grid: tuple[int, ...]
    extra: tuple[int, ...]
    if single_query and _use_balanced_scores(tokens, capacity, cache.shape[1], cores):
        # One aligned 32-byte plan row per core instead of per-token owners.
        routing = torch.empty((cores, 8), dtype=torch.int32, device=query.device)
        _plan_intervals[(cores,)](lengths, routing, capacity, _PLAN_PAGE, tokens, cores)
        kernel, grid, tile, extra = _balanced_scores, (cores,), _PLAN_PAGE, (tokens, cores)
    else:
        # Shard disjoint KV tiles, never split a head reduction.
        routing = owners.contiguous()
        shards = max(1, min(triton.cdiv(capacity, _SCORE_TILE), cores // tokens)) if single_query else 1
        kernel, grid, tile, extra = _sharded_scores, (tokens, shards), _SCORE_TILE, (shards,)
    kernel[grid](
        query.contiguous(),
        cache,
        weights.contiguous(),
        table,
        routing,
        lengths,
        scores,
        capacity,
        cache.shape[0],
        cache.shape[1],
        table.stride(0),
        table.stride(1),
        cache.stride(0),
        cache.stride(1),
        cache.stride(3),
        heads,
        dim,
        tile,
        single_query,
        *extra,
        enable_mixed_cv=True,
        enable_auto_bind_sub_block=True,
        disable_tightly_coupled_buffer_reuse=True,
    )
    return scores


@triton.jit
def _store_topk(VAL, IDS, OUT, TILE: tl.constexpr):
    # Input is a contiguous [rows, 2048] top-k result. Preserve sort/tie order.
    lane = tl.program_id(0) * TILE + tl.arange(0, TILE)
    score = tl.load(VAL + lane)
    index = tl.load(IDS + lane).to(tl.int32)
    # isfinite for FP32, including +/-inf and all NaNs without float comparisons.
    finite = (score.to(tl.int32, bitcast=True) & 0x7F800000) != 0x7F800000
    tl.store(OUT + lane, tl.where(finite, index, -1))


def paged_indexer(query, cache, weights, table, cumulative, seq_lens, sparse_count):
    if query.ndim != 3 or not _packed_metadata_ok(query, table, cumulative, seq_lens):
        raise ValueError("Expected a packed TND query and compatible request metadata")
    if query.device.type != "npu" or cache.device != query.device or weights.device != query.device:
        raise ValueError("Indexer inputs must reside on the same NPU")
    if sparse_count <= 0:
        raise ValueError("sparse_count must be positive")
    tokens, _, dim = query.shape
    if weights.shape != query.shape[:2]:
        raise ValueError("weights must have shape [T,H]")
    if cache.ndim != 4 or cache.shape[2:] != (1, dim) or not cache.shape[0] or not cache.shape[1]:
        raise ValueError("expected nonempty PA_BSND cache [blocks,page,1,D]")

    single_query = tokens == seq_lens.numel()
    if single_query:
        owners, lengths = cumulative, seq_lens
    else:
        # Expand once: a packed request can straddle two chunks.
        owners, lengths, _ = prepare_query_metadata(cumulative, seq_lens, tokens)

    capacity = table.shape[1] * cache.shape[1]
    selected = min(sparse_count, capacity)
    full_topk = selected == sparse_count == _TOPK and capacity <= 2**31
    if full_topk:
        result = torch.empty((tokens, 1, sparse_count), device=query.device, dtype=torch.int32)
    else:
        result = torch.full((tokens, 1, sparse_count), -1, device=query.device, dtype=torch.int32)
    for start in range(0, tokens, _QUERY_CHUNK):
        rows = slice(start, min(start + _QUERY_CHUNK, tokens))
        # Decode uses the local program ID; packed owners index the original table.
        scores = _score_chunk(
            query[rows],
            cache,
            weights[rows],
            table[rows] if single_query else table,
            owners[rows],
            lengths[rows],
            single_query,
        )
        # Keep the full candidate domain, including ties, for every row.
        values, indices = torch.topk(scores, selected, dim=-1, sorted=True)
        if (
            full_topk
            and values.dtype == torch.float32
            and indices.dtype in (torch.int64, torch.int32)
            and values.is_contiguous()
            and indices.is_contiguous()
        ):
            _store_topk[(values.numel() // _STORE_TILE,)](values, indices, result[rows], _STORE_TILE)
        else:
            result[rows, 0, :selected] = torch.where(torch.isfinite(values), indices, -1).to(torch.int32)
        del scores, values, indices
    return result
