# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from functools import cache, cached_property
from math import lcm
from typing import Any, Literal, NamedTuple

import torch
import torch_npu
from torch.nn import functional as F
from vllm.model_executor.warmup.jit_warmup_tilelang_helper import kernel_launcher

from vllm_ascend.ops.tilelang.ascend_jit_warmup import AscendTileLangJitKernel

from .pool_cache_layout import (
    _RESIDENT_POOL_CAPACITY,
    HEAD_DIM,
    MAX_SCORE_ROWS,
    NUM_HEADS,
    SCORE_CORES,
    SCORE_TILE_WIDTH,
    SELECT_CORES,
    SHORT_POOL_CAPACITY,
    pool_selection_plan,
    score_group_rows,
    supports_pool_cache,
    supports_score_prefix,
)
from .pool_cache_update import make_pool_factors, make_pool_store, make_tail_and_factors
from .pool_score import _fits_score_pipeline, make_pool_scores
from .pool_topk_select import make_pool_merge, make_pool_select, split_selection

_SCORE_WORKSPACE_BYTES = 256 * 1024 * 1024
_SPARSE_MLA_BLOCK_N = 128
_MAX_POOL_SIZE = 128
_MAX_TOKEN_TOPK = 8192
_MAX_SELECTED_POOLS = 2048


class PoolKeyCompileKey(NamedTuple):
    stage: Literal["store", "tail", "factors", "score", "select", "merge"]
    params: tuple[int | bool, ...] = ()

    @property
    def split(self):
        return self.stage == "select" and self.params[3] > 1


class PoolWarmupLayout(NamedTuple):
    key: torch.Tensor
    scales: torch.Tensor
    tail: torch.Tensor | None
    pool: int
    topk: int
    output: torch.Tensor | None
    columns: int
    batches: set[tuple[int, int, bool]]
    projected_widths: set[int]
    pcp_producer: bool


class PoolKeyKernel(AscendTileLangJitKernel[PoolKeyCompileKey]):
    """Share the worker device across stages, with a distinct key space for each PrimFunc."""

    def __init__(self, device: torch.device):
        super().__init__()
        self._device_index = device.index

    def get_warmup_keys(self, get_layout, config):
        layout: PoolWarmupLayout | None = get_layout(config)
        if layout is None:
            return []
        key, scales, tail, pool = layout.key, layout.scales, layout.tail, layout.pool
        keys = []
        if tail is not None:
            speculative = tail.shape[1] > pool
            keys.extend(_update_keys(key, scales, tail, speculative))
            for width in sorted(layout.projected_widths):
                keys.extend(_update_keys(key, scales, tail, speculative, width, pairwise_prob_sum=True))
        for rows, requests, full in sorted(layout.batches):
            # Eager calls may trim a wide table down to a single resident tile.
            bound = None
            if not supports_pool_score_workspace(rows, layout.columns, key.shape[1], bound, full_graph=full):
                if full:
                    continue
                bound = _RESIDENT_POOL_CAPACITY
            plan = _selection_plan(
                key,
                scales,
                pool,
                layout.topk,
                layout.output,
                rows,
                (requests, layout.columns),
                bound,
                requests + 2,
                joint=bool(layout.projected_widths),
                pcp_producer=layout.pcp_producer,
            )
            keys.extend(plan.keys())
        return [k for k in dict.fromkeys(keys) if not self.is_jit_cached(self.kernel(k), (k.params,))]

    def warmup_inputs(self, compile_key):
        return {"key": compile_key}

    @cached_property
    def _factories(self):
        import tilelang

        def factory(builder):
            @tilelang.jit(target="ascend", execution_backend="tvm_ffi")
            def build(params):
                return builder(*params)

            return build

        return {
            "store": factory(make_pool_store),
            "tail": factory(make_tail_and_factors),
            "factors": factory(make_pool_factors),
            "score": factory(make_pool_scores),
            "select": factory(make_pool_select),
            "merge": factory(make_pool_merge),
        }

    def kernel(self, key: PoolKeyCompileKey):
        return self._factories[key.stage]

    @kernel_launcher
    def __call__(self, key: PoolKeyCompileKey):
        return (key,), (key.params,)

    def executor(self, key: PoolKeyCompileKey):
        self._check_device()
        if not self.is_jit_cached(self.kernel(key), (key.params,)):
            return None
        if key.split:
            merge = key._replace(stage="merge")
            if not self.is_jit_cached(self.kernel(merge), (merge.params,)):
                return None
            return split_selection(self(key), self(merge), *key.params[:4])
        return self(key)


@cache
def pool_key_kernel(device: torch.device) -> PoolKeyKernel:
    """Share one wrapper across layers. TileLang owns the compiled executors."""
    return PoolKeyKernel(device)


class _SelectionPlan(NamedTuple):
    columns: int
    capacity: int
    pitch: int
    chunk: int
    group: int
    use_prefix: bool
    factors: Any
    score: Any
    select: Any
    last_select: Any

    def keys(self):
        keys = []
        for key in (self.factors, self.score, self.select, self.last_select):
            if key is not None:
                keys.append(key)
                if key.split:
                    keys.append(key._replace(stage="merge"))
        return tuple(keys)


def supports_pool_layout(key, scales, heads, dim, pool, topk):
    return (
        (heads, dim) == (NUM_HEADS, HEAD_DIM)
        and supports_pool_cache(key, scales)
        and 0 < pool <= _MAX_POOL_SIZE
        and 0 < topk <= _MAX_TOKEN_TOPK
        and topk % pool == 0
        and topk // pool <= _MAX_SELECTED_POOLS
    )


def supports_pool_key_indexer(query, key, scales, pool, topk):
    return (
        query.ndim == 3
        and query.dtype in (torch.bfloat16, torch.float16)
        and query.device == key.device
        and supports_pool_layout(key, scales, query.shape[1], query.shape[2], pool, topk)
    )


def _score_table_columns(columns: int, page: int, max_visible_pools: int | None) -> int:
    if max_visible_pools is None:
        return columns
    if max_visible_pools < 0:
        raise ValueError("max_visible_pools must be a nonnegative upper bound")
    return min(columns, (max_visible_pools + page - 1) // page)


def _score_capacity(columns: int, page: int) -> int:
    tiles = (columns * page + SCORE_TILE_WIDTH - 1) // SCORE_TILE_WIDTH
    return max(1, tiles) * SCORE_TILE_WIDTH


def supports_pool_score_workspace(
    tokens: int, columns: int, page: int, max_visible_pools: int | None, *, full_graph: bool = False
) -> bool:
    capacity = _score_capacity(_score_table_columns(columns, page, max_visible_pools), page)
    # Replays can reuse one score buffer for consecutive groups, even with a wide reserved table.
    rows = min(tokens, MAX_SCORE_ROWS) if full_graph or capacity <= _RESIDENT_POOL_CAPACITY else tokens
    return rows * capacity * 4 <= _SCORE_WORKSPACE_BYTES


def pool_key_indexer(
    query,
    key,
    weights,
    scales,
    table,
    ends,
    positions,
    pool,
    topk,
    output=None,
    *,
    prepared=None,
    max_visible_pools=None,
    uniform_score_tiles=None,
):
    """Score causal histories using an optional host upper bound on eager visible pools."""
    if not supports_pool_key_indexer(query, key, scales, pool, topk):
        raise ValueError("Unsupported TileLang PoolKeyIndexer cache layout or query geometry")
    return pool_key_indexer_from_supported_layout(
        query,
        key,
        weights,
        scales,
        table,
        ends,
        positions,
        pool,
        topk,
        output,
        prepared=prepared,
        max_visible_pools=max_visible_pools,
        uniform_score_tiles=uniform_score_tiles,
    )


def pool_key_indexer_from_supported_layout(
    query,
    key,
    weights,
    scales,
    table,
    ends,
    positions,
    pool,
    topk,
    output,
    *,
    prepared,
    max_visible_pools,
    uniform_score_tiles,
    plan=None,
):
    tokens, heads, _ = query.shape
    width = topk + pool - 1
    pitch = (width + 7) // 8 * 8
    if (
        weights.shape != (tokens, heads)
        or table.ndim != 2
        or table.dtype != torch.int32
        or ends.shape != (table.shape[0],)
        or ends.dtype != torch.int64
        or positions.shape != (tokens,)
        or positions.dtype != torch.int64
        or any(t.device != query.device for t in (weights, table, ends, positions))
    ):
        raise ValueError("Incompatible TileLang PoolKeyIndexer request metadata")
    if output is None:
        output = torch.empty((tokens, pitch), dtype=torch.int32, device=query.device)
    elif (
        output.ndim != 2
        or output.shape[0] < tokens
        or output.shape[1] < width
        or output.dtype != torch.int32
        or output.device != query.device
        or output.stride(1) != 1
        or output.stride(0) < output.shape[1]
    ):
        raise ValueError("PoolKeyIndexer output must have non-overlapping int32 rows covering all token IDs")
    output = output[:tokens]
    if not tokens or not ends.numel():
        return output.fill_(-1)[:, :width].unsqueeze(1)
    if plan is None:
        plan = prepare_pool_selection(
            key,
            scales,
            pool,
            topk,
            output,
            tokens,
            table.shape,
            max_visible_pools,
            uniform_score_tiles,
            joint=prepared is not None,
        )
    if plan is None:
        raise RuntimeError("PoolKeyIndexer selection was not warmed for this layout.")
    columns = plan.columns
    # Keep the pitch stable under graph replay. Physical K/scale page strides
    # can differ because their views share the model's padded cache allocation.
    if columns < table.shape[1]:
        table = table[:, :columns]
    table = table.contiguous()
    ends = ends.contiguous()
    positions = positions.contiguous()
    if prepared is None:
        q, qscale = torch_npu.npu_dynamic_quant(query.contiguous(), dst_type=torch.float8_e4m3fn)
        factors = torch.empty_like(qscale)
        plan.factors(weights.to(torch.bfloat16).contiguous(), qscale, factors)
    else:
        q, factors = prepared
        if (
            q.shape != query.shape
            or q.dtype != torch.float8_e4m3fn
            or factors.shape != weights.shape
            or factors.dtype != torch.float32
            or q.device != query.device
            or factors.device != query.device
        ):
            raise ValueError("Prepared PoolKeyIndexer inputs require one FP8 query and FP32 factor per token and head")
        q = q.contiguous()
    if uniform_score_tiles is None:
        uniform_score_tiles = ends[:1]
    elif not plan.use_prefix:
        uniform_score_tiles = uniform_score_tiles[:1]
    scores = torch.empty((plan.chunk, plan.capacity), device=q.device, dtype=torch.float32)
    direct = output.shape[1] == plan.pitch and output.is_contiguous()
    scratch = None if direct else output.new_empty((plan.chunk, plan.pitch))
    if not direct and output.shape[1] > width:
        output[:, width:].fill_(-1)
    factors = factors.contiguous()
    for start in range(0, tokens, plan.chunk):
        stop = min(start + plan.chunk, tokens)
        work = scores[: stop - start]
        dst = output[start:stop] if scratch is None else scratch[: stop - start]
        if key.shape[0] and table.shape[1]:
            plan.score(
                q, key[:, :, 0], factors, scales, table, ends, positions, uniform_score_tiles, work, start, plan.group
            )
        select = plan.select if stop - start == plan.chunk else plan.last_select
        select(work, positions, ends, table, dst, start, key.shape[0])
        if not direct:
            output[start:stop, :width].copy_(dst[:, :width])
    return output[:, :width].unsqueeze(1)


def _score_plan(
    tokens, requests, capacity, key, scales, pool, topk, hint_size, *, table_capacity=None, pcp_producer=False
):
    group = score_group_rows(tokens, requests)
    # PCP prefill uses CANN. Size the producer's schedule for cached prompt tails,
    # but keep every padded row and the live request boundaries in the launch.
    split_history = pcp_producer or tokens <= MAX_SCORE_ROWS * requests
    if min(tokens, group) * capacity * 4 > _SCORE_WORKSPACE_BYTES:
        raise ValueError("A single PoolKeyIndexer query group exceeds the score workspace budget")
    chunk = max(group, _SCORE_WORKSPACE_BYTES // (4 * capacity * group) * group)
    wave = SCORE_CORES * group
    if wave > chunk:
        # When a full score wave does not fit, align selection without splitting a query group.
        wave = lcm(SELECT_CORES, group)
    if split_history and wave <= chunk < tokens:
        chunk = chunk // wave * wave
    elif chunk < tokens:
        # Balance sub-wave chunks in whole query groups to avoid a separate short tail.
        launches = (tokens + chunk - 1) // chunk
        row_multiple = launches * group
        chunk = (tokens + row_multiple - 1) // row_multiple * group
    chunk = min(tokens, chunk)
    bundles = (chunk + group - 1) // group
    splits = 1 if split_history else max(1, SCORE_CORES // (1 << (bundles - 1).bit_length()))
    tile_partitions = SCORE_CORES if bundles == 1 else splits
    # Fixed splits need no separate schedule when the whole table fits in the selection.
    selected = topk // pool
    pipeline_capacity = table_capacity if split_history and table_capacity is not None else capacity
    prefetch = pipeline_capacity > tile_partitions * SCORE_TILE_WIDTH or (not split_history and capacity <= selected)
    has_hint = split_history and prefetch and hint_size > 0
    work_groups = min(bundles, (requests + group - 1) // group) if pcp_producer else bundles
    use_prefix = (
        has_hint
        and capacity > selected
        and work_groups * 2 >= SCORE_CORES
        and supports_score_prefix(tokens, requests, hint_size)
    )
    short_history = split_history and prefetch and not has_hint and _fits_score_pipeline(bundles, capacity)
    buffer_rows = MAX_SCORE_ROWS if split_history and not use_prefix else group
    score = PoolKeyCompileKey(
        "score",
        (
            key.shape[1],
            pool,
            selected,
            buffer_rows,
            key.stride(0),
            scales.stride(0),
            splits,
            split_history,
            prefetch,
            has_hint,
            short_history,
            use_prefix,
        ),
    )
    return chunk, group, score, use_prefix


def _direct_output(output, width, pitch):
    model_pitch = (width + _SPARSE_MLA_BLOCK_N - 1) // _SPARSE_MLA_BLOCK_N * _SPARSE_MLA_BLOCK_N
    return output is not None and output.shape[1] in (pitch, model_pitch) and output.is_contiguous()


def _selector_key(pool, topk, page, rows, capacity, pitch):
    splits, histogram = pool_selection_plan(pool, topk, rows, capacity)
    return PoolKeyCompileKey("select", (pool, topk, page, splits, histogram, pitch))


def _selection_plan(
    key, scales, pool, topk, output, tokens, table_shape, max_visible_pools, hint_size, joint, *, pcp_producer=False
):
    """Map one descriptor to its workspace and compile keys without launching or allocating."""
    requests, reserved = table_shape
    page = key.shape[1]
    columns = _score_table_columns(reserved, page, max_visible_pools)
    capacity = _score_capacity(columns, page)
    # Eager bounds shrink the workspace. Reuse the graph's pipeline and whole-row
    # selector without assigning extra workers to a short history.
    table_capacity = select_capacity = capacity
    if hint_size and columns < reserved:
        table_capacity = _score_capacity(reserved, page)
        select_capacity = max(capacity, min(table_capacity, SHORT_POOL_CAPACITY))
    if capacity > 2**31 - 1 or tokens > 2**31 - 1:
        raise ValueError("PoolKeyIndexer workspace dimensions exceed the kernel index range")
    width = topk + pool - 1
    pitch = (width + 7) // 8 * 8
    if _direct_output(output, width, pitch):
        pitch = output.shape[1]
    chunk, group, score, use_prefix = _score_plan(
        tokens,
        requests,
        capacity,
        key,
        scales,
        pool,
        topk,
        hint_size,
        table_capacity=table_capacity,
        pcp_producer=pcp_producer,
    )
    factors = None if joint else PoolKeyCompileKey("factors")
    select = _selector_key(pool, topk, page, chunk, select_capacity, pitch)
    last = tokens % chunk
    last_select = _selector_key(pool, topk, page, last, select_capacity, pitch) if last else select
    return _SelectionPlan(columns, capacity, pitch, chunk, group, use_prefix, factors, score, select, last_select)


def prepare_pool_selection(
    key, scales, pool, topk, output, tokens, table_shape, max_visible_pools, hint, joint, *, pcp_producer=False
):
    """Resolve every chunk before the backend publishes any cache updates."""
    kernel = pool_key_kernel(key.device)
    plan = _selection_plan(
        key,
        scales,
        pool,
        topk,
        output,
        tokens,
        table_shape,
        max_visible_pools,
        hint.numel() if hint is not None else 0,
        joint,
        pcp_producer=pcp_producer,
    )
    factors = None if joint else kernel.executor(plan.factors)
    score = kernel.executor(plan.score)
    select = kernel.executor(plan.select)
    last = select if plan.last_select == plan.select else kernel.executor(plan.last_select)
    if (not joint and factors is None) or score is None or select is None or last is None:
        return None
    return plan._replace(factors=factors, score=score, select=select, last_select=last)


def _update_keys(key, scales, tail, speculative, tail_width=0, pairwise_prob_sum=False):
    store = PoolKeyCompileKey(
        "store",
        (
            key.shape[1],
            key.stride(0),
            scales.stride(0),
            tail.stride(0),
            tail.shape[1],
            tail_width,
            tail_width > 0 and speculative,
            pairwise_prob_sum,
        ),
    )
    if tail_width:
        return (store,)
    return store, PoolKeyCompileKey("tail", (tail.stride(0), tail.shape[1], speculative))


def projected_update_ready(key, scales, tail, speculative, writes):
    # The gather precedes the decision to score or reuse top-k. Either
    # reduction must be available before sending projected rows to peers.
    kernel = pool_key_kernel(key.device)
    width = writes.shape[1] if writes.shape[0] == 1 else 0
    keys = _update_keys(key, scales, tail, speculative)
    pairwise = _update_keys(key, scales, tail, speculative, width, pairwise_prob_sum=True)
    return all(kernel.executor(k) is not None for k in (*keys, pairwise[0]))


def prepare_pool_update(
    hidden,
    packed_weight,
    norm_weight,
    norm_bias,
    eps,
    ape,
    key,
    scales,
    tail,
    query_start_loc,
    start_pos,
    slot_mapping,
    history_indices,
    write_indices,
    retained_indices,
    query,
    weights,
    *,
    pairwise_prob_sum,
    keys_projected=False,
):
    """Publish FP8 pools and update rollback rows using global write metadata.

    The split path keeps every history read before the tail writes, including
    a PCP chunk wrapping the tail ring.
    """
    tokens = hidden.shape[0]
    reqs = start_pos.numel()
    if not tokens or not reqs:
        return None
    tail_width = write_indices.shape[1] if keys_projected and reqs == 1 and query is None else 0
    keys = _update_keys(key, scales, tail, retained_indices is not None, tail_width, pairwise_prob_sum)
    kernel = pool_key_kernel(key.device)
    store = kernel.executor(keys[0])
    tail_factors = kernel.executor(keys[1]) if not tail_width else None
    if store is None or (not tail_width and tail_factors is None):
        return NotImplemented
    projected = hidden if keys_projected else F.linear(hidden, packed_weight)
    normalized = F.layer_norm(projected[:, :HEAD_DIM].float(), (HEAD_DIM,), norm_weight.float(), norm_bias.float(), eps)
    starts = query_start_loc.contiguous()
    offsets = start_pos.contiguous()
    writes = write_indices.contiguous()
    retained_rows = writes if retained_indices is None else retained_indices.contiguous()
    history = history_indices.contiguous()
    store(
        normalized,
        projected,
        ape,
        starts,
        offsets,
        slot_mapping[:tokens].contiguous(),
        history,
        tail,
        key[:, :, 0].view(torch.uint8),
        scales,
        writes if tail_width else history,
        retained_rows if tail_width else history,
    )
    if tail_factors is None:
        return None
    if query is not None and query.shape[0]:
        q, qs = torch_npu.npu_dynamic_quant(query.contiguous(), dst_type=torch.float8_e4m3fn)
        w = weights.to(torch.bfloat16).contiguous()
    else:
        q = None
        qs = hidden.new_empty((0, NUM_HEADS), dtype=torch.float32)
        w = hidden.new_empty((0, NUM_HEADS))
    factors = torch.empty_like(qs)
    tail_factors(
        normalized,
        projected,
        starts,
        offsets,
        writes,
        retained_rows,
        tail,
        w,
        qs,
        factors,
    )
    return (q, factors) if q is not None else None
