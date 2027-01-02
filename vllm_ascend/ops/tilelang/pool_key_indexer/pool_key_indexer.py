# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from functools import cache, cached_property
from typing import Literal, NamedTuple

import torch
import torch_npu
from vllm.model_executor.warmup.jit_warmup_tilelang_helper import kernel_launcher

from vllm_ascend.ops.tilelang.ascend_jit_warmup import AscendTileLangJitKernel

from .pool_cache_layout import (
    HEAD_DIM,
    NUM_HEADS,
    OUTPUT_WIDTH,
    POOL_SIZE,
    SCORE_TILE_WIDTH,
    VECTOR_CORES,
    pool_selection_plan,
    score_group_rows,
    supports_pool_cache,
)
from .pool_score import make_pool_factors, make_pool_scores
from .pool_topk_select import make_pool_merge, make_pool_select, split_selection

_SCORE_WORKSPACE_BYTES = 256 * 1024 * 1024
_OUTPUT_PITCHES = tuple((OUTPUT_WIDTH + align - 1) // align * align for align in (8, 128))


class PoolKeyCompileKey(NamedTuple):
    stage: Literal["factors", "score", "select", "merge"]
    params: tuple[int | bool, ...] = ()

    @property
    def split(self):
        return self.stage == "select" and self.params[1] > 1


def _scale_matrix(key: torch.Tensor, scale: torch.Tensor) -> torch.Tensor | None:
    if key.ndim != 4:
        return None
    if scale.shape == (*key.shape[:2], 1, 1):
        scale = scale[:, :, 0, 0]
    return scale if supports_pool_cache(key, scale) else None


def _score_key(key, scales):
    return PoolKeyCompileKey("score", (key.shape[1], key.stride(0), scales.stride(0)))


def _selector_key(page, rows, capacity, pitch):
    splits, histogram = pool_selection_plan(rows, capacity)
    return PoolKeyCompileKey("select", (page, splits, histogram, pitch))


def _score_capacity(pools):
    return (pools + SCORE_TILE_WIDTH - 1) // SCORE_TILE_WIDTH * SCORE_TILE_WIDTH


class PoolKeyKernel(AscendTileLangJitKernel[PoolKeyCompileKey]):
    """Share the worker device across stages, with a distinct key space for each PrimFunc."""

    def __init__(self, device: torch.device):
        super().__init__()
        self._device_index = device.index

    def get_warmup_keys(self, cache, pitch, max_model_len):
        if pitch not in _OUTPUT_PITCHES:
            return []
        # Page strides are known only after KV binding. Batch sizes and live
        # request boundaries stay dynamic, including across MTP graph replays.
        views = cache.kv_cache
        if not isinstance(views, list):
            views = [views]
        capacity = _score_capacity((max_model_len + POOL_SIZE - 1) // POOL_SIZE)
        keys: list[PoolKeyCompileKey] = []
        for key, scale in views:
            scales = _scale_matrix(key, scale)
            if scales is None:
                continue
            keys.extend((PoolKeyCompileKey("factors"), _score_key(key, scales)))
            # Both core count and split counts are powers of two, so each plan covers a power-of-two row count.
            for shift in range(VECTOR_CORES.bit_length()):
                select = _selector_key(key.shape[1], 1 << shift, capacity, pitch)
                keys.append(select)
                if select.split:
                    keys.append(select._replace(stage="merge"))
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
            return split_selection(self(key), self(merge), *key.params[:2])
        return self(key)


@cache
def pool_key_kernel(device: torch.device) -> PoolKeyKernel:
    """Share one wrapper across layers. TileLang owns the compiled executors."""
    return PoolKeyKernel(device)


def select_pools(
    query: torch.Tensor,
    weights: torch.Tensor,
    key: torch.Tensor,
    scale: torch.Tensor,
    table: torch.Tensor,
    block_size: int,
    ends: torch.Tensor | None,
    positions: torch.Tensor,
    output: torch.Tensor,
) -> bool:
    """Write packed token IDs on a warm hit. Leave output untouched on a miss."""
    tokens = query.shape[0]
    scales = _scale_matrix(key, scale)
    if scales is None or not key.shape[0]:
        return False
    page = key.shape[1]
    if (
        not tokens
        or query.shape != (tokens, NUM_HEADS, HEAD_DIM)
        or query.dtype not in (torch.bfloat16, torch.float16)
        or weights.shape != (tokens, NUM_HEADS)
        or table.ndim != 2
        or not table.numel()
        or table.dtype != torch.int32
        or block_size <= 0
        or page % block_size
        or table.shape[1] % (page // block_size)
        or ends is None
        or ends.shape != (table.shape[0],)
        or ends.dtype != torch.int64
        or positions.shape != (tokens,)
        or positions.dtype != torch.int64
        or output.ndim != 2
        or output.shape[0] != tokens
        or output.shape[1] not in _OUTPUT_PITCHES
        or output.dtype != torch.int32
        or not output.is_contiguous()
        or any(t.device != query.device for t in (key, weights, table, ends, positions, output))
    ):
        return False

    capacity = _score_capacity(table.shape[1] * block_size)
    group = score_group_rows(tokens, table.shape[0])
    chunk = min(tokens, _SCORE_WORKSPACE_BYTES // (4 * capacity * group) * group)
    if not chunk:
        return False
    kernel = pool_key_kernel(key.device)
    factors_op = kernel.executor(PoolKeyCompileKey("factors"))
    score = kernel.executor(_score_key(key, scales))
    select = kernel.executor(_selector_key(page, tokens, capacity, output.shape[1]))
    if factors_op is None or score is None or select is None:
        return False

    if block_size != page:
        # A physical K/scale page spans consecutive kernel subpages.
        subpages = page // block_size
        table = torch.div(table[:, ::subpages], subpages, rounding_mode="floor")
    table = table.contiguous()
    ends = ends.contiguous()
    positions = positions.contiguous()
    q, qscale = torch_npu.npu_dynamic_quant(query.contiguous(), dst_type=torch.float8_e4m3fn)
    factors = torch.empty_like(qscale)
    factors_op(weights.to(torch.bfloat16).contiguous(), qscale, factors)
    scores = torch.empty((chunk, capacity), dtype=torch.float32, device=query.device)
    for start in range(0, tokens, chunk):
        stop = min(start + chunk, tokens)
        work = scores[: stop - start]
        score(q, key[:, :, 0], factors, scales, table, ends, positions, work, start, group)
        select(work, positions, ends, table, output[start:stop], start, key.shape[0])
    return True
