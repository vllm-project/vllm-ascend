# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Worker-owned TileLang attention over the two index planes of NOVA-KV."""

import math
from collections.abc import Iterable
from dataclasses import dataclass
from typing import Any

import torch
from vllm.model_executor.warmup.jit_warmup_tilelang_helper import kernel_launcher, make_tilelang_warmup_tensor
from vllm.v1.worker.workspace import current_workspace_manager

from vllm_ascend.ops.tilelang import HAS_TILELANG
from vllm_ascend.ops.tilelang.ascend_jit_warmup import AscendTileLangJitKernel
from vllm_ascend.quantization.methods.kv_cache.nova_kv import DECODE_QUERY_TILE

_TILE = DECODE_QUERY_TILE
_DIM = 256
_MIN_PAGE = 128
# Bound JIT variants and partial storage independently of scheduler limits.
_REQUESTS_PER_LAUNCH = 32
_MAX_SPLITS = 256


@dataclass(frozen=True)
class _Layout:
    pages: int
    page_tokens: int
    page_stride: int
    scale_stride: int
    table_width: int


@dataclass(frozen=True)
class _AttentionKey:
    batch: int
    heads: int
    layout: _Layout
    splits: int
    split_tokens: int
    scale: float


@dataclass(frozen=True)
class _PrepareKey:
    rows: int
    groups: int


@dataclass(frozen=True)
class _MergeKey:
    rows: int
    groups: int
    splits: int


_Key = _PrepareKey | _AttentionKey | _MergeKey


class _DecodeJit(AscendTileLangJitKernel[_Key]):
    """Share prepare and merge kernels across layers with different page layouts."""

    def __init__(self):
        super().__init__()
        self._implementations: dict[_Key, Any] = {}

    def get_warmup_keys(self, keys):
        return keys

    def kernel(self, key: _Key):
        if key not in self._implementations:
            # The factories use TileLang tensor annotations. Only import them
            # after the worker has selected its device.
            from .kernels import build_attention, build_merge, build_prepare

            if isinstance(key, _PrepareKey):
                kernel = build_prepare(key.rows, key.groups, _TILE)
            elif isinstance(key, _MergeKey):
                kernel = build_merge(key.rows, key.groups, key.splits, _TILE)
            else:
                layout = key.layout
                kernel = build_attention(
                    key.batch,
                    key.heads,
                    layout.pages,
                    layout.page_tokens,
                    layout.page_stride,
                    layout.scale_stride,
                    layout.table_width,
                    key.splits,
                    key.split_tokens,
                    key.scale,
                    _TILE,
                )
            self._implementations[key] = kernel
        return self._implementations[key]

    def warmup_inputs(self, compile_key: _Key) -> dict[str, Any]:
        """Match the launch shapes including the allocator's physical page stride."""
        key = compile_key
        tensor = make_tilelang_warmup_tensor
        args: tuple[Any, ...]
        if isinstance(key, _PrepareKey):
            args = (
                tensor(torch.float32, key.rows, key.groups, _DIM),
                tensor(torch.float32, key.rows, key.groups),
                tensor(torch.float16, key.rows, _TILE, _DIM),
                tensor(torch.float32, key.rows, _TILE),
            )
        elif isinstance(key, _MergeKey):
            args = (
                tensor(torch.float32, key.rows, key.splits, _TILE, _DIM),
                tensor(torch.float32, key.rows, key.splits, _TILE),
                tensor(torch.float32, key.rows, key.groups, _DIM),
                tensor(torch.float32, key.rows, key.groups),
            )
        else:
            layout = key.layout
            page = layout.page_tokens
            rows = key.batch * key.heads
            codes = tensor(
                torch.uint8, layout.pages, key.heads, 64, page, strides=(layout.page_stride, 64 * page, page, 1)
            )
            scales = tensor(
                torch.bfloat16, layout.pages, key.heads, 3, page, strides=(layout.scale_stride, 3 * page, page, 1)
            )
            args = (
                tensor(torch.float16, rows, _TILE, _DIM),
                tensor(torch.float32, rows, _TILE),
                codes,
                codes,
                scales,
                tensor(torch.float16, 2 * key.heads * 64 * 256 * 4),
                tensor(torch.int32, key.batch, layout.table_width),
                tensor(torch.int32, key.batch),
                tensor(torch.int32, key.batch),
                tensor(torch.float32, rows, key.splits, _TILE, _DIM),
                tensor(torch.float32, rows * key.splits * _TILE),
            )
        return {"key": key, "args": args}

    @kernel_launcher
    def __call__(self, key: _Key, args: tuple):
        return (key,), args


class NovaKVDecode:
    """Use one compiled kernel set per worker with lane-local reusable scratch.

    Outputs are borrowed until the next decode in the same workspace slot.
    A short prefill may group several queries that see the same prefix.
    """

    def __init__(
        self,
        max_tokens: int,
        max_batch: int,
        heads: int,
        groups: int,
        device: torch.device,
        scale: float,
        batch_invariant: bool = False,
    ):
        if not HAS_TILELANG:
            raise RuntimeError("NOVA-KV requires TileLang")
        try:
            from tilelang.ascend.language import simd  # noqa: F401
        except ImportError as exc:
            raise RuntimeError("NOVA-KV requires TileLang with the Ascend SIMD dialect") from exc
        if heads < 1 or not 1 <= groups <= 6 or not 1 <= max_batch <= torch.iinfo(torch.int32).max:
            raise ValueError("Invalid NOVA-KV per-rank head geometry or request capacity")
        if not 1 <= max_tokens <= torch.iinfo(torch.int32).max or not math.isfinite(scale) or scale <= 0:
            raise ValueError("Invalid NOVA-KV context length or attention scale")
        self.max_tokens = max_tokens
        self.max_batch = max_batch
        self.heads = heads
        self.groups = groups
        self.device = device
        self.scale = scale
        self.batch_invariant = batch_invariant
        self.jit = _DecodeJit()
        # Only final results survive the next launch. The split width can
        # change at batch four, so smaller batches also affect peak scratch.
        self._launch_capacity = min(max_batch, _REQUESTS_PER_LAUNCH)
        self._max_partials = max(
            batch * math.ceil(max_tokens / self._split_tokens(batch)) for batch in range(1, self._launch_capacity + 1)
        )
        self._workspace()

    def _split_tokens(self, batch: int) -> int:
        # Split boundaries determine FP16 probability rescaling and FP32
        # reduction order. Use one width across batch-invariant executions.
        width = 4096 if self.max_tokens >= 65536 and (batch >= 4 or self.batch_invariant) else 1024
        # For long contexts widen the split in whole tiles to bound the merge.
        return width * math.ceil(self.max_tokens / (_MAX_SPLITS * width))

    def _workspace(self):
        def allocate():
            rows = self._launch_capacity * self.heads * _TILE
            output_rows = self.max_batch * self.heads * _TILE
            partials = self._max_partials * self.heads * _TILE
            return (
                torch.empty((rows, _DIM), dtype=torch.float16, device=self.device),
                torch.empty(rows, dtype=torch.float32, device=self.device),
                torch.empty((partials, _DIM), dtype=torch.float32, device=self.device),
                torch.empty(partials, dtype=torch.float32, device=self.device),
                torch.empty((output_rows, _DIM), dtype=torch.float32, device=self.device),
                torch.empty(output_rows, dtype=torch.float32, device=self.device),
                torch.empty(
                    self._launch_capacity * math.ceil(self.max_tokens / _MIN_PAGE),
                    dtype=torch.int32,
                    device=self.device,
                ),
            )

        key = ("nova_kv_decode", self.device, self.max_tokens, self.max_batch, self.heads, self._max_partials)
        return current_workspace_manager().get_persistent_resource(key, allocate)

    def _layout(self, views) -> _Layout:
        key, value, scales = views
        if key.ndim != 4 or key.shape != value.shape or key.shape[1:3] != (self.heads, 64):
            raise ValueError("NOVA-KV decode requires planar D256 K/V")
        pages, heads, _, page = key.shape
        if pages < 1 or page <= 0 or page % _MIN_PAGE or scales.shape != (pages, heads, 3, page):
            raise ValueError("NOVA-KV decode requires 128-aligned pages and three scale planes")
        if key.dtype != torch.uint8 or value.dtype != torch.uint8 or scales.dtype != torch.bfloat16:
            raise ValueError("NOVA-KV decode requires uint8 payloads and BF16 scales")
        if any(view.device != self.device for view in views):
            raise ValueError("NOVA-KV cache must belong to the decode worker device")
        if (
            key.stride()[1:] != (64 * page, page, 1)
            or value.stride() != key.stride()
            or scales.stride()[1:] != (3 * page, page, 1)
            or key.stride(0) < heads * 64 * page
            or scales.stride(0) < heads * 3 * page
        ):
            raise ValueError("NOVA-KV decode requires contiguous planes within each padded page")
        return _Layout(pages, page, key.stride(0), scales.stride(0), math.ceil(self.max_tokens / page))

    def _launches(self, batch: int, groups: int, layout: _Layout):
        if not 1 <= batch <= self.max_batch or not 1 <= groups <= _TILE:
            raise ValueError("NOVA-KV decode exceeds the reserved batch or grouped query capacity")
        split_tokens = self._split_tokens(batch)
        splits = math.ceil(self.max_tokens / split_tokens)
        # The last slice uses the same reduction order as the full batch.
        for start in range(0, batch, _REQUESTS_PER_LAUNCH):
            size = min(batch - start, _REQUESTS_PER_LAUNCH)
            rows = size * self.heads
            yield (
                start,
                _PrepareKey(rows, groups),
                _AttentionKey(size, self.heads, layout, splits, split_tokens, self.scale),
                _MergeKey(rows, groups, splits),
            )

    def register_warmup(self, views, capture_sizes: Iterable[int]) -> None:
        """Register after cache binding in the runner's active registry window."""
        layout = self._layout(views)
        keys = []
        for size in capture_sizes:
            for _, prepare, attention, merge in self._launches(size, self.groups, layout):
                keys.extend((prepare, attention, merge))
        if keys:
            self.jit.register_warmup(tuple(dict.fromkeys(keys)))

    def __call__(self, query, mean, views, books, table, starts, ends):
        layout = self._layout(views)
        if query.ndim != 4 or query.shape[1] != self.heads or query.shape[-1] != _DIM or mean.shape != query.shape[:-1]:
            raise ValueError("NOVA-KV requires grouped queries and one mean per query row")
        if query.dtype != torch.float32 or mean.dtype != torch.float32:
            raise ValueError("NOVA-KV projected queries and means must use FP32")
        batch, heads, groups, _ = query.shape
        if books.shape != (2 * heads, 64, 256, 4) or books.dtype != torch.float16:
            raise ValueError("Expected concatenated FP16 NOVA-KV centers")
        if (
            table.ndim != 2
            or table.shape[0] != batch
            or table.shape[1] < layout.table_width
            or table.dtype != torch.int32
        ):
            raise ValueError("Expected an INT32 block table covering the configured context")
        if any(bound.shape != (batch,) or bound.dtype != torch.int32 for bound in (starts, ends)):
            raise ValueError("Expected one INT32 start and end per request")
        if any(x.device != self.device for x in (query, mean, books, table, starts, ends)):
            raise ValueError("NOVA-KV inputs must belong to the decode worker device")
        if not all(x.is_contiguous() for x in (query, mean, books, starts, ends)):
            raise ValueError("NOVA-KV requires contiguous projected queries, means, codebooks and bounds")

        q_buf, bias_buf, partial_buf, partial_lse_buf, output, lse, compact = self._workspace()
        width = layout.table_width
        for start, prepare, attention, merge in self._launches(batch, groups, layout):
            rows, splits = prepare.rows, attention.splits
            requests = slice(start, start + attention.batch)
            # Normalize padded table rows to the same compact stride used by warmup.
            pages = table[requests, :width]
            if pages.stride() != (width, 1):
                pages = compact[: attention.batch * width].view(attention.batch, width).copy_(pages)
            q = q_buf[: rows * _TILE].view(rows, _TILE, _DIM)
            bias = bias_buf[: rows * _TILE].view(rows, _TILE)
            partial = partial_buf[: rows * splits * _TILE].view(rows, splits, _TILE, _DIM)
            partial_lse = partial_lse_buf[: rows * splits * _TILE]
            result = slice(start * heads * groups, (start * heads + rows) * groups)
            out = output[result].view(rows, groups, _DIM)
            norm = lse[result].view(rows, groups)
            self.jit(prepare, (query[requests].view(rows, groups, _DIM), mean[requests].view(rows, groups), q, bias))
            self.jit(
                attention,
                (q, bias, *views, books.view(-1), pages, starts[requests], ends[requests], partial, partial_lse),
            )
            self.jit(merge, (partial, partial_lse.view(rows, splits, _TILE), out, norm))
        count = batch * heads * groups
        return output[:count].view_as(query), lse[:count].view_as(mean)
