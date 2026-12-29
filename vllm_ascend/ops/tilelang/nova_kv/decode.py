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
from vllm_ascend.ops.tilelang.nova_kv.schedule import PIPELINE_GROUPS, resident_lanes
from vllm_ascend.quantization.methods.kv_cache.nova_kv import DECODE_QUERY_TILE, SCALE_LANES

_TILE = DECODE_QUERY_TILE
_DIM = 256
_MIN_PAGE = 128
# Bound JIT variants and partial storage independently of scheduler limits.
_ROWS_PER_LAUNCH = 32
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
    width: int
    row_offset: int
    splits: int
    split_tokens: int
    scale: float
    pipeline_groups: int = 0
    lanes_per_head: int = 0

    @property
    def pipelined(self) -> bool:
        return self.pipeline_groups > 0

    @property
    def table_rows(self) -> int:
        # A launch can start or finish inside an MTP request.
        return (self.row_offset + self.batch + self.width - 1) // self.width


@dataclass(frozen=True)
class _PrepareKey:
    rows: int
    groups: int


@dataclass(frozen=True)
class _MergeKey:
    rows: int
    groups: int
    splits: int
    pipeline_heads: int = 0
    split_tokens: int = 0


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
            from .kernels.decode_standard import build_attention, build_merge, build_prepare

            if isinstance(key, _PrepareKey):
                kernel = build_prepare(key.rows, key.groups, _TILE)
            elif isinstance(key, _MergeKey):
                if key.pipeline_heads:
                    from .kernels.decode_pipelined import build_pipelined_merge

                    kernel = build_pipelined_merge(
                        key.rows // key.pipeline_heads, key.pipeline_heads, key.groups, key.splits, key.split_tokens
                    )
                else:
                    kernel = build_merge(key.rows, key.groups, key.splits, _TILE)
            elif key.pipelined:
                layout = key.layout
                args = (
                    key.batch,
                    key.heads,
                    key.pipeline_groups,
                    layout.pages,
                    layout.page_tokens,
                    layout.page_stride,
                    layout.scale_stride,
                    layout.table_width,
                    key.splits,
                    key.split_tokens,
                    key.scale,
                )
                # Warmup and replay use the same key. Zero lanes retain the
                # original single-tile pipeline, including its FP32 reconstruction.
                if key.lanes_per_head > 0:
                    from .kernels.decode_paired import build_paired_decode

                    kernel = build_paired_decode(*args, key.lanes_per_head)
                else:
                    from .kernels.decode_pipelined import build_pipelined_decode

                    kernel = build_pipelined_decode(*args)
            else:
                layout = key.layout
                kernel = build_attention(
                    key.batch,
                    key.heads,
                    layout.pages,
                    layout.page_tokens,
                    layout.page_stride,
                    layout.scale_stride,
                    key.table_rows,
                    layout.table_width,
                    key.width,
                    key.row_offset,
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
            if key.pipeline_heads:
                batch = key.rows // key.pipeline_heads
                args += (tensor(torch.int32, batch), tensor(torch.int32, batch))
        else:
            layout = key.layout
            page = layout.page_tokens
            rows = key.batch * key.heads
            codes = tensor(
                torch.uint8, layout.pages, key.heads, 64, page, strides=(layout.page_stride, 64 * page, page, 1)
            )
            scales = tensor(
                torch.bfloat16,
                layout.pages,
                key.heads,
                SCALE_LANES,
                page,
                strides=(layout.scale_stride, SCALE_LANES * page, page, 1),
            )
            args = (
                tensor(torch.float32, rows, key.pipeline_groups, _DIM)
                if key.pipelined
                else tensor(torch.float16, rows, _TILE, _DIM),
                tensor(torch.float32, rows, key.pipeline_groups or _TILE),
                codes,
                codes,
                scales,
                tensor(torch.float16, 2 * key.heads * 64 * 256 * 4),
                tensor(torch.int32, key.table_rows, layout.table_width),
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
        self._lanes_per_head = resident_lanes(device, heads, groups, batch_invariant)
        self.jit = _DecodeJit()
        self._pipeline_batches: tuple[int, ...] = ()
        # Only final results survive the next launch. The split width can
        # change at batch four, so smaller batches also affect peak scratch.
        self._launch_capacity = min(max_batch, _ROWS_PER_LAUNCH)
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
        if pages < 1 or page <= 0 or page % _MIN_PAGE or scales.shape != (pages, heads, SCALE_LANES, page):
            raise ValueError("NOVA-KV decode requires 128-aligned pages and two scale planes")
        if key.dtype != torch.uint8 or value.dtype != torch.uint8 or scales.dtype != torch.bfloat16:
            raise ValueError("NOVA-KV decode requires uint8 payloads and BF16 scales")
        if any(view.device != self.device for view in views):
            raise ValueError("NOVA-KV cache must belong to the decode worker device")
        if (
            key.stride()[1:] != (64 * page, page, 1)
            or value.stride() != key.stride()
            or scales.stride()[1:] != (SCALE_LANES * page, page, 1)
            or key.stride(0) < heads * 64 * page
            or scales.stride(0) < heads * SCALE_LANES * page
        ):
            raise ValueError("NOVA-KV decode requires contiguous planes within each padded page")
        return _Layout(pages, page, key.stride(0), scales.stride(0), math.ceil(self.max_tokens / page))

    def _launches(self, batch: int, groups: int, layout: _Layout, width: int = 1, pipelined: bool = False):
        if not 1 <= batch <= self.max_batch or not 1 <= groups <= _TILE:
            raise ValueError("NOVA-KV decode exceeds the reserved batch or grouped query capacity")
        if not isinstance(width, int) or width < 1 or batch % width:
            raise ValueError("NOVA-KV decode requires a positive verification width dividing the query count")
        if pipelined and (width != 1 or groups != self.groups or groups not in PIPELINE_GROUPS or self.batch_invariant):
            raise ValueError("Pipelined NOVA-KV requires single-token GQA3 or GQA6 without batch invariance")
        split_tokens = self._split_tokens(batch)
        splits = math.ceil(self.max_tokens / split_tokens)
        # The last slice uses the same reduction order as the full batch.
        for start in range(0, batch, _ROWS_PER_LAUNCH):
            size = min(batch - start, _ROWS_PER_LAUNCH)
            rows = size * self.heads
            # A worker can reuse a head's codebooks only if its launch spans
            # more than one wave. Re-evaluate this for a short final slice.
            lanes = self._lanes_per_head if pipelined and size * splits > self._lanes_per_head else 0
            yield (
                start,
                _PrepareKey(rows, groups),
                _AttentionKey(
                    size,
                    self.heads,
                    layout,
                    width,
                    start % width,
                    splits,
                    split_tokens,
                    self.scale,
                    groups if pipelined else 0,
                    lanes,
                ),
                _MergeKey(rows, groups, splits, self.heads, split_tokens)
                if pipelined
                else _MergeKey(rows, groups, splits),
            )

    def register_warmup(self, views, capture_sizes: Iterable[int], *, width: int = 1, pipelined: bool = False) -> None:
        """Register flattened query counts after cache binding in the active registry window."""
        layout = self._layout(views)
        keys = []
        capture_sizes = tuple(capture_sizes)
        if pipelined:
            self._pipeline_batches = tuple(sorted({n for n in capture_sizes if n <= _ROWS_PER_LAUNCH}))
        for size in capture_sizes:
            for _, prepare, attention, merge in self._launches(size, self.groups, layout, width, pipelined):
                if not pipelined:
                    keys.append(prepare)
                keys.extend((attention, merge))
        if keys:
            self.jit.register_warmup(tuple(dict.fromkeys(keys)))

    def __call__(self, query, mean, views, books, table, starts, ends, *, width: int = 1, planes=None):
        """Attend with one block table row per request and one interval per query."""
        layout = self._layout(views)
        if query.ndim != 4 or query.shape[1] != self.heads or query.shape[-1] != _DIM or mean.shape != query.shape[:-1]:
            raise ValueError("NOVA-KV requires grouped queries and one mean per query row")
        if query.dtype != torch.float32 or mean.dtype != torch.float32:
            raise ValueError("NOVA-KV projected queries and means must use FP32")
        batch, heads, groups, _ = query.shape
        if planes is not None and (
            planes.shape != (2, heads, 64, 4, 2, 128)
            or planes.dtype != torch.float16
            or not planes.is_contiguous()
            or planes.device != self.device
        ):
            raise ValueError("Expected contiguous NOVA-KV FP16 byte planes on the worker device")
        if books.shape != (2 * heads, 64, 256, 4) or books.dtype != torch.float16:
            raise ValueError("Expected concatenated FP16 NOVA-KV centers")
        if (
            table.ndim != 2
            or table.shape[0] * width != batch
            or table.shape[1] < layout.table_width
            or table.dtype != torch.int32
        ):
            raise ValueError("Expected one INT32 block table row per request covering the configured context")
        if any(bound.shape != (batch,) or bound.dtype != torch.int32 for bound in (starts, ends)):
            raise ValueError("Expected one INT32 start and end per query")
        if any(x.device != self.device for x in (query, mean, books, table, starts, ends)):
            raise ValueError("NOVA-KV inputs must belong to the decode worker device")
        if not all(x.is_contiguous() for x in (query, mean, books, starts, ends)):
            raise ValueError("NOVA-KV requires contiguous projected queries, means, codebooks and bounds")

        q_buf, bias_buf, partial_buf, partial_lse_buf, output, lse, compact = self._workspace()
        # Mixed prefill/decode can visit every intermediate decode batch. Reuse a
        # warmed shape only within the same reduction order, with zero-length rows.
        live_query, live_mean = query, mean
        if planes is not None and batch not in self._pipeline_batches and width == 1 and 0 < batch <= _ROWS_PER_LAUNCH:
            for bucket in self._pipeline_batches:
                if bucket <= batch or self._split_tokens(bucket) != self._split_tokens(batch):
                    continue
                pad = bucket - batch
                query = torch.nn.functional.pad(query, (0, 0, 0, 0, 0, 0, 0, pad))
                mean = torch.nn.functional.pad(mean, (0, 0, 0, 0, 0, pad))
                table = torch.nn.functional.pad(table[:, : layout.table_width], (0, 0, 0, pad))
                starts = torch.nn.functional.pad(starts, (0, pad))
                ends = torch.nn.functional.pad(ends, (0, pad))
                batch = bucket
                break
        for start, prepare, attention, merge in self._launches(batch, groups, layout, width, planes is not None):
            rows, splits = prepare.rows, attention.splits
            queries = slice(start, start + attention.batch)
            first = start // width
            pages = table[first : first + attention.table_rows, : layout.table_width]
            # Compact only padding, never repeat the block table for verification tokens.
            if pages.stride() != (layout.table_width, 1):
                pages = compact[: pages.numel()].view_as(pages).copy_(pages)
            q = query[queries].view(rows, groups, _DIM)
            bias = mean[queries].view(rows, groups)
            partial = partial_buf[: rows * splits * _TILE].view(rows, splits, _TILE, _DIM)
            partial_lse = partial_lse_buf[: rows * splits * _TILE]
            result = slice(start * heads * groups, (start * heads + rows) * groups)
            out = output[result].view(rows, groups, _DIM)
            norm = lse[result].view(rows, groups)
            bounds = (starts[queries], ends[queries])
            if planes is None:
                padded = q_buf[: rows * _TILE].view(rows, _TILE, _DIM)
                padded_bias = bias_buf[: rows * _TILE].view(rows, _TILE)
                self.jit(prepare, (q, bias, padded, padded_bias))
                q, bias = padded, padded_bias
            lookup = books if planes is None else planes
            self.jit(attention, (q, bias, *views, lookup.view(-1), pages, *bounds, partial, partial_lse))
            live = () if planes is None else bounds
            self.jit(merge, (partial, partial_lse.view(rows, splits, _TILE), out, norm, *live))
        count = len(live_query) * heads * groups
        return output[:count].view_as(live_query), lse[:count].view_as(live_mean)
