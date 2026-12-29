# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""HY4 request metadata, paged C8 attention and graph-safe backend."""

from __future__ import annotations

from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from functools import partial
from typing import Any, ClassVar, NamedTuple, cast

import torch
from vllm.config.cache import CacheDType
from vllm.forward_context import get_forward_context, is_forward_context_available
from vllm.model_executor.models.extract_hidden_states import CacheOnlyAttentionBackend, CacheOnlyAttentionImpl
from vllm.triton_utils import HAS_TRITON
from vllm.utils.torch_utils import get_dtype_size
from vllm.v1.attention.backend import AttentionCGSupport, AttentionMetadataBuilder
from vllm.v1.kv_cache_interface import compute_layer_kv_cache_shape_bytes
from vllm.v1.kv_cache_layout import KVCacheLayout

from vllm_ascend.device.device_config import get_ascend_device_type
from vllm_ascend.device.hardware import AscendDeviceType
from vllm_ascend.hisparse.c8 import C8_ROW_BYTES
from vllm_ascend.logger import init_logger_ascend
from vllm_ascend.models.hy_v4_flash.hy4_keypool import (
    PKI_MAX_QUERY_ROWS,
    pool_key_indices,
    supports_decode_pki,
    supports_prefill_pki,
)
from vllm_ascend.ops.triton.hy_v4_flash import attention_ops as triton_ops
from vllm_ascend.ops.triton.hy_v4_flash.attention_geometry import (
    BATCH_VERIFY_MAX_QUERIES,
    BATCH_VERIFY_SPARSE_SHAPE,
    BATCH_VERIFY_SWA_SHAPE,
    INDEX_DIM,
    MAX_FUSED_C8_READ_ROWS,
    PAGED_POOL_DECODE_SHAPE,
    QUERY_CHUNK,
)
from vllm_ascend.ops.triton.hy_v4_flash.attention_ops import (
    is_prefill_batch,
    logical_positions,
    mla_context,
    native_indexpool_select,
    prepare_indexpool_selection,
    reuse_prefill_metadata,
    window_candidates,
)
from vllm_ascend.ops.triton.hy_v4_flash.build_indexpool_candidates import sparse_candidates
from vllm_ascend.ops.triton.hy_v4_flash.c8_sparse_attention import (
    empty_packed_c8_rows,
    gather_compact_c8_packed_rows,
    supports_c8_qk_heads,
)
from vllm_ascend.ops.triton.hy_v4_flash.gather_paged_field import copy_paged_cache_lanes, supports_paged_cache_copy
from vllm_ascend.ops.triton.hy_v4_flash.indexpool_scores import select_pool_candidates, write_pool_scores
from vllm_ascend.ops.triton.hy_v4_flash.mla_utils import head_bmm as _head_bmm
from vllm_ascend.utils import attention_calculation_stream, npu_stream_switch


class _EagerDecodePlan(NamedTuple):
    visible: torch.Tensor
    ends: torch.Tensor
    window: torch.Tensor | None = None
    rows: tuple[torch.Tensor, torch.Tensor] | None = None


@dataclass
class FlashAttentionMetadata:
    query_start_loc: tuple[int, ...]
    seq_lens: tuple[int, ...]  # CPU bounds for speculative decode, exact lengths for prefill
    block_table: torch.Tensor
    slot_mapping: torch.Tensor
    precise_decode_reqs: tuple[bool, ...] = ()
    decode_seq_lens: torch.Tensor | None = None
    prefill_reqs: tuple[bool, ...] = ()
    query_start_loc_device: torch.Tensor | None = None
    expanded_window_plan: tuple | None = None
    flashmla_request_slots: torch.Tensor | None = None
    flashmla_request_slots_cpu: tuple[int, ...] = ()
    seed_history_reqs: tuple[bool, ...] = ()
    flashmla_seed_flags: torch.Tensor | None = None
    device_seq_lens: torch.Tensor | None = None
    # Completed prompt tokens are a guaranteed prefix, even after draft rejection.
    eager_prompt_tokens_cpu: tuple[int, ...] | None = None
    eager_query_rows: tuple[tuple[torch.Tensor, torch.Tensor], ...] = ()
    eager_geometry: tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None = None
    eager_window: torch.Tensor | None = None
    eager_flags: torch.Tensor | None = None
    eager_width_hint: tuple[torch.Tensor, torch.npu.Event] | None = None


def prepare_eager_lengths(metadata, input_batch, seeded_requests):
    """Bind exact prompt progress and device decode geometry, independent of SWA cache storage."""
    count = input_batch.num_reqs
    # Adaptive verification can distribute a partial draft budget differently
    # on device. Right-align each request in its scheduled width, once per step.
    query_rows: tuple[tuple[torch.Tensor, torch.Tensor], ...] = ()
    progress = tuple(map(int, input_batch.num_computed_prefill_tokens_np[:count]))
    drafts = getattr(input_batch, "num_draft_tokens_per_req", None)
    if drafts is not None and 0 < input_batch.num_draft_tokens < drafts.sum():
        starts = input_batch.query_start_loc.long()
        rows = []
        # Only verification requests (the leading rows) can move.
        for i, width in enumerate(input_batch.num_scheduled_tokens[:count]):
            if not drafts[i]:
                break
            size = min(int(width), input_batch.num_tokens)
            token = starts[i + 1 : i + 2] + torch.arange(-size, 0, device=starts.device)
            # Distinct indices even for leading padding. Masked writes preserve
            # any neighboring request's rows at those indices.
            rows.append((token.remainder(input_batch.num_tokens), token >= starts[i : i + 1]))
        query_rows = tuple(rows)
    # A padded dense reduction can change rounding and hence draft acceptance.
    # Stage one scalar per step, shared by cache groups. Never wait for it.
    hint = None
    if (
        count == 1
        and not query_rows
        and getattr(input_batch, "has_prefill", True) is False
        and input_batch.seq_lens.device.type == "npu"
        and progress[0] < BATCH_VERIFY_SPARSE_SHAPE[1]
    ):
        lengths = input_batch.seq_lens
        host = torch.empty(1, dtype=lengths.dtype, device="cpu", pin_memory=True)
        host.copy_(lengths[:1], non_blocking=True)
        ready = torch.npu.Event()
        ready.record()
        hint = host, ready
    for meta in {id(m): m for m in metadata.values()}.values():
        if not hasattr(meta, "device_seq_lens"):
            continue
        batch = len(meta.seq_lens)
        prefill = meta.prefill_reqs or (False,) * batch
        meta.seed_history_reqs = tuple(
            prefill[i] or req not in seeded_requests for i, req in enumerate(input_batch.req_ids)
        ) + (False,) * (batch - count)
        # The builder already bound device_seq_lens and query_start_loc_device.
        # Prompt progress is exact. Decode lengths on the host are only bounds.
        meta.prefill_reqs = prefill
        meta.eager_prompt_tokens_cpu = progress
        meta.eager_query_rows = query_rows
        meta.eager_geometry = None
        meta.eager_window = None
        meta.eager_flags = None
        meta.eager_width_hint = hint if batch == 1 and not any(prefill) else None
        if any(prefill):
            loc = meta.query_start_loc
            meta.seq_lens = tuple(
                progress[i] + loc[i + 1] - loc[i] if prefill[i] else bound for i, bound in enumerate(meta.seq_lens)
            )


def get_flash_attention_metadata(layer_name: str | None = None) -> FlashAttentionMetadata | None:
    if not is_forward_context_available():
        return None
    metadata = get_forward_context().attn_metadata
    if not isinstance(metadata, dict):
        return None
    batch = metadata.get(layer_name) if layer_name is not None else next(iter(metadata.values()), None)
    return batch if isinstance(batch, FlashAttentionMetadata) else None


_metadata_batch_fields: ContextVar[dict | None] = ContextVar("hy4_metadata_batch_fields", default=None)


@contextmanager
def flash_metadata_batch():
    """Share immutable request fields only during one synchronous metadata build.

    Cache groups retain independent metadata objects and device/cache views.
    Retained tensor references prevent identity reuse; resetting in finally
    prevents reuse across requests, batches, capture, failures, or workers.
    """
    token = _metadata_batch_fields.set({})
    try:
        yield
    finally:
        _metadata_batch_fields.reset(token)


def flash_request_fields(meta, precise_decode):
    is_prefilling = getattr(meta, "is_prefilling", None)
    sources = (meta.query_start_loc_cpu, meta.seq_lens_cpu, is_prefilling)
    cache = _metadata_batch_fields.get()
    key = (meta.num_reqs, precise_decode, *(id(source) for source in sources))
    if cache is not None and key in cache:
        return cache[key][1]
    query_starts = tuple(meta.query_start_loc_cpu[: meta.num_reqs + 1].tolist())
    seq_lens = tuple(meta.seq_lens_cpu[: meta.num_reqs].tolist())
    prefill_reqs = tuple(is_prefilling[: meta.num_reqs].tolist()) if is_prefilling is not None else ()
    precise_decode_reqs = tuple(not prefill for prefill in prefill_reqs) if precise_decode else ()
    fields = (query_starts, seq_lens, precise_decode_reqs, prefill_reqs)
    if cache is not None:
        cache[key] = (sources, fields)
    return fields


logger = init_logger_ascend(__name__)

# Bound temporary KV storage only for the compact attention fallback.
_COMPACT_C8_REQUEST_TILE = 8


# Validated paged QLI width, independent of the compact attention verification shape.
PAGED_C8_MAX_QUERIES = 7


def _compact_request_tiles(batch):
    for first in range(0, batch, _COMPACT_C8_REQUEST_TILE):
        yield slice(first, min(first + _COMPACT_C8_REQUEST_TILE, batch))


class FlashMetadataBuilder(AttentionMetadataBuilder[FlashAttentionMetadata]):
    _cudagraph_support = AttentionCGSupport.UNIFORM_BATCH

    def __init__(self, kv_cache_spec, layer_names, vllm_config, device):
        super().__init__(kv_cache_spec, layer_names, vllm_config, device)
        self.precise_decode = vllm_config.speculative_config is not None

    def build(self, common_prefix_len, common_attn_metadata, fast_build=False):
        meta = common_attn_metadata
        query_starts, seq_lens, precise_decode_reqs, prefill_reqs = flash_request_fields(meta, self.precise_decode)
        return FlashAttentionMetadata(
            query_starts,
            seq_lens,
            meta.block_table_tensor,
            meta.slot_mapping,
            precise_decode_reqs,
            prefill_reqs=prefill_reqs,
            query_start_loc_device=getattr(meta, "query_start_loc", None),
            device_seq_lens=getattr(meta, "seq_lens", None),
        )

    def build_for_cudagraph_capture(self, common_attn_metadata):
        metadata = self.build(0, common_attn_metadata)
        metadata.decode_seq_lens = common_attn_metadata.seq_lens
        return metadata


class FlashAttentionBackend(CacheOnlyAttentionBackend):
    supported_kv_cache_dtypes: ClassVar[list[CacheDType]] = ["auto", "bfloat16", "fp8"]
    uses_contiguous_cache_components: ClassVar[bool] = True

    @staticmethod
    def get_name():
        return "HYV4_FLASH_ASCEND"

    @staticmethod
    def get_builder_cls():
        return FlashMetadataBuilder

    @staticmethod
    def get_impl_cls():
        return FlashAttentionImpl

    @staticmethod
    def get_runtime_shapes_and_dtypes(spec, num_blocks, layout, kernel_block_size=None):
        del layout
        blocks, heads, tokens, content_bytes = compute_layer_kv_cache_shape_bytes(spec, num_blocks, kernel_block_size)
        dtype = spec.dtype
        return ((blocks, heads, tokens, content_bytes // get_dtype_size(dtype)),), (dtype,)

    @classmethod
    def supported_kv_cache_layouts(cls) -> tuple[KVCacheLayout, ...]:
        # HY4 has one KV head, so LBNHC and LBHNC are byte-identical.
        return (KVCacheLayout.LBNHC, KVCacheLayout.LBHNC)


class FlashAttentionImpl(CacheOnlyAttentionImpl):
    @staticmethod
    def forward_paged(
        layer, meta, hidden, q_c, q_nope, q_pe, kv_c, k_pe, positions, out, *, reuse_prefill_output=False
    ):
        cache = layer.kv_cache.view(-1, layer.cache_width)
        block_size = layer.kv_cache.shape[2]
        num_tokens = meta.query_start_loc[-1]
        if not num_tokens:
            return out
        snapshot = layer.topk_snapshot
        if snapshot is not None:
            snapshot[:num_tokens].fill_(-1)
        full_graph = meta.decode_seq_lens is not None
        projected_index = None
        index_stream = None
        if (
            reuse_prefill_output
            and layer.use_cann_prefill
            and layer.fuse_c8_qk
            and not full_graph
            and layer.indexer is not None
            and q_c is not None
            and num_tokens >= 2048
            and any((length - 1) // layer.indexer.ratio > layer.indexer.budget for length in meta.seq_lens)
        ):
            from .attention import _prefill_index_projection_stream

            main_stream = torch.npu.current_stream(hidden.device)
            index_stream = _prefill_index_projection_stream(hidden.device)
            index_stream.wait_stream(main_stream)
            with npu_stream_switch(index_stream, enabled=True):
                hidden.record_stream(index_stream)
                q_c.record_stream(index_stream)
                projected_index = layer.indexer.project_queries(hidden[:num_tokens], q_c[:num_tokens])
            logger.info_once("HYV4 Prefill overlaps index query projections with the cache update.")
        keys = layer._write_cache_rows(
            cache,
            meta,
            hidden,
            kv_c,
            k_pe,
            positions,
            num_tokens,
            full_graph=full_graph,
        )
        if not full_graph and getattr(layer, "flashmla_cache", None) is not None and meta.flashmla_request_slots_cpu:
            from .flashmla import seed_cache

            seed_cache(layer, cache, meta, block_size)
        if getattr(layer, "use_expanded_window_prefill", False) and not full_graph and snapshot is None:
            from vllm_ascend.ops.triton.hy_v4_flash.attention_ops import attend_expanded_window

            value = attend_expanded_window(
                q_nope[:num_tokens],
                q_pe[:num_tokens],
                cache,
                meta,
                layer.kv_b_proj.weight,
                layer.learnable_sink_param,
                layer.scale,
                block_size=block_size,
                projection_weights=layer._expanded_window_kv_projection,
            )
            if value is not None:
                logger.info_once("HYV4 Prefill uses native FlashAttn with expanded 256-wide K/V and sinks.")
                value = value.reshape_as(out[:num_tokens])
                if reuse_prefill_output:
                    return value
                out[:num_tokens].copy_(value)
                return out
        query, wv = layer._absorb_query(q_nope[:num_tokens], q_pe[:num_tokens])
        if full_graph:
            _forward_decode_graph(layer, meta, cache, block_size, hidden, q_c, positions, query, wv, out)
            return out

        if keys is not None and layer.incremental_index_pool:
            layer._update_index_pool(cache, block_size, meta, keys, positions)
        if layer.decode_index_pages is not None:
            from vllm_ascend.ops.triton.hy_v4_flash.indexpool_cache import refresh_pages

            scales = layer.decode_index_scales
            for request, length in enumerate(meta.seq_lens):
                if getattr(meta, "eager_prompt_tokens_cpu", None) is not None and not meta.prefill_reqs[request]:
                    continue
                # Mooncake leaves a prompt token for the consumer to replay.
                # Seed derived pages here after import, then write only newly
                # completed groups in eager Decode and captured Decode.
                if meta.query_start_loc[request + 1] > meta.query_start_loc[request] and (
                    scales is None or not meta.prefill_reqs or meta.prefill_reqs[request]
                ):
                    refresh_pages(
                        cache,
                        layer.decode_index_pages,
                        meta.block_table[request],
                        block_size,
                        length,
                        scales=scales,
                        ratio=layer.indexer.ratio,
                    )
        if index_stream is not None:
            main_stream.wait_stream(index_stream)
            for projection in cast(tuple[torch.Tensor, ...], projected_index):
                projection.record_stream(main_stream)
        return _attend_eager(
            layer,
            meta,
            cache,
            block_size,
            hidden,
            q_c,
            positions,
            query,
            wv,
            out,
            reuse_output=reuse_prefill_output,
            index_projections=projected_index,
        )


def _select_sparse_prefill_fallback(
    layer,
    q_index,
    w_index,
    pool,
    pooled_history,
    fallback_pool,
    groups,
    logical,
    first_position,
    *,
    use_cann_sparse,
    can_store_bf16,
):
    score_pool = pool
    if pooled_history is not None and pooled_history.dtype == torch.bfloat16:
        if fallback_pool is None:
            fallback_pool = pooled_history.float()
        score_pool = fallback_pool[:groups]
    if use_cann_sparse or can_store_bf16:
        q_index = q_index.float()
    selected = sparse_candidates(
        q_index,
        w_index,
        score_pool,
        logical,
        layer.indexer.ratio,
        layer.indexer.budget,
    )
    if use_cann_sparse and first_position >= layer.indexer.budget * layer.indexer.ratio:
        # LightningIndexer emits int32. Cast just the fallback rows so
        # the mixed batch stays int32 through concatenation and CANN.
        selected = selected.to(torch.int32)
    return selected, fallback_pool


def _write_early_prefill_windows(
    layer, prefill_query, shared_kv, first_position, history_start, seq_len, start, dtype, wv, write_output
):
    early_contexts = triton_ops.attend_window_chunks(
        prefill_query,
        shared_kv,
        first_position,
        history_start,
        min(layer.window, seq_len),
        layer.learnable_sink_param,
        layer.scale,
        layer.latent_dim,
        QUERY_CHUNK,
        dtype,
    )
    for offset, context in early_contexts:
        lo = start + offset
        write_output(lo, lo + context.size(0), _head_bmm(context, wv))


def _attend_prefill_window_tail(layer, query, cache, block_table, block_size, seq_len, loop_stop, stop, snapshot, wv):
    context = triton_ops.attend_c8_window(
        query[loop_stop:stop],
        cache,
        block_table,
        block_size,
        seq_len,
        layer.learnable_sink_param,
        layer.scale,
        window=layer.window,
        allow_wide_queries=layer.fuse_c8_prefill_window,
    )
    if snapshot is not None:
        logical = torch.arange(seq_len - (stop - loop_stop), seq_len, device=query.device)
        snapshot[loop_stop:stop, : layer.window].copy_(window_candidates(logical, layer.window))
    return _head_bmm(context, wv)


def _needs_index_scores(layer, seq_len):
    return layer.indexer is not None and (seq_len - 1) // layer.indexer.ratio > layer.indexer.budget


def _encode_eager_index_queries(layer, meta, cache, hidden, q_c, positions, query, all_prefill, *, projected=None):
    if layer.indexer is None or not any(_needs_index_scores(layer, length) for length in meta.seq_lens):
        return None, None, False
    count = meta.query_start_loc[-1] if projected is not None else query.shape[0]
    inputs = (hidden[:count], q_c[:count], positions[..., :count])
    if not all_prefill:
        query_rows, weights = layer.indexer.encode_queries(*inputs)
        return query_rows, weights, False
    # E4M3 bins with power-of-two scales are exactly representable in BF16.
    store_bf16 = (
        layer.fuse_c8_qk
        and query.dtype == torch.bfloat16
        and cache.dtype == torch.uint8
        and any(
            stop - start >= QUERY_CHUNK and seq_len - (stop - start) >= (layer.indexer.budget + 1) * layer.indexer.ratio
            for seq_len, start, stop in zip(meta.seq_lens, meta.query_start_loc, meta.query_start_loc[1:])
        )
    )
    query_rows, weights = layer.indexer.encode_queries(
        *inputs,
        shared_positions=positions,
        output_dtype=torch.bfloat16 if store_bf16 else torch.float32,
        projected=projected,
    )
    return query_rows, weights, store_bf16


def _window_suffix_start(layer, query, cache, block_table, start, stop, seq_len, is_prefill):
    num_queries = stop - start
    if (
        layer.fuse_c8_prefill_window
        and is_prefill
        and layer.indexer is None
        and layer.window == 512
        and query.dtype == torch.bfloat16
        and query.is_contiguous()
        and cache.dtype == torch.uint8
        and cache.is_contiguous()
        and block_table.is_contiguous()
    ):
        early = max(0, layer.window - 1 - (seq_len - num_queries))
        early = ((early + QUERY_CHUNK - 1) // QUERY_CHUNK) * QUERY_CHUNK
        if num_queries - early >= QUERY_CHUNK:
            return start + early
    return stop


class _SparsePrefillAttention:
    """Collect C8 candidates and own the cache packing and backend dispatch for one request."""

    def __init__(self, layer, query, cache, block_table, block_size, seq_len, all_prefill):
        self.query = query
        self.cache = cache
        self.block_table = block_table
        self.block_size = block_size
        self.seq_len = seq_len
        self.all_prefill = all_prefill
        self.allow_wide_queries = all_prefill and layer.fuse_c8_qk
        self.sink = layer.learnable_sink_param
        self.scale = layer.scale
        self.ratio = layer.indexer.ratio
        self.budget = layer.indexer.budget
        self.first_position = seq_len - query.shape[0]
        self.full_history = self.first_position >= (self.budget + 1) * self.ratio
        self.rows: list[torch.Tensor] = []
        self.packed_pages = None

    def collect_full_recall(self, available_rows, chunk):
        from vllm_ascend.ops.triton.hy_v4_flash.build_indexpool_candidates import build_full_recall_rows

        full_recall_end = (self.budget + 1) * self.ratio
        rows = max(0, min(available_rows, full_recall_end - self.first_position))
        if rows != available_rows:
            # Preserve the original 16-row groups at the LI boundary.
            rows = rows // chunk * chunk
        if rows:
            dtype = torch.int32 if self.first_position >= self.budget * self.ratio else torch.int64
            device = self.query.device
            selected = reuse_prefill_metadata(
                device,
                ("full_recall", self.first_position, rows, self.budget, self.ratio, dtype),
                partial(build_full_recall_rows, self.first_position, rows, self.budget, self.ratio, device, dtype),
            )
            self.rows.append(selected)
        return rows

    def prepare_pages(self):
        if (
            not self.all_prefill
            or not self.full_history
            or not supports_paged_cache_copy(self.cache, self.block_table, self.block_size)
        ):
            return
        num_pages = (self.seq_len + self.block_size - 1) // self.block_size
        if not 0 < num_pages <= self.block_table.numel():
            return
        # Wait for this step's KV write, then overlap packing with index selection.
        compute_stream = torch.npu.current_stream(self.cache.device)
        self.copy_stream = attention_calculation_stream()
        self.copy_stream.wait_stream(compute_stream)
        with npu_stream_switch(self.copy_stream, enabled=True):
            self.cache.record_stream(self.copy_stream)
            self.block_table.record_stream(self.copy_stream)
            self.packed_pages = copy_paged_cache_lanes(
                self.cache, self.block_table, num_pages * self.block_size, 0, C8_ROW_BYTES
            )

    def attend(self):
        selected = self.rows[0] if len(self.rows) == 1 else torch.cat(self.rows, dim=0)
        num_queries = self.query.shape[0]

        if self.packed_pages is not None:
            compute_stream = torch.npu.current_stream(self.cache.device)
            compute_stream.wait_stream(self.copy_stream)
            self.packed_pages.record_stream(compute_stream)
        context = triton_ops.attend_c8_v2(
            self.query,
            self.cache,
            self.block_table,
            self.block_size,
            selected,
            self.seq_len,
            self.sink,
            self.scale,
            compact_prefix=max(0, min(num_queries, self.budget * self.ratio - self.first_position)),
            packed_pages=self.packed_pages,
            allow_wide_queries=self.allow_wide_queries,
        )
        logger.info_once("HYV4 sparse prefill used CANN: queries=%d seq_len=%d", num_queries, self.seq_len)
        return selected, context


def _resolve_eager_width(meta):
    # Decide once per metadata object, before the first indexed layer.
    # A pending copy leaves the masked upper-bound path intact.
    host, ready = meta.eager_width_hint
    meta.eager_width_hint = None
    if ready.query():
        meta.seq_lens = (int(host[0]),)


def _attend_eager(
    layer,
    meta,
    cache,
    block_size,
    hidden,
    q_c,
    positions,
    query,
    wv,
    out,
    *,
    reuse_output=False,
    index_projections=None,
):
    # The indexer lives with the model adapter; defer it to keep metadata
    # independently importable by Engram and the common cache planner.
    from . import attention as compressed_indexer

    parts: list[torch.Tensor] | None = [] if reuse_output else None

    def write_output(start, stop, value):
        value = value.reshape_as(out[start:stop])
        if parts is None:
            out[start:stop].copy_(value)
        else:
            parts.append((start, stop, value))

    snapshot = layer.topk_snapshot
    all_prefill = layer.use_cann_prefill and is_prefill_batch(meta)
    if layer.indexer is not None and getattr(meta, "eager_width_hint", None) is not None:
        _resolve_eager_width(meta)
    index_query, index_weight, can_store_bf16 = _encode_eager_index_queries(
        layer, meta, cache, hidden, q_c, positions, query, all_prefill, projected=index_projections
    )
    pki_weights_ready = (
        index_weight is not None and index_weight.dtype == torch.float32 and index_weight.is_contiguous()
    )
    plan = None
    if (
        getattr(meta, "eager_prompt_tokens_cpu", None) is not None
        and not meta.eager_query_rows
        and not any(meta.prefill_reqs)
        and layer.native_decode_attention
        and (layer.indexer is None or layer.incremental_index_pool)
    ):
        plan = _eager_geometry(layer, meta, cache, block_size, positions.ndim, query.dtype)
    for i, seq_len in enumerate(meta.seq_lens):
        start, stop = meta.query_start_loc[i : i + 2]
        if start == stop:
            continue
        if getattr(layer, "native_decode_attention", False) and meta.prefill_reqs and not meta.prefill_reqs[i]:
            _attend_decode_request(
                layer,
                meta,
                i,
                seq_len,
                cache,
                block_size,
                query,
                wv,
                out,
                index_query,
                index_weight,
                positions.ndim,
                plan=plan,
            )
            continue
        num_queries = stop - start
        verify = num_queries > 1 and bool(meta.precise_decode_reqs and meta.precise_decode_reqs[i])
        batch_verify = layer.batch_verify_attention and verify and num_queries <= BATCH_VERIFY_MAX_QUERIES
        is_prefill = not verify and bool(meta.prefill_reqs and meta.prefill_reqs[i])
        block_table = meta.block_table[i]
        may_score_groups = index_query is not None and _needs_index_scores(layer, seq_len)
        pooled_history = None
        fallback_pool = None
        if may_score_groups:
            if layer.incremental_index_pool:
                ratio = layer.indexer.ratio
                groups = seq_len // ratio
                if (
                    is_prefill
                    and layer.use_cann_prefill
                    and cache.dtype == torch.uint8
                    and cache.is_contiguous()
                    and block_table.dtype in (torch.int32, torch.int64)
                    and block_table.is_contiguous()
                    and block_size == 64
                    and ratio == 4
                ):
                    pooled_history = layer.ops.read_prefill_pool(cache, block_table, groups, block_size, ratio)
                else:
                    pooled_history = torch.empty((groups, INDEX_DIM), dtype=torch.float32, device=hidden.device)
                    layer.ops.copy_pool_keys(cache, block_table, pooled_history, 0, block_size, ratio, write=False)
            else:
                history = torch.arange(seq_len, device=hidden.device)
                raw_keys, key_pos = layer._read_index_rows(cache, block_table, block_size, history, positions.ndim)
        loop_stop = _window_suffix_start(layer, query, cache, block_table, start, stop, seq_len, is_prefill)
        reuse_window = is_prefill and layer.indexer is None and num_queries > QUERY_CHUNK and loop_stop > start
        batch_early_window = (
            reuse_window
            and loop_stop - start > QUERY_CHUNK
            and snapshot is None
            and query.dtype == torch.bfloat16
            and query.is_contiguous()
            and cache.dtype == torch.uint8
            and layer.use_eager_prefill_fusions
        )
        fuse_sparse_prefill = (
            is_prefill
            and may_score_groups
            and layer.fuse_c8_qk
            and query.dtype == torch.bfloat16
            and query.is_contiguous()
            and cache.dtype == torch.uint8
            and cache.is_contiguous()
            and cache.shape[-1] % 4 == 0
            and block_table.is_contiguous()
            and (query.shape[1] > 0 if layer.use_cann_prefill else supports_c8_qk_heads(query.shape[1]))
        )
        use_cann_sparse = layer.use_cann_prefill and fuse_sparse_prefill
        use_c8_indexer = all_prefill and layer.use_c8_prefill_li and is_prefill and may_score_groups
        history_start = max(0, seq_len - num_queries + 1 - layer.window) if layer.indexer is None else 0
        shared_kv = None
        if (
            reuse_window
            or verify
            and (not may_score_groups or seq_len <= (stop - start) * layer.indexer.ratio * (layer.indexer.budget + 1))
        ):
            # The sliding-window union is bounded by this step's query
            # count plus the window width, independent of the prefix length.
            shared_end = seq_len - (stop - loop_stop)
            if batch_early_window:
                shared_positions = logical_positions(history_start, shared_end, hidden.device)
            else:
                shared_positions = torch.arange(history_start, shared_end, device=hidden.device)
            if (
                batch_early_window
                and layer.use_cann_prefill
                and layer.use_fp8_cache
                and HAS_TRITON
                and get_ascend_device_type() is AscendDeviceType.A5
                and cache.ndim == 2
                and cache.is_contiguous()
                and cache.shape[-1] >= C8_ROW_BYTES
                and cache.shape[-1] % 4 == 0
                and cache.storage_offset() % 4 == 0
                and block_size > 0
                and block_table.ndim == 1
                and block_table.is_contiguous()
                and block_table.device == cache.device
                and block_table.dtype in (torch.int32, torch.int64)
                and 0 < shared_positions.numel() <= MAX_FUSED_C8_READ_ROWS
                and shared_end <= block_table.numel() * block_size
            ):
                # Reuse the FP32 C8 reader without changing SWA reduction shapes.
                shared_kv = triton_ops.gather_c8_rows(cache, block_table, block_size, shared_positions)
            else:
                shared_kv = layer._gather_attention_rows(cache, block_table, block_size, shared_positions)
        prefill_query = query[start:loop_stop].float() if reuse_window else None
        first_position = seq_len - num_queries
        end_position = seq_len - (stop - loop_stop)
        if use_cann_sparse or use_c8_indexer:
            prefill_logical = logical_positions(first_position, end_position, hidden.device)
        elif reuse_window and not batch_early_window:
            prefill_logical = torch.arange(first_position, end_position, device=hidden.device)
        else:
            prefill_logical = None
        if (
            batch_verify
            and layer.indexer is None
            and (layer.local_heads, layer.window) == BATCH_VERIFY_SWA_SHAPE
            and seq_len - num_queries + 1 >= layer.window
        ):
            # Every query has a complete window, one row wider in history
            # than the preceding query. Use overlapping views of the gather.
            selected = shared_positions.unfold(0, layer.window, 1)
            kv_selected = cast(torch.Tensor, shared_kv).unfold(0, layer.window, 1).transpose(1, 2)
            if snapshot is not None:
                snapshot[start:stop, : layer.window].copy_(selected)
            value = layer._attend_decoded(query[start:stop], selected, kv_selected, wv)
            write_output(start, stop, value)
            continue
        batch_sparse = (
            batch_verify
            and may_score_groups
            and (seq_len - num_queries) // layer.indexer.ratio > layer.indexer.budget
            and (layer.local_heads, (layer.indexer.budget + 1) * layer.indexer.ratio) == BATCH_VERIFY_SPARSE_SHAPE
            and cache.shape[-1] % 4 == 0
        )
        candidate_rows = []
        # Match the candidate and reduction widths of a single-token decode
        # for each verification query. Keep the batched projection and MoE.
        cached_groups = -1
        li_cache = None
        li_c8_pool = None
        li_c8_selected = None
        li_c8_start = li_c8_end = start
        li_tail = None
        processed_until = start
        if batch_early_window:
            _write_early_prefill_windows(
                layer,
                prefill_query,
                shared_kv,
                first_position,
                history_start,
                seq_len,
                start,
                query.dtype,
                wv,
                write_output,
            )
            processed_until = loop_stop
        chunk = 1 if verify else QUERY_CHUNK
        early_fusion = layer.use_eager_prefill_fusions and is_prefill and snapshot is None
        sparse_prefill = None
        if use_cann_sparse:
            prefill_cls = getattr(layer, "prefill_attention_cls", _SparsePrefillAttention)
            sparse_prefill = prefill_cls(layer, query[start:stop], cache, block_table, block_size, seq_len, all_prefill)
            if early_fusion:
                processed_until += sparse_prefill.collect_full_recall(loop_stop - start, chunk)
            if processed_until < loop_stop:
                sparse_prefill.prepare_pages()

        for lo in range(processed_until, loop_stop, chunk):
            if lo < processed_until:
                continue
            hi = min(lo + chunk, loop_stop)
            visible_len = seq_len - (stop - hi)
            history_len = visible_len if verify else seq_len
            score_groups = may_score_groups and (history_len - 1) // layer.indexer.ratio > layer.indexer.budget
            scores = None
            if shared_kv is not None and not score_groups and not reuse_window:
                first = max(0, visible_len - layer.window) if layer.indexer is None else 0
                selected_slice = slice(first - history_start, visible_len - history_start)
                selected = shared_positions[selected_slice].unsqueeze(0)
                kv_selected = shared_kv[selected_slice].unsqueeze(0)
            else:
                logical = (
                    prefill_logical[lo - start : hi - start]
                    if prefill_logical is not None
                    else torch.arange(visible_len - (hi - lo), visible_len, device=hidden.device)
                )
                if layer.indexer is None:
                    selected = window_candidates(logical, min(layer.window, history_len))
                elif score_groups:
                    groups = history_len // layer.indexer.ratio
                    if groups != cached_groups:
                        if pooled_history is not None:
                            pool = pooled_history[:groups]
                        else:
                            end = groups * layer.indexer.ratio
                            pool = layer.indexer.encode_keys(raw_keys[:end], key_pos[..., :end])
                        cached_groups = groups
                    q_index, w_index = index_query[lo:hi], index_weight[lo:hi]
                    c8_rows = min(compressed_indexer.C8_BATCH_ROWS, (loop_stop - lo) // chunk * chunk)
                    pki_rows = min(PKI_MAX_QUERY_ROWS, loop_stop - lo)
                    pki_end = lo + pki_rows
                    pki_visible = seq_len - (stop - pki_end)
                    if lo < li_c8_end:
                        selected = cast(torch.Tensor, li_c8_selected)[lo - li_c8_start : hi - li_c8_start]
                    elif (
                        use_c8_indexer
                        and pki_weights_ready
                        and supports_prefill_pki(
                            q_index,
                            pki_rows,
                            pki_visible,
                            pool.shape[0],
                            tp_shard=layer.shard_prefill_li,
                            ratio=layer.indexer.ratio,
                            budget=layer.indexer.budget,
                        )
                    ):
                        if li_c8_pool is None:
                            li_c8_pool = compressed_indexer.pack_c8_li_rows(pool.to(torch.bfloat16).contiguous())
                        # PKI accepts the span's entire query count, including the final partial tile.
                        # Its metadata uses the true right edge of that span.
                        if pki_rows % QUERY_CHUNK:
                            logger.info_once("HY4 Prefill PKI handles an unaligned query span (rows=%d).", pki_rows)
                        selected = pool_key_indices(
                            compressed_indexer.pack_c8_li_rows(index_query[lo:pki_end].to(torch.bfloat16)),
                            index_weight[lo:pki_end],
                            li_c8_pool,
                            pki_visible,
                            layer.indexer.ratio,
                            (layer.indexer.budget + 1) * layer.indexer.ratio,
                        )
                        if use_cann_sparse:
                            cast(_SparsePrefillAttention, sparse_prefill).rows.append(selected)
                            processed_until = pki_end
                            continue
                        li_c8_selected, li_c8_start, li_c8_end = selected, lo, pki_end
                        selected = selected[: hi - lo]
                    elif (
                        use_c8_indexer
                        and hi - lo == QUERY_CHUNK
                        and c8_rows >= compressed_indexer.WIDE_SCORE_ROWS
                        and visible_len - chunk >= (layer.indexer.budget + 1) * layer.indexer.ratio
                    ):
                        end = lo + c8_rows
                        if li_c8_pool is None:
                            li_c8_pool = compressed_indexer.pack_c8_li_rows(pool.to(torch.bfloat16).contiguous())
                        tail = compressed_indexer.prepare_tail(
                            prefill_logical[lo - start : end - start], layer.indexer.ratio
                        )
                        selected = compressed_indexer.select_many_c8(
                            index_query[lo:end],
                            index_weight[lo:end],
                            li_c8_pool,
                            visible_len,
                            tail=tail,
                            tp_shard=layer.shard_prefill_li,
                            ratio=layer.indexer.ratio,
                            budget=layer.indexer.budget,
                        )
                        logger.info_once("HYV4 Prefill uses the CANN C8 Lightning Indexer.")
                        if use_cann_sparse:
                            cast(_SparsePrefillAttention, sparse_prefill).rows.append(selected)
                            processed_until = end
                            continue
                        # Ordinary attention consumes the same candidates a query tile at a time.
                        li_c8_selected, li_c8_start, li_c8_end = selected, lo, end
                        selected = selected[: hi - lo]
                    elif use_cann_sparse and compressed_indexer.eligible(
                        q_index,
                        w_index,
                        pool,
                        visible_len,
                        hi - lo,
                        layer.indexer.ratio,
                        layer.indexer.budget,
                    ):
                        if li_cache is None or li_cache.shape[0] != pool.shape[0]:
                            li_cache = pool.to(torch.bfloat16).contiguous()
                            li_c8_pool = None
                        if li_tail is None:
                            li_tail = reuse_prefill_metadata(
                                hidden.device,
                                ("li_tail", first_position, end_position),
                                lambda prefill_logical=prefill_logical: compressed_indexer.prepare_tail(
                                    prefill_logical
                                ),
                            )
                        # Full Prefill chunks share the same key pool. Only their causal lengths vary.
                        rows = min(compressed_indexer.BATCH_ROWS, (loop_stop - lo) // chunk * chunk)
                        if rows > chunk:
                            end = lo + rows
                            tail = li_tail[lo - start : end - start]
                            selected = compressed_indexer.select_many(
                                index_query[lo:end],
                                index_weight[lo:end],
                                li_cache,
                                visible_len,
                                tail=tail,
                                tp_shard=layer.shard_prefill_li and all_prefill,
                            )
                            cast(_SparsePrefillAttention, sparse_prefill).rows.append(selected)
                            processed_until = end
                            continue
                        selected = compressed_indexer.select(
                            q_index,
                            w_index,
                            li_cache,
                            visible_len,
                            tail=li_tail[lo - start : hi - start],
                        )
                    else:
                        selected, fallback_pool = _select_sparse_prefill_fallback(
                            layer,
                            q_index,
                            w_index,
                            pool,
                            pooled_history,
                            fallback_pool,
                            groups,
                            logical,
                            first_position,
                            use_cann_sparse=use_cann_sparse,
                            can_store_bf16=can_store_bf16,
                        )
                    if batch_sparse:
                        candidate_rows.append(selected)
                        continue
                else:
                    # Every complete group fits the recall budget, so only causality matters.
                    visible = torch.arange(visible_len, device=hidden.device)
                    selected = visible.expand(hi - lo, -1).masked_fill(visible > logical[:, None], -1)
                if use_cann_sparse:
                    cast(_SparsePrefillAttention, sparse_prefill).rows.append(selected)
                    continue
                if fuse_sparse_prefill:
                    scores, kv_selected = layer.ops.gather_c8_qk(query[lo:hi], cache, block_table, block_size, selected)
                elif shared_kv is None:
                    kv_selected = layer._gather_attention_rows(cache, block_table, block_size, selected.clamp_min(0))
                else:
                    valid_indices = (selected - history_start).clamp_min(0)
                    kv_selected = shared_kv.index_select(0, valid_indices.flatten()).view(*selected.shape, -1)
            if snapshot is not None:
                snapshot[lo:hi, : selected.shape[-1]].copy_(selected)
            value = layer._attend_decoded(
                query[lo:hi],
                selected,
                kv_selected,
                wv,
                scores=scores,
                query_fp32=cast(torch.Tensor, prefill_query)[lo - start : hi - start] if reuse_window else None,
                fuse_prefill_logits=early_fusion and reuse_window,
            )
            write_output(lo, hi, value)
        if loop_stop < stop:
            value = _attend_prefill_window_tail(
                layer, query, cache, block_table, block_size, seq_len, loop_stop, stop, snapshot, wv
            )
            write_output(loop_stop, stop, value)
            logger.info_once(
                "HYV4 Prefill uses fused C8 sliding-window attention. seq_len=%d prefill_queries=%d fused_queries=%d",
                seq_len,
                num_queries,
                stop - loop_stop,
            )
        if sparse_prefill is not None and sparse_prefill.rows:
            selected, context = sparse_prefill.attend()
            if snapshot is not None:
                snapshot[start:stop, : selected.size(-1)].copy_(selected)
            write_output(start, stop, _head_bmm(context, wv))
        if batch_sparse:
            selected = torch.cat(candidate_rows, dim=0)
            valid_indices = selected.clamp_min(0)
            if shared_kv is None:
                kv_selected = layer.ops.gather_c8_rows(cache, meta.block_table[i], block_size, valid_indices)
            else:
                kv_selected = shared_kv.index_select(0, valid_indices.flatten()).view(*selected.shape, -1)
            if snapshot is not None:
                snapshot[start:stop, : selected.shape[-1]].copy_(selected)
            value = layer._attend_decoded(query[start:stop], selected, kv_selected, wv, split_pv=True)
            write_output(start, stop, value)

    if parts:
        # Keep the projection output directly when it covers the batch.
        # If several adjacent pieces cover it, materialize the final layout once.
        cursor = 0
        for start, stop, _ in parts:
            if start != cursor:
                break
            cursor = stop
        else:
            if cursor == out.shape[0]:
                if len(parts) == 1:
                    return parts[0][2]
                if len(parts) <= 32:
                    return torch.cat([value for _, _, value in parts], dim=0)
        for start, stop, value in parts:
            out[start:stop].copy_(value)
    return out


def _can_write_pki_snapshot(snapshot, num_tokens):
    # PKI writes the full top-k output directly into the graph buffer.
    return (
        snapshot.dtype == torch.int32
        and snapshot.is_contiguous()
        and snapshot.shape[0] >= num_tokens
        and snapshot.shape[1] == 2048
    )


def _can_use_single_query_compact_c8(layer, query):
    return (
        layer.use_pd_decode
        and layer.native_decode_attention
        and layer.use_fp8_cache
        and layer.indexer is not None
        and layer.learnable_sink_param is not None
        and query.dtype == torch.bfloat16
        and query.shape[-2:] == (32, 576)
    )


def _compact_c8_context(
    layer, query, cache, table, block_size, selected, prepared_metadata=None, *, preserve_gaps=False
):
    from vllm_ascend.ops.triton.hy_v4_flash.attention_ops import attend_compact_c8

    batch, queries, width = selected.shape
    if preserve_gaps:
        from vllm_ascend.ops.triton.hy_v4_flash.c8_sparse_attention import compact_c8_metadata

        prepared_metadata = compact_c8_metadata(selected.flatten(0, 1), preserve_gaps=True)
    contexts = []
    for requests in _compact_request_tiles(batch):
        size = requests.stop - requests.start
        slots = slice(requests.start * queries, requests.stop * queries)
        ids = selected[requests].reshape(size, queries * width)
        if getattr(layer, "decode_data_fusions", False):
            from vllm_ascend.ops.triton.hy_v4_flash.gather_paged_field import gather_packed_c8_rows

            packed = gather_packed_c8_rows(cache, table[requests], block_size, ids)
        else:
            packed = layer._gather(cache, table[requests], block_size, ids.clamp_min(0), slice(C8_ROW_BYTES))
        metadata = None if prepared_metadata is None else tuple(value[slots] for value in prepared_metadata)
        contexts.append(
            attend_compact_c8(
                query[slots],
                packed.view(size * queries, width, C8_ROW_BYTES),
                ids.view(-1, width),
                layer.learnable_sink_param,
                layer.scale,
                fuse_metadata=getattr(layer, "decode_data_fusions", False),
                prepared_metadata=metadata,
            )
        )
    return contexts[0] if len(contexts) == 1 else torch.cat(contexts, dim=0)


def _eager_geometry(layer, meta, cache, block_size, position_ndim, dtype):
    """Reuse device geometry within one step. Keep per-layer KV and per-request attention separate."""
    n = len(meta.seq_lens)
    width = meta.query_start_loc[1] if n else 0
    if not 0 < width <= BATCH_VERIFY_MAX_QUERIES or any(v != j * width for j, v in enumerate(meta.query_start_loc)):
        return None
    if meta.eager_geometry is None:
        lengths = meta.device_seq_lens[:n].long()
        visible = lengths[:, None] + torch.arange(-width, 0, device=lengths.device)
        visible.masked_fill_(meta.slot_mapping[: n * width].view(n, width) < 0, -1)
        ends = visible.amax(dim=1) + 1
        history = torch.minimum(lengths - width, ends)
        meta.eager_geometry = visible, ends, history
    visible, ends, history = meta.eager_geometry
    if layer.indexer is not None:
        tables = meta.block_table[:n]
        if layer.decode_index_pages is not None and any(meta.seed_history_reqs):
            from vllm_ascend.ops.triton.hy_v4_flash.indexpool_cache import seed_history

            if meta.eager_flags is None:
                flags = torch.tensor(meta.seed_history_reqs, dtype=torch.int32, device="cpu", pin_memory=True)
                meta.eager_flags = flags.to(cache.device, non_blocking=True)
            seed_history(
                cache,
                layer.decode_index_pages,
                tables,
                history,
                meta.eager_flags,
                block_size,
                0,
                layer.indexer.ratio,
                scales=layer.decode_index_scales,
            )
        _update_decode_pool_batched(layer, cache, tables, block_size, ends, width, position_ndim, history_len=history)
    if layer.indexer is None:
        window = min(layer.window, layer.max_model_len)
        if meta.eager_window is None or meta.eager_window.shape[-1] != window:
            meta.eager_window = window_candidates(visible.flatten(), window).view(n, width, window)
        rows = None
        # Bound the temporary packed KV allocation to 32 full DFly verification requests.
        if n > 1 and n * width <= 32 * BATCH_VERIFY_MAX_QUERIES and _can_gather_decode_rows(layer, cache, dtype):
            rows = gather_compact_c8_packed_rows(
                cache, meta.block_table[:n], block_size, meta.eager_window.flatten(0, 1), queries_per_request=width
            )
        return _EagerDecodePlan(visible, ends, meta.eager_window, rows)
    return _EagerDecodePlan(visible, ends)


def _attend_decode_request(
    layer,
    meta,
    request,
    host_bound: int,
    cache,
    block_size,
    query,
    wv,
    out,
    index_query,
    index_weight,
    position_ndim,
    *,
    plan=None,
):
    start, stop = meta.query_start_loc[request : request + 2]
    count = stop - start
    table = meta.block_table[request]
    prompt_cpu = getattr(meta, "eager_prompt_tokens_cpu", None)
    query_rows = getattr(meta, "eager_query_rows", ())
    dynamic = request < len(query_rows)
    if dynamic:
        token_ids, live = query_rows[request]
        query = query.index_select(0, token_ids)
        if index_query is not None:
            index_query = index_query.index_select(0, token_ids)
            index_weight = index_weight.index_select(0, token_ids)
        count = token_ids.numel()
        start, stop = 0, count

    def store(target, value):
        if dynamic:
            previous = target.index_select(0, token_ids)
            mask = live.view((-1,) + (1,) * (previous.ndim - 1))
            value = value.reshape_as(previous).to(previous.dtype)
            target.index_copy_(0, token_ids, torch.where(mask, value, previous))
        else:
            target[start:stop].copy_(value.reshape_as(target[start:stop]))

    device_end = None
    if plan is not None:
        visible, device_end = plan.visible[request], plan.ends[request : request + 1]
        host_bound = min(host_bound, layer.max_model_len)
    elif prompt_cpu is None:
        visible = torch.arange(host_bound - count, host_bound, device=query.device)
    else:
        # Keep Python shape decisions on the host. Never convert the corrected
        # device length to a Python scalar, including in min() or a branch.
        host_bound = min(host_bound, layer.max_model_len)
        device_end = meta.device_seq_lens[request : request + 1].long()
        visible = device_end + torch.arange(-count, 0, device=query.device)
        if dynamic:
            visible.masked_fill_(~live | (meta.slot_mapping.index_select(0, token_ids) < 0), -1)
        else:
            visible.masked_fill_(meta.slot_mapping[start:stop] < 0, -1)
        if layer.indexer is not None and layer.incremental_index_pool:
            history = device_end - (live.sum(0, keepdim=True) if dynamic else count)
            # Slots after the last live query must not close a group or
            # overwrite its scale. An entirely padded row has no history.
            device_end = visible.amax(0, keepdim=True) + 1
            history = torch.minimum(history, device_end)
            if layer.decode_index_pages is not None and meta.seed_history_reqs[request]:
                from vllm_ascend.ops.triton.hy_v4_flash.indexpool_cache import seed_history

                seed_history(
                    cache,
                    layer.decode_index_pages,
                    table.unsqueeze(0),
                    history.view(1),
                    device_end.new_ones(1, dtype=torch.int32),
                    block_size,
                    0,
                    layer.indexer.ratio,
                    scales=layer.decode_index_scales,
                )
            _update_decode_pool(layer, cache, table, block_size, device_end, count, position_ndim, history_len=history)
    if layer.indexer is None:
        selected = (
            plan.window[request]
            if plan is not None
            else window_candidates(visible, min(layer.window, layer.max_model_len))
        )
    elif (
        layer.decode_index_scales is not None
        and count <= PAGED_C8_MAX_QUERIES
        and (host_bound - 1) // layer.indexer.ratio > layer.indexer.budget
        and index_query.is_contiguous()
        and index_weight.is_contiguous()
    ):
        from vllm_ascend.ops.triton.hy_v4_flash.select_indexpool import select_pages

        selected = select_pages(
            index_query[start:stop],
            index_weight[start:stop],
            layer.decode_index_pages,
            table.unsqueeze(0),
            visible.unsqueeze(0),
            layer.max_model_len // layer.indexer.ratio,
            scales=layer.decode_index_scales,
            ratio=layer.indexer.ratio,
            budget=layer.indexer.budget,
        )[0]
        logger.info_once("HYV4 Flash uses paged C8 LightningIndexerV2 for Decode.")
    elif (host_bound - 1) // layer.indexer.ratio > layer.indexer.budget:
        ratio = layer.indexer.ratio
        pool = _read_decode_pool(
            layer,
            cache,
            table,
            block_size,
            host_bound,
            position_ndim,
            full_graph=False,
            device_end=device_end,
        )
        selected = _score_decode_pool(layer, index_query[start:stop], index_weight[start:stop], pool, visible)
        dense = _dense_decode_candidates(visible, selected.shape[-1])
        selected = torch.where((visible // ratio > layer.indexer.budget)[:, None], selected, dense)
    else:
        width = min(host_bound, (layer.indexer.budget + 1) * layer.indexer.ratio)
        selected = _dense_decode_candidates(visible, width)
    if layer.topk_snapshot is not None:
        store(layer.topk_snapshot[:, : selected.shape[-1]], selected)
    compact = None
    if count == 1 and selected.shape[-1] == 2048 and _can_use_single_query_compact_c8(layer, query):
        compact = _compact_c8_context(
            layer, query[start:stop], cache, table.unsqueeze(0), block_size, selected.unsqueeze(0)
        )
        if prompt_cpu is None or not meta.precise_decode_reqs or prompt_cpu[request] >= 2047:
            store(out, _head_bmm(compact, wv))
            return
        # The host bound may cross 2048 after a rejection. Only the device
        # knows whether the short-query or compact result is authoritative.
    if plan is not None and plan.rows is not None:
        packed = plan.rows
        rows = type(packed)(packed[0][start:stop], packed[1][start:stop])
    elif _can_gather_decode_rows(layer, cache, query.dtype):
        rows = gather_compact_c8_packed_rows(cache, table, block_size, selected)
    else:
        rows = layer._gather_attention_rows(cache, table, block_size, selected, mask_padding=True)
    context = mla_context(
        query[start:stop],
        selected,
        rows,
        layer.learnable_sink_param,
        layer.scale,
    )
    if compact is not None:
        context = torch.where(visible[:, None, None] >= 2047, compact, context)
    store(out, _head_bmm(context, wv))


def _forward_decode_graph(layer, meta, cache, block_size, hidden, q_c, positions, query, wv, out):
    seq_lens = meta.decode_seq_lens
    num_tokens = query.shape[0]
    num_queries = num_tokens // seq_lens.shape[0]
    if (
        getattr(layer, "flashmla_cache", None) is not None
        and meta.flashmla_request_slots is not None
        and 1 <= num_queries <= BATCH_VERIFY_MAX_QUERIES
        and query.dtype == torch.bfloat16
        and meta.block_table.dtype == torch.int32
        and layer.topk_snapshot is None
    ):
        from .flashmla import attend_window, window_plan

        plan = window_plan(layer, meta, num_tokens, query.device)
        context = attend_window(layer, meta, query, plan=plan)
        value = _head_bmm(context, wv)
        out[:num_tokens].copy_(value.reshape_as(out[:num_tokens]))
        out[:num_tokens].masked_fill_(plan.write_slots[:, None] < 0, 0)
        logger.info_once("HYV4 Flash uses public FlashMLA BAND attention with a persistent decode cache.")
        return
    geometry = {}
    if layer.use_pd_decode:
        # Cache only read-only tensors within this forward and stream.
        context = get_forward_context()
        stream = torch.npu.current_stream(query.device).npu_stream
        key: tuple[Any, ...] = (id(meta), num_tokens, query.device, stream)
        geometry = context.additional_kwargs.setdefault("hy4_decode_geometry", {}).setdefault(key, {})
        # Cache groups may have separate metadata for the same ordered batch of model positions.
        if layer.indexer is not None and "indexer_factors" not in geometry:
            batch_key = (positions.data_ptr(), positions.shape, positions.stride(), num_tokens, query.device, stream)
            geometry["indexer_factors"] = context.additional_kwargs.setdefault("hy4_indexer_factors", {}).setdefault(
                batch_key, {}
            )
    layout = geometry.get("logical")
    if layout is None:
        live = meta.slot_mapping[:num_tokens].view(-1, num_queries) >= 0
        seq_lens = seq_lens.long().masked_fill(~live[:, 0], 0)
        offsets = torch.arange(num_queries, device=query.device)
        logical = (seq_lens[:, None] - num_queries + offsets).masked_fill(~live, -1)
        layout = geometry["logical"] = (live, seq_lens, offsets, logical)
    else:
        logger.info_once("HYV4 Flash reuses Decode query geometry within a forward.")
    live, seq_lens, offsets, logical = layout
    snapshot = layer.topk_snapshot
    window = min(layer.window, layer.max_model_len)
    batch_size = seq_lens.shape[0]
    if (
        layer.use_pd_decode
        and layer.native_decode_attention
        and layer.use_fp8_cache
        and layer.indexer is None
        and num_queries == BATCH_VERIFY_MAX_QUERIES
        and window == 512
        and layer.local_heads == 64
        and query.dtype == torch.bfloat16
    ):
        if getattr(layer, "decode_data_fusions", False):
            from vllm_ascend.ops.triton.hy_v4_flash.c8_sparse_attention import window_c8_selection

            selected, metadata = window_c8_selection(logical, window)
        else:
            lane = torch.arange(window, device=query.device)
            lengths = (logical + 1).clamp(0, window)
            selected = (logical + 1 - window).clamp_min(0)[..., None] + lane
            selected.masked_fill_(lane >= lengths[..., None], -1)
            metadata = None
        context = _compact_c8_context(
            layer, query, cache, meta.block_table[:batch_size], block_size, selected, metadata
        )
        selected = selected.flatten(0, 1)
        value = _head_bmm(context, wv)
        out[:num_tokens].copy_(value.reshape_as(out[:num_tokens]))
        out[:num_tokens].masked_fill_(~live.reshape(-1, 1), 0)
        if snapshot is not None:
            snapshot[:num_tokens, :window].copy_(selected)
        logger.info_once("HYV4 Flash uses compact CANN C8 attention for sliding-window Decode.")
        return
    shared_positions = None
    if (
        layer.share_swa_c8_reads
        and layer.indexer is None
        and num_queries == BATCH_VERIFY_MAX_QUERIES
        and window == BATCH_VERIFY_SWA_SHAPE[1]
        and (layer.use_pd_decode or layer.local_heads == BATCH_VERIFY_SWA_SHAPE[0])
        and cache.shape[-1] % torch.int32.itemsize == 0
    ):
        key = ("window_positions", window)
        shared_positions = geometry.get(key)
        if shared_positions is None:
            # The union of consecutive windows has window + num_queries - 1 rows.
            history_offsets = torch.arange(1 - window - num_queries, 0, device=query.device)
            shared_positions = seq_lens[:, None] + history_offsets
            shared_positions.masked_fill_(shared_positions > logical.amax(dim=1, keepdim=True), -1)
            geometry[key] = shared_positions

    if shared_positions is not None and layer.use_pd_decode and layer.local_heads == 64 and query.shape[-1] == 576:
        logger.info_once("HYV4 Flash batches sliding-window Decode attention across requests.")
        if batch_size == 8:
            logger.info_once("HYV4 Flash batches sliding-window Decode attention for eight requests.")
        key = ("window_selection", window)
        selection = geometry.get(key)
        if selection is None:
            selected = window_candidates(logical.flatten(), window)
            window_rows = (offsets[:, None] + torch.arange(window, device=query.device)).flatten()
            selection = geometry[key] = (selected, window_rows)
        selected, window_rows = selection
        if snapshot is not None:
            snapshot[:num_tokens, :window].copy_(selected)
        direct_rows = _can_gather_decode_rows(layer, cache, query.dtype)
        if direct_rows:
            rows = empty_packed_c8_rows(num_tokens, window, query.device)
            from vllm_ascend.ops.triton.hy_v4_flash.c8_sparse_attention import gather_compact_c8_batch

            rows = gather_compact_c8_batch(
                cache, meta.block_table[:batch_size], block_size, selected, num_queries, output=rows
            )
        else:
            rows = torch.empty(
                (num_tokens, window, query.shape[-1]),
                dtype=torch.float32,
                device=query.device,
            )
            for request in range(batch_size):
                history = layer._gather_attention_rows(
                    cache,
                    meta.block_table[request],
                    block_size,
                    shared_positions[request],
                    mask_padding=True,
                )
                start = request * num_queries
                target = rows[start : start + num_queries].view(-1, rows.shape[-1])
                torch.index_select(history, 0, window_rows, out=target)
        layer._attend_decoded(query, selected, rows, wv, out[:num_tokens])
        out[:num_tokens].masked_fill_(~live.reshape(-1, 1), 0)
        return

    score_groups = (
        layer.indexer is not None
        and not getattr(layer, "_short_indexpool_capture", False)
        and layer.max_model_len > (layer.indexer.budget + 1) * layer.indexer.ratio
    )
    use_paged_pool = False
    page_scales = layer.decode_index_scales
    use_c8_pages = page_scales is not None and num_queries <= PAGED_C8_MAX_QUERIES
    if score_groups:
        index_query, index_weight = layer.indexer.encode_queries(
            hidden[:num_tokens],
            q_c[:num_tokens],
            positions[..., :num_tokens],
            full_graph=True,
            decode_factor_cache=(geometry, "query"),
        )
        use_paged_pool = (
            (use_c8_pages or (page_scales is None and layer.fuse_indexpool_select))
            and layer.incremental_index_pool
            and (layer.use_pd_decode or layer.local_heads == BATCH_VERIFY_SPARSE_SHAPE[0])
            and (
                use_c8_pages
                or (
                    num_queries,
                    layer.indexer.num_heads,
                    layer.indexer.ratio,
                    layer.indexer.budget,
                )
                == PAGED_POOL_DECODE_SHAPE
            )
            and meta.block_table.stride(-1) == 1
            and index_query.is_contiguous()
            and index_weight.is_contiguous()
        )
    single_query_compact = num_queries == 1 and _can_use_single_query_compact_c8(layer, query)
    batched_pool = use_paged_pool and layer.use_pd_decode and layer.ops is triton_ops
    batch_sparse = (
        batched_pool
        and layer.use_fp8_cache
        and cache.shape[-1] % torch.int32.itemsize == 0
        and layer.local_heads == 32
        and (num_queries == BATCH_VERIFY_MAX_QUERIES or single_query_compact)
        and query.shape[-1] == 576
        and (layer.indexer.budget + 1) * layer.indexer.ratio == 2048
    )
    if batch_sparse:
        logger.info_once("HYV4 Flash batches sparse Decode attention across requests.")
    refresh = getattr(layer, "pool_refresh", None)
    if refresh is not None and layer.decode_index_pages is not None:
        from vllm_ascend.ops.triton.hy_v4_flash.indexpool_cache import seed_history

        seed_history(
            cache,
            layer.decode_index_pages,
            meta.block_table,
            seq_lens,
            refresh,
            block_size,
            num_queries,
            layer.indexer.ratio,
            scales=page_scales,
        )
    use_pki = (
        batch_sparse
        and use_c8_pages
        and 1 <= batch_size <= 256
        and getattr(layer, "decode_data_fusions", False)
        and (snapshot is None or _can_write_pki_snapshot(snapshot, num_tokens))
        and supports_decode_pki(
            index_query,
            layer.decode_index_pages,
            meta.block_table,
            layer.max_model_len // layer.indexer.ratio,
            layer.indexer.ratio,
        )
    )
    batched_selected = None
    # Keep partial Decode batches on the paged path as requests finish and new ones arrive.
    # Only PKI extends the original batched selection shapes.
    if batched_pool and (use_pki or batch_size in (2, 4, 8)):
        from vllm_ascend.ops.triton.hy_v4_flash.select_indexpool import prepare_paged_indexpool_selection, select_pages

        logger.info_once("HYV4 Flash batches Decode IndexPool selection across requests.")
        if batch_size == 8:
            logger.info_once("HYV4 Flash batches Decode IndexPool selection for eight requests.")
        ratio = layer.indexer.ratio
        budget = layer.indexer.budget
        max_groups = layer.max_model_len // ratio
        if layer.decode_index_pages is not None:
            requests = slice(0, batch_size)
            _update_decode_pool_batched(
                layer,
                cache,
                meta.block_table[requests],
                block_size,
                seq_lens[requests],
                num_queries,
                positions.ndim,
                decode_factor_cache=(geometry, ("tail", requests.start, requests.stop)),
            )
            logger.info_once("HYV4 Flash batches Decode IndexPool tail key encoding.")
            slots = slice(requests.start * num_queries, requests.stop * num_queries)
            options = {}
            if use_c8_pages:
                state_key = (
                    "c8_paged_indexpool",
                    use_pki,
                    requests.start,
                    requests.stop,
                    max_groups,
                    layer.indexer.num_heads,
                    index_query.shape[-1],
                    ratio,
                    budget,
                )
                state = geometry.get(state_key)
                if state is None:
                    state = prepare_paged_indexpool_selection(
                        logical[requests],
                        max_groups,
                        quantized=True,
                        num_heads=layer.indexer.num_heads,
                        head_dim=index_query.shape[-1],
                        ratio=ratio,
                        budget=budget,
                        use_pki=use_pki,
                    )
                    geometry[state_key] = state
                options = {"scales": page_scales, "selection_state": state}
                if use_pki:
                    options["use_pki"] = True
                    if snapshot is not None:
                        # Write the same INT32 storage consumed by DFly and paged QSFA.
                        options["pki_out"] = snapshot[slots].view(-1, num_queries, 2048)
            batched_selected = select_pages(
                index_query[slots],
                index_weight[slots],
                layer.decode_index_pages,
                meta.block_table[requests],
                logical[requests],
                max_groups,
                ratio=ratio,
                budget=budget,
                fuse_postprocess=not use_c8_pages and getattr(layer, "decode_data_fusions", False),
                **options,
            )
            if use_pki and batch_size > 8:
                logger.info_once("HY4 uses full rank-local FlashInfer PoolKeyIndexer above eight Decode requests.")
            if use_pki:
                logger.info_once("HYV4 Flash uses paged FlashInfer PoolKeyIndexer for Decode.")
            elif use_c8_pages:
                logger.info_once("HYV4 Flash uses paged C8 LightningIndexerV2 for Decode.")
            else:
                logger.info_once("HYV4 Flash uses paged CANN LightningIndexerV2 for Decode verification.")
        else:
            scores = torch.empty((batch_size, num_queries, max_groups), dtype=torch.float32, device=query.device)
            for request in range(batch_size):
                start = request * num_queries
                stop = start + num_queries
                table = meta.block_table[request]
                _update_decode_pool(
                    layer,
                    cache,
                    table,
                    block_size,
                    seq_lens[request],
                    num_queries,
                    positions.ndim,
                    decode_factor_cache=(geometry, ("tail", request, request + 1)),
                )
                write_pool_scores(
                    index_query[start:stop],
                    index_weight[start:stop],
                    cache,
                    table,
                    logical[request],
                    block_size,
                    max_groups,
                    ratio,
                    budget,
                    scores[request],
                )
            batched_selected = select_pool_candidates(
                scores.flatten(0, 1), logical.flatten(), max_groups, ratio, budget
            ).view(batch_size, num_queries, -1)

    def select_request(request, start, stop, table, visible):
        ratio = layer.indexer.ratio
        budget = layer.indexer.budget
        # BF16 pages already contain the same authoritative pooled keys. Keep
        # one B1 scorer per request, including the original length convention.
        paged_bf16 = (
            use_paged_pool
            and isinstance(layer.decode_index_pages, torch.Tensor)
            and page_scales is None
            and layer.decode_index_pages.dtype == torch.bfloat16
        )
        pool = (
            layer.decode_index_pages
            if paged_bf16
            else _read_decode_pool(
                layer,
                cache,
                table,
                block_size,
                seq_lens[request],
                positions.ndim,
                decode_factor_cache=(geometry, ("history", request)),
            )
        )
        page_options = {"block_table": table} if paged_bf16 else {}
        selected = _score_decode_pool(
            layer,
            index_query[start:stop],
            index_weight[start:stop],
            pool,
            visible,
            geometry=geometry,
            request=request,
            **page_options,
        )
        candidate_key = ("dense_candidates", selected.shape[-1])
        dense = geometry.get(candidate_key)
        if dense is None:
            dense = _dense_decode_candidates(logical.flatten(), selected.shape[-1]).view(batch_size, num_queries, -1)
            geometry[candidate_key] = dense
        mask_key = ("sparse_candidate_rows", ratio, budget)
        sparse_rows = geometry.get(mask_key)
        if sparse_rows is None:
            sparse_rows = logical // ratio > budget
            geometry[mask_key] = sparse_rows
        return torch.where(sparse_rows[request, :, None], selected, dense[request])

    if batch_sparse and batched_selected is None:
        logger.info_once("HY4_CHECK_ROUTE per-request IndexPool select for remaining sizes")
        per_request = []
        for request in range(batch_size):
            start = request * num_queries
            stop = start + num_queries
            table = meta.block_table[request]
            visible = logical[request]
            _update_decode_pool(
                layer,
                cache,
                table,
                block_size,
                seq_lens[request],
                num_queries,
                positions.ndim,
                decode_factor_cache=(geometry, ("tail", request, request + 1)),
            )
            per_request.append(select_request(request, start, stop, table, visible))
        batched_selected = torch.stack(per_request)
    if batch_sparse:
        selected = cast(torch.Tensor, batched_selected)
        if not use_pki and snapshot is not None:
            snapshot[:num_tokens, : selected.shape[-1]].copy_(selected.flatten(0, 1))
        tables = meta.block_table[:batch_size]
        context = None
        if getattr(layer, "use_paged_qsfa", False):
            context = layer.attend_paged_c8(query, cache, tables, block_size, selected)
        if context is None:
            context = _compact_c8_context(layer, query, cache, tables, block_size, selected, preserve_gaps=use_pki)
        value = _head_bmm(context, wv)
        out[:num_tokens].copy_(value.reshape_as(out[:num_tokens]))
        return
    compact_sparse = (
        layer.use_pd_decode
        and layer.native_decode_attention
        and layer.use_fp8_cache
        and layer.indexer is not None
        and query.dtype == torch.bfloat16
        and layer.local_heads == 32
        and (num_queries == BATCH_VERIFY_MAX_QUERIES or single_query_compact)
    )
    for request in range(seq_lens.shape[0]):
        start = request * num_queries
        stop = start + num_queries
        table = meta.block_table[request]
        visible = logical[request]
        if layer.indexer is None:
            candidate_key = ("window_candidates", window)
            candidates = geometry.get(candidate_key)
            if candidates is None:
                candidates = window_candidates(logical.flatten(), window).view(batch_size, num_queries, -1)
                geometry[candidate_key] = candidates
            selected = candidates[request]
        else:
            if layer.incremental_index_pool and batched_selected is None:
                _update_decode_pool(
                    layer,
                    cache,
                    table,
                    block_size,
                    seq_lens[request],
                    num_queries,
                    positions.ndim,
                    decode_factor_cache=(geometry, ("tail", request, request + 1)),
                )
            if batched_selected is not None:
                selected = batched_selected[request]
            elif score_groups:
                selected = select_request(request, start, stop, table, visible)
            else:
                width = min(
                    layer.max_model_len,
                    (layer.indexer.budget + 1) * layer.indexer.ratio,
                )
                candidate_key = ("dense_candidates", width)
                candidates = geometry.get(candidate_key)
                if candidates is None:
                    candidates = _dense_decode_candidates(logical.flatten(), width).view(batch_size, num_queries, -1)
                    geometry[candidate_key] = candidates
                selected = candidates[request]
        if snapshot is not None:
            snapshot[start:stop, : selected.shape[-1]].copy_(selected)
        if compact_sparse and selected.shape[-1] == 2048:
            from vllm_ascend.ops.triton.hy_v4_flash.attention_ops import attend_compact_c8

            if getattr(layer, "decode_data_fusions", False):
                from vllm_ascend.ops.triton.hy_v4_flash.gather_paged_field import gather_packed_c8_rows

                packed = gather_packed_c8_rows(cache, table, block_size, selected)
            else:
                packed = layer._gather(cache, table, block_size, selected.clamp_min(0), slice(C8_ROW_BYTES))
            context = attend_compact_c8(
                query[start:stop],
                packed,
                selected,
                layer.learnable_sink_param,
                layer.scale,
                fuse_metadata=getattr(layer, "decode_data_fusions", False),
            )
            value = _head_bmm(context, wv)
            out[start:stop].copy_(value.reshape_as(out[start:stop]))
            logger.info_once("HYV4 Flash uses compact CANN C8 attention for sparse Decode.")
            continue
        q = query[start:stop]
        if _can_gather_decode_rows(layer, cache, q.dtype):
            rows = gather_compact_c8_packed_rows(cache, table, block_size, selected)
        elif shared_positions is None:
            rows = layer._gather_attention_rows(cache, table, block_size, selected, mask_padding=True)
        else:
            history = layer._gather_attention_rows(
                cache,
                table,
                block_size,
                shared_positions[request],
                mask_padding=True,
            )
            rows = history.unfold(0, window, 1).transpose(1, 2)
        layer._attend_decoded(
            q,
            selected,
            rows,
            wv,
            out[start:stop],
        )
    if shared_positions is not None:
        # Inactive queries may overlap live KV rows in the unfolded view.
        out[:num_tokens].masked_fill_(~live.reshape(-1, 1), 0)


def _dense_decode_candidates(visible, width):
    history = torch.arange(width, device=visible.device).expand(visible.shape[0], -1)
    return history.masked_fill(history > visible[:, None], -1)


def _update_decode_pool(
    layer, cache, table, block_size, seq_len, num_queries, position_ndim, *, decode_factor_cache=None, history_len=None
):
    ratio = layer.indexer.ratio
    first = (seq_len - num_queries if history_len is None else history_len).clamp_min(0) // ratio
    end = seq_len // ratio
    # A width-q decode can close at most ceil(q / ratio) groups.
    width = ((num_queries + ratio - 1) // ratio) * ratio
    history = first * ratio + torch.arange(width, device=seq_len.device)
    history = history.masked_fill(history >= end * ratio, 0)
    raw, key_pos = layer._read_index_rows(cache, table, block_size, history, position_ndim)
    keys = layer.indexer.encode_keys(
        raw, key_pos, full_graph=history_len is None, decode_factor_cache=decode_factor_cache
    )
    _write_decode_pool(layer, cache, table, keys, first, end, block_size)


def _update_decode_pool_batched(
    layer,
    cache,
    tables,
    block_size,
    seq_lens,
    num_queries,
    position_ndim,
    *,
    decode_factor_cache=None,
    history_len=None,
):
    ratio = layer.indexer.ratio
    first = (seq_lens - num_queries if history_len is None else history_len).clamp_min(0) // ratio
    end = seq_lens // ratio
    groups_per_request = (num_queries + ratio - 1) // ratio
    width = groups_per_request * ratio
    history = first[:, None] * ratio + torch.arange(width, device=seq_lens.device)
    history = history.masked_fill(history >= end[:, None] * ratio, 0)
    raw, key_pos = layer._read_index_rows(cache, tables, block_size, history, position_ndim)
    keys = layer.indexer.encode_keys(
        raw, key_pos, full_graph=history_len is None, decode_factor_cache=decode_factor_cache
    )
    keys = keys.reshape(tables.shape[0], groups_per_request, -1)
    if getattr(layer, "decode_index_scales", None) is not None and layer.ops is triton_ops and keys.is_contiguous():
        from vllm_ascend.ops.triton.hy_v4_flash.indexpool_cache import copy_pool_keys_batched

        logger.info_once("HY4 batched pool writes active")
        copy_pool_keys_batched(
            cache, tables, keys, first, end, block_size, ratio, layer.decode_index_pages, layer.decode_index_scales
        )
        return
    # Requests can share physical pages. Keep the original order of page writes.
    for request in range(tables.shape[0]):
        _write_decode_pool(layer, cache, tables[request], keys[request], first[request], end[request], block_size)


def _write_decode_pool(layer, cache, table, keys, first, end, block_size):
    ratio = layer.indexer.ratio
    scales = layer.decode_index_scales
    sidecar = {"c8_pages": (layer.decode_index_pages, scales)} if scales is not None else {}
    layer.ops.copy_pool_keys(cache, table, keys, first, block_size, ratio, write=True, end_group=end, **sidecar)
    if layer.decode_index_pages is not None and scales is None:
        from vllm_ascend.ops.triton.hy_v4_flash.indexpool_cache import write_pages

        write_pages(keys, layer.decode_index_pages, table, first, end, block_size)


def _read_decode_pool(
    layer,
    cache,
    table,
    block_size,
    seq_len,
    position_ndim,
    *,
    full_graph=True,
    decode_factor_cache=None,
    device_end=None,
):
    ratio = layer.indexer.ratio
    end = (seq_len if device_end is None else device_end) // ratio
    groups = (layer.max_model_len if full_graph else seq_len) // ratio
    bounded = full_graph or device_end is not None
    if layer.incremental_index_pool:
        keys = torch.empty(
            (groups, INDEX_DIM),
            dtype=torch.bfloat16 if getattr(layer, "decode_data_fusions", False) else torch.float32,
            device=cache.device,
        )
        layer.ops.copy_pool_keys(
            cache, table, keys, 0, block_size, ratio, write=False, end_group=end if bounded else None
        )
        return keys
    history = torch.arange(groups * ratio, device=cache.device)
    if bounded:
        history = history.masked_fill(history >= end * ratio, 0)
    raw, key_pos = layer._read_index_rows(cache, table, block_size, history, position_ndim)
    return layer.indexer.encode_keys(raw, key_pos, full_graph=full_graph, decode_factor_cache=decode_factor_cache)


def _score_decode_pool(layer, query, weights, pool, visible, *, geometry=None, request=None, block_table=None):
    ratio = layer.indexer.ratio
    budget = layer.indexer.budget
    # The contiguous BF16 CANN adapter uses fixed IndexPool metadata.
    if (layer.indexer.num_heads, ratio, budget) != PAGED_POOL_DECODE_SHAPE[1:]:
        return sparse_candidates(query.float(), weights.float(), pool.float(), visible, ratio, budget)

    selection_state = None
    paged = block_table is not None
    pool_rows = layer.max_model_len // ratio if paged else pool.shape[0]
    if geometry is not None:
        selection_key = ("indexpool_selection", request, query.shape[0], pool_rows, paged)
        selection_state = geometry.get(selection_key)
        if selection_state is None:
            prepare_options = {"paged": True} if paged else {}
            selection_state = prepare_indexpool_selection(visible, query.shape[0], pool_rows, **prepare_options)
            geometry[selection_key] = selection_state
    page_options = {"block_table": block_table, "max_groups": pool_rows} if paged else {}
    return native_indexpool_select(
        query,
        weights,
        pool,
        visible,
        selection_state,
        fuse_postprocess=getattr(layer, "decode_data_fusions", False),
        **page_options,
    )


def _can_gather_decode_rows(layer, cache, output_dtype):
    return (
        getattr(layer, "decode_data_fusions", False)
        and layer.fuse_c8_qk
        and output_dtype == torch.bfloat16
        and cache.is_contiguous()
        and cache.shape[-1] % torch.int32.itemsize == 0
        and cache.storage_offset() % torch.int32.itemsize == 0
    )
