# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Eager Prefill and Decode request execution."""

from functools import partial

import torch
from vllm.triton_utils import HAS_TRITON

from vllm_ascend.device.device_config import get_ascend_device_type
from vllm_ascend.device.hardware import AscendDeviceType
from vllm_ascend.hisparse.c8 import C8_ROW_BYTES
from vllm_ascend.logger import init_logger_ascend
from vllm_ascend.utils import attention_calculation_stream, npu_stream_switch

from . import attention_ops as triton_ops
from .attention_ops import (
    BATCH_VERIFY_MAX_QUERIES,
    BATCH_VERIFY_SPARSE_SHAPE,
    BATCH_VERIFY_SWA_SHAPE,
    MAX_FUSED_C8_READ_ROWS,
    QUERY_CHUNK,
    _head_bmm,
    is_prefill_batch,
    logical_positions,
    reuse_prefill_metadata,
    window_candidates,
)
from .cache import copy_paged_cache_lanes, supports_c8_qk_heads, supports_paged_cache_copy
from .indexer import INDEX_DIM, sparse_candidates

logger = init_logger_ascend(__name__)


class EagerAttentionMixin:
    """Eager Prefill and Decode request execution."""

    def _select_sparse_prefill_fallback(
        self,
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
        select_candidates = sparse_candidates
        if use_cann_sparse:
            from .indexer_prefill import select_partial_prefill_pool

            select_candidates = select_partial_prefill_pool
        if use_cann_sparse or can_store_bf16:
            q_index = q_index.float()
        selected = select_candidates(
            q_index,
            w_index,
            score_pool,
            logical,
            self.indexer.ratio,
            self.indexer.budget,
        )
        if use_cann_sparse and first_position >= self.indexer.budget * self.indexer.ratio:
            # LightningIndexer emits int32. Cast just the fallback rows so
            # the mixed batch stays int32 through concatenation and CANN.
            selected = selected.to(torch.int32)
        return selected, fallback_pool

    def _write_early_prefill_windows(
        self, prefill_query, shared_kv, first_position, history_start, seq_len, start, dtype, wv, write_output
    ):
        from .prefill_ops import attend_window_chunks

        early_contexts = attend_window_chunks(
            prefill_query,
            shared_kv,
            first_position,
            history_start,
            min(self.window, seq_len),
            self.learnable_sink_param,
            self.scale,
            self.latent_dim,
            QUERY_CHUNK,
            dtype,
        )
        for offset, context in early_contexts:
            lo = start + offset
            write_output(lo, lo + context.size(0), _head_bmm(context, wv))

    def _attend_prefill_window_tail(
        self, query, cache, block_table, block_size, seq_len, loop_stop, stop, snapshot, wv
    ):
        context = self.ops.attend_c8_window(
            query[loop_stop:stop],
            cache,
            block_table,
            block_size,
            seq_len,
            self.learnable_sink_param,
            self.scale,
            window=self.window,
            allow_wide_queries=self.fuse_c8_prefill_window,
        )
        if snapshot is not None:
            logical = torch.arange(seq_len - (stop - loop_stop), seq_len, device=query.device)
            snapshot[loop_stop:stop, : self.window].copy_(window_candidates(logical, self.window))
        return _head_bmm(context, wv)

    def _needs_index_scores(self, seq_len):
        return self.indexer is not None and (seq_len - 1) // self.indexer.ratio > self.indexer.budget

    def _encode_eager_index_queries(self, meta, cache, hidden, q_c, positions, query, all_prefill, *, projected=None):
        if self.indexer is None or not any(self._needs_index_scores(length) for length in meta.seq_lens):
            return None, None, False
        count = meta.query_start_loc[-1] if projected is not None else query.shape[0]
        inputs = (hidden[:count], q_c[:count], positions[..., :count])
        if not all_prefill:
            query_rows, weights = self.indexer.encode_queries(*inputs)
            return query_rows, weights, False
        # E4M3 bins with power-of-two scales are exactly representable in BF16.
        store_bf16 = (
            self.fuse_c8_qk
            and query.dtype == torch.bfloat16
            and cache.dtype == torch.uint8
            and any(
                stop - start >= QUERY_CHUNK
                and seq_len - (stop - start) >= (self.indexer.budget + 1) * self.indexer.ratio
                for seq_len, start, stop in zip(meta.seq_lens, meta.query_start_loc, meta.query_start_loc[1:])
            )
        )
        query_rows, weights = self.indexer.encode_queries(
            *inputs,
            shared_positions=positions,
            output_dtype=torch.bfloat16 if store_bf16 else torch.float32,
            projected=projected,
        )
        return query_rows, weights, store_bf16

    def _window_suffix_start(self, query, cache, block_table, start, stop, seq_len, is_prefill):
        num_queries = stop - start
        if (
            self.fuse_c8_prefill_window
            and is_prefill
            and self.indexer is None
            and self.window == 512
            and query.device.type == "npu"
            and query.dtype == torch.bfloat16
            and query.is_contiguous()
            and cache.dtype == torch.uint8
            and cache.is_contiguous()
            and block_table.is_contiguous()
        ):
            early = max(0, self.window - 1 - (seq_len - num_queries))
            early = ((early + QUERY_CHUNK - 1) // QUERY_CHUNK) * QUERY_CHUNK
            if num_queries - early >= QUERY_CHUNK:
                return start + early
        return stop

    def _attend_eager(
        self,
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
        parts = [] if reuse_output else None

        def write_output(start, stop, value):
            value = value.reshape_as(out[start:stop])
            if parts is None:
                out[start:stop].copy_(value)
            else:
                parts.append((start, stop, value))

        snapshot = self.topk_snapshot
        all_prefill = self.use_cann_prefill and is_prefill_batch(meta)
        index_query, index_weight, can_store_bf16 = self._encode_eager_index_queries(
            meta, cache, hidden, q_c, positions, query, all_prefill, projected=index_projections
        )
        for i, seq_len in enumerate(meta.seq_lens):
            start, stop = meta.query_start_loc[i : i + 2]
            if start == stop:
                continue
            if getattr(self, "native_decode_attention", False) and meta.prefill_reqs and not meta.prefill_reqs[i]:
                self._attend_decode_request(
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
                )
                continue
            num_queries = stop - start
            verify = num_queries > 1 and bool(meta.precise_decode_reqs and meta.precise_decode_reqs[i])
            batch_verify = (
                self.batch_verify_attention
                and verify
                and num_queries <= BATCH_VERIFY_MAX_QUERIES
                and query.device.type == "npu"
            )
            is_prefill = not verify and bool(meta.prefill_reqs and meta.prefill_reqs[i])
            block_table = meta.block_table[i]
            may_score_groups = index_query is not None and self._needs_index_scores(seq_len)
            pooled_history = None
            fallback_pool = None
            if may_score_groups:
                if self.incremental_index_pool:
                    ratio = self.indexer.ratio
                    groups = seq_len // ratio
                    if (
                        is_prefill
                        and self.use_cann_prefill
                        and cache.device.type == "npu"
                        and cache.dtype == torch.uint8
                        and cache.is_contiguous()
                        and block_table.dtype in (torch.int32, torch.int64)
                        and block_table.is_contiguous()
                        and block_size == 64
                        and ratio == 4
                    ):
                        pooled_history = self.ops.read_prefill_pool(cache, block_table, groups, block_size, ratio)
                    else:
                        pooled_history = torch.empty((groups, INDEX_DIM), dtype=torch.float32, device=hidden.device)
                        self.ops.copy_pool_keys(cache, block_table, pooled_history, 0, block_size, ratio, write=False)
                else:
                    history = torch.arange(seq_len, device=hidden.device)
                    raw_keys, key_pos = self._read_index_rows(cache, block_table, block_size, history, positions.ndim)
            loop_stop = self._window_suffix_start(query, cache, block_table, start, stop, seq_len, is_prefill)
            reuse_window = is_prefill and self.indexer is None and num_queries > QUERY_CHUNK and loop_stop > start
            batch_early_window = (
                reuse_window
                and loop_stop - start > QUERY_CHUNK
                and snapshot is None
                and query.device.type == "npu"
                and query.dtype == torch.bfloat16
                and query.is_contiguous()
                and cache.dtype == torch.uint8
                and self.fuse_prefill_causal_prefix
            )
            fuse_sparse_prefill = (
                is_prefill
                and may_score_groups
                and query.device.type == "npu"
                and self.fuse_c8_qk
                and query.dtype == torch.bfloat16
                and query.is_contiguous()
                and cache.dtype == torch.uint8
                and cache.is_contiguous()
                and cache.shape[-1] % 4 == 0
                and block_table.is_contiguous()
                and (query.shape[1] > 0 if self.use_cann_prefill else supports_c8_qk_heads(query.shape[1]))
            )
            use_cann_sparse = self.use_cann_prefill and fuse_sparse_prefill
            prefill_c8_v2_rows = []
            history_start = max(0, seq_len - num_queries + 1 - self.window) if self.indexer is None else 0
            shared_kv = None
            if (
                reuse_window
                or verify
                and (not may_score_groups or seq_len <= (stop - start) * self.indexer.ratio * (self.indexer.budget + 1))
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
                    and self.use_cann_prefill
                    and self.use_fp8_cache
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
                    shared_kv = self._gather_attention_rows(cache, block_table, block_size, shared_positions)
            prefill_query = query[start:loop_stop].float() if reuse_window else None
            first_position = seq_len - num_queries
            end_position = seq_len - (stop - loop_stop)
            if use_cann_sparse:
                prefill_logical = logical_positions(first_position, end_position, hidden.device)
            elif reuse_window and not batch_early_window:
                prefill_logical = torch.arange(first_position, end_position, device=hidden.device)
            else:
                prefill_logical = None
            if (
                batch_verify
                and self.indexer is None
                and (self.local_heads, self.window) == BATCH_VERIFY_SWA_SHAPE
                and seq_len - num_queries + 1 >= self.window
            ):
                # Every query has a complete window, one row wider in history
                # than the preceding query. Use overlapping views of the gather.
                selected = shared_positions.unfold(0, self.window, 1)
                kv_selected = shared_kv.unfold(0, self.window, 1).transpose(1, 2)
                if snapshot is not None:
                    snapshot[start:stop, : self.window].copy_(selected)
                value = self._attend_decoded(query[start:stop], selected, kv_selected, wv, token_start=start)
                write_output(start, stop, value)
                continue
            batch_sparse = (
                batch_verify
                and may_score_groups
                and (seq_len - num_queries) // self.indexer.ratio > self.indexer.budget
                and (self.local_heads, (self.indexer.budget + 1) * self.indexer.ratio) == BATCH_VERIFY_SPARSE_SHAPE
                and cache.shape[-1] % 4 == 0
            )
            candidate_rows = []
            # Match the candidate and reduction widths of a single-token decode
            # for each verification query. Keep the batched projection and MoE.
            cached_groups = -1
            li_cache = None
            li_c8_pool = None
            li_tail = None
            processed_until = start
            if batch_early_window:
                self._write_early_prefill_windows(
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
            early_fusion = (
                self.fuse_prefill_causal_prefix and is_prefill and snapshot is None and query.device.type == "npu"
            )
            if early_fusion and use_cann_sparse:
                from .indexer_prefill import build_full_recall_rows

                history_budget = self.indexer.budget
                ratio = self.indexer.ratio
                first = seq_len - num_queries
                full_recall_end = (history_budget + 1) * ratio
                full_recall_rows = max(0, min(loop_stop - start, full_recall_end - first))
                if full_recall_rows != loop_stop - start:
                    # Preserve the original 16-row groups at the LI boundary.
                    full_recall_rows = full_recall_rows // chunk * chunk
                if full_recall_rows:
                    dtype = torch.int32 if first >= history_budget * ratio else torch.int64
                    selected = reuse_prefill_metadata(
                        query.device,
                        ("full_recall", first, full_recall_rows, history_budget, ratio, dtype),
                        partial(
                            build_full_recall_rows,
                            first,
                            full_recall_rows,
                            history_budget,
                            ratio,
                            query.device,
                            dtype,
                        ),
                    )
                    prefill_c8_v2_rows.append(selected)
                    processed_until += full_recall_rows
            packed_pages = None
            if (
                use_cann_sparse
                and all_prefill
                and processed_until < loop_stop
                and first_position >= (self.indexer.budget + 1) * self.indexer.ratio
                and supports_paged_cache_copy(cache, block_table, block_size)
            ):
                num_pages = (seq_len + block_size - 1) // block_size
                if 0 < num_pages <= block_table.numel():
                    # The current step's KV write runs on main. The pack can
                    # overlap index selection once its source pages are ready.
                    compute_stream = torch.npu.current_stream(cache.device)
                    copy_stream = attention_calculation_stream()
                    copy_stream.wait_stream(compute_stream)
                    with npu_stream_switch(copy_stream, enabled=True):
                        cache.record_stream(copy_stream)
                        block_table.record_stream(copy_stream)
                        packed_pages = copy_paged_cache_lanes(
                            cache, block_table, num_pages * block_size, 0, C8_ROW_BYTES
                        )

            for lo in range(processed_until, loop_stop, chunk):
                if lo < processed_until:
                    continue
                hi = min(lo + chunk, loop_stop)
                visible_len = seq_len - (stop - hi)
                history_len = visible_len if verify else seq_len
                score_groups = may_score_groups and (history_len - 1) // self.indexer.ratio > self.indexer.budget
                scores = None
                if shared_kv is not None and not score_groups and not reuse_window:
                    first = max(0, visible_len - self.window) if self.indexer is None else 0
                    selected_slice = slice(first - history_start, visible_len - history_start)
                    selected = shared_positions[selected_slice].unsqueeze(0)
                    kv_selected = shared_kv[selected_slice].unsqueeze(0)
                else:
                    logical = (
                        prefill_logical[lo - start : hi - start]
                        if prefill_logical is not None
                        else torch.arange(visible_len - (hi - lo), visible_len, device=hidden.device)
                    )
                    if self.indexer is None:
                        selected = window_candidates(logical, min(self.window, history_len))
                    elif score_groups:
                        groups = history_len // self.indexer.ratio
                        if groups != cached_groups:
                            if pooled_history is not None:
                                pool = pooled_history[:groups]
                            else:
                                end = groups * self.indexer.ratio
                                pool = self.indexer.encode_keys(raw_keys[:end], key_pos[..., :end])
                            cached_groups = groups
                        q_index, w_index = index_query[lo:hi], index_weight[lo:hi]
                        if use_cann_sparse and self.li_prefill.eligible(
                            q_index,
                            w_index,
                            pool,
                            visible_len,
                            hi - lo,
                            self.indexer.ratio,
                            self.indexer.budget,
                        ):
                            if li_cache is None or li_cache.shape[0] != pool.shape[0]:
                                li_cache = pool.to(torch.bfloat16).contiguous()
                                li_c8_pool = None
                            if li_tail is None:
                                li_tail = reuse_prefill_metadata(
                                    hidden.device,
                                    ("li_tail", first_position, end_position),
                                    lambda prefill_logical=prefill_logical: self.li_prefill.prepare_tail(
                                        prefill_logical
                                    ),
                                )
                            # Full Prefill chunks share the same key pool. Only their causal lengths vary.
                            batch_rows = (
                                self.li_prefill.C8_BATCH_ROWS
                                if self.use_c8_prefill_li and all_prefill
                                else self.li_prefill.BATCH_ROWS
                            )
                            rows = min(batch_rows, (loop_stop - lo) // chunk * chunk)
                            if rows > chunk:
                                end = lo + rows
                                tail = li_tail[lo - start : end - start]
                                if self.use_c8_prefill_li and all_prefill and rows >= self.li_prefill.WIDE_SCORE_ROWS:
                                    if li_c8_pool is None:
                                        li_c8_pool = self.li_prefill.pack_c8_li_rows(li_cache)
                                    selected = self.li_prefill.select_many_c8(
                                        index_query[lo:end], index_weight[lo:end], li_c8_pool, visible_len, tail=tail
                                    )
                                    logger.info_once("HYV4 Prefill uses the CANN C8 Lightning Indexer.")
                                else:
                                    selected = self.li_prefill.select_many(
                                        index_query[lo:end],
                                        index_weight[lo:end],
                                        li_cache,
                                        visible_len,
                                        tail=tail,
                                        tp_shard=self.shard_prefill_li and all_prefill,
                                    )
                                prefill_c8_v2_rows.append(selected)
                                processed_until = end
                                continue
                            selected = self.li_prefill.select(
                                q_index,
                                w_index,
                                li_cache,
                                visible_len,
                                tail=li_tail[lo - start : hi - start],
                            )
                        else:
                            selected, fallback_pool = self._select_sparse_prefill_fallback(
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
                        prefill_c8_v2_rows.append(selected)
                        continue
                    if fuse_sparse_prefill:
                        scores, kv_selected = self.ops.gather_c8_qk(
                            query[lo:hi], cache, block_table, block_size, selected
                        )
                    elif shared_kv is None:
                        kv_selected = self._gather_attention_rows(cache, block_table, block_size, selected.clamp_min(0))
                    else:
                        valid_indices = (selected - history_start).clamp_min(0)
                        kv_selected = shared_kv.index_select(0, valid_indices.flatten()).view(*selected.shape, -1)
                if snapshot is not None:
                    snapshot[lo:hi, : selected.shape[-1]].copy_(selected)
                value = self._attend_decoded(
                    query[lo:hi],
                    selected,
                    kv_selected,
                    wv,
                    scores=scores,
                    query_fp32=prefill_query[lo - start : hi - start] if reuse_window else None,
                    fuse_prefill_logits=early_fusion and reuse_window,
                    token_start=lo,
                )
                write_output(lo, hi, value)
            if loop_stop < stop:
                value = self._attend_prefill_window_tail(
                    query, cache, block_table, block_size, seq_len, loop_stop, stop, snapshot, wv
                )
                write_output(loop_stop, stop, value)
                logger.info_once(
                    "HYV4 Prefill uses fused C8 sliding-window attention. "
                    "seq_len=%d prefill_queries=%d fused_queries=%d",
                    seq_len,
                    num_queries,
                    stop - loop_stop,
                )
            if prefill_c8_v2_rows:
                selected = (
                    prefill_c8_v2_rows[0] if len(prefill_c8_v2_rows) == 1 else torch.cat(prefill_c8_v2_rows, dim=0)
                )
                if packed_pages is not None:
                    compute_stream.wait_stream(copy_stream)
                    packed_pages.record_stream(compute_stream)
                context = self.ops.attend_c8_v2(
                    query[start:stop],
                    cache,
                    block_table,
                    block_size,
                    selected,
                    seq_len,
                    self.learnable_sink_param,
                    self.scale,
                    compact_prefix=max(
                        0,
                        min(
                            num_queries,
                            self.indexer.budget * self.indexer.ratio - (seq_len - num_queries),
                        ),
                    ),
                    packed_pages=packed_pages,
                    allow_wide_queries=all_prefill and self.fuse_c8_qk,
                )
                if snapshot is not None:
                    snapshot[start:stop, : selected.size(-1)].copy_(selected)
                value = _head_bmm(context, wv)
                write_output(start, stop, value)
                logger.info_once(
                    "HYV4 Prefill used aclnnKvQuantSparseFlashAttentionV2: queries=%d topk=%d seq_len=%d",
                    num_queries,
                    selected.size(-1),
                    seq_len,
                )
            if batch_sparse:
                selected = torch.cat(candidate_rows, dim=0)
                valid_indices = selected.clamp_min(0)
                if shared_kv is None:
                    kv_selected = self.ops.gather_c8_rows(cache, meta.block_table[i], block_size, valid_indices)
                else:
                    kv_selected = shared_kv.index_select(0, valid_indices.flatten()).view(*selected.shape, -1)
                if snapshot is not None:
                    snapshot[start:stop, : selected.shape[-1]].copy_(selected)
                value = self._attend_decoded(
                    query[start:stop], selected, kv_selected, wv, split_pv=True, token_start=start
                )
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
