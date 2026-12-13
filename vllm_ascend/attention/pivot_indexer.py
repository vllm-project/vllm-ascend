# SPDX-License-Identifier: Apache-2.0
"""Grouped PIVOT selection with fixed candidate budgets including the window.

Refine re-scores 4096 shared candidates per query. Reuse emits per-query rows
of width 2048 with causal local-window updates inside Coarse.
Both paths support BF16 grouped decode and positional prefill groups.
"""

from __future__ import annotations

import dataclasses
from types import SimpleNamespace
from typing import TYPE_CHECKING

import torch
import torch.nn.functional as F
from vllm.logger import logger
from vllm.utils.torch_utils import async_tensor_h2d

from vllm_ascend.ascend_config import PIVOT_MAX_GROUP_SIZE

if TYPE_CHECKING:
    from vllm.config import VllmConfig
    from vllm.v1.worker.gpu.input_batch import InputBatch

# Candidate budgets include the local window; Reuse emits the final sparse budget directly.
_COARSE_BUDGET = 4096
_REFINE_BUDGET = 2048
# PivotGeometry keeps a full request group dense below this history length.
_REUSE_MIN_HISTORY = 4095


class PivotDraftConfidence:
    """DSpark proposal weights by request slot and graph-stable verification weights."""

    def __init__(self, max_reqs: int, group_size: int, device: torch.device):
        self.group_size = group_size
        self.proposal = torch.zeros((max_reqs, group_size), dtype=torch.float32, device=device)
        self.weights = torch.zeros_like(self.proposal)
        # The final row is a zero-weight sentinel for requests without a proposal.
        self.missing_slot = max_reqs
        self.pending = torch.zeros((max_reqs + 1, group_size), dtype=torch.float32, device=device)
        self.pending_requests: dict[int, str] = {}
        self.uniform_ends = torch.arange(1, max_reqs + 1, dtype=torch.int32, device=device) * group_size

    def publish(self, confidence: torch.Tensor) -> None:
        proposal = self.proposal[: confidence.shape[0]]
        proposal[:, 1:].copy_(confidence)
        proposal[:, 1:].nan_to_num_(nan=1.0).clamp_(0, 1)
        # A nonzero anchor also marks the rows that contain a full proposal.
        proposal[:, 0].fill_(1)

    def store_proposal(self, batch: InputBatch) -> None:
        self.pending.index_copy_(0, batch.idx_mapping, self.proposal[: batch.num_reqs])
        self.pending_requests.update(zip(batch.idx_mapping_np.tolist(), batch.req_ids))

    def prepare_verification(self, batch: InputBatch, draft_tokens: dict[str, list[int]]) -> None:
        self.weights.zero_()
        indices = []
        for row, (slot, request) in enumerate(zip(batch.idx_mapping_np.tolist(), batch.req_ids)):
            owner = self.pending_requests.pop(slot, None)
            valid = (
                owner == request
                and not batch.is_prefilling_np[row]
                and batch.num_scheduled_tokens[row] == self.group_size
                and len(draft_tokens.get(request, ())) == self.group_size - 1
            )
            indices.append(slot if valid else self.missing_slot)
        if indices:
            device_indices = async_tensor_h2d(indices, dtype=torch.int64, device=self.pending.device)
            self.weights[: batch.num_reqs].copy_(self.pending.index_select(0, device_indices))

    def pool_query(self, query: torch.Tensor, query_ends: torch.Tensor, key_lengths: torch.Tensor) -> torch.Tensor:
        batch_size = query_ends.numel()
        groups = query.reshape(batch_size, self.group_size, *query.shape[1:])
        weights = self.weights[:batch_size]
        trailing_dims = (1,) * (query.ndim - 1)
        row_weights = weights.view(batch_size, self.group_size, *trailing_dims)
        norm = weights.sum(dim=1).clamp_min(1).view(batch_size, 1, *trailing_dims)
        proxy = (groups.float() * row_weights).sum(dim=1, keepdim=True) / norm
        # The unmodified kernel still takes the mean. Identical rows yield the
        # weighted proxy, while dense-prefix rows must keep their own queries.
        uniform = (query_ends == self.uniform_ends[:batch_size]).all()
        enabled = uniform & (weights[:, 0] > 0) & (key_lengths - self.group_size >= _REUSE_MIN_HISTORY)
        return torch.where(enabled.view(batch_size, 1, *trailing_dims), proxy.to(query.dtype), groups).reshape_as(query)


def get_pivot_draft_confidence(vllm_config: VllmConfig) -> PivotDraftConfidence | None:
    # The target and its shallow-copied draft config share this spec config.
    return getattr(vllm_config.speculative_config, "_pivot_draft_confidence", None)


def _request_counts(cum: torch.Tensor) -> torch.Tensor:
    """Per-request query-token counts from cumulative ends (query_start_loc[1:])."""
    starts = torch.cat([torch.zeros(1, dtype=cum.dtype, device=cum.device), cum[:-1]])
    return (cum - starts).to(torch.int64)


def build_prefill_geometry(
    cum,
    seq_lens,
    block_table,
    D,
    *,
    group_size,
    reuse: bool = False,
    cum_cpu=None,
    seq_lens_cpu=None,
):
    """Build positional groups for the prefill tail once per metadata step."""
    if group_size == 0:
        return None
    g = group_size
    device = block_table.device

    # Compute request counts and group sizes on CPU to avoid per-step D2H syncs.
    cum_host = cum_cpu.to(dtype=torch.int64) if cum_cpu is not None else cum.detach().to(device="cpu", dtype=torch.int64)
    seq_host = seq_lens_cpu.to(dtype=torch.int64) if seq_lens_cpu is not None else seq_lens.detach().to(device="cpu", dtype=torch.int64)
    if cum_host.shape[0] > seq_host.shape[0]:
        # query_start_loc_cpu has length num_reqs + 1 (leading 0); slice ends.
        cum_host = cum_host[1 : seq_host.shape[0] + 1]

    pre_req_host = cum_host > D
    if not bool(pre_req_host.any()):
        return None
    tail_cum_host = cum_host[pre_req_host] - D
    starts_host = torch.cat([torch.zeros(1, dtype=torch.int64), tail_cum_host[:-1]])
    tail_q_host = tail_cum_host - starts_host
    n_r_host = (tail_q_host + g - 1) // g
    P = int(n_r_host.sum().item())
    if P == 0:
        return None
    N_tail = int(tail_cum_host[-1].item())

    pre_req = pre_req_host.to(device=device, non_blocking=True)
    request_query_ends = tail_cum_host.to(device=device, dtype=torch.int32, non_blocking=True)
    request_seq_lens = seq_host[pre_req_host].to(device=device, dtype=torch.int32, non_blocking=True)
    request_block_table = block_table[pre_req]

    if reuse:
        return SimpleNamespace(
            g=g,
            N_tail=N_tail,
            aslq_refine=None,
            sequence_lengths=None,
            group_bt=None,
            request_query_ends=request_query_ends,
            request_seq_lens=request_seq_lens,
            request_block_table=request_block_table,
        )

    group_sizes_host = torch.full((P,), g, dtype=torch.int64)
    nonempty = n_r_host > 0
    group_sizes_host[n_r_host.cumsum(0)[nonempty] - 1] = (tail_q_host - (n_r_host - 1) * g)[nonempty]
    req_base_host = n_r_host.cumsum(0) - n_r_host
    L_r_host = seq_host[pre_req_host] - tail_q_host
    group_j_host = torch.arange(P, dtype=torch.int64) - torch.repeat_interleave(req_base_host, n_r_host)
    group_start_host = torch.repeat_interleave(L_r_host, n_r_host) + group_j_host * g

    n_r = n_r_host.to(device=device, non_blocking=True)
    aslq_refine = group_sizes_host.cumsum(0).to(device=device, dtype=torch.int32, non_blocking=True)
    sequence_lengths = (group_start_host + group_sizes_host).to(device=device, dtype=torch.int32, non_blocking=True)
    return SimpleNamespace(
        g=g,
        N_tail=N_tail,
        aslq_refine=aslq_refine,
        sequence_lengths=sequence_lengths,
        group_bt=request_block_table.repeat_interleave(n_r, dim=0),
        request_query_ends=request_query_ends,
        request_seq_lens=request_seq_lens,
        request_block_table=request_block_table,
    )


def _has_valid_decode_geometry(metadata, reuse):
    group = metadata.pivot_decode_g
    minimum_group = 1 if reuse else 2
    return (
        metadata.num_decodes > 0
        and group is not None
        and metadata.num_decodes * group == metadata.num_decode_tokens
        and minimum_group <= group <= PIVOT_MAX_GROUP_SIZE
    )


class PivotIndexer:
    """BF16 PIVOT selection using per-query refinement or causal reuse."""

    @staticmethod
    def select_topk(
        q_li: torch.Tensor,
        weights: torch.Tensor,
        key: torch.Tensor,
        attn_metadata,
        actual_seq_lengths_query: torch.Tensor,
        actual_seq_lengths_key: torch.Tensor,
        *,
        reuse: bool,
    ) -> torch.Tensor | None:
        """Decode-head topk_indices [D, 1, 2048]; None -> caller falls back
        to the native indexer. Geometry comes from metadata (host-only, zero
        D2H) -> FULL_DECODE_ONLY capturable."""
        cum = actual_seq_lengths_query  # [R], cumulative ends
        seq_lens = actual_seq_lengths_key  # [R], == L + g at indexer time
        if cum.shape[0] == 0:
            return None

        K = attn_metadata.num_decodes
        D = attn_metadata.num_decode_tokens
        g = attn_metadata.pivot_decode_g
        if not _has_valid_decode_geometry(attn_metadata, reuse):
            logger.warning_once(
                "PIVOT: decode head geometry K=%d D=%d g=%s is not a "
                "uniform grouped-decode segment; bailing the whole batch to "
                "the native indexer.",
                K,
                D,
                g,
            )
            return None

        cum = cum.to(dtype=torch.int32)
        seq_lens = seq_lens.to(dtype=torch.int32)

        query_lengths = cum[:K]
        key_lengths = seq_lens[:K]

        q_dq = q_li[:D]  # raw BF16 [D, H, Dh]
        confidence = attn_metadata.pivot_draft_confidence
        if reuse and confidence is not None and g == confidence.group_size:
            q_dq = confidence.pool_query(q_dq, query_lengths, key_lengths)

        # Pass the current KV lengths directly; the op derives the historical
        # prefix, group means, and window union itself.
        C, aslk_op = torch.ops._C_ascend.npu_indexer_coarse_screen(
            q_dq,
            weights[:D],
            key,
            actual_seq_lengths_query=query_lengths,
            actual_seq_lengths_key=key_lengths,
            block_table=attn_metadata.block_table[:K],
            coarse_count=_REFINE_BUDGET if reuse else _COARSE_BUDGET,
            has_window=1,
            group_size=g,
            proxy_mode=1,
            is_modify_localwindow=reuse,
        )

        if reuse:
            return C.unsqueeze(1)

        # Refine emits KV positions directly.
        topk_dec = torch.ops._C_ascend.npu_indexer_refine(
            q_dq,
            key,
            weights[:D],
            C,
            sequence_lengths=key_lengths,
            window_size=g,
            actual_seq_lengths_query=query_lengths,
            actual_seq_lengths_key=aslk_op,
            block_table=attn_metadata.block_table[:K],
            layout_query="TND",
            layout_key="PA_BSND",
            sparse_count=_REFINE_BUDGET,
        )
        return topk_dec

    @staticmethod
    def select_topk_prefill(
        q_li: torch.Tensor,
        weights: torch.Tensor,
        key: torch.Tensor,
        attn_metadata,
        prefill_tail_start: int,
        *,
        reuse: bool,
    ) -> torch.Tensor | None:
        """Prefill-tail topk_indices via prefill-PIVOT; None -> native
        fallback. Consumes the per-step geometry from
        metadata.pivot_prefill (build_prefill_geometry); prefill is always
        eager."""
        geo = attn_metadata.pivot_prefill
        min_group = 1 if reuse else 2
        if geo is None or not min_group <= geo.g <= PIVOT_MAX_GROUP_SIZE:
            return None
        D = prefill_tail_start

        # Only consume valid prefill tokens; skip the graph-padded tail.
        q_dq = q_li[D : D + geo.N_tail]
        w_t = weights[D : D + geo.N_tail]

        C, aslk_op = torch.ops._C_ascend.npu_indexer_coarse_screen(
            q_dq,
            w_t,
            key,
            actual_seq_lengths_query=geo.request_query_ends if reuse else geo.aslq_refine,
            actual_seq_lengths_key=geo.request_seq_lens if reuse else geo.sequence_lengths,
            block_table=geo.request_block_table if reuse else geo.group_bt,
            coarse_count=_REFINE_BUDGET if reuse else _COARSE_BUDGET,
            has_window=1,
            group_size=geo.g,
            proxy_mode=1,
            is_modify_localwindow=reuse,
        )
        if reuse:
            return C.unsqueeze(1)

        topk_pre = torch.ops._C_ascend.npu_indexer_refine(
            q_dq,
            key,
            w_t,
            C,
            sequence_lengths=geo.sequence_lengths,
            window_size=geo.g,
            actual_seq_lengths_query=geo.aslq_refine,
            actual_seq_lengths_key=aslk_op,
            block_table=geo.group_bt,
            layout_query="TND",
            layout_key="PA_BSND",
            sparse_count=_REFINE_BUDGET,
        )
        return topk_pre


def select_pivot(sfa_impl, query, weights, kv_cache, metadata, query_lengths, key_lengths):
    """Select PIVOT rows; None leaves the caller's native inputs unchanged."""
    if sfa_impl.enable_sparse_li_c8:
        return None
    pivot_config = metadata.pivot_config
    reuse = pivot_config.mode != "refine"
    decode_rows = metadata.num_decode_tokens
    prefill_rows = metadata.num_actual_tokens - decode_rows
    use_prefill_pivot = prefill_rows > 0 and pivot_config.prefill_group_size > 0
    use_decode_pivot = decode_rows > 0 and pivot_config.enable_decode
    if not use_decode_pivot and not use_prefill_pivot:
        return None

    # The indexer cache is a (k, scale) pair; the K view lives in slot 0.
    key = kv_cache[0]
    decode_indices = None
    if decode_rows:
        if use_decode_pivot:
            decode_indices = PivotIndexer.select_topk(
                query, weights, key, metadata, query_lengths, key_lengths, reuse=reuse
            )
        else:
            decode_indices = _native_indexer_segment(
                sfa_impl,
                query,
                weights,
                kv_cache,
                metadata,
                query_lengths,
                key_lengths,
                requests=slice(0, metadata.num_decodes),
                rows=slice(0, decode_rows),
            )
        if decode_indices is None:
            return None

    prefill_indices = None
    if prefill_rows:
        if use_prefill_pivot:
            prefill_indices = PivotIndexer.select_topk_prefill(
                query,
                weights,
                key,
                metadata,
                prefill_tail_start=decode_rows,
                reuse=reuse,
            )
        else:
            prefill_indices = _native_indexer_segment(
                sfa_impl,
                query,
                weights,
                kv_cache,
                metadata,
                query_lengths,
                key_lengths,
                requests=slice(metadata.num_decodes, None),
                rows=slice(decode_rows, metadata.num_actual_tokens),
            )
        if prefill_indices is None:
            return None

    if decode_indices is None:
        indices = prefill_indices
    elif prefill_indices is None:
        indices = decode_indices
    else:
        indices = torch.cat([decode_indices, prefill_indices], dim=0)
    return _apply_output_guards(indices, sfa_impl, query.shape[0], metadata.num_actual_tokens)


def _native_indexer_segment(
    sfa_impl, query, weights, kv_cache, metadata, query_lengths, key_lengths, *, requests, rows
):
    """Run the native BF16 indexer on a self-contained request segment."""
    from vllm_ascend.attention.indexer import INDEXER_K_CACHE_SLOT, INDEXER_SCALE_CACHE_SLOT
    from vllm_ascend.device.device_op import DeviceOperator

    segment_metadata = dataclasses.replace(metadata, block_table=metadata.block_table[requests])
    cumulative_lengths = query_lengths[requests]
    if rows.start:
        cumulative_lengths = cumulative_lengths - rows.start
    return DeviceOperator.indexer_select_post_process(
        query[rows],
        None,
        None,
        weights[rows],
        kv_cache,
        INDEXER_K_CACHE_SLOT,
        INDEXER_SCALE_CACHE_SLOT,
        segment_metadata,
        cumulative_lengths,
        key_lengths[requests],
        False,
        False,
        getattr(sfa_impl, "use_torch_npu_lightning_indexer", False),
        topk=sfa_impl.topk_tokens,
    )


def _native_topk(q_li, q_li_scale, weights, indexer, metadata, q_li_shape_ori=None):
    """Whole-batch native selection: the selector fallback, bypassing topk_selector to avoid recursion."""
    from vllm_ascend.attention.indexer import INDEXER_K_CACHE_SLOT, INDEXER_SCALE_CACHE_SLOT
    from vllm_ascend.device.device_op import DeviceOperator

    kv_cache = indexer.k_cache.kv_cache
    return DeviceOperator.indexer_select_post_process(
        q_li,
        q_li_scale,
        q_li_shape_ori,
        weights,
        kv_cache,
        INDEXER_K_CACHE_SLOT,
        INDEXER_SCALE_CACHE_SLOT,
        metadata,
        metadata.actual_seq_lengths_query,
        metadata.actual_seq_lengths_key,
        indexer.enable_sparse_li_c8,
        indexer.enable_sparse_li_c4,
        indexer.use_torch_npu_lightning_indexer,
        topk=indexer.topk_tokens,
    )


def pivot_topk_selector(q_li, weights, indexer, metadata, q_li_scale, q_li_shape_ori=None):
    """PIVOT selector attached to AscendSFAIndexerMetadata.topk_selector.

    The indexer returns directly when a topk_selector is present and never
    falls back to the native branch, so every rejection path here must call
    _native_topk explicitly, exactly once. Eager and graph paths share this
    function and never mutate metadata fields.
    """
    import vllm.envs as envs_vllm

    pivot_config = metadata.pivot_config
    if (
        q_li_scale is not None
        or getattr(indexer, "enable_sparse_li_c8", False)
        or getattr(indexer, "enable_sparse_li_c4", False)
        or getattr(indexer, "topk_tokens", 2048) != 2048
        or getattr(envs_vllm, "VLLM_BATCH_INVARIANT", False)
        or pivot_config is None
        or not pivot_config.enabled
        # The builder normally skips installing the selector for sharded/gather
        # batches; keep this guard so other metadata paths cannot bypass it.
        or getattr(metadata, "kv_gather_block_ids", None) is not None
    ):
        return _native_topk(q_li, q_li_scale, weights, indexer, metadata, q_li_shape_ori=q_li_shape_ori)

    kv_cache = indexer.k_cache.kv_cache
    indices = select_pivot(
        indexer,
        q_li,
        weights,
        kv_cache,
        metadata,
        metadata.cum_query_lens,
        metadata.seq_lens,
    )
    if indices is None:
        return _native_topk(q_li, q_li_scale, weights, indexer, metadata, q_li_shape_ori=q_li_shape_ori)
    return indices


def _apply_output_guards(topk_indices: torch.Tensor, sfa_impl, padded_rows: int, actual_rows: int) -> torch.Tensor:
    """Pad graph rows and index-cache columns with -1 in one operation."""
    row_padding = max(0, padded_rows - actual_rows)
    column_padding = 0
    if getattr(sfa_impl, "use_index_cache", False) and sfa_impl.topk_indices_buffer is not None:
        column_padding = max(0, sfa_impl.topk_indices_buffer.shape[-1] - topk_indices.shape[-1])
    if not row_padding and not column_padding:
        return topk_indices
    return F.pad(topk_indices, (0, column_padding, 0, 0, 0, row_padding), value=-1)
