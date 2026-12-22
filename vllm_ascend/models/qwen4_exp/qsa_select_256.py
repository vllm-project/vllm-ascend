# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Ascend project
"""Vectorized QSA indexer selection for indexer head_dim != 128 (dense Qwen4).

The CANN LightningIndexerV2 kernels hardcode HEAD_DIM=128, so the dense Qwen4
model (indexer_head_dim=256) falls back to a PyTorch reference implementation.
That reference is correct but has two problems:

* prefill: it loops over every query row in Python and re-gathers the compressed
  keys per row, so a 64k prompt performs 64k host iterations per indexer layer;
* decode: the host loop plus ``.tolist()`` syncs prevent ACL graph capture.

This module replaces it with two shapes-static paths that share one compact
contract (the existing Triton packer ``pack_qsa_group_indices_npu`` is reused
unchanged, including the optional fused main-KV store):

* prefill (``rows > requests``): group rows by request, gather the paged
  compressed keys *once per request*, then evaluate scores in row chunks with a
  single batched GEMM per query chunk and ``torch.topk``;
* decode (``rows <= requests``): gather the paged key table once, compute
  ``sum_h ReLU(q_h . k_g) / sqrt(D)`` with ``bmm`` and select groups with
  ``torch.topk``.  Every shape is static (``block_table`` width is fixed by
  ``max_model_len``) and no host value is read, so ACL graph can capture it.

Both paths keep the exact score definition of LightningIndexerV2:
``sum_h max(q_h . k_g, 0) / sqrt(head_dim)``.
"""

from __future__ import annotations

import os

import torch
from vllm.forward_context import get_forward_context, is_forward_context_available
from vllm.logger import init_logger

from vllm_ascend.ops.triton.qwen4_exp.qsa import pack_qsa_group_indices_npu

from .capabilities import use_qsa_hotpath
from .lightning_indexer import QSAIndexerMetadataProtocol, _tensor_storage_signature

logger = init_logger(__name__)

__all__ = ["qsa_select_paged_tokens_256"]

# Debug switch: force float32 dot products (bit-identical to the reference
# implementation, but much slower on Ascend because the cube unit runs fp32
# matmuls at a fraction of the bf16 rate).
_FP32_DOTS = os.environ.get("QSA256_FP32_DOTS", "0") == "1"

_NEG_INF = -1.0e30
_PREFILL_ROW_CHUNK = 1024
_PREFILL_PLAN_CACHE_KEY = "qsa_256_prefill_plan"


def _resolve_out(
    query: torch.Tensor,
    token_topk: int,
    compress_ratio: int,
    out: torch.Tensor | None,
    out_prefilled: bool,
) -> tuple[torch.Tensor, int, int]:
    rows = int(query.shape[0])
    hotpath = use_qsa_hotpath()
    block_topk = token_topk // compress_ratio
    packed_width = block_topk + compress_ratio - 1
    output_width = packed_width if hotpath else token_topk + compress_ratio - 1
    if out is None:
        out = torch.empty((rows, output_width), dtype=torch.int32, device=query.device)
        out_prefilled = False
    elif out.ndim != 2 or out.shape[0] < rows or out.shape[1] != output_width:
        raise ValueError("QSA selection output does not match the hardware buffer layout")
    if not hotpath and not out_prefilled:
        out.fill_(-1)
    return out, block_topk, packed_width


def _visible_groups(
    positions: torch.Tensor,
    seq_lens: torch.Tensor,
    token_to_req: torch.Tensor,
    requests: int,
    compress_ratio: int,
) -> torch.Tensor:
    valid = (token_to_req >= 0) & (token_to_req < requests)
    req = torch.where(valid, token_to_req, torch.zeros_like(token_to_req))
    seq = seq_lens[:requests][req]
    visible = torch.minimum((positions + 1) // compress_ratio, seq // compress_ratio)
    visible = torch.where(valid, visible, torch.zeros_like(visible))
    return visible.clamp_min(0)


def _topk_groups(scores: torch.Tensor, block_topk: int) -> torch.Tensor:
    width = int(scores.shape[-1])
    k = min(block_topk, width)
    index = torch.topk(scores, k, dim=1, largest=True).indices.to(torch.int32)
    if k < block_topk:
        pad = torch.full(
            (int(scores.shape[0]), block_topk - k),
            -1,
            dtype=index.dtype,
            device=scores.device,
        )
        index = torch.cat([index, pad], dim=1)
    return index


def _pack(
    groups: torch.Tensor,
    attn_metadata: QSAIndexerMetadataProtocol,
    token_topk: int,
    compress_ratio: int,
    out: torch.Tensor,
    packed_width: int,
    rows: int,
    pack_kwargs: dict,
) -> torch.Tensor:
    return pack_qsa_group_indices_npu(
        groups,
        attn_metadata.logical_positions[:rows],
        attn_metadata.seq_lens,
        attn_metadata.token_to_req[:rows],
        compress_ratio,
        token_topk,
        out[:rows, :packed_width],
        **pack_kwargs,
    )


def _decode_select_256(
    query: torch.Tensor,
    compressed_key_cache: torch.Tensor,
    attn_metadata: QSAIndexerMetadataProtocol,
    token_topk: int,
    compress_ratio: int,
    out: torch.Tensor,
    block_topk: int,
    packed_width: int,
    pack_kwargs: dict,
) -> torch.Tensor:
    rows, heads, head_dim = query.shape
    requests = int(attn_metadata.seq_lens.shape[0])
    block_table = attn_metadata.block_table[:requests]
    page_size = int(compressed_key_cache.shape[1])
    num_cache_pages = int(compressed_key_cache.shape[0])
    groups_per_req = int(block_table.shape[1]) * page_size
    if groups_per_req <= 0:
        return out

    token_to_req = attn_metadata.token_to_req[:rows]
    visible = _visible_groups(
        attn_metadata.logical_positions[:rows],
        attn_metadata.seq_lens,
        token_to_req,
        requests,
        compress_ratio,
    )

    # Gather the paged compressed keys once for the whole request batch.  Page
    # ids are clamped so padded block-table entries never form bad addresses;
    # their scores are masked below.
    pages = block_table.clamp(0, max(num_cache_pages - 1, 0))
    key_bytes = compressed_key_cache.reshape(num_cache_pages, page_size * head_dim)
    gathered = key_bytes[pages].reshape(requests, groups_per_req, head_dim)

    valid = (token_to_req >= 0) & (token_to_req < requests)
    req = torch.where(valid, token_to_req, torch.zeros_like(token_to_req)).long()
    keys = gathered.index_select(0, req)  # [rows, groups_per_req, head_dim]

    if _FP32_DOTS:
        scores = torch.matmul(query[:rows].float(), keys.transpose(1, 2).float())
    else:
        scores = torch.matmul(query[:rows], keys.transpose(1, 2))  # [rows, heads, groups]
    scores.relu_()
    scores = scores.sum(dim=1, dtype=torch.float32) / (head_dim**0.5)

    g = torch.arange(groups_per_req, device=query.device).unsqueeze(0)
    scores = scores.masked_fill(g >= visible.unsqueeze(1), _NEG_INF)

    groups_out = _topk_groups(scores, block_topk)
    groups_out = torch.where(
        groups_out < visible.unsqueeze(1), groups_out, torch.full_like(groups_out, -1)
    )
    return _pack(
        groups_out,
        attn_metadata,
        token_topk,
        compress_ratio,
        out,
        packed_width,
        rows,
        pack_kwargs,
    )


def _host_plan(
    attn_metadata: QSAIndexerMetadataProtocol,
    rows: int,
    requests: int,
    compress_ratio: int,
) -> list[tuple[int, int, int, int, int]]:
    """Return ``(request, row_start, row_end, max_visible, seq_len)`` per request.

    Computed once per forward: every indexer layer of the same forward shares
    the request tables, so only the first layer pays the host conversion.
    """
    positions = attn_metadata.logical_positions[:rows]
    token_to_req = attn_metadata.token_to_req[:rows]
    seq_lens = attn_metadata.seq_lens[:requests]
    context = get_forward_context() if is_forward_context_available() else None
    cache = None
    if context is not None:
        cache = context.additional_kwargs.setdefault(_PREFILL_PLAN_CACHE_KEY, {})
    key = (
        rows,
        requests,
        _tensor_storage_signature(positions),
        _tensor_storage_signature(token_to_req),
        _tensor_storage_signature(seq_lens),
    )
    plan = cache.get(key) if cache is not None else None
    if plan is not None:
        return plan

    t2r_cpu = token_to_req.tolist()
    pos_cpu = positions.tolist()
    seq_cpu = seq_lens.tolist()
    spans: dict[int, list[int]] = {}
    for row in range(rows):
        req = int(t2r_cpu[row])
        if 0 <= req < requests:
            span = spans.get(req)
            if span is None:
                spans[req] = [row, row + 1]
            else:
                span[1] = row + 1
    plan = []
    for req in sorted(spans):
        start, end = spans[req]
        seq = int(seq_cpu[req])
        vmax = 0
        for row in range(start, end):
            vis = min((int(pos_cpu[row]) + 1) // compress_ratio, seq // compress_ratio)
            if vis > vmax:
                vmax = vis
        plan.append((req, start, end, max(vmax, 0), seq))
    if cache is not None:
        cache[key] = plan
    return plan


def _prefill_select_256(
    query: torch.Tensor,
    compressed_key_cache: torch.Tensor,
    attn_metadata: QSAIndexerMetadataProtocol,
    token_topk: int,
    compress_ratio: int,
    out: torch.Tensor,
    block_topk: int,
    packed_width: int,
    pack_kwargs: dict,
) -> torch.Tensor:
    rows, heads, head_dim = query.shape
    requests = int(attn_metadata.seq_lens.shape[0])
    block_table = attn_metadata.block_table
    page_size = int(compressed_key_cache.shape[1])
    num_cache_pages = int(compressed_key_cache.shape[0])
    groups = torch.full((rows, block_topk), -1, dtype=torch.int32, device=query.device)
    key_bytes = compressed_key_cache.reshape(num_cache_pages, page_size * head_dim)
    positions = attn_metadata.logical_positions
    for req, start, end, vmax, seq in _host_plan(
        attn_metadata, rows, requests, compress_ratio
    ):
        if vmax <= 0:
            continue
        npages = (vmax + page_size - 1) // page_size
        pages = block_table[req, :npages].clamp(0, max(num_cache_pages - 1, 0))
        keys = key_bytes[pages].reshape(-1, head_dim)[:vmax]
        seq_visible = seq // compress_ratio
        for c0 in range(start, end, _PREFILL_ROW_CHUNK):
            c1 = min(end, c0 + _PREFILL_ROW_CHUNK)
            chunk = c1 - c0
            q = query[c0:c1].reshape(-1, head_dim)
            if _FP32_DOTS:
                dots = torch.mm(q.float(), keys.t().float())
            else:
                dots = torch.mm(q, keys.t())  # [chunk*heads, vmax]
            dots = dots.reshape(chunk, heads, vmax).relu_()
            scores = dots.sum(dim=1, dtype=torch.float32) / (head_dim**0.5)
            vis = torch.minimum(
                (positions[c0:c1] + 1) // compress_ratio,
                torch.full_like(positions[c0:c1], seq_visible),
            ).clamp_min(0)
            g = torch.arange(vmax, device=query.device).unsqueeze(0)
            scores = scores.masked_fill(g >= vis.unsqueeze(1), _NEG_INF)
            index = _topk_groups(scores, block_topk)
            index = torch.where(
                index < vis.unsqueeze(1), index, torch.full_like(index, -1)
            )
            groups[c0:c1] = index
    return _pack(
        groups,
        attn_metadata,
        token_topk,
        compress_ratio,
        out,
        packed_width,
        rows,
        pack_kwargs,
    )


def qsa_select_paged_tokens_256(
    query: torch.Tensor,
    compressed_key_cache: torch.Tensor,
    attn_metadata: QSAIndexerMetadataProtocol,
    token_topk: int,
    compress_ratio: int,
    out: torch.Tensor | None = None,
    *,
    indexer_format=None,
    out_prefilled: bool = False,
    main_key: torch.Tensor | None = None,
    main_value: torch.Tensor | None = None,
    main_key_cache: torch.Tensor | None = None,
    main_value_cache: torch.Tensor | None = None,
    main_slot_mapping: torch.Tensor | None = None,
    main_source_row_map: torch.Tensor | None = None,
) -> torch.Tensor:
    """Select QSA groups for an indexer head dimension other than 128.

    Decode (``rows <= requests``) is fully device-side and static-shaped so ACL
    graph can capture it; prefill groups rows per request and vectorizes the
    score/top-k work.
    """
    if not isinstance(compressed_key_cache, torch.Tensor):
        raise TypeError("QSA 256 selection requires an unquantized compressed key cache")
    rows = int(query.shape[0])
    out, block_topk, packed_width = _resolve_out(
        query, token_topk, compress_ratio, out, out_prefilled
    )
    if rows == 0:
        return out

    pack_kwargs: dict = {}
    if use_qsa_hotpath() and all(
        t is not None
        for t in (main_key, main_value, main_key_cache, main_value_cache, main_slot_mapping)
    ):
        pack_kwargs = dict(
            key=main_key,
            value=main_value,
            key_cache=main_key_cache,
            value_cache=main_value_cache,
            slot_mapping=main_slot_mapping,
            source_row_map=main_source_row_map,
        )

    requests = int(attn_metadata.seq_lens.shape[0])
    # [mtp-prototype] Uniform speculative-verification decode batches carry
    # (1 + num_speculative_tokens) query rows per request. They are pure decode
    # and must stay device-side so ACL graph capture/replay remains possible.
    num_prefills = int(getattr(attn_metadata, "num_prefills", 0) or 0)
    decode_query_len = int(getattr(attn_metadata, "decode_query_len", 0) or 0)
    is_spec_verify_decode = (
        num_prefills == 0
        and decode_query_len >= 2
        and rows == requests * decode_query_len
    )
    if rows > requests and not is_spec_verify_decode:
        logger.info_once(
            "QSA 256 selection: vectorized per-request prefill path (rows=%d > requests=%d).",
            rows,
            requests,
        )
        return _prefill_select_256(
            query,
            compressed_key_cache,
            attn_metadata,
            token_topk,
            compress_ratio,
            out,
            block_topk,
            packed_width,
            pack_kwargs,
        )
    if is_spec_verify_decode:
        logger.info_once(
            "QSA 256 selection: graph-safe speculative verify decode path "
            "(rows=%d, requests=%d, decode_query_len=%d).",
            rows,
            requests,
            decode_query_len,
        )
    else:
        logger.info_once("QSA 256 selection: device-only decode path (graph safe).")
    return _decode_select_256(
        query,
        compressed_key_cache,
        attn_metadata,
        token_topk,
        compress_ratio,
        out,
        block_topk,
        packed_width,
        pack_kwargs,
    )