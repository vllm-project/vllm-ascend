# Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
#
"""CANN Torch LightningIndexerV2 adapter for Qwen3.8 QSA."""

from __future__ import annotations

from typing import Protocol

import torch
from vllm.utils.torch_utils import canonicalize_singleton_dim_strides

from vllm_ascend.ops.triton.qwen4_exp.lightning_v2_prepare import prepare_qsa_lightning_v2_inputs
from vllm_ascend.ops.triton.qwen4_exp.qsa import pack_qsa_group_indices_npu

_HEAD_DIM = 128


class QSAIndexerMetadataProtocol(Protocol):
    """Metadata fields consumed by the Ascend sparse QSA implementation."""

    num_actual_tokens: int
    block_table: torch.Tensor
    slot_mapping: torch.Tensor
    token_to_req: torch.Tensor
    logical_positions: torch.Tensor
    query_start_loc: torch.Tensor
    seq_lens: torch.Tensor


def qsa_select_paged_tokens_lightning_v2(
    query: torch.Tensor,
    compressed_key_cache: torch.Tensor,
    attn_metadata: QSAIndexerMetadataProtocol,
    token_topk: int,
    compress_ratio: int,
    out: torch.Tensor | None = None,
) -> torch.Tensor:
    """Select QSA groups with native request-batched LightningIndexerV2.

    Preserve the original request batch and page table.
    The QSA producer must provide packed, contiguous query suffixes: local row i
    of request r has logical position seq_lens[r] - query_len[r] + i. The upstream
    QSA builder establishes this relationship. Request boundaries start at zero
    and their final live boundary equals the number of live query rows. Positions
    and token_to_req must describe those same rows; arbitrary reordering is not
    supported. These are value-level preconditions, not host tensor reads here.

    Keep padded request capacity and derive the active ranges from device
    query boundaries. Clamp boundaries to the supplied query rows so padded
    requests have zero query length when the caller trims the query tensor.
    Generate the Liv2 schedule from the same boundaries used by the kernel.

    Preserve the caller's INT32 output buffer and fill unused entries with -1.
    For Qwen3.8 (token_topk=2048, compress_ratio=4), each 2051-column row
    stores 512 logical group IDs and up to three original-token tail IDs
    in its first 515 columns.
    Later MTP steps must continue to reuse the buffer without invoking selection.
    """
    # CANN checks even singleton-axis strides strictly. Cache views may have
    # an arbitrary stride on the size-one head axis; normalize metadata only,
    # preserving storage, storage offset and the physical stride between pages.
    compressed_key_cache = canonicalize_singleton_dim_strides(compressed_key_cache)
    # Request counts and packing buffers follow the QSA builder contract.
    # Leave operator input and tiling validation to the upstream implementation.
    rows = query.shape[0]
    requests = attn_metadata.seq_lens.shape[0]
    output_width = token_topk + compress_ratio - 1
    if out is None:
        out = torch.empty((rows, output_width), dtype=torch.int32, device=query.device)
    out.fill_(-1)
    if not rows:
        return out

    lengths = attn_metadata.seq_lens[:requests]
    block_topk = token_topk // compress_ratio
    token_to_req = attn_metadata.token_to_req[:rows]
    query_positions = attn_metadata.logical_positions[:rows]
    page_table = attn_metadata.block_table[:requests]

    # ---- 310P bring-up: pure-torch LightningIndexerV2 mirror ----
    # Score = relu(q·k) / sqrt(head_dim) over every visible compressed group;
    # per-query top-k over group ids; then pack groups + open tail.
    from vllm.platforms import current_platform as _cp
    if not _cp.is_cuda_alike():
        q = query.float()  # [rows, heads, head_dim] (heads==1 for QSA indexer)
        head_dim = q.shape[-1]
        score_divisor = head_dim ** 0.5
        seq_long = lengths.to(torch.int64)
        qpos_long = query_positions.to(torch.int64)

        # visible compressed groups per row
        visible = torch.minimum(
            (qpos_long + 1) // compress_ratio,
            seq_long[token_to_req.clamp(min=0)] // compress_ratio,
        ).clamp(min=0)

        max_cols = int(visible.max().item()) if rows else 0
        if max_cols == 0:
            # no visible groups yet (warmup step 0): everything stays -1
            packed_width = block_topk + compress_ratio - 1
            return out
        k_cache = compressed_key_cache  # [pages, 128, 1, head_dim]
        page_size = k_cache.shape[1]
        num_pages = k_cache.shape[0]

        # gather visible keys per row: [rows, max_cols, head_dim]
        cols = torch.arange(max_cols, device=q.device).reshape(1, -1)
        logical_page = (cols // page_size).clamp(max=page_table.shape[1] - 1)
        page_offset = cols % page_size
        physical_page = page_table[
            token_to_req.clamp(min=0).long().reshape(-1, 1), logical_page
        ].to(torch.int64)  # [rows, max_cols]
        valid = (cols < visible.reshape(-1, 1)) & (physical_page >= 0) & (physical_page < num_pages)
        safe_page = physical_page.clamp(min=0)
        # 310P: aclnnIndex rejects bf16; flatten to 1D view and gather via flat
        # integer indices, computing in fp32. Cache layout [pages,128,1,128]:
        # keep the singleton head axis as kv-head dim.
        k_flat = k_cache.reshape(-1, k_cache.shape[-1]).float()  # [pages*128, head_dim]
        flat_idx = (safe_page * page_size + page_offset).reshape(-1).to(torch.int64)
        keys = k_flat[flat_idx].reshape(rows, max_cols, 1, -1)  # [rows, cols, 1, head_dim]

        # q [rows, H, d] x keys [rows, cols, 1, d] -> per-(head,col) dot, then
        # reduce the head axis (LI-v2 max-over-heads semantics for MQA cache).
        dots = torch.einsum("rhd,rchd->rch", q, keys)  # [rows, cols, H]
        scores = dots.max(dim=2).values  # [rows, cols]
        scores = torch.relu(scores) / score_divisor
        scores = torch.where(valid, scores, torch.full_like(scores, float("-inf")))

        k = min(block_topk, max_cols)
        topv, topi = torch.topk(scores, k, dim=1)  # [rows, k] group ids
        # GBSA indexes the page cache with these ids; any -inf slot must never
        # leak as an address. Clamp to [0, max_cols) and mark rejected via -1.
        safe_topi = topi.clamp(min=0, max=max(max_cols - 1, 0))
        blocks = torch.where(torch.isfinite(topv), safe_topi, torch.full_like(topi, -1)).to(torch.int32)
        if k < block_topk:
            pad = torch.full((rows, block_topk - k), -1, dtype=torch.int32, device=q.device)
            blocks = torch.cat([blocks, pad], dim=1)

        # pack groups + open-group tail (mirror of _pack_qsa_group_indices_kernel)
        packed_width = block_topk + compress_ratio - 1
        packed_out = out[:rows, :packed_width]
        packed_out.fill_(-1)
        complete_groups = torch.minimum(
            torch.minimum((qpos_long + 1) // compress_ratio, seq_long[token_to_req.clamp(min=0)] // compress_ratio),
            torch.full_like(qpos_long, block_topk),
        ).clamp(min=0).to(torch.int64)

        # group slots: first complete_groups entries from blocks; rest -1
        grp_cols = torch.arange(block_topk, device=q.device).reshape(1, -1)
        grp_valid = grp_cols < complete_groups.reshape(-1, 1)
        blocks_g = torch.where(grp_valid, blocks, torch.full_like(blocks, -1))
        packed_out[:, :block_topk] = blocks_g.to(torch.int32)

        # tail slots: original-token positions of the open group
        tail_start = ((qpos_long + 1) // compress_ratio) * compress_ratio
        tail_count = ((qpos_long + 1) - tail_start).clamp(min=0).clamp(max=compress_ratio - 1)
        tail_count = torch.minimum(tail_count, (seq_long[token_to_req.clamp(min=0)] - tail_start).clamp(min=0)).to(torch.int64)
        tail_off = torch.arange(compress_ratio - 1, device=q.device).reshape(1, -1)
        tail_vals = (tail_start.reshape(-1, 1) + tail_off).to(torch.int32)
        tail_valid = tail_off < tail_count.reshape(-1, 1)
        packed_out[:, block_topk:] = torch.where(tail_valid, tail_vals, torch.full_like(tail_vals, -1))
        return out

    # Register CANN Torch operators lazily in the executing worker.
    import cann_ops_transformer  # noqa: F401

    # Metadata uses original-token lengths. Only request-sized arrays are
    # materialized; there is no token-wise length or page-table gather.
    weights, cu_query, compressed_lengths, residual_lengths = prepare_qsa_lightning_v2_inputs(
        query, lengths, attn_metadata.query_start_loc, compress_ratio
    )
    common = dict(
        cu_seqlens_q=cu_query,
        seqused_k=compressed_lengths,
        cmp_residual_k=residual_lengths,
        layout_q="TND",
        layout_k="PA_BBND",
        mask_mode=3,
        cmp_ratio=compress_ratio,
    )
    block_topk = token_topk // compress_ratio
    # MRV2 prepares one schedule outside the layer loop. A caller that trims
    # the query further must regenerate it for the new boundary instead.
    metadata = getattr(attn_metadata, "qsa_lightning_v2_metadata", None)
    if metadata is None or rows != attn_metadata.num_actual_tokens:
        metadata = torch.ops.cann_ops_transformer.lightning_indexer_metadata(
            query.shape[1],
            1,
            _HEAD_DIM,
            block_topk,
            batch_size=requests,
            **common,
        )
    groups, _ = torch.ops.cann_ops_transformer.lightning_indexer(
        query,
        compressed_key_cache,
        weights,
        block_topk,
        block_table=attn_metadata.block_table[:requests],
        metadata=metadata,
        return_value=0,
        **common,
    )
    packed_width = block_topk + compress_ratio - 1
    pack_qsa_group_indices_npu(
        groups.squeeze(1),
        attn_metadata.logical_positions[:rows],
        lengths,
        attn_metadata.token_to_req[:rows],
        compress_ratio,
        token_topk,
        out[:rows, :packed_width],
    )
    return out
