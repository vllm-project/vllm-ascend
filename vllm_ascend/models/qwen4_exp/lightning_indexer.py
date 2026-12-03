# Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
#
"""CANN Torch LightningIndexerV2 adapter for Qwen3.8 QSA."""

from __future__ import annotations

from typing import Any, Protocol, cast

import torch
from vllm.utils.torch_utils import canonicalize_singleton_dim_strides

from vllm_ascend.attention.context_parallel.kv_chunk_utils import gather_kv_chunk
from vllm_ascend.ops.triton.qwen4_exp.lightning_v2_prepare import prepare_qsa_lightning_v2_inputs
from vllm_ascend.ops.triton.qwen4_exp.qsa import pack_qsa_group_indices_npu
from vllm_ascend.ops.triton.sharded_indexer import pack_local_candidates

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


class _DCPIndexerMetadata(QSAIndexerMetadataProtocol, Protocol):
    dcp_interleave: int


def qsa_lightning_indexer_args(
    metadata: QSAIndexerMetadataProtocol, rows: int, compress_ratio: int, dcp_inputs=None, *, prepared=None
) -> dict[str, Any]:
    """Share layout and bounds between the LI-v2 schedule and the operator."""
    common: dict[str, Any] = {"layout_q": "TND", "layout_k": "PA_BBND"}
    # TODO: Remove the K-prefix/BSND compatibility once supported CANN LI-v2
    # kernels stop reading the optional cu_seqlens_k for paged K.
    if dcp_inputs is None:
        if prepared is None:
            lengths = metadata.seq_lens
            prepared = (
                metadata.query_start_loc[: lengths.shape[0] + 1].clamp_max(rows),
                lengths.floor_divide(compress_ratio),
                lengths.remainder(compress_ratio),
            )
        cu_query, compressed_lengths, residual_lengths = prepared
        common.update(
            cu_seqlens_q=cu_query,
            cu_seqlens_k=torch.nn.functional.pad(compressed_lengths.cumsum(0, dtype=torch.int32), (1, 0)),
            seqused_k=compressed_lengths,
            cmp_residual_k=residual_lengths,
            mask_mode=3,
            cmp_ratio=compress_ratio,
        )
    else:
        local_lengths, _ = dcp_inputs
        # Each DCP virtual request has one query, so BSND with S=1 is equivalent.
        common.update(layout_q="BSND", seqused_k=local_lengths, mask_mode=0, cmp_ratio=1)
    return common


def _select_candidates(query, cache, attn_metadata, token_topk, compress_ratio, inputs=None, *, use_prepared=True):
    # Register CANN operators lazily in the executing worker.
    import cann_ops_transformer  # noqa: F401

    rows = query.shape[0]
    sharded = inputs is not None
    table = inputs[1] if sharded else attn_metadata.block_table[: attn_metadata.seq_lens.shape[0]]
    weights, *prepared = prepare_qsa_lightning_v2_inputs(
        query, attn_metadata.seq_lens, attn_metadata.query_start_loc, compress_ratio
    )
    common = qsa_lightning_indexer_args(attn_metadata, rows, compress_ratio, inputs, prepared=prepared)
    block_topk = token_topk // compress_ratio
    metadata = getattr(attn_metadata, "qsa_lightning_v2_metadata", None) if use_prepared else None
    if metadata is None or rows != attn_metadata.num_actual_tokens:
        metadata = torch.ops.cann_ops_transformer.lightning_indexer_metadata(
            query.shape[1],
            1,
            _HEAD_DIM,
            block_topk,
            batch_size=table.shape[0],
            max_seqlen_q=1 if sharded else -1,
            **common,
        )
    groups, scores = torch.ops.cann_ops_transformer.lightning_indexer(
        query.unsqueeze(1) if sharded else query,
        canonicalize_singleton_dim_strides(cache),
        weights.unsqueeze(1) if sharded else weights,
        block_topk,
        block_table=table,
        metadata=metadata,
        return_value=int(sharded),
        **common,
    )
    return (groups.squeeze(1), scores.squeeze(1)) if sharded else (groups, scores)


def qsa_select_paged_tokens_lightning_v2(
    query: torch.Tensor,
    compressed_key_cache: torch.Tensor,
    attn_metadata: QSAIndexerMetadataProtocol,
    token_topk: int,
    compress_ratio: int,
    out: torch.Tensor | None = None,
    *,
    dcp_group=None,
) -> torch.Tensor:
    """Select QSA groups with BF16 LightningIndexerV2.

    DCP searches the local compressed prefix per query and merges candidates
    with distributed_topk. The unsharded path preserves the original request batch.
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
    stores up to 512 winning group IDs (rank-local under DCP), followed by
    up to three global residual token IDs in its first 515 columns.
    Later MTP steps must continue to reuse the buffer without invoking selection.
    """
    # Request counts and packing buffers follow the QSA builder contract.
    # Leave operator input and tiling validation to the upstream implementation.
    rows = query.shape[0]
    output_width = token_topk + compress_ratio - 1
    if out is None:
        out = torch.empty((rows, output_width), dtype=torch.int32, device=query.device)
    out.fill_(-1)
    if not rows:
        return out

    sharded = dcp_group is not None and dcp_group.world_size > 1
    inputs = None
    if sharded:
        from vllm_ascend.models.qwen4_exp.qsa_cp import qsa_dcp_indexer_inputs

        inputs = (
            getattr(attn_metadata, "qsa_dcp_indexer_inputs", None) if rows == attn_metadata.num_actual_tokens else None
        )
        if inputs is None:
            inputs = qsa_dcp_indexer_inputs(attn_metadata, compress_ratio, rows)
    block_topk = token_topk // compress_ratio
    groups, scores = _select_candidates(
        query,
        compressed_key_cache,
        attn_metadata,
        token_topk,
        compress_ratio,
        inputs,
    )
    if sharded:
        from vllm_ascend.attention.context_parallel.sharded_indexer import distributed_topk
        from vllm_ascend.attention.utils import build_valid_topk_mask

        # Indexer query heads are replicated across TP. Exchange only candidates.
        valid = build_valid_topk_mask(groups, inputs[0][:, None, None])
        group_interleave = cast(_DCPIndexerMetadata, attn_metadata).dcp_interleave // compress_ratio
        groups = distributed_topk(
            groups.masked_fill(~valid, -1),
            scores.masked_fill(~valid, -torch.inf),
            dcp_group,
            block_topk,
            group_interleave,
            return_local=True,
        )
    packed_width = block_topk + compress_ratio - 1
    pack_qsa_group_indices_npu(
        groups.squeeze(1),
        attn_metadata.logical_positions[:rows],
        attn_metadata.seq_lens,
        attn_metadata.token_to_req[:rows],
        compress_ratio,
        token_topk,
        out[:rows, :packed_width],
    )
    return out


def qsa_select_chunked_tokens(query, cache, metadata, token_topk, compress_ratio, out, chunks, group):
    """Merge exact candidates across bounded compressed-history chunks."""
    rows = query.shape[0]
    topk = token_topk // compress_ratio
    if out is None:
        out = torch.empty((rows, token_topk + compress_ratio - 1), dtype=torch.int32, device=query.device)
    out.fill_(-1)
    winners = torch.full((rows, 1, topk), -1, dtype=torch.int32, device=query.device)
    winner_scores = torch.full_like(winners, -torch.inf, dtype=torch.float32)
    requests = metadata.token_to_req[:rows].long()
    for chunk in chunks:
        (gathered,) = gather_kv_chunk((cache,), chunk, group)
        if rows == 0:
            continue
        starts = chunk.starts[requests]
        lengths = torch.minimum((metadata.visible_blocks[:rows] - starts).clamp_min(0), chunk.lengths[requests])
        candidates, scores = _select_candidates(
            query,
            gathered,
            metadata,
            token_topk,
            compress_ratio,
            (lengths, chunk.block_table[requests].contiguous()),
            use_prepared=False,
        )
        valid = (candidates >= 0) & (candidates < lengths[:, None, None])
        candidates = (candidates + starts[:, None, None]).masked_fill(~valid, -1)
        scores = scores.masked_fill(~valid, -torch.inf)
        # Reuse the exact device candidate sorter with identity coordinates.
        # Keep at most 2K pairs; global IDs break ties across chunk boundaries.
        packed = pack_local_candidates(
            torch.cat((winners, candidates), dim=-1),
            torch.cat((winner_scores, scores), dim=-1),
            1,
            0,
            1,
            sort_candidates=True,
        )
        winners = packed[:, :topk, 0].unsqueeze(1)
        winner_scores = packed[:, :topk, 1].view(torch.float32).unsqueeze(1)
        del gathered
    pack_qsa_group_indices_npu(
        winners.squeeze(1),
        metadata.logical_positions[:rows],
        metadata.seq_lens,
        metadata.token_to_req[:rows],
        compress_ratio,
        token_topk,
        out[:, : topk + compress_ratio - 1],
    )
    return out
