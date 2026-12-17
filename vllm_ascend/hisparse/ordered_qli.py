# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Position-ordered BF16 and FP8 index selection for HiSparse decode on Ascend 950."""

import torch

# Private QLI mode. Bit 30 marks a tie at the cutoff for the resolver.
_ORDERED_TOPK = 4


def supports_ordered_fp8(wrapper) -> bool:
    """Check the per-layer cache contract, including mixed BF16/FP8 checkpoints."""
    # The attention implementation holds an IndexerWrapper. The scale and
    # cache dtypes are properties of the worker's underlying backend.
    indexer = getattr(wrapper, "impl", None)
    return (
        getattr(indexer, "enable_sparse_li_c8", False)
        and indexer.c8_k_cache_dtype == torch.float8_e4m3fn
        and indexer.c8_k_scale_cache_dtype == torch.float32
        and indexer.head_dim == 128
        and indexer.n_head in (8, 16, 24, 32, 64)
        and indexer.topk_tokens == 2048
    )


def _ordered_weights(weights: torch.Tensor, head_dim: int) -> torch.Tensor:
    """Expose [K | W] as a contiguous view so the kernel can DMA only W."""
    rows, heads = weights.shape
    width = head_dim + heads
    if weights.stride() == (width, 1) and weights.storage_offset() >= head_dim:
        return weights.as_strided((rows, width), (width, 1), weights.storage_offset() - head_dim)
    return weights.contiguous()


def _ordered_metadata(indexer, metadata):
    """BF16 and FP8 use the same V2 schedule and must agree on its geometry."""
    from vllm_ascend.attention.indexer import QLIMetadataConfig, get_qli_metadata

    return get_qli_metadata(
        getattr(metadata, "ordered_qli_inputs", None),
        QLIMetadataConfig(indexer.n_head, indexer.head_dim, 1, topk=indexer.topk_tokens),
        metadata.actual_seq_lengths_query,
        metadata.actual_seq_lengths_key,
        torch.ops._C_ascend.npu_quant_lightning_indexer_v2_metadata,
    )


def ordered_fp8(query, weights, indexer, metadata, query_scale) -> torch.Tensor:
    """Return ascending positions with bit 30 marking ties at the cutoff.

    Only the ordered resolver consumes these private indices. It strips
    the tag before planning and restores the native GT/EQ order for SFA.
    """
    key, key_scale = indexer.k_cache.kv_cache
    if (
        query.dtype != torch.float8_e4m3fn
        or key.dtype != query.dtype
        or query_scale is None
        or query_scale.dtype != torch.float32
        or key_scale.dtype != torch.float32
        or weights.dtype != torch.bfloat16
        or key.shape[1:] != (128, 1, 128)
        or key_scale.shape != (*key.shape[:3], 1)
    ):
        raise ValueError("Ordered HiSparse QLI requires E4M3 Q/K, FP32 scales, BF16 weights and 128-token pages.")
    if metadata.block_table.size(1) * key.size(1) < indexer.topk_tokens:
        # No cutoff exists if the whole table fits strictly below K. The
        # shape bound is static, causal row lengths remain live in the graph.
        from vllm_ascend.ops.triton.hisparse_ordered import short_ordered_indices

        output = torch.empty((weights.size(0), 1, indexer.topk_tokens), dtype=torch.int32, device=query.device)
        return short_ordered_indices(metadata.actual_seq_lengths_query, metadata.actual_seq_lengths_key, output)
    inputs = _ordered_metadata(indexer, metadata)
    return torch.ops._C_ascend.npu_quant_lightning_indexer_v3(
        query.view(-1, indexer.n_head, indexer.head_dim),
        key,
        _ordered_weights(weights, indexer.head_dim),
        query_scale.view(-1, indexer.n_head),
        key_scale.squeeze(-1),
        indexer.topk_tokens,
        1,
        cu_seqlens_q=inputs.query_start_loc,
        seqused_k=inputs.seq_lens,
        block_table=metadata.block_table,
        metadata=inputs.metadata,
        layout_q="TND",
        layout_k="PA_BBND",
        mask_mode=3,
        cmp_ratio=1,
        candidate_mode=_ORDERED_TOPK,
        return_value=0,
    )[0]


def supports_ordered_bf16(wrapper) -> bool:
    """The S2 operator consumes unquantized GLM positions, one key head and 32 query heads."""
    indexer = getattr(wrapper, "impl", None)
    return (
        getattr(indexer, "n_head", None) == 32
        and indexer.head_dim == 128
        and indexer.topk_tokens == 2048
        and not indexer.enable_sparse_li_c8
        and not getattr(indexer, "enable_sparse_li_c4", False)
    )


def ordered_bf16(query, weights, indexer, metadata, query_scale, *, width) -> torch.Tensor:
    """Select BF16 TopK with the same cutoff tags consumed by the FP8 resolver."""
    key = indexer.k_cache.kv_cache[0]
    if (
        query.dtype != torch.bfloat16
        or key.dtype != torch.bfloat16
        or key.shape[1:] != (128, 1, 128)
        or query_scale is not None
    ):
        raise ValueError(
            f"Expected unquantized BF16 Q/K and 128-token pages, got {query.dtype}, {key.dtype}, {key.shape}"
        )
    query = query.view(-1, indexer.n_head, indexer.head_dim)
    lengths = metadata.actual_seq_lengths_key
    # Under TP1 without context sharding the builder already owns the live
    # TND prefix including the initial zero. Do not rebuild it in every layer.
    prefix = metadata.query_start_loc
    if prefix is None or prefix.numel() != lengths.numel() + 1:
        raise ValueError("Expected one query offset per request plus the initial zero")
    pages = metadata.block_table[: lengths.numel()]
    inputs = _ordered_metadata(indexer, metadata)
    return torch.ops._C_ascend.npu_lightning_indexer_bf_ordered_s2(
        query, key, weights.float(), inputs.query_start_loc, inputs.seq_lens, pages, inputs.metadata, width
    )
