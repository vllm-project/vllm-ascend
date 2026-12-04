# SPDX-License-Identifier: Apache-2.0
"""Adapt the generic CANN GBSA operator to Qwen4Exp QSA semantics."""

import torch
from vllm.config.compilation import CUDAGraphMode
from vllm.forward_context import get_forward_context

from vllm_ascend import envs
from vllm_ascend.ops.gbsa import (
    generic_block_sparse_attention,
    generic_block_sparse_attention_metadata,
)
from vllm_ascend.ops.triton.qwen4_exp.gbsa import prepare_qsa_gbsa_inputs

GBSA_COMPRESS_RATIO = 4
GBSA_RESIDUAL_TOKENS = GBSA_COMPRESS_RATIO - 1
GBSA_PAGE_SIZE = 128


def requires_qsa_fia_fallback(head_dim: int) -> bool:
    native_dim = envs.VLLM_ASCEND_QSA_GBSA_NATIVE_HEAD_DIM
    if native_dim not in (0, 128):
        raise ValueError("QSA GBSA native head dimension must be 0 (automatic/native) or 128")
    return native_dim != 0 and head_dim != native_dim


def _qsa_gbsa_fia_fallback(
    query, key_cache, value_cache, compact_indices, row_visible_lens, row_block_table, output
) -> torch.Tensor:
    # FIA imports GBSA constants; defer this import until both modules are loaded.
    from .fia import QSA_FIA_MASK_BUDGET_BYTES, QSA_FIA_QUERY_TILE, prepare_qsa_fia_paged_kv, qsa_fia_attention

    context = get_forward_context()
    if context.cudagraph_runtime_mode == CUDAGraphMode.FULL:
        raise RuntimeError("The GBSA head-width compatibility path requires eager or PIECEWISE execution")
    # This independent compatibility fix has no exact scheduler-host length
    # contract. Read one length vector per call; the CPU metadata PR can remove
    # this sync once the host precision and graph replay contracts are connected.
    lengths = row_visible_lens.cpu().tolist()
    max_length = max(lengths, default=0)
    if max_length == 0:
        output.zero_()
        return output
    mask_width = (max_length + GBSA_PAGE_SIZE - 1) // GBSA_PAGE_SIZE * GBSA_PAGE_SIZE
    if mask_width > QSA_FIA_MASK_BUDGET_BYTES:
        raise ValueError("QSA FIA mask cannot fit one query row")
    rows_per_tile = min(QSA_FIA_QUERY_TILE, QSA_FIA_MASK_BUDGET_BYTES // mask_width)
    for start in range(0, query.shape[0], rows_per_tile):
        end = min(start + rows_per_tile, query.shape[0])
        tile_lengths = lengths[start:end]
        tile_length = max(tile_lengths)
        if tile_length == 0:
            output[start:end].zero_()
            continue
        keys, values, table, _ = prepare_qsa_fia_paged_kv(
            key_cache, value_cache, row_block_table[start:end], tile_length
        )
        qsa_fia_attention(
            query[start:end],
            keys,
            values,
            compact_indices[start:end],
            row_visible_lens[start:end],
            tile_length,
            output[start:end],
            block_table=table,
            kv_lengths=tile_lengths,
        )
    return output


def qsa_gbsa_attention(
    query: torch.Tensor,
    key_cache: torch.Tensor,
    value_cache: torch.Tensor,
    compact_indices: torch.Tensor,
    block_table: torch.Tensor,
    token_to_req: torch.Tensor,
    logical_positions: torch.Tensor,
    seq_lens: torch.Tensor,
    output: torch.Tensor,
) -> torch.Tensor:
    if key_cache.ndim != 4 or value_cache.ndim != 4:
        raise ValueError("QSA GBSA requires 4-D K/V caches")
    if key_cache.shape != value_cache.shape:
        raise ValueError("QSA GBSA requires matching K/V cache shapes")
    # The table width counts logical kernel pages; pool rows also include
    # packed gaps and therefore do not describe the sequence-length bound.
    logical_max_seqlen_kv = block_table.shape[1] * GBSA_PAGE_SIZE
    num_kv_heads = key_cache.shape[2]
    if query.dtype not in (torch.float16, torch.bfloat16):
        raise ValueError("QSA GBSA requires FP16/BF16 query")
    if key_cache.dtype != query.dtype or value_cache.dtype != query.dtype:
        raise ValueError("QSA GBSA requires matching Q/K/V dtypes")
    if compact_indices.shape[1] <= GBSA_RESIDUAL_TOKENS:
        raise ValueError("QSA GBSA requires compact LI-v2 indices")
    if min(key_cache.shape[:3]) == 0 or min(block_table.shape) == 0:
        raise ValueError("QSA GBSA requires nonempty KV cache and block table")
    if key_cache.shape != value_cache.shape or key_cache.shape[-1] != query.shape[-1]:
        raise ValueError("QSA GBSA requires matching KV shapes and Q/K head dimensions")
    if key_cache.shape[1] != GBSA_PAGE_SIZE:
        raise ValueError("QSA GBSA requires 128-token paged KV cache")
    if query.shape[1] % num_kv_heads:
        raise ValueError("QSA GBSA requires query heads divisible by KV heads")
    if seq_lens.shape != (block_table.shape[0],):
        raise ValueError("QSA GBSA sequence lengths must match block table rows")
    if token_to_req.shape != (query.shape[0],):
        raise ValueError("QSA GBSA request mapping must match query rows")
    if logical_positions.shape != (query.shape[0],):
        raise ValueError("QSA GBSA logical positions must match query rows")

    sparse_idx, sparse_count, row_visible_lens, cu_q, row_block_table = prepare_qsa_gbsa_inputs(
        compact_indices, logical_positions, seq_lens, token_to_req, block_table, num_kv_heads
    )
    if requires_qsa_fia_fallback(query.shape[-1]):
        return _qsa_gbsa_fia_fallback(
            query, key_cache, value_cache, compact_indices, row_visible_lens, row_block_table, output
        )
    common = dict(
        cu_seqlens_q=cu_q,
        seqused_kv=row_visible_lens,
        layout_q="TND",
        layout_kv="PA_BBND",
        layout_sparse_pattern=4,
        mask_mode=1,
        quant_mode=0,
        softmax_precision=0,
        residual_block_mode=0,
        is_consistent_topk=False,
    )
    metadata = generic_block_sparse_attention_metadata(
        sparse_idx,
        sparse_count,
        query.shape[1],
        num_kv_heads,
        query.shape[-1],
        [1, GBSA_COMPRESS_RATIO],
        max_seqlen_q=1,
        max_seqlen_kv=int(logical_max_seqlen_kv),
        **common,
    )
    result, _ = generic_block_sparse_attention(
        query.contiguous(),
        key_cache,
        value_cache,
        sparse_idx,
        sparse_count,
        [1, GBSA_COMPRESS_RATIO],
        metadata=metadata,
        block_table=row_block_table,
        softmax_scale=query.shape[-1] ** -0.5,
        **common,
    )
    output.copy_(result)
    return output


__all__ = ["qsa_gbsa_attention"]
