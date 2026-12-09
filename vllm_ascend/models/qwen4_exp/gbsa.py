# SPDX-License-Identifier: Apache-2.0
"""Adapt the generic CANN GBSA operator to Qwen4Exp QSA semantics (BF16 / MXFP8 / MXFP4)."""

import torch

from vllm_ascend.ops.gbsa import (
    GBSAQuantMode,
    generic_block_sparse_attention,
    generic_block_sparse_attention_metadata,
)
from vllm_ascend.ops.triton.qwen4_exp.gbsa_explicit_residual import prepare_qsa_gbsa_inputs as prepare_explicit
from vllm_ascend.ops.triton.qwen4_exp.gbsa_input_preparation import prepare_qsa_gbsa_inputs
from vllm_ascend.ops.triton.qwen4_exp.qsa_layout import (
    GBSA_COMPRESS_RATIO,
    GBSA_PAGE_SIZE,
    GBSA_RESIDUAL_TOKENS,
    MXFP8_HEAD_DIM,
    resolve_qsa_kv_layout,
)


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
    prepared_metadata: torch.Tensor | None = None,
    *,
    query_start_loc: torch.Tensor | None = None,
    max_query_len: int | None = None,
    saved_row_lengths: bool = False,
    q_scale: torch.Tensor | None = None,
    k_scale: torch.Tensor | None = None,
    v_scale: torch.Tensor | None = None,
) -> torch.Tensor:
    """Execute BF16 or A5 MX-quantized GBSA attention over 128-token paged QSA caches."""
    if key_cache.ndim != 4 or value_cache.ndim != 4:
        raise ValueError("QSA GBSA requires 4-D K/V caches")
    if key_cache.shape != value_cache.shape:
        raise ValueError("QSA GBSA requires matching K/V cache shapes")
    # The table width counts logical kernel pages; pool rows also include
    # packed gaps and therefore do not describe the sequence-length bound.
    logical_max_seqlen_kv = block_table.shape[1] * GBSA_PAGE_SIZE
    num_kv_heads, layout_kv = resolve_qsa_kv_layout(key_cache)
    quant_mode = GBSAQuantMode.NO_QUANT
    head_dim = query.shape[-1]
    if q_scale is not None:
        if query.dtype == torch.uint8:
            # GBSA takes packed E2M1 bytes but its metadata and output use logical D.
            quant_mode = GBSAQuantMode.FP4_E2M1_DYNAMIC_CX
            head_dim *= 2
            if head_dim not in (192, 256):
                raise ValueError("QSA MXFP4 GBSA requires logical head dimension 192 or 256")
        elif query.dtype == torch.float8_e4m3fn:
            if head_dim != MXFP8_HEAD_DIM:
                raise ValueError(f"QSA MXFP8 GBSA requires FP8 E4M3 Q/K/V and head_dim={MXFP8_HEAD_DIM}")
            quant_mode = GBSAQuantMode.MXFP8
        else:
            raise ValueError("QSA MX GBSA requires packed FP4 E2M1 or FP8 E4M3")
        if output.shape != (*query.shape[:-1], head_dim):
            raise ValueError("QSA MX GBSA requires matching output and logical head dimension 192 or 256")
        if k_scale is None or v_scale is None:
            raise ValueError("QSA MX GBSA requires Q/K/V scales")
        expected_shapes = (
            (*query.shape[:-1], head_dim // 64, 2),
            (*key_cache.shape[:-1], head_dim // 64, 2),
            (
                key_cache.shape[0],
                *((num_kv_heads, 2) if layout_kv == "PA_BNBD" else (2, num_kv_heads)),
                head_dim,
                2,
            ),
        )
        if output.dtype not in (torch.float16, torch.bfloat16):
            raise ValueError("QSA MX output must be FP16/BF16")
        if any(scale.shape != shape for scale, shape in zip((q_scale, k_scale, v_scale), expected_shapes)):
            raise ValueError("QSA MX scale shapes do not match the GBSA contract")
        for scale in (q_scale, k_scale, v_scale):
            if scale.dtype != torch.float8_e8m0fnu or not scale.is_contiguous():
                raise ValueError("QSA MX scales must be contiguous E8M0 tensors")
    elif k_scale is not None or v_scale is not None:
        raise ValueError("QSA MX GBSA requires all three scales")
    elif query.dtype not in (torch.float16, torch.bfloat16):
        raise ValueError("QSA GBSA requires FP16/BF16 query")
    if key_cache.dtype != query.dtype or value_cache.dtype != query.dtype:
        raise ValueError("QSA GBSA requires matching Q/K/V dtypes")
    if compact_indices.shape[1] <= GBSA_RESIDUAL_TOKENS:
        raise ValueError("QSA GBSA requires compact LI-v2 indices")
    if min(key_cache.shape[:3]) == 0 or min(block_table.shape) == 0:
        raise ValueError("QSA GBSA requires nonempty KV cache and block table")
    if key_cache.shape != value_cache.shape or key_cache.shape[-1] != query.shape[-1]:
        raise ValueError("QSA GBSA requires matching KV shapes and Q/K head dimensions")
    if query.shape[1] % num_kv_heads:
        raise ValueError("QSA GBSA requires query heads divisible by KV heads")
    if quant_mode == GBSAQuantMode.FP4_E2M1_DYNAMIC_CX and query.shape[1] // num_kv_heads > 16:
        raise ValueError("QSA MXFP4 GBSA supports up to 16 query heads per KV head")
    if seq_lens.shape != (block_table.shape[0],):
        raise ValueError("QSA GBSA sequence lengths must match block table rows")
    if token_to_req.shape != (query.shape[0],):
        raise ValueError("QSA GBSA request mapping must match query rows")
    if logical_positions.shape != (query.shape[0],):
        raise ValueError("QSA GBSA logical positions must match query rows")

    if query_start_loc is not None:
        if query_start_loc.shape != (block_table.shape[0] + 1,):
            raise ValueError("QSA GBSA needs one query boundary per request plus the final offset")
        if query_start_loc.dtype != torch.int64:
            raise ValueError("QSA GBSA query boundaries must be int64")
        if query_start_loc.device != query.device:
            raise ValueError("QSA GBSA query boundaries must match query device")
    if max_query_len is None:
        if query_start_loc is not None and prepared_metadata is None:
            raise ValueError("QSA GBSA packed query layout requires max_query_len")
        effective_max_query_len = 1
    elif max_query_len < 1:
        raise ValueError("QSA GBSA max_query_len must be positive")
    else:
        effective_max_query_len = max_query_len

    if (
        prepared_metadata is None
        and query_start_loc is not None
        and not saved_row_lengths
        and max_query_len == 1
        and query.shape[0] == block_table.shape[0]
    ):
        # Single-token draft graphs replay one query per row, including padded requests.
        query_start_loc = torch.arange(query.shape[0] + 1, dtype=torch.int64, device=query.device)

    explicit_residuals = quant_mode == GBSAQuantMode.FP4_E2M1_DYNAMIC_CX
    prepare_inputs = prepare_explicit if explicit_residuals else prepare_qsa_gbsa_inputs
    sparse_idx, sparse_count, kv_lengths, cu_q, page_table = prepare_inputs(
        compact_indices,
        logical_positions,
        seq_lens,
        token_to_req,
        block_table,
        num_kv_heads,
        query_start_loc,
        **({"saved_row_lengths": True} if saved_row_lengths else {}),
    )
    # FULL graph slots can reserve more queries than a padded request has KV.
    # Keep storage offsets for indexing and pass the usable causal span separately.
    used_q = (
        torch.minimum(cu_q.diff().to(torch.int32), kv_lengths)
        if quant_mode == GBSAQuantMode.MXFP8 and query_start_loc is not None
        else None
    )
    common = dict(
        seqused_q=used_q,
        cu_seqlens_q=cu_q,
        seqused_kv=kv_lengths,
        layout_q="TND",
        layout_kv=layout_kv,
        layout_sparse_pattern=4,
        mask_mode=1,
        quant_mode=quant_mode,
        softmax_precision=0,
        residual_block_mode=0 if explicit_residuals else 1,
        is_consistent_topk=False,
    )
    metadata = prepared_metadata
    if metadata is None:
        metadata = generic_block_sparse_attention_metadata(
            sparse_idx,
            sparse_count,
            query.shape[1],
            num_kv_heads,
            head_dim,
            [1, GBSA_COMPRESS_RATIO],
            max_seqlen_q=effective_max_query_len,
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
        q_dequant_scale=q_scale,
        k_dequant_scale=k_scale,
        v_dequant_scale=v_scale,
        attention_out_dtype=output.dtype if q_scale is not None else None,
        block_table=page_table,
        softmax_scale=head_dim**-0.5,
        **common,
    )
    output.copy_(result)
    return output


__all__ = [
    "GBSA_COMPRESS_RATIO",
    "GBSA_PAGE_SIZE",
    "GBSA_RESIDUAL_TOKENS",
    "MXFP8_HEAD_DIM",
    "qsa_gbsa_attention",
    "resolve_qsa_kv_layout",
]
