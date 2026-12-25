# SPDX-License-Identifier: Apache-2.0
"""Experimental prefill-only union GBSA integration for Qwen4Exp.

The official transformer operator package is required; decode keeps the stock GBSA path.
Union construction stays on the device, including the exact per-query mask.
"""

from types import ModuleType
from typing import Any

import torch

from .gbsa import resolve_qsa_kv_layout

UNION_SIZE = 8
BLOCK_Y = 4
GBSA_PAGE_SIZE = 128


def _cann_union_inputs(compact_indices: torch.Tensor, prepared: Any) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Translate Qwen compact rows into the CANN UnionSparseGen input contract."""
    from cann_ops_nn import union_sparse_gen

    # The last three columns are saved residual token positions, not block IDs.
    blocks = compact_indices[:, :-3]
    indices = blocks.contiguous().unsqueeze(0)
    # CANN ignores negative IDs. Read the full prefix even when holes precede valid IDs.
    counts = prepared.sparse_counts
    q_len = prepared.fixed_q_length
    kv_len = prepared.fixed_kv_length
    return union_sparse_gen(
        indices,
        counts,
        cu_sqlen_q=None if q_len is not None else prepared.cu_q_cpu,
        seq_used_kv=None if kv_len is not None else prepared.seq_lens_cpu,
        max_q_seqlen=q_len if q_len is not None else -1,
        max_kv_seqlen=kv_len if kv_len is not None else -1,
        block_shape=(1, BLOCK_Y),
        union_size=UNION_SIZE,
        mask_type=1,
        residual_block_mode=1,
        is_input_idx_sorted=False,
    )


def _build_union_gbsa_kwargs(cu_q, seq_lens, layout_kv):
    return dict(
        cu_seqlens_q=cu_q,
        seqused_kv=seq_lens,
        layout_q="TND",
        layout_kv=layout_kv,
        layout_sparse_pattern=4,
        mask_mode=3,
        quant_mode=0,
        softmax_precision=0,
        win_left=-1,
        win_right=-1,
        residual_block_mode=0,
        is_consistent_topk=False,
    )


def _run_union_gbsa(
    union_ops: ModuleType,
    query: torch.Tensor,
    key_cache: torch.Tensor,
    value_cache: torch.Tensor,
    union_inputs: tuple[torch.Tensor, torch.Tensor, torch.Tensor],
    cu_q: torch.Tensor,
    seq_lens: torch.Tensor,
    block_table: torch.Tensor,
    output: torch.Tensor,
    *,
    max_query_length: int,
    prepared_metadata=None,
    c4_scales: tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None = None,
) -> torch.Tensor:
    """Use the same native attention contract for single and packed requests."""
    kv_heads, layout_kv = resolve_qsa_kv_layout(key_cache)
    q_heads = query.shape[1]
    if kv_heads < 1 or q_heads < 1 or q_heads % kv_heads or q_heads // kv_heads > 16:
        raise ValueError("Union GBSA requires 1 to 16 Q heads per KV head and evenly sized head groups")
    if kv_heads > 1:
        # The QSA indexer selects the same blocks for all KV heads.
        union_inputs = tuple(t.expand(kv_heads, *t.shape[1:]).contiguous() for t in union_inputs)
    union_idx, union_count, exact = union_inputs
    common = _build_union_gbsa_kwargs(cu_q, seq_lens, layout_kv)
    shape = [UNION_SIZE, BLOCK_Y]
    head_dim = query.shape[-1]
    quant_args = {}
    metadata = prepared_metadata
    if c4_scales is not None:
        head_dim = output.shape[-1]
        if head_dim not in (192, 256) or query.shape[-1] * 2 != head_dim or query.dtype != torch.uint8:
            raise ValueError("C4 Union GBSA requires packed MXFP4 queries with logical dimension 192 or 256")
        common["quant_mode"] = union_ops.GBSAQuantMode.FP4_E2M1_DYNAMIC_CX
        metadata = None
        quant_args = dict(
            q_dequant_scale=c4_scales[0],
            k_dequant_scale=c4_scales[1],
            v_dequant_scale=c4_scales[2],
            attention_out_dtype=output.dtype,
        )
    if metadata is None:
        metadata = union_ops.generic_block_sparse_attention_metadata(
            union_idx,
            union_count,
            q_heads,
            kv_heads,
            head_dim,
            shape,
            max_seqlen_q=max_query_length,
            max_seqlen_kv=block_table.shape[1] * GBSA_PAGE_SIZE,
            **common,
        )
    # A native superset alone does not guarantee the Python wrapper accepts out.
    supports_out = "out" in (getattr(union_ops.generic_block_sparse_attention, "__kwdefaults__", None) or {})
    native_out = hasattr(torch.ops._C_ascend, "npu_generic_block_sparse_attention_out")
    output_args = {"out": output} if supports_out and native_out and output.is_contiguous() else {}
    result, _ = union_ops.generic_block_sparse_attention(
        query.contiguous(),
        key_cache,
        value_cache,
        union_idx,
        union_count,
        shape,
        metadata=metadata,
        block_table=block_table.contiguous(),
        attn_mask=exact,
        softmax_scale=head_dim**-0.5,
        return_softmax_lse=False,
        **quant_args,
        **output_args,
        **common,
    )
    if result is not output:
        output.copy_(result)
    return output


def qsa_union_gbsa_attention(
    query: torch.Tensor,
    key_cache: torch.Tensor,
    value_cache: torch.Tensor,
    compact_indices: torch.Tensor,
    block_table: torch.Tensor,
    token_to_req: torch.Tensor,
    logical_positions: torch.Tensor,
    seq_lens: torch.Tensor,
    output: torch.Tensor,
    *,
    request_index: int,
    prepared: Any,
    c4_scales: tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None = None,
) -> torch.Tensor:
    # Lazy import isolates the optional vendor package from model discovery and
    # from stock decode/graph capture. Missing support must fail visibly.
    from vllm_ascend.ops import gbsa as union_ops

    union_inputs = _cann_union_inputs(compact_indices, prepared)
    cu_q = prepared.cu_q
    selected_lengths = prepared.seq_lens
    selected_table = prepared.block_table
    max_query_length = prepared.max_query_length
    return _run_union_gbsa(
        union_ops,
        query,
        key_cache,
        value_cache,
        union_inputs,
        cu_q,
        selected_lengths,
        selected_table,
        output,
        max_query_length=max_query_length,
        prepared_metadata=prepared.gbsa_metadata,
        c4_scales=c4_scales,
    )


def qsa_union_gbsa_attention_batch(
    query: torch.Tensor,
    key_cache: torch.Tensor,
    value_cache: torch.Tensor,
    compact_indices: torch.Tensor,
    block_table: torch.Tensor,
    token_to_req: torch.Tensor,
    logical_positions: torch.Tensor,
    seq_lens: torch.Tensor,
    output: torch.Tensor,
    *,
    query_starts: tuple[int, ...],
    request_indices: tuple[int, ...],
    prepared: Any,
    c4_scales: tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None = None,
) -> torch.Tensor:
    """Run adjacent packed Prefill requests in one union GBSA launch."""
    from vllm_ascend.ops import gbsa as union_ops

    if not request_indices or len(request_indices) + 1 != len(query_starts):
        raise ValueError("Each packed query segment must have one request")
    union_inputs = _cann_union_inputs(compact_indices, prepared)
    cu_q = prepared.cu_q
    table = prepared.block_table
    lengths = prepared.seq_lens
    max_query_length = prepared.max_query_length
    return _run_union_gbsa(
        union_ops,
        query,
        key_cache,
        value_cache,
        union_inputs,
        cu_q,
        lengths,
        table,
        output,
        max_query_length=max_query_length,
        prepared_metadata=prepared.gbsa_metadata,
        c4_scales=c4_scales,
    )
