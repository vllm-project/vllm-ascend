# SPDX-License-Identifier: Apache-2.0
"""Adapt the generic CANN GBSA operator to Qwen4Exp QSA semantics (BF16 / MXFP8 / MXFP4 / INT8)."""

import os
import torch

from vllm_ascend.ops.gbsa import (
    GBSAQuantMode,
    generic_block_sparse_attention,
    generic_block_sparse_attention_metadata,
)
from vllm_ascend.ops.triton.qwen4_exp.gbsa_input_preparation import prepare_qsa_gbsa_inputs
from vllm_ascend.ops.triton.qwen4_exp.qsa_layout import (
    GBSA_COMPRESS_RATIO,
    GBSA_PAGE_SIZE,
    GBSA_RESIDUAL_TOKENS,
    MXFP4_VALUES_PER_BYTE,
    MXFP8_HEAD_DIM,
    resolve_qsa_kv_layout,
)
from vllm_ascend.ops.triton.qwen4_exp.quantize_qsa_query import quantize_qsa_query

C8_PROBABILITY_QUANT_SCALE = 127.0

# The reused native library may expose the out variant before the Python
# wrapper gains its keyword. Both ABIs must support it; decide outside capture.
_GBSA_ACCEPTS_OUT = "out" in (getattr(generic_block_sparse_attention, "__kwdefaults__", None) or {})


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
    p_scale: torch.Tensor | None = None,
    used_q: torch.Tensor | None = None,
    has_visible: torch.Tensor | None = None,
) -> torch.Tensor:
    """Execute BF16, A5 MXFP8/MXFP4, or A2/A3 INT8 GBSA attention over 128-token paged QSA caches."""
    if key_cache.ndim != 4 or value_cache.ndim != 4:
        raise ValueError("QSA GBSA requires 4-D K/V caches")
    if key_cache.shape != value_cache.shape:
        raise ValueError("QSA GBSA requires matching K/V cache shapes")
    if key_cache.shape[-1] != query.shape[-1]:
        raise ValueError("QSA GBSA requires matching Q/K head dimensions")
    is_int8 = p_scale is not None
    if is_int8 and not query.shape[0]:
        output.zero_()
        return output
    if is_int8:
        block_table = block_table[: seq_lens.shape[0]]
    # The table width counts logical kernel pages; pool rows also include
    # packed gaps and therefore do not describe the sequence-length bound.
    logical_max_seqlen_kv = block_table.shape[1] * GBSA_PAGE_SIZE
    num_kv_heads, layout_kv = resolve_qsa_kv_layout(key_cache)
    quant_mode = GBSAQuantMode.NO_QUANT
    head_dim = query.shape[-1]
    if p_scale is not None:
        if k_scale is not None and k_scale.ndim == 4 and k_scale.shape[-1] == 1:
            k_scale = k_scale.squeeze(-1)
        if query.dtype != torch.bfloat16 or key_cache.dtype != torch.int8 or value_cache.dtype != torch.int8:
            raise ValueError("QSA INT8 GBSA requires BF16 query and INT8 K/V cache")
        if (
            k_scale is None
            or k_scale.shape != (key_cache.shape[0], num_kv_heads, GBSA_PAGE_SIZE)
            or v_scale is None
            or v_scale.shape != (num_kv_heads, query.shape[-1])
            or p_scale.shape != (1,)
        ):
            raise ValueError("QSA INT8 GBSA requires [pages,heads,128] K, [heads,dim] V and [1] P FP32 scales")
        quant_mode = GBSAQuantMode.INT8_QK_DYNAMIC_V_STATIC
    elif q_scale is not None:
        if query.dtype == torch.uint8:
            # GBSA takes packed E2M1 bytes but its metadata and output use logical D.
            quant_mode = GBSAQuantMode.FP4_E2M1_DYNAMIC_CX
            head_dim *= MXFP4_VALUES_PER_BYTE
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
        for scale, shape in zip((q_scale, k_scale, v_scale), expected_shapes):
            if scale.shape != shape:
                raise ValueError("QSA MX scale shapes do not match the GBSA contract")
            if scale.dtype != torch.float8_e8m0fnu or not scale.is_contiguous():
                raise ValueError("QSA MX scales must be contiguous E8M0 tensors")
    elif k_scale is not None or v_scale is not None:
        raise ValueError("QSA MX GBSA requires all three scales")
    elif query.dtype not in (torch.float16, torch.bfloat16):
        raise ValueError("QSA GBSA requires FP16/BF16 query")
    if not is_int8 and (key_cache.dtype != query.dtype or value_cache.dtype != query.dtype):
        raise ValueError("QSA GBSA requires matching Q/K/V dtypes")
    if compact_indices.ndim != 2 or compact_indices.shape[0] != query.shape[0]:
        raise ValueError("QSA GBSA requires one compact index row per query")
    if compact_indices.shape[1] <= GBSA_RESIDUAL_TOKENS:
        raise ValueError("QSA GBSA requires compact LI-v2 indices")
    if min(key_cache.shape[:3]) == 0 or min(block_table.shape) == 0:
        raise ValueError("QSA GBSA requires nonempty KV cache and block table")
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
        if query_start_loc is not None and prepared_metadata is None and not is_int8:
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

    sparse_idx, sparse_count, kv_lengths, cu_q, page_table = prepare_qsa_gbsa_inputs(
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
    if query_start_loc is None:
        used_q = None
    elif used_q is None and quant_mode != GBSAQuantMode.NO_QUANT:
        used_q = torch.minimum(cu_q.diff().to(torch.int32), kv_lengths)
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
        residual_block_mode=1,
        is_consistent_topk=False,
    )
    if is_int8:
        q_input, q_scale = quantize_qsa_query(query)
    else:
        q_input = query.contiguous()
    metadata = prepared_metadata
    if metadata is None:
        metadata = generic_block_sparse_attention_metadata(
            sparse_idx,
            sparse_count,
            q_input.shape[1],
            num_kv_heads,
            head_dim,
            [1, GBSA_COMPRESS_RATIO],
            max_seqlen_q=effective_max_query_len,
            max_seqlen_kv=int(logical_max_seqlen_kv),
            **common,
        )
    use_direct_output = (
        not is_int8
        and _GBSA_ACCEPTS_OUT
        and output.is_contiguous()
        and hasattr(torch.ops._C_ascend, "npu_generic_block_sparse_attention_out")
    )
    output_args = {"out": output} if use_direct_output else {}
    result, _ = generic_block_sparse_attention(
        q_input,
        key_cache,
        value_cache,
        sparse_idx,
        sparse_count,
        [1, GBSA_COMPRESS_RATIO],
        metadata=metadata,
        q_dequant_scale=q_scale,
        k_dequant_scale=k_scale,
        v_dequant_scale=v_scale,
        p_quant_scale=p_scale,
        attention_out_dtype=output.dtype if q_scale is not None else None,
        block_table=page_table,
        softmax_scale=head_dim**-0.5,
        **output_args,
        **common,
    )
    if is_int8:
        if has_visible is not None:
            mask = has_visible
        elif query_start_loc is not None and not saved_row_lengths:
            req_idx = token_to_req.to(torch.int64)
            req_idx = torch.where(req_idx < 0, req_idx + seq_lens.shape[0], req_idx)
            mask = ((logical_positions >= 0) & (kv_lengths[req_idx] > 0)).view(-1, 1, 1)
        else:
            mask = (kv_lengths > 0).view(-1, 1, 1)
        torch.where(mask, result, result.new_zeros(()), out=output)
    elif not use_direct_output:
        output.copy_(result)
    return output


def qsa_int8_c8_attention(
    query: torch.Tensor,
    key_cache: torch.Tensor,
    value_cache: torch.Tensor,
    compact_indices: torch.Tensor,
    block_table: torch.Tensor,
    token_to_req: torch.Tensor,
    logical_positions: torch.Tensor,
    seq_lens: torch.Tensor,
    output: torch.Tensor,
    v_scale: torch.Tensor,
    p_scale: torch.Tensor,
    *,
    key_scales: torch.Tensor,
    prefill_kv_length: int | None = None,
    layer: object = None,
    attn_metadata: object = None,
) -> torch.Tensor:
    """Resolve prepared/draft query boundaries and execute A2/A3 INT8 GBSA (`quant_mode=7`)."""
    if attn_metadata is not None and getattr(attn_metadata, "qsa_idle_eager", False):
        return output
    num_tokens = query.shape[0]
    reuse_selection = bool(layer is not None and getattr(getattr(layer, "indexer", None), "skip_topk", False))
    saved_row_lengths = (
        reuse_selection
        and attn_metadata is not None
        and getattr(attn_metadata, "max_query_len", 0) == 1
        and num_tokens == block_table.shape[0]
    )
    grouped_prefill = (
        not reuse_selection and prefill_kv_length is not None and num_tokens > 0 and seq_lens.shape[0] == 1
    )
    prepared = (
        getattr(attn_metadata, "qsa_c8_gbsa_metadata", None)
        if attn_metadata is not None
        and not reuse_selection
        and not grouped_prefill
        and getattr(attn_metadata, "qsa_c8_gbsa_rows", num_tokens) == num_tokens
        else None
    )
    used_q: torch.Tensor | None = None
    has_vis: torch.Tensor | None = None
    if saved_row_lengths:
        cu_q: torch.Tensor | None = torch.arange(num_tokens + 1, device=query.device, dtype=torch.int64)
        max_q = 1
    elif grouped_prefill:
        cu_q = torch.tensor([0, num_tokens], device=query.device, dtype=torch.int64)
        max_q = num_tokens
    elif prepared is not None:
        cu_q = getattr(attn_metadata, "qsa_request_cu_q", None)
        max_q = max(int(getattr(attn_metadata, "max_query_len", 1) or 1), 1) if cu_q is not None else 1
        used_q = getattr(attn_metadata, "qsa_c8_used_q", None) if cu_q is not None else None
        has_vis = getattr(attn_metadata, "qsa_c8_has_visible", None)
        if has_vis is not None:
            has_vis = has_vis[:num_tokens]
    elif (
        not reuse_selection
        and attn_metadata is not None
        and (req_cu_q := getattr(attn_metadata, "qsa_request_cu_q", None)) is not None
    ):
        cu_q = req_cu_q
        max_q = max(int(getattr(attn_metadata, "max_query_len", 1) or 1), 1)
    else:
        cu_q = None
        max_q = 1

    return qsa_gbsa_attention(
        query,
        key_cache,
        value_cache,
        compact_indices,
        block_table,
        token_to_req,
        logical_positions,
        seq_lens,
        output,
        prepared,
        query_start_loc=cu_q,
        max_query_len=max_q,
        saved_row_lengths=saved_row_lengths,
        k_scale=key_scales,
        v_scale=v_scale,
        p_scale=p_scale,
        used_q=used_q,
        has_visible=has_vis,
    )


__all__ = [
    "C8_PROBABILITY_QUANT_SCALE",
    "GBSA_COMPRESS_RATIO",
    "GBSA_PAGE_SIZE",
    "GBSA_RESIDUAL_TOKENS",
    "MXFP8_HEAD_DIM",
    "qsa_gbsa_attention",
    "qsa_int8_c8_attention",
    "resolve_qsa_kv_layout",
]


if os.environ.get("QWEN4_RL_ALIGNMENT") == "1":
    from contextvars import ContextVar
    from dataclasses import dataclass
    from functools import lru_cache

    from vllm.triton_utils import tl, triton

    @triton.jit
    def _qwen4_whole_rows(header):
        i = tl.arange(0, 16)
        known = (tl.load(header) == 0x5341534D) & (tl.load(header + 1) == 8) & (tl.load(header + 2) == 272)
        flags = tl.load(header + 8)
        # Under v8, the non-FD schedule uses the original SA task count at index 4.
        # The regular kernel distributes those complete queries across the physical cores.
        use = known & (flags == 3)
        tl.store(header + i, tl.where(i == 8, 2, 0), mask=use & (i >= 5) & (i <= 10))

    def qwen4_whole_rows(metadata):
        if metadata.dtype != torch.int32 or not metadata.is_contiguous() or metadata.numel() != 1024:
            raise ValueError("Expected Ascend 950 GBSA v8 int32[1024] metadata")
        _qwen4_whole_rows[(1,)](metadata)
        return metadata

    QWEN4_GBSA_COMPRESS_RATIO = 4
    QWEN4_GBSA_RESIDUAL_TOKENS = QWEN4_GBSA_COMPRESS_RATIO - 1
    QWEN4_GBSA_PAGE_SIZE = 128

    def qwen4_qsa_gbsa_attention(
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
        dense_only: bool = False,
        packed_stable: bool = False,
    ) -> torch.Tensor:
        from vllm_ascend.ops.gbsa import (
            generic_block_sparse_attention,
            generic_block_sparse_attention_metadata,
        )
        from vllm_ascend.ops.triton.qwen4_exp.gbsa_input_preparation import (
            qwen4_prepare_qsa_gbsa_inputs,
        )

        if key_cache.ndim != 4 or value_cache.ndim != 4:
            raise ValueError("QSA GBSA requires 4-D K/V caches")
        if key_cache.shape != value_cache.shape:
            raise ValueError("QSA GBSA requires matching K/V cache shapes")
        # The table width counts logical kernel pages; pool rows also include
        # packed gaps and therefore do not describe the sequence-length bound.
        logical_max_seqlen_kv = block_table.shape[1] * QWEN4_GBSA_PAGE_SIZE
        num_kv_heads = key_cache.shape[2]
        if query.dtype not in (torch.float16, torch.bfloat16):
            raise ValueError("QSA GBSA requires FP16/BF16 query")
        if key_cache.dtype != query.dtype or value_cache.dtype != query.dtype:
            raise ValueError("QSA GBSA requires matching Q/K/V dtypes")
        if compact_indices.shape[1] <= QWEN4_GBSA_RESIDUAL_TOKENS:
            raise ValueError("QSA GBSA requires compact LI-v2 indices")
        if min(key_cache.shape[:3]) == 0 or min(block_table.shape) == 0:
            raise ValueError("QSA GBSA requires nonempty KV cache and block table")
        if key_cache.shape != value_cache.shape or key_cache.shape[-1] != query.shape[-1]:
            raise ValueError("QSA GBSA requires matching KV shapes and Q/K head dimensions")
        if key_cache.shape[1] != QWEN4_GBSA_PAGE_SIZE:
            raise ValueError("QSA GBSA requires 128-token paged KV cache")
        if query.shape[1] % num_kv_heads:
            raise ValueError("QSA GBSA requires query heads divisible by KV heads")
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
            and max_query_len == 1
            and query.shape[0] == block_table.shape[0]
        ):
            # Single-token draft graphs replay one query per row, including padded requests.
            query_start_loc = torch.arange(query.shape[0] + 1, dtype=torch.int64, device=query.device)

        sparse_idx, sparse_count, kv_lengths, cu_q, page_table = qwen4_prepare_qsa_gbsa_inputs(
            compact_indices,
            logical_positions,
            seq_lens,
            token_to_req,
            block_table,
            num_kv_heads,
            query_start_loc,
            dense_only=dense_only,
        )
        common = dict(
            cu_seqlens_q=cu_q,
            seqused_kv=kv_lengths,
            layout_q="TND",
            layout_kv="PA_BBND",
            layout_sparse_pattern=4,
            mask_mode=1,
            quant_mode=0,
            softmax_precision=0,
            residual_block_mode=1,
            is_consistent_topk=False,
        )
        metadata = prepared_metadata
        if metadata is None:
            metadata = generic_block_sparse_attention_metadata(
                sparse_idx,
                sparse_count,
                query.shape[1],
                num_kv_heads,
                query.shape[-1],
                [1, QWEN4_GBSA_COMPRESS_RATIO],
                max_seqlen_q=effective_max_query_len,
                max_seqlen_kv=int(logical_max_seqlen_kv),
                **common,
            )
        if packed_stable:
            metadata = qwen4_whole_rows(metadata)
        use_direct_output = output.is_contiguous() and hasattr(
            torch.ops._C_ascend, "npu_generic_block_sparse_attention_out"
        )
        output_args = {"out": output} if use_direct_output else {}
        result, _ = generic_block_sparse_attention(
            query.contiguous(),
            key_cache,
            value_cache,
            sparse_idx,
            sparse_count,
            [1, QWEN4_GBSA_COMPRESS_RATIO],
            metadata=metadata,
            block_table=page_table,
            softmax_scale=query.shape[-1] ** -0.5,
            **output_args,
            **common,
        )
        if not use_direct_output:
            output.copy_(result)
        return output

    def _qwen4_ordered_qsa_gbsa(
        query,
        key_cache,
        value_cache,
        compact_indices,
        block_table,
        token_to_req,
        logical_positions,
        seq_lens,
        output,
        dense_only=False,
    ):
        n = query.shape[0]
        if n == 0:
            return output
        # prepare_qsa_gbsa_inputs inside qsa_gbsa_attention already sorts complete groups in Triton.
        # Repeat n < 32 up to 32 rows so CANN GBSA never enters Split-K, keeping 100% bitwise equality
        # across all dense tokens (logical_positions < 2048) between prefill/actor and decode/vllm.
        if n >= 32:
            return qwen4_qsa_gbsa_attention(
                query,
                key_cache,
                value_cache,
                compact_indices,
                block_table,
                token_to_req,
                logical_positions,
                seq_lens,
                output,
                dense_only=dense_only,
            )
        rep = (32 + n - 1) // n
        q_p = query.repeat(rep, 1, 1)[:32].contiguous()
        s_p = compact_indices.repeat(rep, 1)[:32].contiguous()
        r_p = token_to_req.repeat(rep)[:32].contiguous()
        p_p = logical_positions.repeat(rep)[:32].contiguous()
        o_p = torch.empty_like(q_p)
        qwen4_qsa_gbsa_attention(
            q_p, key_cache, value_cache, s_p, block_table, r_p, p_p, seq_lens, o_p, dense_only=dense_only
        )
        output.copy_(o_p[:n])
        return output

    def qwen4_ordered_qsa(
        query,
        key_cache,
        value_cache,
        compact_indices,
        block_table,
        token_to_req,
        logical_positions,
        seq_lens,
        output,
        max_seq_len=None,
        is_full_graph=False,
        **kwargs,
    ):
        from vllm_ascend.ops.triton.qwen4_exp.qsa import qwen4_sparse_rows

        has_sparse = is_full_graph or max_seq_len is None or max_seq_len > 2048
        _qwen4_ordered_qsa_gbsa(
            query,
            key_cache,
            value_cache,
            compact_indices,
            block_table,
            token_to_req,
            logical_positions,
            seq_lens,
            output,
            dense_only=has_sparse,
        )
        if has_sparse:
            qwen4_sparse_rows(
                query,
                key_cache,
                value_cache,
                compact_indices,
                block_table,
                token_to_req,
                logical_positions,
                seq_lens,
                output,
                compact=is_full_graph,
            )
        return output

    qwen4_decode_scope = ContextVar("qwen4_dense_decode_scope", default=None)
    _qwen4_reported_capture = set()

    @triton.jit
    def _qwen4_decode_geometry(
        positions,
        lengths,
        requests,
        table,
        indices,
        counts,
        visible,
        cu_q,
        pages,
        s_pos,
        s_len,
        s_req,
        s_tr,
        s_tc,
        nreq,
        real_rows,
        rows,
        COLUMNS: tl.constexpr,
        TABLE_BLOCK: tl.constexpr,
        KV_HEADS: tl.constexpr,
    ):
        row = tl.program_id(0)
        src = row % real_rows
        request = tl.load(requests + src * s_req)
        request = tl.where(request < 0, request + nreq, request)
        pos = tl.load(positions + src * s_pos)
        n = tl.minimum(tl.maximum(pos + 1, 0), tl.load(lengths + request * s_len))
        n = tl.where(pos < 2048, n, 0)
        group = tl.arange(0, 512)
        for h in tl.static_range(KV_HEADS):
            tl.store(indices + (h * rows + row) * 512 + group, tl.where(group < n // 4, group, -1))
            tl.store(counts + h * rows + row, n // 4)
        tl.store(visible + row, n)
        tl.store(cu_q + row, row)
        if row == 0:
            tl.store(cu_q + rows, rows)
        col = tl.arange(0, TABLE_BLOCK)
        page = tl.load(table + request * s_tr + col * s_tc, mask=col < COLUMNS, other=0)
        tl.store(pages + row * COLUMNS + col, page, mask=col < COLUMNS)

    def qwen4_build_geometry(query, key_cache, table, requests, positions, lengths, minimum_rows):
        from vllm_ascend.ops.gbsa import generic_block_sparse_attention_metadata

        n, heads, dim = query.shape
        kv = key_cache.shape[2]
        rows = max(n, minimum_rows)
        # The dense call sees at most 2,048 tokens. Sparse rows use the untouched full page table.
        cols = min(table.shape[1], 16)
        device = query.device
        indices = torch.empty((kv, rows, 512), dtype=torch.int32, device=device)
        counts = torch.empty((kv, rows), dtype=torch.int32, device=device)
        visible = torch.empty(rows, dtype=torch.int32, device=device)
        cu_q = torch.empty(rows + 1, dtype=torch.int64, device=device)
        pages = torch.empty((rows, cols), dtype=table.dtype, device=device)
        _qwen4_decode_geometry[(rows,)](
            positions,
            lengths,
            requests,
            table,
            indices,
            counts,
            visible,
            cu_q,
            pages,
            positions.stride(0),
            lengths.stride(0),
            requests.stride(0),
            *table.stride(),
            len(lengths),
            n,
            rows,
            cols,
            triton.next_power_of_2(cols),
            kv,
        )
        args = dict(
            cu_seqlens_q=cu_q,
            seqused_kv=visible,
            layout_q="TND",
            layout_kv="PA_BBND",
            layout_sparse_pattern=4,
            mask_mode=1,
            quant_mode=0,
            softmax_precision=0,
            residual_block_mode=1,
            is_consistent_topk=False,
        )
        meta = generic_block_sparse_attention_metadata(
            indices, counts, heads, kv, dim, [1, 4], max_seqlen_q=1, max_seqlen_kv=cols * 128, **args
        )
        return indices, counts, pages, meta, args

    def qwen4_dense_decode(
        query, key_cache, value_cache, table, requests, positions, lengths, output, bank, minimum_rows=32
    ):
        from vllm_ascend.ops.gbsa import generic_block_sparse_attention

        n, heads, dim = query.shape
        # Only reuse work when all layout inputs refer to the same live device buffers.
        tensors = (table, requests, positions, lengths)
        key = (
            query.device,
            n,
            heads,
            dim,
            key_cache.shape[2],
            minimum_rows,
            tuple((t.data_ptr(), tuple(t.shape), t.stride()) for t in tensors),
        )
        reused = key in bank
        if not reused:
            bank[key] = qwen4_build_geometry(
                query, key_cache, table, requests, positions, lengths, minimum_rows
            )
        if torch.npu.is_current_stream_capturing() and (n, reused) not in _qwen4_reported_capture:
            print(
                f"Q4_DENSE_DECODE_CAPTURE rows={n} reuse={reused} table_columns={table.shape[1]}", flush=True
            )
            _qwen4_reported_capture.add((n, reused))
        indices, counts, pages, meta, args = bank[key]
        rows = counts.shape[1]
        if n < rows:
            q = query.repeat((rows + n - 1) // n, 1, 1)[:rows].contiguous()
            dest = torch.empty_like(q)
        else:
            q = query.contiguous()
            dest = output if output.is_contiguous() else torch.empty_like(q)
        generic_block_sparse_attention(
            q,
            key_cache,
            value_cache,
            indices,
            counts,
            [1, 4],
            metadata=meta,
            block_table=pages,
            softmax_scale=dim**-0.5,
            out=dest,
            **args,
        )
        if dest is not output:
            output.copy_(dest[:n])
        return output

    @triton.jit
    def _qwen4_logical(ids, tab, req, pos, lens, out, counts, nreq, cols, ir, ic, tr, tc, rr, pr, lr):
        row = tl.program_id(0)
        r = tl.load(req + row * rr)
        r = tl.where(r < 0, r + nreq, r)
        p = tl.load(pos + row * pr)
        limit = tl.minimum(p + 1, tl.load(lens + r * lr))
        i = tl.arange(0, 512)
        g = tl.load(ids + row * ir + i * ic, mask=p >= 2048, other=-1)
        valid = (g >= 0) & (g < limit // 4)
        bits = tl.where(valid, g + 0x00800000, 0x7F000000).to(tl.float32, bitcast=True)
        s = tl.extra.cann.extension.sort(bits[None, :], dim=1, descending=False)
        g = s.reshape((512,)).to(tl.int32, bitcast=True) - 0x00800000
        pg = tl.load(
            tab + r * tr + g // 32 * tc, mask=(g >= 0) & (g < limit // 4) & (g // 32 < cols), other=-1
        )
        valid = pg >= 0
        dst = tl.cumsum(valid.to(tl.int32), 0) - 1
        for j in tl.static_range(4):
            tl.store(out + row * 2051 + dst * 4 + j, g * 4 + j, mask=valid)
        offset = 4 * tl.sum(valid.to(tl.int32), 0)
        j = tl.arange(0, 4)
        tail = tl.load(ids + row * ir + (512 + j) * ic, mask=(p >= 2048) & (j < 3), other=-1)
        pg = tl.load(
            tab + r * tr + tail // 128 * tc,
            mask=(tail >= 0) & (tail < limit) & (tail // 128 < cols),
            other=-1,
        )
        ok = pg >= 0
        dst = tl.cumsum(ok.to(tl.int32), 0) - 1
        tl.store(out + row * 2051 + offset + dst, tail, mask=ok)
        total = offset + tl.sum(ok.to(tl.int32), 0)
        z = tl.arange(0, 4096)
        tl.store(
            out + row * 2051 + z, tl.where((total == 0) & (z == 0), 0, -1), mask=(z >= total) & (z < 2051)
        )
        tl.store(counts + row, tl.maximum(total, 1))

    def qwen4_logical(q, k, v, ids, table, req, pos, lens, output, *, cu, max_query, all_sparse=True):
        from vllm_ascend.ops.gbsa import (
            generic_block_sparse_attention,
            generic_block_sparse_attention_metadata,
        )

        if (
            len(q)
            and q.dtype == torch.bfloat16
            and q.shape[1:] == (4, 256)
            and k.shape[1:3] == (128, 1)
            and ids.shape[1] == 515
        ):
            from vllm_ascend.models.qwen4_exp.gbsa_union import qwen4_response

            return qwen4_response(q, k, v, ids, table, req, pos, lens, output, all_sparse=all_sparse)
        n, heads, dim = q.shape
        sel = torch.empty((1, n, 2051), device=q.device, dtype=torch.int32)
        counts = torch.empty((1, n), device=q.device, dtype=torch.int32)
        _qwen4_logical[(n,)](
            ids,
            table,
            req,
            pos,
            lens,
            sel,
            counts,
            len(lens),
            table.shape[1],
            *ids.stride(),
            *table.stride(),
            req.stride(0),
            pos.stride(0),
            lens.stride(0),
        )
        common = dict(
            cu_seqlens_q=cu,
            seqused_kv=lens,
            mask_mode=0,
            softmax_precision=0,
            layout_q="TND",
            layout_kv="PA_BBND",
            layout_sparse_pattern=4,
            residual_block_mode=0,
        )
        meta = generic_block_sparse_attention_metadata(
            sel,
            counts,
            heads,
            1,
            dim,
            [1, 1],
            max_seqlen_q=max_query,
            max_seqlen_kv=128 * table.shape[1],
            **common,
        )
        direct = all_sparse and output.is_contiguous()
        tmp = output if direct else torch.empty_like(q)
        generic_block_sparse_attention(
            q.contiguous(),
            k,
            v,
            sel,
            counts,
            [1, 1],
            metadata=qwen4_whole_rows(meta),
            block_table=table.contiguous(),
            softmax_scale=0.0625,
            out=tmp,
            **common,
        )
        if not direct:
            output.copy_(tmp if all_sparse else torch.where(pos[:, None, None] >= 2048, tmp, output))
        return output

    @dataclass
    class Qwen4Group:
        rows: object
        requests: object
        token_request: torch.Tensor
        starts: torch.Tensor
        lengths: torch.Tensor
        max_count: int
        pages: int

    def qwen4_make_groups(spans, rows, device):
        if spans is None or sum(n for _, n, _ in spans) != rows:
            return None

        groups = [[], []]
        prompt_intervals = []
        offset = 0
        for request, (start, count, prompt_prefix) in enumerate(spans):
            dense = max(0, min(count, 2048 - start))
            grouped = max(dense, min(count, min(prompt_prefix, QWEN4_MAX_CANONICAL_TOKENS) - start))
            if dense:
                groups[0].append((request, offset, dense, start + dense))
            if grouped > dense:
                prompt_intervals.append((request, offset + dense, grouped - dense, start + dense))
            if count > grouped:
                groups[1].append((request, offset + grouped, count - grouped, start + count))
            offset += count
        if all(start + count <= 2048 for start, count, _ in spans):
            return None

        def pack(records):
            if not records:
                return None
            reqs, first, count, lens = zip(*records, strict=True)
            limit = first[-1] + count[-1]
            if sum(count) == limit - first[0]:
                selection = slice(first[0], limit)
            else:
                selection = torch.tensor(
                    [j for _, s, n, _ in records for j in range(s, s + n)], device=device
                )
            take = None if reqs == tuple(range(len(spans))) else torch.tensor(reqs, device=device)
            offsets = [0]
            for size in count:
                offsets.append(offsets[-1] + size)
            # Input segment boundaries are host-owned. Transfer once and share across layers.
            tokens = torch.tensor(
                [i for i, n in enumerate(count) for _ in range(n)], device=device, dtype=torch.int32
            )
            starts = torch.tensor(offsets, device=device, dtype=torch.int64)
            ends = torch.tensor(lens, device=device, dtype=torch.int32)
            return Qwen4Group(selection, take, tokens, starts, ends, max(count), (max(lens) + 127) // 128)

        return (pack(groups[0]), pack(groups[1]), tuple(prompt_intervals))

    def qwen4_run_groups(groups, q, k, v, ids, table, positions, output):

        dense, response, intervals = groups
        for request, offset, count, start in intervals:
            rows = slice(offset, offset + count)
            qwen4_prompt_qsa(q[rows], k, v, ids[rows], table[request : request + 1], start, output[rows])
        for grouped, group in zip((True, False), (dense, response), strict=True):
            if group is None:
                continue
            idx = group.rows
            pages = table[:, : group.pages]
            if group.requests is not None:
                pages = pages.index_select(0, group.requests)
            selection = isinstance(idx, slice)
            qq, ii, pp = (t[idx] if selection else t.index_select(0, idx) for t in (q, ids, positions))
            dst = output[idx] if selection else torch.empty_like(qq)
            if grouped:
                qwen4_qsa_gbsa_attention(
                    qq,
                    k,
                    v,
                    ii,
                    pages,
                    group.token_request,
                    pp,
                    group.lengths,
                    dst,
                    query_start_loc=group.starts,
                    max_query_len=group.max_count,
                    packed_stable=True,
                )
            else:
                qwen4_logical(
                    qq,
                    k,
                    v,
                    ii,
                    pages,
                    group.token_request,
                    pp,
                    group.lengths,
                    dst,
                    cu=group.starts,
                    max_query=group.max_count,
                )
            if not selection:
                output.index_copy_(0, idx, dst)
        return output

    QWEN4_WIDTH = 1024
    # At one 256-wide BF16 KV head, two 32K caches occupy 32 MiB per rank.
    QWEN4_MAX_CANONICAL_TOKENS = 32768

    @lru_cache(maxsize=8)
    def _qwen4_coordinates(device, stream, base):
        with torch.inference_mode(False), torch.no_grad():
            opts = dict(device=device, dtype=torch.int32)
            positions = torch.arange(base, base + QWEN4_WIDTH, **opts)
            tail = ((positions[:, None] + 1) // 4) * 4 + torch.arange(3, **opts)
            groups = torch.arange(512, **opts).expand(QWEN4_WIDTH, -1)
            dummy = torch.cat([groups, torch.where(tail <= positions[:, None], tail, -1)], 1)
            cu = torch.tensor([0, QWEN4_WIDTH], device=device, dtype=torch.int64)
            end = torch.tensor([base + QWEN4_WIDTH], **opts)
            return positions, torch.zeros_like(positions), cu, end, dummy

    def qwen4_prompt_qsa(q, k, v, ids, table, start, output):
        if start < 2048 or table.shape[0] != 1 or len(q) != len(ids):
            raise ValueError("Expected a single sparse prompt interval")
        if start < 8192 and len(q):
            take = min(len(q), 8192 - start)
            from vllm_ascend.models.qwen4_exp.gbsa_union import qwen4_logical_prompt

            qwen4_logical_prompt(q[:take], k, v, ids[:take], table, start, output[:take], full_prompt=8192)
            if take < len(q):
                qwen4_prompt_qsa(q[take:], k, v, ids[take:], table, start + take, output[take:])
            return output
        stop = start + len(q)
        live_pages = (stop + 127) // 128
        if table.shape[1] < live_pages:
            raise ValueError("Incomplete live prompt page table")
        stream = torch.npu.current_stream(q.device).npu_stream
        full_pages = ((stop + QWEN4_WIDTH - 1) // QWEN4_WIDTH) * QWEN4_WIDTH // 128
        if 128 * full_pages > QWEN4_MAX_CANONICAL_TOKENS:
            raise ValueError("Canonical attention exceeds its scratch bound")
        real = table[0, :live_pages]
        if full_pages > live_pages:
            real = torch.cat((real, real[:1].expand(full_pages - live_pages)))
        addresses = real.long()
        local_k = k.index_select(0, addresses)
        local_v = v.index_select(0, addresses)
        local_table = torch.arange(full_pages, device=q.device, dtype=table.dtype)[None]
        for base in range(start // QWEN4_WIDTH * QWEN4_WIDTH, stop, QWEN4_WIDTH):
            left, right = max(start, base), min(stop, base + QWEN4_WIDTH)
            src = slice(left - start, right - start)
            dst = slice(left - base, right - base)
            positions, requests, cu, end, dummy = _qwen4_coordinates(q.device, stream, base)
            npage = (base + QWEN4_WIDTH) // 128
            pages = local_table[:, :npage]
            if right - left == QWEN4_WIDTH:
                query, selection = q[src].contiguous(), ids[src]
            else:
                query = q.new_zeros((QWEN4_WIDTH, *q.shape[1:]))
                selection = dummy.clone()
                query[dst].copy_(q[src])
                selection[dst].copy_(ids[src])
            result = torch.empty_like(query)
            qwen4_qsa_gbsa_attention(
                query,
                local_k[:npage],
                local_v[:npage],
                selection,
                pages,
                requests,
                positions,
                end,
                result,
                query_start_loc=cu,
                max_query_len=QWEN4_WIDTH,
                packed_stable=True,
            )
            output[src].copy_(result[dst])
        return output
