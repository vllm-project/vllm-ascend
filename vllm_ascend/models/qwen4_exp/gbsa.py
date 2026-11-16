# SPDX-License-Identifier: Apache-2.0
"""Adapt the generic CANN GBSA operator to Qwen4Exp QSA semantics (BF16 / MXFP8 / MXFP4 / INT8)."""

import torch
from vllm import envs

from vllm_ascend.ops.gbsa import (
    GBSAQuantMode,
    generic_block_sparse_attention,
    generic_block_sparse_attention_metadata,
)
from vllm_ascend.ops.triton.qwen4_exp.gbsa_input_preparation import prepare_qsa_gbsa_inputs
from vllm_ascend.ops.triton.qwen4_exp.gbsa_packing import pack_selected_kv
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


_checked_metadata_devices: set[torch.device] = set()


def _use_batch_invariant_gbsa_schedule(metadata: torch.Tensor) -> None:
    """Select the CANN v8 non-split schedule: a single core owns each (query, KV head)."""
    # generic_block_sparse_attention_metadata_kernel.h defines the 1024-int v8 wire format.
    # Reject an unfamiliar layout before writing to the scheduling fields.
    if metadata.dtype != torch.int32 or metadata.shape != (1024,):
        raise RuntimeError("Unexpected CANN GBSA metadata layout in batch-invariant mode")
    if metadata.device not in _checked_metadata_devices:
        # All calls on this worker use the same loaded CANN library. Check once
        # during warm-up; a D2H read on every decode step serializes the stream.
        if metadata[:3].tolist() != [0x5341534D, 8, 272]:
            raise RuntimeError("Batch-invariant GBSA requires the CANN v8 scheduling metadata")
        _checked_metadata_devices.add(metadata.device)
    # fdActiveCoreNum, decodePerCoreTaskNum, combineTaskNum, fdScheduleFlags,
    # fdTotalFlatTaskNum, fdPartialTaskNum. Retain FD_ACTUAL_BLOCK_PREFIX.
    metadata[5:11].zero_()
    metadata[8].fill_(2)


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

    # Packed rows have independent boundaries. Quantized caches retain their
    # native layout because their scale planes are indexed by physical page.
    pack_rows = envs.VLLM_BATCH_INVARIANT and quant_mode == GBSAQuantMode.NO_QUANT
    if pack_rows:
        query_start_loc = None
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
    if pack_rows:
        if layout_kv == "PA_BNBD":
            key_cache = key_cache.transpose(1, 2)
            value_cache = value_cache.transpose(1, 2)
        # Limit temporary KV storage; each query sees all of its selected blocks.
        # Packing changes indices and lengths, so rebuild metadata per chunk
        # instead of reusing metadata prepared for the original paged layout.
        for first in range(0, query.shape[0], 32):
            rows = slice(first, first + 32)
            packed_k, packed_v, idx, lens, table = pack_selected_kv(
                key_cache,
                value_cache,
                page_table[rows],
                sparse_idx[:, rows],
                sparse_count[:, rows],
                kv_lengths[rows],
            )
            size = lens.shape[0]
            output[rows].copy_(
                _run_packed_gbsa(
                    query[rows],
                    packed_k,
                    packed_v,
                    idx,
                    sparse_count[:, rows].contiguous(),
                    lens,
                    cu_q[: size + 1],
                    table,
                    table.shape[1] * GBSA_PAGE_SIZE,
                    1,
                )
            )
        return output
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


def _run_packed_gbsa(
    query,
    key_cache,
    value_cache,
    sparse_idx,
    sparse_count,
    kv_lengths,
    cu_q,
    page_table,
    logical_max_seqlen_kv,
    effective_max_query_len,
):
    num_kv_heads = key_cache.shape[2]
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
    metadata = generic_block_sparse_attention_metadata(
        sparse_idx,
        sparse_count,
        query.shape[1],
        num_kv_heads,
        query.shape[-1],
        [1, GBSA_COMPRESS_RATIO],
        max_seqlen_q=effective_max_query_len,
        max_seqlen_kv=logical_max_seqlen_kv,
        **common,
    )
    _use_batch_invariant_gbsa_schedule(metadata)
    result, _ = generic_block_sparse_attention(
        query.contiguous(),
        key_cache,
        value_cache,
        sparse_idx,
        sparse_count,
        [1, GBSA_COMPRESS_RATIO],
        metadata=metadata,
        block_table=page_table,
        softmax_scale=query.shape[-1] ** -0.5,
        **common,
    )
    return result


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
