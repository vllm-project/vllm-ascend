# SPDX-License-Identifier: Apache-2.0
"""NPU sparse attention ops for MiniMax-M3 on Ascend."""

from __future__ import annotations

from functools import lru_cache
from inspect import signature
from typing import Any, cast

import torch
import torch.distributed
import torch_npu
from vllm.distributed import get_tp_group
from vllm.distributed.parallel_state import GroupCoordinator

from vllm_ascend.device.hardware_profile import HardwareCapability, get_current_hardware_profile
from vllm_ascend.models.minimax_m3.ops.msa_m3_mxfp4 import mxfp4_index_score
from vllm_ascend.ops.triton.msa.msa_m3_index_postprocess import index_decode_topk_fused
from vllm_ascend.ops.triton.msa.msa_m3_index_topk import merge_index_pages
from vllm_ascend.ops.triton.sharded_indexer import (
    build_local_key_lengths,
    pack_local_candidates,
)

_MSA_INDEX_BLOCK_SIZE = 128
_GBSA_MASK_MODE_CAUSAL = 1
_GBSA_NO_QUANT = 0
_GBSA_FP8_STATIC_CAST_P = 5
_GBSA_INT8_FULL_QUANT = 7
_GBSA_Q_FP8_KV_FP4 = 8
_GBSA_SOFTMAX_PRECISION = 0
_GBSA_FP8_SOFTMAX_PRECISION = 1
_MSA_SCORE_BLOCK_ALIGNMENT = 16
# At TP4 a 96 KiB pack saves 288 KiB of receive storage per rank. Below
# this crossover, AllGather is competitive on the small decode graphs.
_MIN_INDEX_EXCHANGE_SAVINGS = 288 * 1024
_FP8_E4M3_MAX = 448.0

# CANN restricts ``topk`` to this range.
_INDEX_SCORE_TOPK_MAX = 128
# The operator produces incorrect results when topk is not a multiple of 8.
_INDEX_SCORE_TOPK_WRITE_ALIGNMENT = 8

if get_current_hardware_profile().supports(HardwareCapability.FP8_ATTENTION):
    from vllm_ascend.ops.triton.msa.msa_m3_index_topk import (
        minimax_m3_index_topk as _minimax_m3_index_prefill_topk,
    )
elif get_current_hardware_profile().supports(HardwareCapability.RUNTIME_CUSTOM_OPS):
    from vllm_ascend.models.minimax_m3.ops.msa_m3_triton import (
        minimax_m3_index_topk as _minimax_m3_index_prefill_topk,
    )


def _as_ascendc_index_kv_cache(
    index_kv_cache: torch.Tensor | tuple[torch.Tensor, ...],
) -> torch.Tensor:
    """Convert the runtime index K cache to the AscendC BBND layout.

    The model runner binds this K-only cache as a one-element tuple whose
    tensor is shaped ``[num_blocks, 128, head_dim]``. Direct calls may pass
    that tensor without the tuple. MsaIndexScore expects the BBND shape
    ``[num_blocks, 128, 1, head_dim]`` instead.
    """
    if isinstance(index_kv_cache, (tuple, list)):
        index_kv_cache = index_kv_cache[0]
    return index_kv_cache.unsqueeze(2)


def _index_key_scale(index_kv_cache: torch.Tensor | tuple[torch.Tensor, ...] | list[torch.Tensor]) -> torch.Tensor:
    """Return the INT8 index cache's scale companion.

    A bare int8 cache tensor carries no scale: indexing [1] would silently
    slice block 1 of the cache and feed it to the operator as key_scale.
    """
    if isinstance(index_kv_cache, torch.Tensor):
        raise ValueError("INT8 index cache requires the (cache, scale) pair, got a bare tensor")
    return index_kv_cache[1]


def _quantize_index_int8(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    quantized, scale = torch_npu.npu_dynamic_quant(x.contiguous())
    # MsaIndexScoreV2 requires positive scales, including for all-zero rows.
    return quantized, torch.where(scale > 0, scale, 1.0)


def _split_main_kv_cache(
    kv_cache: torch.Tensor | tuple[torch.Tensor, ...] | list[torch.Tensor],
) -> tuple[torch.Tensor, torch.Tensor]:
    if isinstance(kv_cache, (tuple, list)):
        if len(kv_cache) < 2:
            raise ValueError("Main kv cache tuple must contain K and V tensors")
        k_cache, v_cache = kv_cache[0], kv_cache[1]
    else:
        if kv_cache.ndim != 5:
            raise ValueError(f"Unexpected main kv cache ndim: {kv_cache.ndim}")
        if kv_cache.shape[0] == 2:
            k_cache, v_cache = kv_cache[0], kv_cache[1]
        elif kv_cache.shape[1] == 2:
            k_cache, v_cache = kv_cache[:, 0], kv_cache[:, 1]
        else:
            raise ValueError(f"Unexpected main kv cache shape: {tuple(kv_cache.shape)}")
    if k_cache.ndim != 4 or v_cache.ndim != 4:
        raise ValueError(f"Unexpected split main kv cache shapes: {tuple(k_cache.shape)}, {tuple(v_cache.shape)}")
    return k_cache, v_cache


def _select_num_idx_from_topk(topk_idx: torch.Tensor) -> torch.Tensor:
    return (topk_idx >= 0).sum(dim=-1).to(dtype=torch.int32)


def _to_fp8_e4m3(tensor: torch.Tensor) -> torch.Tensor:
    if tensor.dtype == torch.float8_e4m3fn:
        return tensor
    return tensor.clamp(min=-_FP8_E4M3_MAX, max=_FP8_E4M3_MAX).to(torch.float8_e4m3fn)


def _build_cu_seqlens_q(query_lens: torch.Tensor) -> torch.Tensor:
    cu_seqlens_q = torch.empty(
        query_lens.numel() + 1,
        dtype=torch.int64,
        device=query_lens.device,
    )
    cu_seqlens_q[0] = 0
    torch.cumsum(
        query_lens.to(dtype=torch.int64),
        dim=0,
        out=cu_seqlens_q[1:],
    )
    return cu_seqlens_q


def _gbsa_softmax_precision(kv_cache_dtype: torch.dtype, fp8_bnbd: bool = False) -> int:
    if fp8_bnbd:
        # Regular A5 FP8 with PA_BNBD requires high precision (0) and GQA group <= 16.
        return _GBSA_SOFTMAX_PRECISION
    if kv_cache_dtype == torch.float8_e4m3fn:
        return _GBSA_FP8_SOFTMAX_PRECISION
    if kv_cache_dtype == torch.bfloat16:
        return get_current_hardware_profile().minimax_m3_gbsa_bf16_softmax_precision
    return _GBSA_SOFTMAX_PRECISION


def _gbsa_quant_mode(kv_cache_dtype: torch.dtype) -> int:
    if kv_cache_dtype == torch.uint8:
        return _GBSA_Q_FP8_KV_FP4
    if kv_cache_dtype == torch.float8_e4m3fn:
        return _GBSA_FP8_STATIC_CAST_P
    if kv_cache_dtype == torch.int8:
        return _GBSA_INT8_FULL_QUANT
    return _GBSA_NO_QUANT


def _decode_gbsa_metadata_key(
    num_tokens: int,
    num_heads: int,
    num_kv_heads: int,
    head_size: int,
    topk: int,
    query_len: int,
    kv_cache_dtype: torch.dtype = torch.bfloat16,
    fp8_bnbd: bool = False,
) -> tuple[Any, ...]:
    return (
        (num_tokens, num_heads, head_size),
        (num_kv_heads, num_tokens, topk),
        (num_kv_heads, num_tokens),
        num_kv_heads,
        query_len,
        kv_cache_dtype,
        _gbsa_softmax_precision(kv_cache_dtype, fp8_bnbd),
    )


def _gbsa_kv_layout(quant_mode: int, fp8_bnbd: bool) -> str:
    return "PA_BNBD" if quant_mode in (_GBSA_INT8_FULL_QUANT, _GBSA_Q_FP8_KV_FP4) or fp8_bnbd else "PA_BBND"


def _build_generic_block_sparse_attention_metadata(
    topk_idx: torch.Tensor,
    select_num_idx: torch.Tensor,
    cu_seqlens_q: torch.Tensor,
    seq_lens: torch.Tensor,
    *,
    num_heads: int,
    num_kv_heads: int,
    head_size: int,
    block_size: int,
    max_query_len: int,
    quant_mode: int,
    softmax_precision: int,
    fp8_bnbd: bool = False,
) -> torch.Tensor:
    from cann_ops_transformer.ops import generic_block_sparse_attention_metadata

    return generic_block_sparse_attention_metadata(
        topk_idx,
        select_num_idx,
        num_heads,
        num_kv_heads,
        head_size,
        [1, block_size],
        cu_seqlens_q=cu_seqlens_q,
        seqused_kv=seq_lens,
        max_seqlen_q=max_query_len,
        layout_q="TND",
        layout_kv=_gbsa_kv_layout(quant_mode, fp8_bnbd),
        mask_mode=_GBSA_MASK_MODE_CAUSAL,
        quant_mode=quant_mode,
        softmax_precision=softmax_precision,
    )


def _decode_gbsa_block_counts(
    seq_lens: torch.Tensor,
    query_len: int,
    num_kv_heads: int,
    topk: int,
    logical_block_count: int,
) -> torch.Tensor:
    # Match the causal validity mask in index_decode_topk_fused, including
    # zero-length graph padding and each speculative token's query offset.
    offsets = torch.arange(query_len, dtype=torch.int32, device=seq_lens.device)
    visible_blocks = torch.div(
        seq_lens[:, None] - query_len + offsets + _MSA_INDEX_BLOCK_SIZE,
        _MSA_INDEX_BLOCK_SIZE,
        rounding_mode="floor",
    ).clamp_(0, min(topk, logical_block_count))
    return visible_blocks.reshape(1, -1).expand(num_kv_heads, -1).contiguous()


@torch.no_grad()
def prepare_decode_gbsa_metadata(
    seq_lens: torch.Tensor,
    cu_seqlens_q: torch.Tensor,
    query_len: int,
    num_heads: int,
    num_kv_heads: int,
    head_size: int,
    topk: int,
    logical_block_count: int,
    kv_cache_dtype: torch.dtype = torch.bfloat16,
    fp8_bnbd: bool = False,
) -> torch.Tensor:
    """Prepare a supported decode schedule before any layer's IndexScore."""
    counts = _decode_gbsa_block_counts(seq_lens, query_len, num_kv_heads, topk, logical_block_count)
    # CANN's metadata operator reads block counts, not selected block IDs;
    # sparse_block_indices supplies only the [heads, tokens, topk] shape.
    indices_shape = torch.empty((*counts.shape, topk), dtype=torch.int32, device=seq_lens.device)
    return _build_generic_block_sparse_attention_metadata(
        indices_shape,
        counts,
        cu_seqlens_q,
        seq_lens,
        num_heads=num_heads,
        num_kv_heads=num_kv_heads,
        head_size=head_size,
        block_size=_MSA_INDEX_BLOCK_SIZE,
        max_query_len=query_len,
        quant_mode=_gbsa_quant_mode(kv_cache_dtype),
        softmax_precision=_gbsa_softmax_precision(kv_cache_dtype, fp8_bnbd),
        fp8_bnbd=fp8_bnbd,
    )


def _sort_valid_gbsa_prefix(
    topk_idx: torch.Tensor,
    select_num_idx: torch.Tensor,
) -> torch.Tensor:
    """Sort valid logical blocks, preserving counts and trailing -1 padding."""
    # Logical block IDs are small exact FP32 integers. Sorting FP32 avoids
    # the slow integer Sort path on Ascend; GBSA still consumes int32 IDs.
    indices = topk_idx.to(dtype=torch.float32)
    positions = torch.arange(indices.shape[-1], device=indices.device, dtype=torch.int32)
    valid = (positions < select_num_idx.unsqueeze(-1)) & (indices >= 0)
    sentinel = float("inf")
    keys = torch.where(valid, indices, sentinel)
    ordered = torch.sort(keys, dim=-1).values
    return torch.where(ordered == sentinel, -1, ordered).to(dtype=torch.int32).contiguous()


def _supports_gbsa_metadata_reuse(q_dtype: torch.dtype, kv_dtype: torch.dtype) -> bool:
    if q_dtype != kv_dtype:
        return kv_dtype == torch.uint8 and q_dtype == torch.float8_e4m3fn
    if kv_dtype == torch.int8:
        return get_current_hardware_profile().supports(HardwareCapability.MINIMAX_M3_INT8_SPARSE_ATTENTION)
    if kv_dtype == torch.float8_e4m3fn:
        return get_current_hardware_profile().supports(HardwareCapability.FP8_ATTENTION)
    return kv_dtype in (torch.uint8, torch.bfloat16)


@torch.no_grad()
def _run_generic_block_sparse_attention(
    q: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    topk_idx: torch.Tensor,
    block_table: torch.Tensor,
    select_num_idx: torch.Tensor,
    cu_seqlens_q: torch.Tensor,
    seq_lens: torch.Tensor,
    *,
    num_kv_heads: int,
    sm_scale: float,
    block_size: int,
    max_query_len: int = -1,
    dequant_scale: torch.Tensor | tuple[torch.Tensor, torch.Tensor] | None = None,
    int8_k_scale: torch.Tensor | None = None,
    int8_v_scale: torch.Tensor | None = None,
    int8_p_scale: torch.Tensor | None = None,
    gbsa_metadata_cache: dict[tuple[Any, ...], torch.Tensor] | None = None,
    indices_are_sorted: bool = False,
) -> torch.Tensor:
    """Run MiniMax-M3 sparse attention through CANN Ops GBSA."""
    select_num_idx = select_num_idx.to(dtype=torch.int32).contiguous()
    if indices_are_sorted:
        if topk_idx.dtype != torch.int32 or not topk_idx.is_contiguous():
            raise ValueError("Pre-sorted GBSA indices must be contiguous int32")
    else:
        topk_idx = _sort_valid_gbsa_prefix(topk_idx, select_num_idx)
    block_table = block_table.to(dtype=torch.int32).contiguous()
    cu_seqlens_q = cu_seqlens_q.to(dtype=torch.int64).contiguous()
    seq_lens = seq_lens.to(dtype=torch.int32).contiguous()

    quant_mode = _gbsa_quant_mode(key.dtype)
    fp8_bnbd = quant_mode == _GBSA_FP8_STATIC_CAST_P and key.shape[1:3] == (num_kv_heads, block_size)
    softmax_precision = _gbsa_softmax_precision(key.dtype, fp8_bnbd)
    quant_kwargs: dict[str, Any] = {}
    if key.dtype == torch.uint8:
        if (
            value.dtype != key.dtype
            or not isinstance(dequant_scale, tuple)
            or len(dequant_scale) != 2
            or any(scale.dtype != torch.bfloat16 for scale in dequant_scale)
            or any(scale.shape != (*key.shape[:-1], q.shape[-1] // 16) for scale in dequant_scale)
        ):
            raise TypeError("A8C4 requires FP4 K/V and separate BF16 scales")
        if q.dtype != torch.float8_e4m3fn:
            q = _to_fp8_e4m3(q)
        quant_mode = _GBSA_Q_FP8_KV_FP4
        softmax_precision = 0
        quant_kwargs = {
            "attention_out_dtype": torch.bfloat16,
            "k_dequant_scale": dequant_scale[0],
            "v_dequant_scale": dequant_scale[1],
        }
    elif key.dtype == torch.float8_e4m3fn:
        if value.dtype != torch.float8_e4m3fn:
            raise TypeError("MiniMax-M3 FP8 sparse attention requires both K and V caches in E4M3")
        q = _to_fp8_e4m3(q)
        # Native BBND keeps fast softmax. BNBD uses the high-precision FP8 path.
        quant_kwargs = {"attention_out_dtype": torch.bfloat16}
    elif key.dtype == torch.int8:
        q_int8, q_scale = torch_npu.npu_dynamic_quant(q.flatten(0, 1).contiguous())
        q_scale = q_scale.view(q.shape[:-1])
        q = q_int8.view_as(q)
        quant_kwargs = {
            "q_dequant_scale": q_scale,
            "k_dequant_scale": int8_k_scale,
            "v_dequant_scale": int8_v_scale,
            "p_quant_scale": int8_p_scale,
            "attention_out_dtype": torch.bfloat16,
        }
    elif q.dtype != key.dtype or value.dtype != key.dtype:
        raise TypeError("MiniMax-M3 sparse attention requires Q, K, and V to have the same dtype")

    block_shape = [1, block_size]
    from cann_ops_transformer.ops import generic_block_sparse_attention

    # Fused C8 IndexScore provides layer-independent counts even for ragged prefill.
    reuse_metadata = (
        gbsa_metadata_cache is not None
        and block_size == _MSA_INDEX_BLOCK_SIZE
        and max_query_len > 0
        and (q.shape[0] == seq_lens.numel() * max_query_len or (indices_are_sorted and key.dtype == torch.int8))
        and _supports_gbsa_metadata_reuse(q.dtype, key.dtype)
    )
    cache = gbsa_metadata_cache if reuse_metadata else None
    cache_key = (
        tuple(q.shape),
        tuple(topk_idx.shape),
        tuple(select_num_idx.shape),
        num_kv_heads,
        max_query_len,
        key.dtype,
        softmax_precision,
    )
    gbsa_metadata = cache.get(cache_key) if cache is not None else None
    if gbsa_metadata is None:
        gbsa_metadata = _build_generic_block_sparse_attention_metadata(
            topk_idx,
            select_num_idx,
            cu_seqlens_q,
            seq_lens,
            num_heads=q.shape[1],
            num_kv_heads=num_kv_heads,
            head_size=q.shape[2],
            block_size=block_size,
            max_query_len=max_query_len,
            quant_mode=quant_mode,
            softmax_precision=softmax_precision,
            fp8_bnbd=fp8_bnbd,
        )
        if cache is not None:
            cache[cache_key] = gbsa_metadata
    out, _ = generic_block_sparse_attention(
        q,
        key,
        value,
        topk_idx,
        select_num_idx,
        block_shape,
        metadata=gbsa_metadata,
        cu_seqlens_q=cu_seqlens_q,
        seqused_kv=seq_lens,
        block_table=block_table,
        layout_q="TND",
        layout_kv=_gbsa_kv_layout(quant_mode, fp8_bnbd),
        softmax_scale=sm_scale,
        mask_mode=_GBSA_MASK_MODE_CAUSAL,
        quant_mode=quant_mode,
        softmax_precision=softmax_precision,
        return_softmax_lse=False,
        **quant_kwargs,
    )
    return out


@torch.no_grad()
def _minimax_m3_index_score(
    idx_q: torch.Tensor | tuple[torch.Tensor, torch.Tensor],
    index_kv_cache: torch.Tensor | tuple[torch.Tensor, ...],
    block_table: torch.Tensor,
    cu_seqlens_q: torch.Tensor,
    seq_lens: torch.Tensor,
    start_loc: torch.Tensor,
    causal_mask: torch.Tensor | None,
    *,
    init_blocks: int = 0,
    local_blocks: int = 0,
) -> torch.Tensor:
    """Compute MSA index scores with the CANN operator.

    ``start_loc`` is the current query block in the complete block table.
    A causal mask selects sparse mode 3; passing no mask selects dense mode 0.
    ``init_blocks`` and ``local_blocks`` are kept for parity with the index
    scoring interface; candidate forcing is applied by the TopK stage.

    An INT8 index cache (with its per-token ``key_scale``) selects the native
    A8C8 path: the BF16 query is quantized per token/head on the fly and the
    operator call is switched to ``msa_index_score_v2``.
    """
    if isinstance(index_kv_cache, tuple) and len(index_kv_cache) == 2 and index_kv_cache[0].dtype == torch.uint8:
        return mxfp4_index_score(
            idx_q,
            index_kv_cache,
            start_loc,
            block_table=block_table,
            atten_mask=causal_mask,
            actual_seq_qlen=cu_seqlens_q,
            actual_seq_klen=seq_lens,
            layout_key="BBND",
            sparse_mode=3 if causal_mask is not None else 0,
            init_blocks=0,
            local_blocks=0,
        )

    if isinstance(idx_q, tuple):
        raise ValueError("Packed index queries require an MXFP4 cache")
    key = _as_ascendc_index_kv_cache(index_kv_cache)
    if key.dtype == torch.int8:
        from cann_ops_transformer.ops import msa_index_score_v2

        idx_q_int8, query_scale = _quantize_index_int8(idx_q)
        return msa_index_score_v2(
            idx_q_int8,
            key,
            start_loc,
            block_table=block_table,
            query_scale=query_scale,
            key_scale=_index_key_scale(index_kv_cache).transpose(1, 2),
            atten_mask=causal_mask,
            actual_seq_qlen=cu_seqlens_q,
            actual_seq_klen=seq_lens,
            layout_key="BBND",
            sparse_mode=3 if causal_mask is not None else 0,
            init_blocks=0,
            local_blocks=0,
        )
    from cann_ops_transformer.ops import msa_index_score

    if torch.float8_e4m3fn == key.dtype and idx_q.dtype != key.dtype:
        idx_q = _to_fp8_e4m3(idx_q)
    return msa_index_score(
        idx_q,
        key,
        start_loc,
        block_table=block_table,
        atten_mask=causal_mask,
        actual_seq_qlen=cu_seqlens_q,
        actual_seq_klen=seq_lens,
        layout_key="BBND",
        sparse_mode=3 if causal_mask is not None else 0,
        init_blocks=0,
        local_blocks=0,
    )


@torch.no_grad()
def _minimax_m3_index_score_topk(
    idx_q: torch.Tensor | tuple[torch.Tensor, torch.Tensor],
    index_kv_cache: torch.Tensor | tuple[torch.Tensor, ...],
    block_table: torch.Tensor,
    cu_seqlens_q: torch.Tensor,
    seq_lens: torch.Tensor,
    start_loc: torch.Tensor,
    causal_mask: torch.Tensor | None,
    *,
    topk: int,
    init_blocks: int = 0,
    local_blocks: int = 0,
    need_counts: bool = True,
    return_values: bool = False,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Run the CANN MsaIndexScore TopK fusion and return its block indices.

    With ``return_values=True``, each block ID is paired with its FP32 score
    so Indexer CP can merge candidates across ranks. Otherwise the second
    output is the per-row valid count if supplied or requested, or ``None``.

    Returns ``[num_index_heads, total_q, topk]`` int32 logical block IDs, already
    ordered by the operator, plus the valid count or the selected FP32 scores.
    """
    if isinstance(index_kv_cache, tuple) and len(index_kv_cache) == 2 and index_kv_cache[0].dtype == torch.uint8:
        output = mxfp4_index_score(
            idx_q,
            index_kv_cache,
            start_loc,
            block_table=block_table,
            actual_seq_qlen=cu_seqlens_q,
            actual_seq_klen=seq_lens,
            atten_mask=causal_mask,
            layout_key="BBND",
            sparse_mode=3 if causal_mask is not None else 0,
            return_choice=2 if return_values else 1,
            topk=topk,
            init_blocks=init_blocks,
            local_blocks=local_blocks,
        )
        if return_values:
            return output[0], output[1]
        return _split_fused_index_score_output(output, need_counts=need_counts)

    if isinstance(idx_q, tuple):
        raise ValueError("Packed index queries require an MXFP4 cache")
    from cann_ops_transformer.ops import msa_index_score

    index_kv_cache_bbnd = _as_ascendc_index_kv_cache(index_kv_cache)
    if index_kv_cache_bbnd.dtype == torch.int8:
        # INT8 C8 index cache: score through the A8C8 operator and ride its
        # fused TopK output, mirroring the BF16 route below.
        from cann_ops_transformer.ops import msa_index_score_v2

        idx_q_int8, query_scale = _quantize_index_int8(idx_q)
        output = msa_index_score_v2(
            idx_q_int8,
            index_kv_cache_bbnd,
            start_loc,
            return_choice=2 if return_values else 1,  # 2: page IDs + FP32 scores; 1: indices only
            topk=topk,
            block_table=block_table,
            query_scale=query_scale,
            key_scale=_index_key_scale(index_kv_cache).transpose(1, 2),
            atten_mask=causal_mask,
            actual_seq_qlen=cu_seqlens_q,
            actual_seq_klen=seq_lens,
            layout_key="BBND",  # paged key: [num_blocks, block_size, heads, dim]
            # 3 requires ``atten_mask`` and 0 forbids it, so both follow the same call.
            sparse_mode=3 if causal_mask is not None else 0,
            init_blocks=init_blocks,
            local_blocks=local_blocks,
        )
        if return_values:
            return output[0], output[1]
        return _split_fused_index_score_output(output, need_counts=need_counts)
    if index_kv_cache_bbnd.dtype == torch.float8_e4m3fn and idx_q.dtype != index_kv_cache_bbnd.dtype:
        idx_q = _to_fp8_e4m3(idx_q)
    output = msa_index_score(
        idx_q,
        index_kv_cache_bbnd,
        start_loc,
        return_choice=2 if return_values else 1,
        topk=topk,
        block_table=block_table,
        atten_mask=causal_mask,
        actual_seq_qlen=cu_seqlens_q,
        actual_seq_klen=seq_lens,
        layout_key="BBND",  # paged key: [num_blocks, block_size, heads, dim]
        # 3 requires ``atten_mask`` and 0 forbids it, so both follow the same call.
        sparse_mode=3 if causal_mask is not None else 0,
        init_blocks=init_blocks,
        local_blocks=local_blocks,
    )
    if return_values:
        return output[0], output[1]
    return _split_fused_index_score_output(output, need_counts=need_counts)


def _split_fused_index_score_output(
    output: Any, *, need_counts: bool = True
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Unpack the fused TopK output into ``(sparse_indices, sparseCount)``.

    Packages that emit ``sparseCount`` return a tuple; older ones return the bare
    tensor and the count is derived here. ``need_counts=False`` skips deriving it,
    which costs five launches, for callers that ignore the count.
    """
    if isinstance(output, tuple):
        return output[0], output[1]
    if not need_counts:
        return output, None
    return output, _select_num_idx_from_topk(output)


@lru_cache
def _index_score_has_return_choice(*, use_v2: bool = False) -> bool:
    """Whether the installed CANN package exposes the fused TopK output.

    ``return_choice`` was added with the TopK fusion, so its presence is what
    separates a new package from an older one. Inspect the wrapper signature
    rather than the op name: a package without the keyword would reject the call
    with ``TypeError`` instead of reaching the kernel.
    """
    try:
        if use_v2:
            from cann_ops_transformer.ops import msa_index_score_v2 as index_score
        else:
            from cann_ops_transformer.ops import msa_index_score as index_score

        return "return_choice" in signature(index_score).parameters
    except Exception:  # noqa: BLE001 -- optional toolchain, any failure -> no fusion
        return False


def _can_use_index_score_topk_fusion(topk: int, *, use_v2: bool = False) -> bool:
    """Whether the fused TopK can serve this ``topk`` on this device.

    ``topk`` must be aligned to the kernel's bulk write-back. The kernel collapses
    the row only for that alignment and otherwise stores slot by slot, which with
    more than one query token returns uninitialised memory for every row but the
    last. Measured on Ascend950DT: ``topk`` in {4, 12, 17} at ``q_len`` in
    {2, 4, 8} produced values like ``1050427392`` and ``-8388609``; ``topk`` in
    {8, 16, 24, 32} was exact for every shape measured.
    """
    if not 0 < topk <= _INDEX_SCORE_TOPK_MAX or topk % _INDEX_SCORE_TOPK_WRITE_ALIGNMENT != 0:
        return False
    return _index_score_has_return_choice(use_v2=True) if use_v2 else _index_score_has_return_choice()


@torch.no_grad()
def minimax_m3_index_prefill(
    idx_q: torch.Tensor | tuple[torch.Tensor, torch.Tensor],
    index_kv_cache: torch.Tensor | tuple[torch.Tensor, ...],
    block_table: torch.Tensor,
    cu_seqlens_q: torch.Tensor,
    seq_lens: torch.Tensor,
    context_lens: torch.Tensor,
    start_loc: torch.Tensor,
    causal_mask: torch.Tensor,
    *,
    max_query_len: int,
    max_seq_len: int,
    topk: int,
    init_blocks: int,
    local_blocks: int,
) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
    """Compute AscendC prefill scores and finalize their block TopK.

    The CANN operator fuses the TopK into its score pass when the installed
    toolchain supports ``return_choice``; otherwise the scores feed the separate
    TopK and sort helpers. Preserve device counts when the fused operator
    returns them; indices-only toolchains keep the single-tensor contract.
    """
    key = index_kv_cache[0] if isinstance(index_kv_cache, (tuple, list)) else index_kv_cache
    if _can_use_index_score_topk_fusion(topk, use_v2=key.dtype == torch.int8):
        indices, counts = _minimax_m3_index_score_topk(
            idx_q,
            index_kv_cache,
            block_table,
            cu_seqlens_q,
            seq_lens,
            start_loc,
            causal_mask,
            topk=topk,
            init_blocks=init_blocks,
            local_blocks=local_blocks,
            need_counts=False,
        )
        return indices if counts is None else (indices, counts)
    score = _minimax_m3_index_score(
        idx_q,
        index_kv_cache,
        block_table,
        cu_seqlens_q,
        seq_lens,
        start_loc,
        causal_mask,
        init_blocks=init_blocks,
        local_blocks=local_blocks,
    )
    logical_block_count = (max_seq_len + _MSA_INDEX_BLOCK_SIZE - 1) // _MSA_INDEX_BLOCK_SIZE
    logical_score_width = (
        (logical_block_count + _MSA_SCORE_BLOCK_ALIGNMENT - 1)
        // _MSA_SCORE_BLOCK_ALIGNMENT
        * _MSA_SCORE_BLOCK_ALIGNMENT
    )
    score = score[..., :logical_score_width]
    return _minimax_m3_index_prefill_topk(
        score,
        cu_seqlens_q,
        context_lens,
        max_query_len,
        topk,
        init_blocks,
        local_blocks,
    )


@torch.no_grad()
def minimax_m3_index_decode_sharded(
    idx_q: torch.Tensor,
    kv: torch.Tensor | tuple[torch.Tensor, ...],
    local_table: torch.Tensor,
    local_seq_lens: torch.Tensor,
    cu_seqlens_q: torch.Tensor,
    seq_lens: torch.Tensor,
    decode_query_len: int,
    *,
    topk: int,
    init_blocks: int,
    local_blocks: int,
    local_page_limits: torch.Tensor,
    local_start_loc: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Exchange local TopK using the builder's zero start buffer, then restore MSA pages."""
    group = get_tp_group()
    if local_blocks == 0 and decode_query_len > 1:
        # Sharding changes causal offsets. Score each query against its own
        # visible prefix so a partial tail cannot expose later queries' keys.
        offsets = torch.arange(1, decode_query_len + 1, dtype=seq_lens.dtype, device=seq_lens.device)
        local_seq_lens = (seq_lens[:, None] - decode_query_len + offsets).clamp_min_(0).flatten()
        build_local_key_lengths(
            local_seq_lens, local_seq_lens, group.world_size, group.rank_in_group, _MSA_INDEX_BLOCK_SIZE
        )
        local_table = local_table.repeat_interleave(decode_query_len, dim=0)
        local_start_loc = local_start_loc.repeat_interleave(decode_query_len)
        cu_seqlens_q = torch.arange(idx_q.shape[0] + 1, dtype=cu_seqlens_q.dtype, device=cu_seqlens_q.device)
    columns, values = _minimax_m3_index_score_topk(
        idx_q, kv, local_table, cu_seqlens_q, local_seq_lens, local_start_loc, None, topk=topk, return_values=True
    )

    heads, tokens, _ = columns.shape
    packed = pack_local_candidates(
        columns.reshape(heads * tokens, 1, topk),
        cast(torch.Tensor, values).reshape(heads * tokens, 1, topk),
        group.world_size,
        group.rank_in_group,
        1,
        page_limits=local_page_limits,
        init_blocks=init_blocks,
    )
    gathered, local_only = _exchange_index_pages(packed, tokens, group)
    return merge_index_pages(
        gathered,
        seq_lens,
        tokens,
        decode_query_len,
        group.rank_in_group,
        group.world_size,
        init_blocks,
        local_blocks,
        local_only=local_only,
    )


def _exchange_index_pages(packed: torch.Tensor, tokens: int, group: GroupCoordinator) -> tuple[torch.Tensor, bool]:
    # Head-major packs already group rows by destination. Equal splits
    # preserve source-rank order and the global merge still sees every peer.
    if (
        packed.nbytes * (group.world_size - 1) >= _MIN_INDEX_EXCHANGE_SAVINGS
        and packed.is_contiguous()
        and tokens > 0
        and packed.shape[0] % (group.world_size * tokens) == 0
    ):
        received = torch.empty_like(packed)
        torch.distributed.all_to_all_single(received, packed, group=group.device_group)
        return received, True
    return group.all_gather(packed, dim=0), False


@torch.no_grad()
def minimax_m3_index_decode(
    idx_q: torch.Tensor | tuple[torch.Tensor, torch.Tensor],
    index_kv_cache: torch.Tensor | tuple[torch.Tensor, ...],
    block_table: torch.Tensor,
    cu_seqlens_q: torch.Tensor,
    seq_lens: torch.Tensor,
    context_lens: torch.Tensor,
    start_loc: torch.Tensor,
    causal_mask: torch.Tensor,
    *,
    topk: int,
    init_blocks: int,
    local_blocks: int,
    decode_query_len: int,
    sort_indices: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute AscendC decode scores and fuse their TopK helpers.

    ``sort_indices`` serves the GBSA consumer, which requires ascending block
    IDs. The fused output is already globally ascending, so the fused results go
    straight through and the separate sort helper is only used on the score path.

    """
    key = index_kv_cache[0] if isinstance(index_kv_cache, (tuple, list)) else index_kv_cache
    if sort_indices and _can_use_index_score_topk_fusion(topk, use_v2=key.dtype == torch.int8):
        return _minimax_m3_index_score_topk(
            idx_q,
            index_kv_cache,
            block_table,
            cu_seqlens_q,
            seq_lens,
            start_loc,
            causal_mask,
            topk=topk,
            init_blocks=init_blocks,
            local_blocks=local_blocks,
        )
    score = _minimax_m3_index_score(
        idx_q,
        index_kv_cache,
        block_table,
        cu_seqlens_q,
        seq_lens,
        start_loc,
        causal_mask,
    )
    return index_decode_topk_fused(
        score,
        context_lens,
        decode_query_len,
        topk,
        block_table.shape[-1],
        init_blocks=init_blocks,
        local_blocks=local_blocks,
        sort_indices=sort_indices,
    )


@torch.no_grad()
def _minimax_m3_sparse_attn_gbsa(
    q: torch.Tensor,
    kv_cache: torch.Tensor | tuple[torch.Tensor, ...] | list[torch.Tensor],
    topk_idx: torch.Tensor,
    block_table: torch.Tensor,
    cu_seqlens_q: torch.Tensor,
    seq_lens: torch.Tensor,
    num_kv_heads: int,
    sm_scale: float,
    output: torch.Tensor | None,
    block_size: int,
    *,
    max_query_len: int = -1,
    int8_k_scale: torch.Tensor | None = None,
    int8_v_scale: torch.Tensor | None = None,
    int8_p_scale: torch.Tensor | None = None,
    ordered_counts: torch.Tensor | None = None,
    gbsa_metadata_cache: dict[tuple[Any, ...], torch.Tensor] | None = None,
) -> torch.Tensor:
    key, value = _split_main_kv_cache(kv_cache)
    out = _run_generic_block_sparse_attention(
        q,
        key,
        value,
        topk_idx,
        block_table,
        ordered_counts if ordered_counts is not None else _select_num_idx_from_topk(topk_idx),
        cu_seqlens_q,
        seq_lens,
        num_kv_heads=num_kv_heads,
        sm_scale=sm_scale,
        block_size=block_size,
        max_query_len=max_query_len,
        int8_k_scale=int8_k_scale,
        int8_v_scale=int8_v_scale,
        int8_p_scale=int8_p_scale,
        indices_are_sorted=ordered_counts is not None,
        gbsa_metadata_cache=gbsa_metadata_cache,
    )
    return out if output is None else output.copy_(out)


@torch.no_grad()
def minimax_m3_sparse_attn(
    q: torch.Tensor,
    kv_cache: torch.Tensor | tuple[torch.Tensor, ...] | list[torch.Tensor],
    topk_idx: torch.Tensor,
    block_table: torch.Tensor,
    cu_seqlens_q: torch.Tensor,
    seq_lens: torch.Tensor,
    prefix_lens: torch.Tensor,
    max_query_len: int,
    num_kv_heads: int,
    sm_scale: float,
    output: torch.Tensor | None,
    block_size: int = 128,
    *,
    dequant_scale: tuple[torch.Tensor, torch.Tensor] | None = None,
    int8_k_scale: torch.Tensor | None = None,
    int8_v_scale: torch.Tensor | None = None,
    int8_p_scale: torch.Tensor | None = None,
) -> torch.Tensor:
    """Run compact FP4 prefill or dispatch native caches to CANN GBSA."""
    if dequant_scale is not None:
        key, value = _split_main_kv_cache(kv_cache)
        if key.dtype != torch.uint8:
            raise TypeError("Compact A8C4 prefill requires packed FP4 pages")
        # CANN mode 8 only accepts maxQSeqLen <= 16. The Triton reader
        # expands a bounded set of pages or streams selected FP4 tiles.
        from vllm_ascend.models.minimax_m3.ops.msa_m3_triton import (
            minimax_m3_sparse_attn as _compact_a8c4_sparse_prefill,
        )

        # Triton prefill reads the same head-major pages through token-first views.
        ks, vs = dequant_scale
        assert output is not None
        _compact_a8c4_sparse_prefill(
            _to_fp8_e4m3(q),
            (key.transpose(1, 2), value.transpose(1, 2)),
            topk_idx,
            block_table,
            cu_seqlens_q,
            seq_lens,
            prefix_lens,
            max_query_len,
            num_kv_heads,
            sm_scale,
            output,
            dequant_scale=(ks.transpose(1, 2), vs.transpose(1, 2)),
        )
        return output

    # Only INT8 (quant mode 7) takes scale arguments.
    scales = {}
    if int8_k_scale is not None:
        scales = {"int8_k_scale": int8_k_scale, "int8_v_scale": int8_v_scale, "int8_p_scale": int8_p_scale}
    return _minimax_m3_sparse_attn_gbsa(
        q,
        kv_cache,
        topk_idx,
        block_table,
        cu_seqlens_q,
        seq_lens,
        num_kv_heads,
        sm_scale,
        output,
        block_size,
        max_query_len=max_query_len,
        **scales,
    )


@torch.no_grad()
def minimax_m3_sparse_attn_decode(
    q: torch.Tensor,
    kv_cache: torch.Tensor | tuple[torch.Tensor, ...] | list[torch.Tensor],
    topk_idx: torch.Tensor,
    block_table: torch.Tensor,
    seq_lens: torch.Tensor,
    num_kv_heads: int,
    sm_scale: float,
    output: torch.Tensor,
    decode_query_len: int,
    block_size: int = 128,
    *,
    select_num_idx: torch.Tensor | None = None,
    dequant_scale: torch.Tensor | tuple[torch.Tensor, torch.Tensor] | None = None,
    cu_seqlens_q: torch.Tensor | None = None,
    int8_k_scale: torch.Tensor | None = None,
    int8_v_scale: torch.Tensor | None = None,
    int8_p_scale: torch.Tensor | None = None,
    gbsa_metadata_cache: dict[tuple[Any, ...], torch.Tensor] | None = None,
    indices_are_sorted: bool = False,
) -> None:
    """Run sparse decode through CANN Ops generic block sparse attention."""
    if q.shape[0] != seq_lens.shape[0] * decode_query_len:
        raise ValueError("Decode query tokens must equal request count times decode_query_len")

    key, value = _split_main_kv_cache(kv_cache)
    # The model metadata builder prepares this immutable uniform prefix once
    # per query length, outside the per-layer attention/graph execution.
    # Keep the fallback for direct callers that do not supply model metadata.
    if cu_seqlens_q is None:
        query_lens = torch.full_like(seq_lens, decode_query_len, dtype=torch.int32)
        cu_seqlens_q = _build_cu_seqlens_q(query_lens)
    elif cu_seqlens_q.shape != (seq_lens.shape[0] + 1,) or cu_seqlens_q.dtype != torch.int64:
        raise ValueError("GBSA cu_seqlens_q must be int64 with request_count + 1 entries")
    if select_num_idx is None:
        select_num_idx = _select_num_idx_from_topk(topk_idx)

    out = _run_generic_block_sparse_attention(
        q,
        key,
        value,
        topk_idx,
        block_table,
        select_num_idx,
        cu_seqlens_q,
        seq_lens,
        num_kv_heads=num_kv_heads,
        sm_scale=sm_scale,
        block_size=block_size,
        max_query_len=decode_query_len,
        dequant_scale=dequant_scale,
        int8_k_scale=int8_k_scale,
        int8_v_scale=int8_v_scale,
        int8_p_scale=int8_p_scale,
        gbsa_metadata_cache=gbsa_metadata_cache,
        indices_are_sorted=indices_are_sorted,
    )
    output.copy_(out)
