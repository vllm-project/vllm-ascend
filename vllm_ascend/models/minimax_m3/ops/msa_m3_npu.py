# SPDX-License-Identifier: Apache-2.0
"""NPU sparse attention ops for MiniMax-M3 on Ascend."""

from __future__ import annotations

from functools import lru_cache
from importlib import import_module
from inspect import signature
from typing import Any

import torch
import torch_npu

from vllm_ascend import envs
from vllm_ascend.device.hardware_profile import HardwareCapability, get_current_hardware_profile
from vllm_ascend.ops.triton.msa.msa_m3_index_postprocess import index_decode_topk_fused
from vllm_ascend.utils import AscendDeviceType, enable_custom_op, get_ascend_device_type

# Existing mode for A5 FP8 KV-gather-Q prefill.
_SPARSE_ATTN_INNER_PRECISE = 4

# Existing mode for A5 KV-gather-Q prefill with BF16 inputs.
_PREFILL_KV_GATHER_Q_INNER_PRECISE = 1

# A3 KV-gather-Q prefill with BF16 inputs: use FP32 scores and partial
# outputs to preserve accuracy.
_A3_PREFILL_KV_GATHER_Q_INNER_PRECISE = 0
_MSA_INDEX_BLOCK_SIZE = 128
_GBSA_MASK_MODE_CAUSAL = 1
_GBSA_NO_QUANT = 0
_GBSA_FP8_STATIC_CAST_P = 5
_GBSA_SOFTMAX_PRECISION = 0
_GBSA_FP8_SOFTMAX_PRECISION = 1
_MSA_SCORE_BLOCK_ALIGNMENT = 16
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


def _k2q_csr_block_stats(cu_block_lens: torch.Tensor) -> tuple[int, int]:
    """Derive ``(total_rows, max_kv)`` from ``cu_block_lens`` on host."""
    cu = cu_block_lens.reshape(-1)
    if cu.numel() <= 1:
        return 0, 0
    block_lens = cu[1:] - cu[:-1]
    total_rows = int(cu[-1].item())
    max_kv = int(block_lens.max().item()) if block_lens.numel() else 0
    return total_rows, max_kv


@torch.no_grad()
def _npu_k2q_csr(
    q2k: torch.Tensor,
    cu_seqlens: torch.Tensor,
    cu_block_lens: torch.Tensor,
    order_method: int = 0,
    total_rows: int = -1,
    max_kv: int = -1,
    use_simt: int | bool = 0,
    q_global_offset: int | bool = False,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Convert MiniMax-M3 q2k indices to k2q CSR on NPU."""
    # A5 disables the generic custom-op loader, so register the in-tree
    # MiniMax M3 operators lazily after the NPU runtime has been initialized.
    import_module("vllm_ascend.vllm_ascend_C")

    enable_custom_op()
    if total_rows < 0 or max_kv < 0:
        derived_total_rows, derived_max_kv = _k2q_csr_block_stats(cu_block_lens)
        if total_rows < 0:
            total_rows = derived_total_rows
        if max_kv < 0:
            max_kv = derived_max_kv
    return torch.ops._C_ascend.npu_k2q_csr(
        q2k,
        cu_seqlens,
        cu_block_lens,
        int(order_method),
        int(total_rows),
        int(max_kv),
        int(use_simt),
        int(q_global_offset),
    )


def _as_ascendc_index_kv_cache(
    index_kv_cache: torch.Tensor | tuple[torch.Tensor],
) -> torch.Tensor:
    """Convert the runtime index K cache to the AscendC BBND layout.

    The model runner binds this K-only cache as a one-element tuple whose
    tensor is shaped ``[num_blocks, 128, head_dim]``. Direct calls may pass
    that tensor without the tuple. MsaIndexScore expects the BBND shape
    ``[num_blocks, 128, 1, head_dim]`` instead.
    """
    if isinstance(index_kv_cache, tuple):
        index_kv_cache = index_kv_cache[0]
    return index_kv_cache.unsqueeze(2)


@lru_cache(maxsize=1)
def _msa_index_a8c8_enabled() -> bool:
    """Opt-in switch for the native A8C8 index-scoring path.

    Requires all of: ``VLLM_ASCEND_MSA_INDEX_A8C8=1``, an A2/A3 device, and a
    ``cann_ops_transformer`` build whose ``msa_index_score_v2`` exposes the
    ``query_scale``/``key_scale`` A8C8 parameters. Any miss keeps the BF16
    path untouched.
    """
    if not envs.VLLM_ASCEND_MSA_INDEX_A8C8:
        return False
    if get_ascend_device_type() not in (AscendDeviceType.A2, AscendDeviceType.A3):
        return False
    try:
        from cann_ops_transformer.ops import msa_index_score_v2

        params = signature(msa_index_score_v2).parameters
        return "query_scale" in params and "key_scale" in params
    except Exception:  # noqa: BLE001 -- vendor package without V2 A8C8 support
        return False


def _quantize_per_token_int8(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Symmetric per-token dynamic INT8 quantization along the last dim.

    On NPU this takes torch_npu's fused single-kernel ``npu_dynamic_quant``
    (the same op the DSA indexer and W8A8 paths use; 7 small aten kernels
    -> 2). The fused op's scale is bit-exact ``max|x| / 127`` and its
    zero-amplitude rows come back with ``scale == 0``, which is clamped back
    to 1 to keep scales positive: the kernel then keeps its post-reduction
    scale path (it also handles non-positive scales by pre-multiplication,
    and the quantized row is all zeros either way, so the dequantized value
    is unchanged). The fused op truncates ties on ~0.1% of values where the
    reference chain rounds half-to-even; both stay self-consistent with the
    scale they return, which is all the kernel requires.

    The reference chain is CPU-portable and matches the operator ST golden
    contract bit-for-bit (symmetric ``max|x| / 127``, zero-vector scale 1,
    zero-point 0, round-to-nearest-even, clip ``[-127, 127]``).
    Returns ``(int8 [.., D], fp32 scale [..])``.
    """
    if x.device.type == "npu":
        q, s = torch_npu.npu_dynamic_quant(x.contiguous())
        s = torch.where(s > 0, s, 1.0)
        return q, s
    x_f32 = x.to(torch.float32)
    amax = x_f32.abs().amax(dim=-1, keepdim=True)
    scale = torch.where(amax > 0, amax * (1.0 / 127.0), 1.0)
    q = torch.round(x_f32 / scale).clamp_(min=-127, max=127).to(torch.int8)
    return q, scale.squeeze(-1).to(torch.float32)


def _split_index_cache(
    index_kv_cache: torch.Tensor | tuple[torch.Tensor, ...],
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Split the runtime index cache into ``(BBND tensor, key_scale or None)``.

    A two-element ``(cache, key_scale)`` tuple marks the A8C8 layout, following
    the same convention as the MXFP4 index-scoring integration.
    """
    key_scale = None
    if isinstance(index_kv_cache, (tuple, list)):
        if len(index_kv_cache) > 1:
            key_scale = index_kv_cache[1]
        index_kv_cache = index_kv_cache[0]
    return index_kv_cache.unsqueeze(2), key_scale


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


def _gbsa_softmax_precision(kv_cache_dtype: torch.dtype) -> int:
    if kv_cache_dtype == torch.float8_e4m3fn:
        return _GBSA_FP8_SOFTMAX_PRECISION
    if kv_cache_dtype == torch.bfloat16:
        return get_current_hardware_profile().minimax_m3_gbsa_bf16_softmax_precision
    return _GBSA_SOFTMAX_PRECISION


def _decode_gbsa_metadata_key(
    num_tokens: int,
    num_heads: int,
    num_kv_heads: int,
    head_size: int,
    topk: int,
    query_len: int,
    kv_cache_dtype: torch.dtype = torch.bfloat16,
) -> tuple[Any, ...]:
    return (
        (num_tokens, num_heads, head_size),
        (num_kv_heads, num_tokens, topk),
        (num_kv_heads, num_tokens),
        num_kv_heads,
        query_len,
        kv_cache_dtype,
        _gbsa_softmax_precision(kv_cache_dtype),
    )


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
        layout_kv="PA_BBND",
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
        quant_mode=_GBSA_FP8_STATIC_CAST_P if kv_cache_dtype == torch.float8_e4m3fn else _GBSA_NO_QUANT,
        softmax_precision=_gbsa_softmax_precision(kv_cache_dtype),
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
    dequant_scale: torch.Tensor | None = None,
    gbsa_metadata_cache: dict[tuple[Any, ...], torch.Tensor] | None = None,
    indices_are_sorted: bool = False,
) -> torch.Tensor:
    """Run MiniMax-M3 sparse attention through CANN Ops GBSA."""
    del dequant_scale
    select_num_idx = select_num_idx.to(dtype=torch.int32).contiguous()
    if indices_are_sorted:
        if topk_idx.dtype != torch.int32 or not topk_idx.is_contiguous():
            raise ValueError("Pre-sorted GBSA indices must be contiguous int32")
    else:
        topk_idx = _sort_valid_gbsa_prefix(topk_idx, select_num_idx)
    block_table = block_table.to(dtype=torch.int32).contiguous()
    cu_seqlens_q = cu_seqlens_q.to(dtype=torch.int64).contiguous()
    seq_lens = seq_lens.to(dtype=torch.int32).contiguous()

    quant_mode = _GBSA_NO_QUANT
    softmax_precision = _gbsa_softmax_precision(key.dtype)
    quant_kwargs: dict[str, Any] = {}
    if key.dtype == torch.float8_e4m3fn:
        if value.dtype != torch.float8_e4m3fn:
            raise TypeError("MiniMax-M3 FP8 sparse attention requires both K and V caches in E4M3")
        q = _to_fp8_e4m3(q)
        quant_mode = _GBSA_FP8_STATIC_CAST_P
        # GBSA quant mode 5 requires precision 1. BF16 follows the hardware policy.
        quant_kwargs = {"attention_out_dtype": torch.bfloat16}
    elif q.dtype != key.dtype or value.dtype != key.dtype:
        raise TypeError("MiniMax-M3 sparse attention requires Q, K, and V to have the same dtype")

    block_shape = [1, block_size]
    from cann_ops_transformer.ops import generic_block_sparse_attention

    # Opt-in only from the model's supported uniform-decode metadata builder. Direct
    # callers and prefill must not assume that layer-dependent counts match.
    # The cache belongs to one decode metadata object, so its sequence/prefix
    # tensors are shared by all entries. Include all other scheduling inputs.
    reuse_metadata = (
        gbsa_metadata_cache is not None
        and (
            torch.bfloat16 == key.dtype
            or (
                torch.float8_e4m3fn == key.dtype
                and get_current_hardware_profile().supports(HardwareCapability.FP8_ATTENTION)
            )
        )
        and q.dtype == key.dtype
        and block_size == _MSA_INDEX_BLOCK_SIZE
        and max_query_len > 0
        and q.shape[0] == seq_lens.numel() * max_query_len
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
        layout_kv="PA_BBND",
        softmax_scale=sm_scale,
        mask_mode=_GBSA_MASK_MODE_CAUSAL,
        quant_mode=quant_mode,
        softmax_precision=softmax_precision,
        return_softmax_lse=False,
        **quant_kwargs,
    )
    return out


def _build_cu_block_lens(
    seq_lens: torch.Tensor,
    block_size: int,
) -> torch.Tensor:
    """Build cumulative logical KV-block counts for each prefill request."""
    block_lens = torch.div(
        seq_lens.to(torch.int32) + block_size - 1,
        block_size,
        rounding_mode="floor",
    )
    cu_block_lens = torch.empty(
        block_lens.numel() + 1,
        dtype=torch.int32,
        device=seq_lens.device,
    )
    cu_block_lens[0] = 0
    torch.cumsum(block_lens, dim=0, out=cu_block_lens[1:])
    return cu_block_lens


@torch.no_grad()
def _minimax_m3_index_score(
    idx_q: torch.Tensor,
    index_kv_cache: torch.Tensor | tuple[torch.Tensor],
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
    index_kv_cache, key_scale = _split_index_cache(index_kv_cache)
    if index_kv_cache.dtype == torch.int8:
        if key_scale is None:
            raise ValueError("INT8 index cache must carry key_scale [NP, 1, P] fp32")
        from cann_ops_transformer.ops import msa_index_score_v2

        idx_q_int8, query_scale = _quantize_per_token_int8(idx_q)
        return msa_index_score_v2(
            idx_q_int8,
            index_kv_cache,
            start_loc,
            block_table=block_table,
            query_scale=query_scale,
            key_scale=key_scale,
            atten_mask=causal_mask,
            actual_seq_qlen=cu_seqlens_q,
            actual_seq_klen=seq_lens,
            layout_key="BBND",
            sparse_mode=3 if causal_mask is not None else 0,
            init_blocks=0,
            local_blocks=0,
        )

    from cann_ops_transformer.ops import msa_index_score

    if index_kv_cache.dtype == torch.float8_e4m3fn and idx_q.dtype != index_kv_cache.dtype:
        idx_q = _to_fp8_e4m3(idx_q)
    return msa_index_score(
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


@torch.no_grad()
def _minimax_m3_index_score_topk(
    idx_q: torch.Tensor,
    index_kv_cache: torch.Tensor | tuple[torch.Tensor],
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
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Run the CANN MsaIndexScore TopK fusion and return its block indices.

    Returns ``[num_index_heads, total_q, topk]`` int32 logical block IDs, already
    ordered by the operator, plus the valid count per row when available.

    An INT8 index cache (with its per-token ``key_scale``) takes the native
    ``msa_index_score_v2`` entry, mirroring :func:`_minimax_m3_index_score`.
    """
    index_kv_cache, key_scale = _split_index_cache(index_kv_cache)
    if index_kv_cache.dtype == torch.int8:
        if key_scale is None:
            raise ValueError("INT8 index cache must carry key_scale [NP, 1, P] fp32")
        from cann_ops_transformer.ops import msa_index_score_v2

        idx_q_int8, query_scale = _quantize_per_token_int8(idx_q)
        output = msa_index_score_v2(
            idx_q_int8,
            index_kv_cache,
            start_loc,
            return_choice=1,  # 1: only ``sparse_indices``; 0: the plain score
            topk=topk,
            block_table=block_table,
            query_scale=query_scale,
            key_scale=key_scale,
            atten_mask=causal_mask,
            actual_seq_qlen=cu_seqlens_q,
            actual_seq_klen=seq_lens,
            layout_key="BBND",  # paged key: [num_blocks, block_size, heads, dim]
            # 3 requires ``atten_mask`` and 0 forbids it, so both follow the same call.
            sparse_mode=3 if causal_mask is not None else 0,
            init_blocks=init_blocks,
            local_blocks=local_blocks,
        )
        return _split_fused_index_score_output(output, need_counts=need_counts)

    from cann_ops_transformer.ops import msa_index_score

    if index_kv_cache.dtype == torch.float8_e4m3fn and idx_q.dtype != index_kv_cache.dtype:
        idx_q = _to_fp8_e4m3(idx_q)
    output = msa_index_score(
        idx_q,
        index_kv_cache,
        start_loc,
        return_choice=1,  # 1: only ``sparse_indices``; 0: the plain score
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
def _index_score_has_return_choice() -> bool:
    """Whether the installed CANN package exposes the fused TopK output.

    ``return_choice`` was added with the TopK fusion, so its presence is what
    separates a new package from an older one. Inspect the wrapper signature
    rather than the op name: a package without the keyword would reject the call
    with ``TypeError`` instead of reaching the kernel.
    """
    try:
        from cann_ops_transformer.ops import msa_index_score

        return "return_choice" in signature(msa_index_score).parameters
    except Exception:  # noqa: BLE001 -- optional toolchain, any failure -> no fusion
        return False


@lru_cache(maxsize=1)
def _msa_index_v2_topk_available() -> bool:
    """Whether the installed ``msa_index_score_v2`` exposes the fused TopK output.

    ``return_choice``/``topk`` arrived with the fused output; packages that ship
    V2 as a plain score entry must keep the score + helper route. Signature
    probing mirrors :func:`_msa_index_a8c8_enabled`.
    """
    try:
        from cann_ops_transformer.ops import msa_index_score_v2

        params = signature(msa_index_score_v2).parameters
        return "return_choice" in params and "topk" in params
    except Exception:  # noqa: BLE001 -- vendor package without the fused entry
        return False


def _can_use_index_score_topk_fusion(topk: int) -> bool:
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
    if _msa_index_a8c8_enabled():
        # The A8C8 cache scores through msa_index_score_v2, so the fused TopK
        # rides on that operator's return_choice/topk output rather than V1's.
        return _msa_index_v2_topk_available()
    return _index_score_has_return_choice()


@torch.no_grad()
def minimax_m3_index_prefill(
    idx_q: torch.Tensor,
    index_kv_cache: torch.Tensor | tuple[torch.Tensor],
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
) -> torch.Tensor:
    """Compute AscendC prefill scores and finalize their block TopK.

    The CANN operator fuses the TopK into its score pass when the installed
    toolchain supports ``return_choice``; otherwise the scores feed the separate
    TopK and sort helpers.
    """
    if _can_use_index_score_topk_fusion(topk):
        indices, _ = _minimax_m3_index_score_topk(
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
        return indices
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
def minimax_m3_index_decode(
    idx_q: torch.Tensor,
    index_kv_cache: torch.Tensor | tuple[torch.Tensor],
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
    if sort_indices and _can_use_index_score_topk_fusion(topk):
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
def _minimax_m3_sparse_attn_a3(
    q: torch.Tensor,
    kv_cache: torch.Tensor | tuple[torch.Tensor, ...] | list[torch.Tensor],
    topk_idx: torch.Tensor,
    block_table: torch.Tensor,
    cu_seqlens_q: torch.Tensor,
    seq_lens: torch.Tensor,
    num_kv_heads: int,
    sm_scale: float,
    output: torch.Tensor,
    block_size: int,
    *,
    max_query_len: int = -1,
) -> None:
    key, value = _split_main_kv_cache(kv_cache)
    out = _run_generic_block_sparse_attention(
        q,
        key,
        value,
        topk_idx,
        block_table,
        _select_num_idx_from_topk(topk_idx),
        cu_seqlens_q,
        seq_lens,
        num_kv_heads=num_kv_heads,
        sm_scale=sm_scale,
        block_size=block_size,
        max_query_len=max_query_len,
    )
    output.copy_(out)


def _minimax_m3_sparse_attn_kv_gather_q(
    q: torch.Tensor,
    kv_cache: torch.Tensor | tuple[torch.Tensor, ...] | list[torch.Tensor],
    topk_idx: torch.Tensor,
    block_table: torch.Tensor,
    cu_seqlens_q: torch.Tensor,
    seq_lens: torch.Tensor,
    num_kv_heads: int,
    sm_scale: float,
    output: torch.Tensor,
    block_size: int,
    total_kv_blocks: int,
    max_kv_blocks: int,
    *,
    supports_fp8: bool,
) -> None:
    key, value = _split_main_kv_cache(kv_cache)

    # A3 uses FP32 scores and partial outputs. Keep A5's existing BF16
    # precision mode; its FP8 cache path overrides this below as before.
    inner_precise = _PREFILL_KV_GATHER_Q_INNER_PRECISE if supports_fp8 else _A3_PREFILL_KV_GATHER_Q_INNER_PRECISE
    if key.dtype == torch.float8_e4m3fn:
        if not supports_fp8:
            raise TypeError("MiniMax-M3 FP8 sparse attention is not supported on this device")
        if value.dtype != torch.float8_e4m3fn:
            raise TypeError("MiniMax-M3 FP8 sparse attention requires both K and V caches in E4M3")
        q = _to_fp8_e4m3(q)
        inner_precise = _SPARSE_ATTN_INNER_PRECISE

    cu_block_lens = _build_cu_block_lens(seq_lens, block_size)
    # Keep the -1 sentinel: K2Q drops invalid entries, while replacing them
    # with zero would add duplicate attention edges for logical KV block 0.
    k2q_row_ptr, k2q_q_indices, k2q_slot_indices = _npu_k2q_csr(
        topk_idx,
        cu_seqlens_q,
        cu_block_lens,
        order_method=1,
        total_rows=total_kv_blocks,
        max_kv=max_kv_blocks,
        use_simt=0,
        q_global_offset=True,
    )

    k2q_row_ptr = k2q_row_ptr.to(dtype=torch.int32).contiguous()
    k2q_q_indices = k2q_q_indices.to(dtype=torch.int32).contiguous()
    k2q_slot_indices = k2q_slot_indices.to(dtype=torch.int32).contiguous()
    q_lens_t = (cu_seqlens_q[1:] - cu_seqlens_q[:-1]).to(torch.int32).contiguous()
    kv_lens_t = seq_lens.to(torch.int32).contiguous()
    out = torch.ops._C_ascend.npu_sparse_attention_score_prefill(
        q,
        key,
        value,
        block_table,
        k2q_row_ptr,
        k2q_q_indices,
        k2q_slot_indices,
        num_kv_heads,
        sm_scale,
        block_size,
        topk_idx.shape[-1],
        inner_precise,
        actual_seq_lengths=q_lens_t,
        actual_seq_lengths_kv=kv_lens_t,
    )
    output.copy_(out)


@lru_cache
def _is_minimax_sparse_attention_split_kv_available() -> bool:
    """Check compatible vendor entry points once per worker process.

    Restart workers after installing the experimental package and sourcing its
    environment; the ACLNN loader also caches its library search paths.
    """
    import_module("vllm_ascend.vllm_ascend_C")

    enable_custom_op()
    return torch.ops._C_ascend.is_minimax_sparse_attention_split_kv_available()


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
    output: torch.Tensor,
    block_size: int = 128,
    total_kv_blocks: int = -1,
    max_kv_blocks: int = -1,
) -> None:
    del prefix_lens
    common_args = (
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
    )
    hardware_profile = get_current_hardware_profile()
    supports_fp8 = hardware_profile.supports(HardwareCapability.FP8_ATTENTION)
    # Select the optional optimization by ACLNN availability. The installed
    # experimental package must provide kernels for the current device.
    if not _is_minimax_sparse_attention_split_kv_available():
        _minimax_m3_sparse_attn_a3(*common_args, max_query_len=max_query_len)
        return

    _minimax_m3_sparse_attn_kv_gather_q(
        *common_args,
        total_kv_blocks,
        max_kv_blocks,
        supports_fp8=supports_fp8,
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
    dequant_scale: torch.Tensor | None = None,
    cu_seqlens_q: torch.Tensor | None = None,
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
        gbsa_metadata_cache=gbsa_metadata_cache,
        indices_are_sorted=indices_are_sorted,
    )
    output.copy_(out)
