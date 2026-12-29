# SPDX-License-Identifier: Apache-2.0
"""Experimental prefill-only union GBSA integration for Qwen4Exp.

The official transformer operator package is required; decode keeps the stock GBSA path.
Union construction stays on the device, including the exact per-query mask.
"""

from dataclasses import dataclass
from types import ModuleType
from typing import Any

import torch

from vllm_ascend.ops.gbsa import GBSAQuantMode
from vllm_ascend.ops.triton.qwen4_exp.broadcast_union_inputs import broadcast_union_inputs
from vllm_ascend.ops.triton.qwen4_exp.qsa_layout import MXFP8_HEAD_DIM
from vllm_ascend.ops.triton.qwen4_exp.quantize_qsa_query import quantize_qsa_query

from .gbsa import resolve_qsa_kv_layout

try:
    import torch_npu
except ImportError:  # CPU-only import environments
    torch_npu = None

UNION_SIZE = 8
BLOCK_Y = 4
GBSA_PAGE_SIZE = 128


@dataclass(frozen=True)
class UnionScales:
    k: torch.Tensor
    v: torch.Tensor
    p: torch.Tensor | None = None  # INT8 uses a static probability scale.

    is_c4: bool = False
    prequantized_c8_query: tuple[torch.Tensor, torch.Tensor] | None = None

    def for_rows(self, rows: slice) -> "UnionScales":
        if self.prequantized_c8_query is None:
            return self
        pq_codes, pq_scales = self.prequantized_c8_query
        return UnionScales(
            k=self.k,
            v=self.v,
            p=self.p,
            is_c4=self.is_c4,
            prequantized_c8_query=(pq_codes[rows], pq_scales[rows]),
        )

    @property
    def mode(self) -> GBSAQuantMode:
        if self.is_c4:
            return GBSAQuantMode.FP4_E2M1_DYNAMIC_CX
        return GBSAQuantMode.MXFP8 if self.p is None else GBSAQuantMode.INT8_QK_DYNAMIC_V_STATIC

    def prepare_query(self, query: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        if query.dtype not in (torch.float16, torch.bfloat16):
            raise ValueError("Quantized Union GBSA requires FP16/BF16 query")
        if self.p is not None:
            if self.prequantized_c8_query is not None:
                pq_codes, pq_scales = self.prequantized_c8_query
                if (
                    pq_codes.shape != query.shape
                    or pq_scales.shape != query.shape[:2]
                    or pq_codes.dtype != torch.int8
                    or pq_scales.dtype != torch.float32
                ):
                    raise ValueError(
                        "QSA INT8 Union GBSA prequantized query must match [rows,heads,dim] INT8 + [rows,heads] FP32"
                    )
                return pq_codes, pq_scales
            return quantize_qsa_query(query)
        if self.is_c4 and query.dtype != torch.bfloat16:
            from vllm_ascend.ops.triton.qwen4_exp.mxfp4 import quantize_qsa_mxfp4

            return quantize_qsa_mxfp4(query)
        if torch_npu is None:
            raise ImportError("MX Union GBSA requires torch_npu")

        if self.is_c4:
            # The E2M1 scale threshold just below 7 matches the QSA packer.
            q, scale = torch_npu.npu_dynamic_mx_quant(
                query.contiguous(),
                dst_type=torch_npu.float4_e2m1fn_x2,
                block_size=32,
                round_mode="round",
                scale_alg=2,
                dst_type_max=6.999,
            )
            q = q.view(torch.uint8)
        else:
            q, scale = torch_npu.npu_dynamic_mx_quant(query.contiguous(), dst_type=torch.float8_e4m3fn)
        return q, scale.view(torch.float8_e8m0fnu)


def _cann_union_inputs(compact_indices: torch.Tensor, prepared: Any) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Translate Qwen compact rows into the CANN UnionSparseGen input contract."""
    from cann_ops_nn import union_sparse_gen

    # Direct LI rows contain only block IDs. Packed rows also carry three residual tokens.
    blocks = compact_indices if compact_indices.shape[1] == prepared.candidate_slots else compact_indices[:, :-3]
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


def _build_union_gbsa_kwargs(cu_q, seq_lens, layout_kv, quant_mode: GBSAQuantMode):
    return dict(
        cu_seqlens_q=cu_q,
        seqused_kv=seq_lens,
        layout_q="TND",
        layout_kv=layout_kv,
        layout_sparse_pattern=4,
        mask_mode=3,
        quant_mode=quant_mode,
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
    prepared_quant_mode: GBSAQuantMode = GBSAQuantMode.NO_QUANT,
    scales: UnionScales | None = None,
    allow_separate_result: bool = False,
) -> torch.Tensor:
    """Use the same native attention contract for single and packed requests."""
    kv_heads, layout_kv = resolve_qsa_kv_layout(key_cache)
    q_heads = query.shape[1]
    max_group = 64 if scales is not None and scales.mode == GBSAQuantMode.MXFP8 else 16
    if kv_heads < 1 or q_heads < 1 or q_heads % kv_heads or q_heads // kv_heads > max_group:
        raise ValueError(f"Union GBSA requires evenly sized groups of 1 to {max_group} Q heads per KV head")
    if kv_heads > 1:
        # The QSA indexer selects the same blocks for all KV heads.
        union_inputs = broadcast_union_inputs(union_inputs, kv_heads)
    union_idx, union_count, exact = union_inputs
    mode = scales.mode if scales is not None else GBSAQuantMode.NO_QUANT
    common = _build_union_gbsa_kwargs(cu_q, seq_lens, layout_kv, mode)
    shape = [UNION_SIZE, BLOCK_Y]
    head_dim = query.shape[-1]
    quant_args = {}
    metadata = prepared_metadata if mode == prepared_quant_mode else None
    if scales is not None:
        query, q_scale = scales.prepare_query(query)
        if scales.is_c4 and (
            head_dim not in (192, 256) or query.shape[-1] * 2 != head_dim or query.dtype != torch.uint8
        ):
            raise ValueError("C4 Union GBSA requires packed MXFP4 queries with logical dimension 192 or 256")
        if scales.mode == GBSAQuantMode.MXFP8 and head_dim != MXFP8_HEAD_DIM:
            raise ValueError(f"QSA MXFP8 Union GBSA requires D{MXFP8_HEAD_DIM}")
        if key_cache.dtype != query.dtype or value_cache.dtype != query.dtype:
            raise ValueError("Quantized Union GBSA requires matching Q/K/V dtypes")
        if output.shape != (*query.shape[:-1], head_dim) or output.dtype not in (torch.bfloat16, torch.float16):
            raise ValueError("Quantized Union GBSA requires FP16/BF16 output with logical head dimension")
        if scales.is_c4:
            # A zero-count schedule would make MXFP4 skip non-empty attention.
            metadata = None
        quant_args = dict(
            q_dequant_scale=q_scale,
            k_dequant_scale=scales.k,
            v_dequant_scale=scales.v,
            p_quant_scale=scales.p,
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
    is_int8 = scales is not None and scales.p is not None
    output_args = {"out": output} if not is_int8 and supports_out and native_out and output.is_contiguous() else {}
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
        if allow_separate_result:
            return result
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
    scales: UnionScales | None = None,
    allow_separate_result: bool = False,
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
        prepared_quant_mode=prepared.gbsa_quant_mode,
        scales=scales,
        allow_separate_result=allow_separate_result,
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
    scales: UnionScales | None = None,
    allow_separate_result: bool = False,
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
        prepared_quant_mode=prepared.gbsa_quant_mode,
        scales=scales,
        allow_separate_result=allow_separate_result,
    )
