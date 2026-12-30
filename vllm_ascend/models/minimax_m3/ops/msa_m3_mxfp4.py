# SPDX-License-Identifier: Apache-2.0
"""MXFP4 query/key packing for MiniMax M3 index scoring on Ascend 950."""

from typing import NamedTuple

import torch
import torch_npu

from vllm_ascend.ops.third_party_ops import ops_transformer
from vllm_ascend.ops.triton.msa.msa_m3_mxfp4_cache import scatter_mxfp4_cache

_MXFP4_GROUP_SIZE = 32
_MXFP4_ELEMENTS_PER_BYTE = 2


class _PackedIndexQuery(NamedTuple):
    data: torch.Tensor
    scales: torch.Tensor

    @property
    def shape(self) -> torch.Size:
        """Logical query shape used for per-token lengths in sharded decode."""
        return torch.Size((*self.data.shape[:-1], self.data.shape[-1] * _MXFP4_ELEMENTS_PER_BYTE))


def pack_mxfp4(tensor: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Quantize the logical last dimension into packed bytes and E8M0 scales."""
    width = tensor.shape[-1]
    if width not in (64, 128):
        raise ValueError("MSAIndexScore MXFP4 supports logical head dimensions 64 and 128")
    if tensor.dtype not in (torch.bfloat16, torch.float16):
        raise TypeError("MiniMax M3 MXFP4 index quantization requires BF16 or FP16 inputs")
    if tensor.numel() == 0:
        return (
            torch.empty(
                (*tensor.shape[:-1], width // _MXFP4_ELEMENTS_PER_BYTE),
                dtype=torch.uint8,
                device=tensor.device,
            ),
            torch.empty(
                (*tensor.shape[:-1], width // _MXFP4_GROUP_SIZE),
                dtype=torch.uint8,
                device=tensor.device,
            ),
        )
    matrix = tensor.reshape(-1, width).contiguous()
    # TorchNPU expects its extended dtype enum for packed FP4 allocation.
    packed, scales = torch_npu.npu_dynamic_mx_quant(
        matrix,
        dst_type=torch_npu.float4_e2m1fn_x2,
        block_size=_MXFP4_GROUP_SIZE,
        scale_alg=0,
    )
    prefix = tensor.shape[:-1]
    packed = packed.view(torch.uint8).reshape(*prefix, width // _MXFP4_ELEMENTS_PER_BYTE)
    # DynamicMxQuant returns scales with its last two dimensions interleaved
    # in pairs. Quantizing the last axis makes flattening those pairs lossless.
    scales = scales.view(torch.uint8).reshape(*prefix, width // _MXFP4_GROUP_SIZE)
    return packed, scales


def insert_mxfp4_index_cache(
    cache: tuple[torch.Tensor, torch.Tensor],
    index_key: torch.Tensor,
    slots: torch.Tensor,
) -> None:
    """Quantize only newly inserted keys, retaining cached prefixes unchanged."""
    key_cache, scale_cache = cache
    packed, scales = pack_mxfp4(index_key)
    scatter_mxfp4_cache(packed, scales, slots, key_cache, scale_cache)


def pack_mxfp4_query_and_insert_cache(
    cache: tuple[torch.Tensor, torch.Tensor],
    index_qk: torch.Tensor,
    num_index_heads: int,
    slots: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Quantize contiguous [all Q rows | all K rows] in one native launch.

    Padding rows are quantized but never inserted. Grouping remains along
    the last dimension, so combining rows does not change their scales.
    """
    if index_qk.ndim != 2 or num_index_heads < 1 or not index_qk.is_contiguous():
        raise ValueError("Combined MXFP4 input must be a contiguous Q/K row matrix")
    tokens, remainder = divmod(index_qk.shape[0], num_index_heads + 1)
    if remainder or slots.ndim != 1 or slots.numel() > tokens:
        raise ValueError("Combined MXFP4 rows and index slots have incompatible sizes")
    actual_tokens = slots.numel()
    if actual_tokens == 0:
        packed, scales = pack_mxfp4(index_qk[:0])
        return packed.reshape(0, num_index_heads, packed.shape[-1]), scales.reshape(
            0, num_index_heads, scales.shape[-1]
        )
    packed, scales = pack_mxfp4(index_qk)
    query_rows = tokens * num_index_heads
    scatter_mxfp4_cache(
        packed[query_rows : query_rows + actual_tokens],
        scales[query_rows : query_rows + actual_tokens],
        slots,
        *cache,
    )
    return (
        packed[:query_rows].reshape(tokens, num_index_heads, packed.shape[-1])[:actual_tokens],
        scales[:query_rows].reshape(tokens, num_index_heads, scales.shape[-1])[:actual_tokens],
    )


def mxfp4_index_score(
    query: torch.Tensor | tuple[torch.Tensor, torch.Tensor],
    cache: tuple[torch.Tensor, torch.Tensor],
    start_loc: torch.Tensor,
    **kwargs,
) -> torch.Tensor:
    """Dispatch packed operands and E8M0 scales through the standard CANN API."""
    # Import the optional CANN binding only in a worker that uses MXFP4.
    msa_index_score = ops_transformer.get_op("msa_index_score")
    if isinstance(query, tuple):
        packed, query_scale = query
        if packed.dtype != torch.uint8 or query_scale.dtype != torch.uint8:
            raise TypeError("Prequantized MXFP4 queries require packed bytes and scale bytes")
        if packed.shape[-1] not in (32, 64) or query_scale.shape != (
            *packed.shape[:-1],
            packed.shape[-1] // 16,
        ):
            raise ValueError("Prequantized MXFP4 query and scale shapes differ")
        logical_width = packed.shape[-1] * _MXFP4_ELEMENTS_PER_BYTE
    else:
        packed, query_scale = pack_mxfp4(query)
        logical_width = query.shape[-1]
    key_cache, scale_cache = cache
    key_scale = scale_cache.reshape(*key_cache.shape[:-1], logical_width // _MXFP4_GROUP_SIZE)
    return msa_index_score(
        packed.view(torch.float4_e2m1fn_x2),
        key_cache.view(torch.float4_e2m1fn_x2).unsqueeze(2),
        start_loc,
        query_scale=query_scale.view(torch.float8_e8m0fnu),
        key_scale=key_scale.unsqueeze(2).view(torch.float8_e8m0fnu),
        **kwargs,
    )


def mxfp4_index_forward(layer, metadata, iq, packed_query, cache):
    """Score packed queries and pages, including the scales owned by each TP rank."""
    from .msa_m3_npu import minimax_m3_index_decode, minimax_m3_index_prefill

    if not isinstance(cache, (tuple, list)) or len(cache) != 2 or cache[0].dtype != torch.uint8:
        raise ValueError("Prequantized queries require the MXFP4 index cache")
    cache = tuple(cache)
    if packed_query is None:
        packed_query = pack_mxfp4(iq)
    data, scales = packed_query
    expected = (metadata.num_actual_tokens, layer.num_index_heads)
    if data.shape != (*expected, layer.index_head_dim // 2) or scales.shape != (*expected, layer.index_head_dim // 32):
        raise ValueError("Prequantized queries do not match indexer metadata")
    split = metadata.num_decode_tokens
    topk_args = dict(topk=layer.topk_blocks, init_blocks=layer.init_blocks, local_blocks=layer.local_blocks)
    decode = prefill = counts = None
    if metadata.num_decodes:
        d = metadata.decode
        query = _PackedIndexQuery(data[:split], scales[:split])
        if getattr(d, "local_seq_lens", None) is None:
            decode, counts = minimax_m3_index_decode(
                query,
                cache,
                d.block_table,
                d.cu_seqlens_q,
                d.seq_lens,
                d.context_lens,
                d.start_loc,
                metadata.causal_mask,
                decode_query_len=d.decode_query_len,
                sort_indices=True,
                **topk_args,
            )
        else:
            # Indexer CP supplies both local_seq_lens and the sharded decode implementation.
            from . import msa_m3_npu

            decode_sharded = getattr(msa_m3_npu, "minimax_m3_index_decode_sharded", None)
            if decode_sharded is None:
                raise RuntimeError("MXFP4 sharded decode requires Indexer CP support")
            decode, counts = decode_sharded(
                query,
                cache,
                d.block_table,
                d.local_seq_lens,
                d.cu_seqlens_q,
                d.seq_lens,
                d.decode_query_len,
                local_page_limits=d.local_page_limits,
                local_start_loc=d.start_loc,
                **topk_args,
            )
    if metadata.num_prefills:
        p = metadata.prefill
        prefill_query = (data[split:], scales[split:])
        pages = getattr(p, "gather_page_ids", None)
        if pages is not None:
            from vllm.distributed import get_tp_group

            group = get_tp_group()
            # HCCL transports E8M0 scales byte-for-byte using the same page IDs as K.
            cache = tuple(
                group.all_gather(x.view(torch.uint8).index_select(0, pages), dim=0).view(x.dtype) for x in cache
            )
            first = group.rank_in_group * layer.num_index_heads // group.world_size
            heads = slice(first, first + layer.num_kv_heads)
            prefill_query = (prefill_query[0][:, heads].contiguous(), prefill_query[1][:, heads].contiguous())
        prefill = minimax_m3_index_prefill(
            prefill_query,
            cache,
            p.block_table,
            p.cu_seqlens_q,
            p.seq_lens,
            p.context_lens,
            p.start_loc,
            metadata.causal_mask,
            max_query_len=p.max_query_len,
            max_seq_len=p.max_seq_len,
            **topk_args,
        )
    return decode, prefill, counts
