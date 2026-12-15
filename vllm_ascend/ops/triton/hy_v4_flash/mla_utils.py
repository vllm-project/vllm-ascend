# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project
"""Numerical helpers shared by HY4 target and draft MLA attention."""

import torch
import torch_npu

from vllm_ascend.device.device_config import is_950

TRANSPOSE_BMM_MAX_TOKENS = 65536
_LATENT, _ROPE_BYTES, _SCALE_BYTES = 512, 128, 16
_QUANT_PER_TILE, _SPARSE_INDICES_ONLY, _MLA_ABSORB, _COMBINED_SCALE = 2, 0, 2, 1


def cache_slots(block_table: torch.Tensor, block_size: int, positions: torch.Tensor) -> torch.Tensor:
    """Translate logical positions using one shared table or one table per request."""
    pages = positions // block_size
    if block_table.ndim == 1:
        blocks = block_table.index_select(0, pages.flatten()).view_as(positions)
    else:
        blocks = block_table.gather(1, pages)
    return blocks.long() * block_size + positions % block_size


def dequantize_c8_rows(packed: torch.Tensor) -> torch.Tensor:
    """Restore selected packed MLA rows to FP32 for eager attention."""
    nope, rope, scales = packed.split((_LATENT, _ROPE_BYTES, _SCALE_BYTES), dim=-1)
    scales = scales.view(torch.float32)
    nope = nope.view(torch.float8_e4m3fn).float().unflatten(-1, (scales.shape[-1], -1))
    latent = (nope * scales.unsqueeze(-1)).flatten(-2)
    return torch.cat((latent, rope.view(torch.bfloat16).float()), dim=-1)


def head_bmm(tokens: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
    """Multiply [T, H, I] by [H, I, O], preserving the existing NPU dispatch."""
    if (
        tokens.device.type == "npu"
        and tokens.dtype == weight.dtype == torch.bfloat16
        and 0 < tokens.shape[0] < TRANSPOSE_BMM_MAX_TOKENS
        and hasattr(torch_npu, "npu_transpose_batchmatmul")
    ):
        return torch_npu.npu_transpose_batchmatmul(tokens, weight, perm_x1=(1, 0, 2), perm_y=(1, 0, 2))
    return torch.bmm(tokens.transpose(0, 1).contiguous(), weight).transpose(0, 1)


def c8_sparse_attention(
    query: torch.Tensor,
    kv: torch.Tensor,
    indices: torch.Tensor,
    sink: torch.Tensor | None,
    scale: float,
    **layout,
) -> torch.Tensor:
    """Run CANN sparse MLA with one packed C8 tensor as both key and value."""
    if _use_hy4_qsfa(query, kv, indices, sink, layout):
        context, _, _ = torch.ops._C_ascend.npu_kv_quant_sparse_flash_attention_vllm(
            query,
            kv,
            kv,
            indices,
            scale,
            key_quant_mode=_QUANT_PER_TILE,
            value_quant_mode=_QUANT_PER_TILE,
            sparse_mode=_SPARSE_INDICES_ONLY,
            attention_mode=_MLA_ABSORB,
            quant_scale_repo_mode=_COMBINED_SCALE,
            tile_size=128,
            rope_head_dim=64,
            sinks=sink,
            **layout,
        )
        return context

    from cann_ops_transformer import kv_quant_sparse_flash_attention

    context, _, _ = kv_quant_sparse_flash_attention(
        query,
        kv,
        kv,
        indices,
        scale,
        _QUANT_PER_TILE,
        _QUANT_PER_TILE,
        sparse_mode=_SPARSE_INDICES_ONLY,
        attention_mode=_MLA_ABSORB,
        quant_scale_repo_mode=_COMBINED_SCALE,
        tile_size=128,
        rope_head_dim=64,
        sinks=sink,
        **layout,
    )
    return context


def _use_hy4_qsfa(query, kv, indices, sink, layout):
    # Route only shapes covered by the vLLM-Ascend kernel. The stock CANN
    # operator still handles short Prefill, paged KV, and other head counts.
    if not (
        query.device.type == "npu"
        and query.dtype == torch.bfloat16
        and kv.dtype == torch.float8_e4m3fn
        and indices.dtype == torch.int32
        and sink is not None
        and sink.dtype == torch.float32
        and query.ndim == kv.ndim == 4
        and query.shape[-2:] == (32, 576)
        and kv.shape[-2:] == (1, 656)
        and sink.shape == (32,)
        and layout.get("layout_query") == "BSND"
        and layout.get("layout_kv") == "BSND"
        and layout.get("sparse_block_size", 1) == 1
        and layout.get("block_table") is None
        and layout.get("actual_seq_lengths_query") is None
    ):
        return False

    batch, rows = query.shape[:2]
    if kv.shape[0] != batch or indices.shape != (batch, rows, 1, 2048) or not is_950():
        return False

    lengths = layout.get("actual_seq_lengths_kv")
    if lengths is None:
        return batch == 1 and 512 <= rows <= 8192 and 2048 <= kv.shape[1] <= 2**31 - 1
    return (
        rows == 1
        and 0 < batch <= 768
        and kv.shape[1] == 2048
        and lengths.shape == (batch,)
        and lengths.dtype == torch.int32
    )
