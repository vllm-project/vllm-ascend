# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project
"""Numerical helpers shared by HY4 target and draft MLA attention."""

import torch
import torch_npu

from vllm_ascend.device.device_config import is_950
from vllm_ascend.ops.third_party_ops import ops_transformer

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
        return torch.ops._C_ascend.npu_hy4_kv_quant_sparse_flash_attention(
            query, kv, indices, sink, scale, layout.get("actual_seq_lengths_kv"), block_table=layout.get("block_table")
        )

    kv_quant_sparse_flash_attention = ops_transformer.get_op("kv_quant_sparse_flash_attention")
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
    # Keep the dispatch decision metadata-only so the graph can replay with new IDs and lengths.
    if not (
        query.device.type == "npu"
        and query.dtype == torch.bfloat16
        and kv.dtype == torch.float8_e4m3fn
        and indices.dtype == torch.int32
        and sink is not None
        and sink.dtype == torch.float32
        and query.ndim == kv.ndim == indices.ndim == 4
        and query.shape[-1] == 576
        and kv.shape[-2:] == (1, 656)
        and sink.shape == (query.shape[2],)
        and query.device == kv.device == indices.device == sink.device
        and layout.get("layout_query") == "BSND"
        and layout.get("sparse_block_size", 1) == 1
        and layout.get("actual_seq_lengths_query") is None
        and is_950()
    ):
        return False

    batch, rows, heads, _ = query.shape
    if indices.shape[:3] != (batch, rows, 1):
        return False
    width = indices.shape[-1]
    lengths = layout.get("actual_seq_lengths_kv")
    table = layout.get("block_table")
    contiguous_kv = layout.get("layout_kv") == "BSND" and table is None and kv.shape[0] == batch
    if lengths is None:
        return (
            contiguous_kv
            and (heads, width) == (32, 2048)
            and batch == 1
            and 512 <= rows <= 8192
            and 2048 <= kv.shape[1] <= 2**31 - 1
        )
    if not (
        rows == 1
        and 0 < batch <= 768
        and lengths.shape == (batch,)
        and lengths.dtype == torch.int32
        and lengths.device == query.device
    ):
        return False
    if contiguous_kv:
        if kv.shape[1] != width:
            return False
        # Each 64-head row needs two 32-head work items. On 32 AICs the one- and
        # three-wave ranges beat V2. Keep the other window batches on V2.
        if (heads, width) == (64, 512):
            return batch <= 16 or 33 <= batch <= 48
        return (heads, width) == (32, 2048)
    return (
        layout.get("layout_kv") == "PA_BSND"
        and (heads, width) == (32, 2054)
        and kv.shape[1] == 64
        and 0 < kv.shape[0] <= (2**31 - 1) // 64
        and table is not None
        and table.dtype == torch.int32
        and table.device == query.device
        and table.shape == (batch, 33)
    )
