# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Kimi K3.1 paged QSFA from the Ascend 950 CANNBot recipes wheels."""

from functools import lru_cache

import torch
import torch.nn.functional as F

# Factory bindings shipped in cannbot_arena_net 0.3.0.post5 (batch 146).
DSL_QUERY_HEADS = (8, 64, 96, 128)
_PACKED_ROW_BYTES = 512 + 64 * 2 + 4 * 4


@lru_cache(maxsize=1)
def load_kimi_dsl_qsfa():
    try:
        from ops.kv_quant_sparse_flash_attention import kv_quant_sparse_flash_attention
    except ModuleNotFoundError as exc:
        if exc.name in ("ops", "ops.kv_quant_sparse_flash_attention"):
            return None
        raise
    return kv_quant_sparse_flash_attention


def supports_kimi_dsl_qsfa(query: torch.Tensor, kv: torch.Tensor, rope_head_dim: int, tile_size: int) -> bool:
    # Page gaps and a nonzero storage offset are legal. The rows inside a page
    # must be dense. Never materialize the cache to satisfy the kernel ABI.
    return (
        rope_head_dim == 64
        and tile_size == 128
        and query.dtype in (torch.bfloat16, torch.float16)
        and query.ndim == 3
        and query.shape[0] > 0
        and 0 < query.shape[1] <= DSL_QUERY_HEADS[-1]
        and query.shape[2] == 576
        and kv.dtype == torch.float8_e4m3fn
        and kv.ndim == 4
        and kv.shape[0] > 0
        and 0 < kv.shape[1] <= 1024
        and kv.shape[2:] == (1, _PACKED_ROW_BYTES)
        and kv.stride()[1:] == (_PACKED_ROW_BYTES, _PACKED_ROW_BYTES, 1)
        and kv.stride(0) >= kv.shape[1] * _PACKED_ROW_BYTES
    )


def kimi_dsl_qsfa(*, query, sinks, return_softmax_lse, **kwargs):
    # The caller runs inside vllm::mla_forward, which owns the graph boundary.
    heads = query.shape[1]
    kernel_heads = next(size for size in DSL_QUERY_HEADS if size >= heads)
    if kernel_heads != heads:
        query = F.pad(query, (0, 0, 0, kernel_heads - heads))
    for name in ("sparse_indices", "block_table", "actual_seq_lengths_query", "actual_seq_lengths_kv"):
        kwargs[name] = kwargs[name].to(torch.int32).contiguous()
    op = load_kimi_dsl_qsfa()
    assert op is not None  # Resolved when initializing the layer's sinks.
    output, maximum, total = op(
        query=query.contiguous(),
        sinks=sinks[:kernel_heads],
        return_softmax_lse=return_softmax_lse,
        **kwargs,
    )
    if kernel_heads != heads:
        output = output[:, :heads]
        if return_softmax_lse:
            maximum, total = maximum[..., :heads], total[..., :heads]
    return output, maximum, total
