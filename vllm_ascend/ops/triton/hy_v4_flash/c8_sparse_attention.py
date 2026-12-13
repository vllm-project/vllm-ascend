# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project
"""HY4 DFly c8 sparse attention."""

import torch

# CANN QSFA per-tile, index-only absorbed MLA ABI.
_QUANT_PER_TILE = 2
_SPARSE_INDICES_ONLY = 0
_MLA_ABSORB = 2
_COMBINED_SCALE = 1


def c8_sparse_attention(
    query: torch.Tensor, kv: torch.Tensor, indices: torch.Tensor, sink: torch.Tensor, scale: float, **layout
) -> torch.Tensor:
    """Run CANN sparse MLA with one packed C8 tensor as both key and value."""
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
