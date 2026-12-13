# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project
"""HY4 DFly draft c8 attention."""

import torch
from torch.nn import functional as F
from vllm.triton_utils import triton

from vllm_ascend.hisparse.c8 import C8_ROW_BYTES

from .c8_sparse_attention import c8_sparse_attention
from .compact_draft_c8_rows import compact_draft_c8_rows

FP8 = torch.float8_e4m3fn


def draft_c8_attention(
    query: torch.Tensor,
    rows: torch.Tensor,
    selected: torch.Tensor,
    sink: torch.Tensor,
    scale: float,
    *,
    block_size: int | None = None,
) -> torch.Tensor:
    """Attend to gathered byte C8 rows, retaining causal draft selections.

    Query is [B*Q, H, 576] and selections are [B, Q, K] (or Q=1 [B, K]).
    Without block_size, rows are per-query [B*Q, K, 656]; otherwise they hold
    one shared history per request [B, K, 656]. Return [B*Q, H, 512], keeping
    empty queries zero. Inputs remain read-only, including packed target KV.
    """
    rows, indices, lengths, active = compact_draft_c8_rows(rows, selected, share_history=block_size is not None)
    batch, width = rows.shape[:2]
    if block_size is None:
        packed = rows.view(batch, width, 1, C8_ROW_BYTES)
        block_table = None
        layout_kv = "BSND"
    else:
        # The original KV pages include sidecars. Page the compacted staging
        # buffer so every query in the request reads the same physical rows.
        pages_per_req = triton.cdiv(width, block_size)
        rows = F.pad(rows, (0, 0, 0, pages_per_req * block_size - width))
        packed = rows.view(-1, block_size, 1, C8_ROW_BYTES)
        block_table = torch.arange(batch * pages_per_req, dtype=torch.int32, device=rows.device)
        block_table = block_table.view(batch, pages_per_req).repeat_interleave(selected.shape[1], dim=0)
        layout_kv = "PA_BSND"
    result = c8_sparse_attention(
        query[:, None].contiguous(),
        packed.view(FP8),
        indices,
        sink.contiguous(),
        scale,
        actual_seq_lengths_kv=lengths,
        sparse_block_size=1,
        layout_query="BSND",
        layout_kv=layout_kv,
        block_table=block_table,
    )
    return result[:, 0].masked_fill(~active[:, None, None], 0)
