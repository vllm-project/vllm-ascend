# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project
"""HY4 DFly C8 layout adaptation and CANN attention dispatch.

Triton implementations live in ops; this module only assembles their inputs,
selects the existing native attention layouts and retains the eager reference.
"""

from collections.abc import Callable

import torch
from torch.nn import functional as F
from vllm.triton_utils import triton

from vllm_ascend.attention.utils import SFA_QSFA_TILE_SIZE
from vllm_ascend.hisparse.c8 import C8_ROW_BYTES
from vllm_ascend.ops.triton.hy_v4_flash.compact_draft_c8_rows import compact_draft_c8_rows
from vllm_ascend.ops.triton.hy_v4_flash.merge_paged_c8_partitions import merge_paged_c8_partitions
from vllm_ascend.ops.triton.hy_v4_flash.mla_utils import (
    c8_sparse_attention as c8_sparse_attention,
)
from vllm_ascend.ops.triton.hy_v4_flash.mla_utils import (
    dequantize_c8_rows as dequantize_c8_rows,
)
from vllm_ascend.ops.triton.hy_v4_flash.mla_utils import (
    head_bmm as head_bmm,
)
from vllm_ascend.ops.triton.hy_v4_flash.prepare_paged_c8_metadata import prepare_paged_c8_metadata

_QUANT_PER_TILE, _SPARSE_INDICES_ONLY, _MLA_ABSORB, _COMBINED_SCALE = 2, 0, 2, 1
FP8 = torch.float8_e4m3fn
# Native QSFA limits each draft attention invocation to eight requests.
ATTENTION_BATCH_CHUNK = 8


def draft_c8_attention(
    query: torch.Tensor,
    rows: torch.Tensor,
    selected: torch.Tensor,
    sink: torch.Tensor,
    scale: float,
    *,
    block_size: int,
) -> torch.Tensor:
    """Attend to gathered byte C8 rows, retaining causal draft selections.

    Query is [B*Q, H, 576], selections are [B, Q, K], and rows hold one
    shared history per request [B, K, 656]. Return [B*Q, H, 512], keeping
    empty queries zero. Inputs remain read-only, including packed target KV.
    """
    rows, indices, lengths, active = compact_draft_c8_rows(rows, selected)
    batch, width = rows.shape[:2]
    # Page the compacted staging buffer so each query shares physical rows.
    pages_per_req = triton.cdiv(width, block_size)
    rows = F.pad(rows, (0, 0, 0, pages_per_req * block_size - width))
    packed = rows.view(-1, block_size, 1, C8_ROW_BYTES)
    block_table = torch.arange(batch * pages_per_req, dtype=torch.int32, device=rows.device)
    block_table = block_table.view(batch, pages_per_req).repeat_interleave(selected.shape[1], dim=0)
    result = c8_sparse_attention(
        query[:, None].contiguous(),
        packed.view(FP8),
        indices,
        sink.contiguous(),
        scale,
        actual_seq_lengths_kv=lengths,
        sparse_block_size=1,
        layout_query="BSND",
        layout_kv="PA_BSND",
        block_table=block_table,
    )
    return result[:, 0].masked_fill(~active[:, None, None], 0)


def mla_attention_probs(
    query: torch.Tensor, latent: torch.Tensor, candidates: torch.Tensor, sink: torch.Tensor, scale: float
) -> torch.Tensor:
    # The sink contributes a logit and a zero-valued vector.
    scores = torch.bmm(query.float(), latent.float().transpose(1, 2)) * scale
    scores.masked_fill_(candidates[:, None, :] < 0, -torch.inf)
    sink_logits = sink.view(1, -1, 1).expand(query.shape[0], -1, -1)
    probs = torch.cat((scores, sink_logits), dim=-1).softmax(dim=-1)[..., :-1]
    return probs


def draft_paged_c8_attention(
    query: torch.Tensor,
    cache: torch.Tensor,
    block_table: torch.Tensor,
    block_size: int,
    scratch_first_page: int,
    payload: torch.Tensor,
    rope: torch.Tensor,
    scales: torch.Tensor,
    positions: torch.Tensor,
    selected: torch.Tensor,
    sink: torch.Tensor,
    scale: float,
    *,
    write_cache: Callable[[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor], None],
) -> torch.Tensor:
    """Read target pages and temporary draft rows with one partitioned QSFA.

    The target supplies its existing C8 writer; only the reserved scratch pages
    are writable through write_cache(slots, payload, rope, scales). Historical
    pages and every other input stay read-only. Query is [B*Q, H, 576], the
    cache has byte rows [capacity, 656], and the return is [B*Q, H, 512].
    """
    # Geometry/dtypes come from the DFly constructor, quantizer and compact
    # mirror allocator. Retain the dynamic scratch bound before any writes.
    batch = selected.shape[0]
    end_row = (scratch_first_page + batch) * block_size
    if scratch_first_page < 0 or end_row > cache.shape[0]:
        raise ValueError("HY4 DFly C8 scratch pages exceed the cache allocation")
    indices, tables, lengths, partition_live, slots = prepare_paged_c8_metadata(
        selected, positions, block_table, block_size, scratch_first_page, index_alignment=SFA_QSFA_TILE_SIZE
    )
    write_cache(slots, payload, rope, scales)
    packed = cache[:end_row].view(-1, block_size, 1, cache.shape[-1]).view(payload.dtype)
    context, maximum, sums = torch.ops._C_ascend.npu_kv_quant_sparse_flash_attention_vllm(
        query=torch.cat((query, query))[:, None],
        key=packed,
        value=packed,
        sparse_indices=indices,
        scale_value=scale,
        key_quant_mode=_QUANT_PER_TILE,
        value_quant_mode=_QUANT_PER_TILE,
        sparse_mode=_SPARSE_INDICES_ONLY,
        attention_mode=_MLA_ABSORB,
        quant_scale_repo_mode=_COMBINED_SCALE,
        return_softmax_lse=True,
        layout_query="BSND",
        layout_kv="PA_BSND",
        block_table=tables,
        actual_seq_lengths_kv=lengths,
    )
    return merge_paged_c8_partitions(context, maximum, sums, partition_live, sink)
