# SPDX-License-Identifier: Apache-2.0
"""Pack visible KV groups and run non-split generic block sparse attention."""

import torch

from vllm_ascend.ops.batch_invariant.triton.gbsa_packing import pack_selected_kv
from vllm_ascend.ops.gbsa import generic_block_sparse_attention, generic_block_sparse_attention_metadata
from vllm_ascend.ops.triton.qwen4_exp.gbsa_input_preparation import prepare_qsa_gbsa_inputs
from vllm_ascend.ops.triton.qwen4_exp.qsa_layout import GBSA_COMPRESS_RATIO, GBSA_PAGE_SIZE

_TILE_ROWS = 32
_checked_metadata_devices: set[torch.device] = set()


def _use_batch_invariant_gbsa_schedule(metadata: torch.Tensor) -> None:
    """Select the CANN v8 non-split schedule: a single core owns each (query, KV head)."""
    # generic_block_sparse_attention_metadata_kernel.h defines the 1024-int v8 wire format.
    # Reject an unfamiliar layout before writing to the scheduling fields.
    if metadata.dtype != torch.int32 or metadata.shape != (1024,):
        raise RuntimeError("Unexpected CANN GBSA metadata layout in batch-invariant mode")
    if metadata.device not in _checked_metadata_devices:
        # All calls on this worker use the same loaded CANN library. Check once
        # during warm-up; a D2H read on every decode step serializes the stream.
        if metadata[:3].tolist() != [0x5341534D, 8, 272]:
            raise RuntimeError("Batch-invariant GBSA requires the CANN v8 scheduling metadata")
        _checked_metadata_devices.add(metadata.device)
    # fdActiveCoreNum, decodePerCoreTaskNum, combineTaskNum, fdScheduleFlags,
    # fdTotalFlatTaskNum, fdPartialTaskNum. Retain FD_ACTUAL_BLOCK_PREFIX.
    metadata[5:11].zero_()
    metadata[8].fill_(2)


def batch_invariant_gbsa(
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
    num_kv_heads: int,
    layout_kv: str,
    fixed_width: bool = False,
) -> torch.Tensor:
    """Use one logical query per row and one bounded KV packing loop."""
    indices, counts, lengths, cu_q, pages = prepare_qsa_gbsa_inputs(
        compact_indices, logical_positions, seq_lens, token_to_req, block_table, num_kv_heads, None
    )
    if layout_kv == "PA_BNBD":
        key_cache = key_cache.transpose(1, 2)
        value_cache = value_cache.transpose(1, 2)
    if fixed_width and 0 < query.shape[0] < _TILE_ROWS:
        cu_q = torch.arange(_TILE_ROWS + 1, dtype=cu_q.dtype, device=cu_q.device)

    for first in range(0, query.shape[0], _TILE_ROWS):
        rows = slice(first, first + _TILE_ROWS)
        q, table, lens = query[rows], pages[rows], lengths[rows]
        idx, count = indices[:, rows], counts[:, rows]
        live = q.shape[0]
        if fixed_width and live < _TILE_ROWS:
            # Only the final tile needs padding. Duplicate a read-only row so
            # the extra queries use valid pages without altering live outputs.
            q, table, lens = _pad(q), _pad(table), _pad(lens)
            idx, count = _pad(idx, 1), _pad(count, 1)
        packed_k, packed_v, idx, lens, table = pack_selected_kv(key_cache, value_cache, table, idx, count, lens)
        result = _run_packed_gbsa(
            q,
            packed_k,
            packed_v,
            idx,
            count.contiguous(),
            lens,
            cu_q[: q.shape[0] + 1],
            table,
        )
        output[rows].copy_(result[:live])
    return output


def _pad(tensor: torch.Tensor, dim: int = 0) -> torch.Tensor:
    shape = list(tensor.shape)
    shape[dim] = _TILE_ROWS - shape[dim]
    return torch.cat((tensor, tensor.narrow(dim, -1, 1).expand(shape)), dim=dim)


def _run_packed_gbsa(
    query,
    key_cache,
    value_cache,
    sparse_idx,
    sparse_count,
    kv_lengths,
    cu_q,
    page_table,
):
    num_kv_heads = key_cache.shape[2]
    common = dict(
        cu_seqlens_q=cu_q,
        seqused_kv=kv_lengths,
        layout_q="TND",
        layout_kv="PA_BBND",
        layout_sparse_pattern=4,
        mask_mode=1,
        quant_mode=0,
        softmax_precision=0,
        residual_block_mode=1,
        is_consistent_topk=False,
    )
    metadata = generic_block_sparse_attention_metadata(
        sparse_idx,
        sparse_count,
        query.shape[1],
        num_kv_heads,
        query.shape[-1],
        [1, GBSA_COMPRESS_RATIO],
        max_seqlen_q=1,
        max_seqlen_kv=page_table.shape[1] * GBSA_PAGE_SIZE,
        **common,
    )
    _use_batch_invariant_gbsa_schedule(metadata)
    result, _ = generic_block_sparse_attention(
        query.contiguous(),
        key_cache,
        value_cache,
        sparse_idx,
        sparse_count,
        [1, GBSA_COMPRESS_RATIO],
        metadata=metadata,
        block_table=page_table,
        softmax_scale=query.shape[-1] ** -0.5,
        **common,
    )
    return result
