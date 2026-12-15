# SPDX-License-Identifier: Apache-2.0
"""BF16 QSA attention on a page-striped context-parallel group."""

import torch
import torch.distributed as dist

from vllm_ascend.ops.gbsa import GBSAMaskMode, generic_block_sparse_attention, generic_block_sparse_attention_metadata
from vllm_ascend.ops.triton.dcp.sfa_dcp_merge import fused_merge
from vllm_ascend.ops.triton.qwen4_exp.gbsa_input_preparation import prepare_qsa_gbsa_inputs
from vllm_ascend.ops.triton.qwen4_exp.qsa_layout import GBSA_COMPRESS_RATIO, GBSA_PAGE_SIZE, resolve_qsa_kv_layout


def qsa_local_decode(
    query: torch.Tensor,
    key_cache: torch.Tensor,
    value_cache: torch.Tensor,
    compact_indices: torch.Tensor,
    local_block_table: torch.Tensor,
    token_to_req: torch.Tensor,
    logical_positions: torch.Tensor,
    seq_lens: torch.Tensor,
    output: torch.Tensor,
    group: dist.ProcessGroup,
) -> torch.Tensor:
    """Attend to owner-local KV and return full TP-local heads to the existing O projection.

    Query rows, TP-local query heads and global LI-v2 selections are already
    replicated within the PCP group. No Q exchange or weight changes are needed.
    """
    ranks, rank = dist.get_world_size(group), dist.get_rank(group)
    tokens, heads, dim = query.shape
    kv_heads, layout_kv = resolve_qsa_kv_layout(key_cache)
    idx, counts, lengths, cu_q, table = prepare_qsa_gbsa_inputs(
        compact_indices,
        logical_positions,
        seq_lens,
        token_to_req,
        local_block_table,
        kv_heads,
        torch.arange(tokens + 1, dtype=torch.int64, device=query.device),
        saved_row_lengths=True,
        dcp_size=ranks,
        dcp_rank=rank,
    )
    # Each row is one query. Its explicit groups and implicit residual already
    # enforce causality, without gathering the paged KV.
    common = dict(
        cu_seqlens_q=cu_q,
        seqused_kv=lengths,
        layout_kv=layout_kv,
        mask_mode=GBSAMaskMode.NO_MASK,
        softmax_precision=0,
        residual_block_mode=1,
    )
    block_shape = [1, GBSA_COMPRESS_RATIO]
    metadata = generic_block_sparse_attention_metadata(
        idx,
        counts,
        query.shape[1],
        kv_heads,
        dim,
        block_shape,
        max_seqlen_q=1,
        max_seqlen_kv=table.shape[1] * GBSA_PAGE_SIZE,
        **common,
    )
    partial, lse = generic_block_sparse_attention(
        query,
        key_cache,
        value_cache,
        idx,
        counts,
        block_shape,
        metadata=metadata,
        block_table=table,
        return_softmax_lse=True,
        softmax_scale=dim**-0.5,
        **common,
    )
    # An owner with no complete selected groups and no residual has zero weight.
    empty = (counts[0] == 0) & (lengths % GBSA_COMPRESS_RATIO == 0)
    lse.masked_fill_(empty[:, None, None], -torch.inf)
    # All peers need the full TP-local output. Gather O and the exact FP32 LSE
    # bits once, rather than all-to-all followed by a second head all-gather.
    words = partial.contiguous().view(-1).view(torch.int32)
    send = torch.cat((words, lse.contiguous().view(-1).view(torch.int32)))
    receive = send.new_empty((ranks, send.numel()))
    dist.all_gather_into_tensor(receive.view(-1), send, group=group)
    parts = receive[:, : words.numel()].view(torch.bfloat16).view(ranks, tokens, heads, dim)
    stats = receive[:, words.numel() :].view(torch.float32).view(ranks, tokens, heads)
    output.copy_(fused_merge(parts, stats, token_dim=1))
    return output
