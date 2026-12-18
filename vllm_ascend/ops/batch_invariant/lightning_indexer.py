# SPDX-License-Identifier: Apache-2.0
"""Request-local LightningIndexer schedules for unquantized prefill."""

import torch


def index_prefill_requests(
    offsets: list[int], q_in, k_in, weights, block_topk, block_table, common, metadata_op, indexer_op
) -> torch.Tensor:
    """Share the paged key cache, isolating each request's selection and reduction order."""
    rows = q_in.shape[0]
    # A shared TND launch can change the BF16 selected set. Isolate the
    # CANN schedules, but pack and store main KV once in original row order.
    groups = torch.full((rows, 1, block_topk), -1, device=q_in.device, dtype=torch.int32)
    for req, (start, end) in enumerate(zip(offsets, offsets[1:])):
        end = min(rows, end)
        if end <= start:
            continue
        local = dict(common)
        local.update(
            cu_seqlens_q=common["cu_seqlens_q"][req : req + 2] - start,
            seqused_k=common["seqused_k"][req : req + 1],
            cmp_residual_k=common["cmp_residual_k"][req : req + 1],
        )
        schedule = metadata_op(q_in.shape[1], 1, q_in.shape[-1], block_topk, batch_size=1, **local)
        selected, _ = indexer_op(
            q_in[start:end],
            k_in,
            weights[start:end],
            block_topk,
            block_table=block_table[req : req + 1],
            metadata=schedule,
            return_value=0,
            **local,
        )
        groups[start:end].copy_(selected)
    return groups
