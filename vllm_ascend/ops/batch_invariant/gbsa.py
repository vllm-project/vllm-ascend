# SPDX-License-Identifier: Apache-2.0
"""Fixed-width generic block sparse attention (GBSA)."""

from collections.abc import Callable

import torch


def batch_invariant_gbsa(
    attention: Callable[..., torch.Tensor],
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
    prepared_metadata: torch.Tensor | None = None,
) -> torch.Tensor:
    """Keep the GBSA query geometry fixed across prefill and small decode batches."""
    # The packed GBSA adapter already repacks KV and rebuilds the non-split
    # schedule in 32-row chunks. Prepare all complete chunks in one call.
    del prepared_metadata
    width = 32
    tail = query.shape[0] % width
    full = query.shape[0] - tail
    if full:
        attention(
            query[:full],
            key_cache,
            value_cache,
            compact_indices[:full],
            block_table,
            token_to_req[:full],
            logical_positions[:full],
            seq_lens,
            output[:full],
        )
    if not tail:
        return output

    def pad(rows: torch.Tensor) -> torch.Tensor:
        # Duplicate a valid read-only row. Only live rows are copied back.
        return torch.cat((rows[full:], rows[-1:].expand(width - tail, *rows.shape[1:])))

    dest = output.new_empty((width, *output.shape[1:]))
    attention(
        pad(query),
        key_cache,
        value_cache,
        pad(compact_indices),
        block_table,
        pad(token_to_req),
        pad(logical_positions),
        seq_lens,
        dest,
    )
    output[full:].copy_(dest[:tail])
    return output
