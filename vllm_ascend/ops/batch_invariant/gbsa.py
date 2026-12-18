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
    # Prepared metadata describes the original batch. Each tile needs its own schedule.
    del prepared_metadata
    # Small decode batches can trigger a split reduction over KV. Use the same
    # 32-row launch for both phases without modifying opaque operator metadata.
    # Each query sees only its own sorted groups, position and current page map.
    width = 32

    def tile(rows: torch.Tensor) -> torch.Tensor:
        if rows.shape[0] == width:
            return rows
        # Duplicate a valid read-only row instead of inventing a page ID.
        return torch.cat((rows, rows[-1:].expand(width - rows.shape[0], *rows.shape[1:])))

    for start in range(0, query.shape[0], width):
        end = min(start + width, query.shape[0])
        size = end - start
        dest = output[start:end] if size == width else output.new_empty((width, *output.shape[1:]))
        attention(
            tile(query[start:end]),
            key_cache,
            value_cache,
            tile(compact_indices[start:end]),
            block_table,
            tile(token_to_req[start:end]),
            tile(logical_positions[start:end]),
            seq_lens,
            dest,
        )
        if size != width:
            output[start:end].copy_(dest[:size])
    return output
