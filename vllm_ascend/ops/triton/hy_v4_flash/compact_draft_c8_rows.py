# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project
"""HY4 DFly compact draft c8 rows."""

import torch
from vllm.triton_utils import tl, triton


@triton.jit
def _compact_c8_indices_kernel(
    selected_ptr,
    order_ptr,
    indices_ptr,
    lengths_ptr,
    active_ptr,
    QUERIES_PER_REQUEST: tl.constexpr,
    NUM_CANDIDATES: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
    SHARE_HISTORY: tl.constexpr,
):
    row = tl.program_id(0)
    col = tl.arange(0, BLOCK_SIZE)
    live = col < NUM_CANDIDATES
    selected_row = row * QUERIES_PER_REQUEST + QUERIES_PER_REQUEST - 1 if SHARE_HISTORY else row
    valid = live & (tl.load(selected_ptr + selected_row * NUM_CANDIDATES + col, live, -1) >= 0)
    rank = tl.cumsum(valid.to(tl.int32), 0) - 1
    count = tl.sum(valid.to(tl.int32), 0)
    # Select complete C8 rows from flattened [batch, candidates, row_bytes].
    base = (row if SHARE_HISTORY else row // QUERIES_PER_REQUEST) * NUM_CANDIDATES
    tl.store(order_ptr + row * NUM_CANDIDATES + rank, base + col, valid)
    tl.store(order_ptr + row * NUM_CANDIDATES + col, base, live & (col >= count))
    # The final query contains the history followed by the entire causal block.
    # Earlier queries use shorter prefixes of that same packed row.
    first = row * QUERIES_PER_REQUEST if SHARE_HISTORY else row
    QUERIES_TO_WRITE: tl.constexpr = QUERIES_PER_REQUEST if SHARE_HISTORY else 1
    history_count = tl.maximum(count - QUERIES_PER_REQUEST, 0) if SHARE_HISTORY else count
    for query in tl.static_range(QUERIES_TO_WRITE):
        query_count = tl.minimum(history_count + query + 1, count)
        output = first + query
        native_index = tl.where(col < tl.maximum(query_count, 1), col, -1)
        tl.store(indices_ptr + output * NUM_CANDIDATES + col, native_index, live)
        tl.store(lengths_ptr + output, tl.maximum(query_count, 1))
        tl.store(active_ptr + output, query_count > 0)


def compact_draft_c8_rows(
    rows: torch.Tensor, selected: torch.Tensor, *, share_history: bool = False
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Return packed C8 rows, int32 indices/lengths and a live-query mask.

    Byte rows are [B, K, 656]; integer selections are [B, K] or [B, Q, K].
    Shared history uses the final query's union of causal candidates. Inputs
    are read-only, and every returned tensor has its own output storage.
    """
    batch, candidates, row_bytes = rows.shape
    queries = selected.shape[1] if selected.ndim == 3 else 1
    # DFly dispatch already selects byte C8 rows and integer selections.
    if selected.shape[0] != batch or selected.shape[-1] != candidates or not 0 < queries <= candidates:
        raise ValueError("DFly compaction requires matching byte C8 rows and integer candidate selections")
    count = batch * queries
    packed_rows = batch if share_history else count
    order = torch.empty(packed_rows * candidates, device=rows.device, dtype=torch.int32)
    indices = torch.empty((count, candidates), device=rows.device, dtype=torch.int32)
    lengths = torch.empty(count, device=rows.device, dtype=torch.int32)
    active = torch.empty(count, device=rows.device, dtype=torch.bool)
    _compact_c8_indices_kernel[(packed_rows,)](
        selected.contiguous(),
        order,
        indices,
        lengths,
        active,
        queries,
        candidates,
        triton.next_power_of_2(candidates),
        share_history,
    )
    packed = rows.flatten(0, 1).index_select(0, order).view(packed_rows, candidates, row_bytes)
    return packed, indices[:, None, None, :], lengths, active
