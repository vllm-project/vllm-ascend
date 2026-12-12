# SPDX-License-Identifier: Apache-2.0
"""Step-local page layout for BF16 Union prefill over a single C8 cache."""

from dataclasses import dataclass, replace

import torch

from vllm_ascend.ops.triton.qwen4_exp.qsa_layout import GBSA_PAGE_SIZE
from vllm_ascend.ops.triton.qwen4_exp.union_cache import (
    _ACTIVE_SUPERSET_LOGICAL_PAGE_LIMIT,
    compact_current_destinations,
    prepare_union_pages,
    uses_request_superset_pages,
)

from .attention_dispatch import QSARequestPlan

# Bound the BF16 workspace by scheduled work. A full chunk from one or two
# requests can cover the end of a 128K prompt and the start of the next one.
_HISTORY_TO_QUERY_RATIO = 4
_LONG_PROMPT_MAX_REQUESTS = 2
_FULL_CHUNK_TOKENS = 8192
_LONG_PROMPT_TOKENS = 128 * 1024


def fits_dense_page_budget(num_requests: int, query_tokens: int, history_tokens: int) -> bool:
    budget = _HISTORY_TO_QUERY_RATIO * query_tokens
    if num_requests <= _LONG_PROMPT_MAX_REQUESTS and query_tokens >= _FULL_CHUNK_TOKENS:
        budget = max(budget, _LONG_PROMPT_TOKENS + _FULL_CHUNK_TOKENS)
    return 0 < history_tokens <= budget


def _page_count(tokens):
    return (tokens + (GBSA_PAGE_SIZE - 1)) // GBSA_PAGE_SIZE


def active_superset_page_bounds(
    lengths_cpu: torch.Tensor | None,
    num_requests: int,
    table_cols: int,
) -> tuple[int, bool]:
    """Return (max_active_cols, fits_superset_budget) from CPU seq-len upper bounds."""
    if lengths_cpu is None or lengths_cpu.device.type != "cpu" or num_requests <= 0 or table_cols <= 0:
        return 0, False
    active_pages = _page_count(lengths_cpu[:num_requests].to(torch.int64)).clamp_min(0)
    total_pages = int(active_pages.sum().item())
    max_cols = min(int(active_pages.max().item()), table_cols)
    return max_cols, 0 < total_pages <= _ACTIVE_SUPERSET_LOGICAL_PAGE_LIMIT


@dataclass(frozen=True)
class UnionPageLayout:
    pages: torch.Tensor
    current_destinations: torch.Tensor
    block_table: torch.Tensor
    request_plan: QSARequestPlan
    # None restores every selected page. Empty skips dequantization entirely.
    restore_indices: torch.Tensor | None = None


def _single_request_pages(num_pages, slots, table, lengths, seq_len_bound, query_len):
    # Keep the single-request path asynchronous. The CPU bound sizes storage
    # only. Live device lengths exclude padding and identify the mixed page
    # straddling the history boundary, which still needs restoration.
    count = min(_page_count(seq_len_bound), table.shape[1])
    history_count = min(_page_count(seq_len_bound - query_len), count)
    compact = torch.arange(count, dtype=torch.int32, device=table.device)
    physical = table[0, :count].long()
    valid = (compact * GBSA_PAGE_SIZE < lengths[:1]) & (physical >= 0) & (physical < num_pages)
    pages = torch.where(valid, physical, -1)
    # Route padded columns to a throwaway slot, preserving physical page zero.
    page_map = torch.full((num_pages + 1,), -1, dtype=torch.int32, device=table.device)
    page_map.scatter_(0, torch.where(valid, physical, num_pages), compact)
    page_map = page_map[:num_pages]
    destinations = compact_current_destinations(num_pages, slots, page_map)
    history = valid[:history_count] & (compact[:history_count] * GBSA_PAGE_SIZE < lengths[:1] - query_len)
    restore = torch.where(history, compact[:history_count], -1)
    return pages, destinations, page_map, restore


def _history_lengths(table, lengths, plan):
    query_lengths = [0] * table.shape[0]
    for request in plan.requests:
        query_lengths[request.request_index] = request.query_end - request.query_start
    host = torch.tensor(query_lengths, dtype=lengths.dtype, device="cpu", pin_memory=table.device.type == "npu")
    return lengths - host.to(device=lengths.device, non_blocking=True)


def _prefill_rows(tensor: torch.Tensor, plan: QSARequestPlan) -> torch.Tensor:
    spans = [tensor[batch.query_start : batch.query_end] for batch in plan.union_batches]
    return spans[0] if len(spans) == 1 else torch.cat(spans)


def prepare_union_layout(
    num_pages: int,
    slots: torch.Tensor,
    indices: torch.Tensor,
    positions: torch.Tensor,
    lengths: torch.Tensor,
    requests: torch.Tensor,
    table: torch.Tensor,
    plan: QSARequestPlan,
    dense_layouts: dict[tuple[int, int, tuple[int, ...]], UnionPageLayout] | None,
    *,
    step_layouts: dict[tuple[int, int, tuple[int, ...], int, int], UnionPageLayout] | None = None,
    active_table_cols: int = 0,
    superset_page_budget_ok: bool = False,
    packed_prefill: bool = False,
    single_seq_len_bound: int | None = None,
    prefill_only: bool = False,
) -> UnionPageLayout:
    """Share request-level page mappings within one attention group's step.

    Both dense-budget layouts and bounded request-superset layouts depend only on
    step-level request page tables and slots, never on per-layer sparse indices.
    """
    signature: tuple[int, int, tuple[int, ...]] | None = None
    step_signature: tuple[int, int, tuple[int, ...], int, int] | None = None
    prefill_rows = plan.prefill_query_rows if prefill_only else None
    superset_pages = uses_request_superset_pages(
        indices,
        table,
        table.shape[1] if dense_layouts is not None else 0,
        superset_page_budget_ok=superset_page_budget_ok,
        num_query_rows=prefill_rows,
    )
    if dense_layouts is not None:
        signature = (num_pages, lengths.data_ptr(), lengths.stride())
        cached = dense_layouts.get(signature)
        if cached is not None:
            return cached
    elif step_layouts is not None and superset_pages:
        step_signature = (num_pages, lengths.data_ptr(), lengths.stride(), slots.data_ptr(), slots.shape[0])
        cached = step_layouts.get(step_signature)
        if cached is not None:
            return cached

    request_layout = dense_layouts is not None or step_signature is not None
    if (
        packed_prefill
        and request_layout
        and table.shape[0] == 1
        and len(plan.requests) == 1
        and single_seq_len_bound is not None
        and single_seq_len_bound >= plan.requests[0].query_end - plan.requests[0].query_start
    ):
        request = plan.requests[0]
        query_len = request.query_end - request.query_start
        pages, current_destinations, page_map, restore_indices = _single_request_pages(
            num_pages, slots, table, lengths, single_seq_len_bound, query_len
        )
    else:
        if prefill_only:
            if superset_pages:
                # Keep the original request IDs and page table. A zero length
                # prevents a Decode-only history from marking any physical pages.
                mask = [False] * lengths.shape[0]
                for batch in plan.union_batches:
                    for request in batch.request_indices:
                        mask[request] = True
                host = torch.tensor(mask, device="cpu", pin_memory=lengths.device.type == "npu")
                lengths = lengths.masked_fill(~host.to(lengths.device, non_blocking=True), 0)
            else:
                indices = _prefill_rows(indices, plan)
                positions = _prefill_rows(positions, plan)
                requests = _prefill_rows(requests, plan)
            # The slot vector follows the cache writes, which can be global
            # under PCP. Its destinations are filtered by the physical page map.
        pages, current_destinations, page_map, restore_indices = prepare_union_pages(
            num_pages,
            slots,
            indices,
            positions,
            lengths,
            requests,
            table,
            table.shape[1] if dense_layouts is not None else 0,
            history_lengths=_history_lengths(table, lengths, plan) if packed_prefill else None,
            active_table_cols=active_table_cols,
            superset_page_budget_ok=superset_page_budget_ok,
        )

    def remap(source: torch.Tensor) -> torch.Tensor:
        return page_map[source.long().clamp(0, num_pages - 1)].clamp_min(0)

    batches = tuple(replace(batch, block_table=remap(batch.block_table)) for batch in plan.prepared_union_batches)
    layout = UnionPageLayout(
        pages, current_destinations, remap(table), replace(plan, prepared_union_batches=batches), restore_indices
    )
    if dense_layouts is not None and signature is not None:
        dense_layouts[signature] = layout
    elif step_layouts is not None and step_signature is not None:
        step_layouts[step_signature] = layout
    return layout
