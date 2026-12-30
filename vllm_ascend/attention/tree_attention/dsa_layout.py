# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Branch-local indexer views for GLM DSA.

Only the index keys and scales need private pages. QLI sees ordinary causal
sequences containing exactly the history and the root-to-query path. Convert
the selected logical offsets back to original node positions before IndexShare
and SFA. MLA payloads never leave the scheduler-owned pages.
"""

from dataclasses import dataclass

import torch

PAGE = 128
TREE_WIDTHS = (4, 8, 16, 32, 64)
MAX_WIDTH = TREE_WIDTHS[-1]
MAX_ROWS = 8 * MAX_WIDTH
MAX_PAGE_COUNT = (1 << 31) // PAGE


def index_rows(
    widths: tuple[int, ...],
    prefills: tuple[bool, ...],
    padded_rows: int,
    device: torch.device,
    *,
    tree_width: int = MAX_WIDTH,
) -> torch.Tensor:
    """One TND sequence per tree query, one unexpanded sequence per prefill.

    Columns are request index, node (-1 for an ordinary sequence), cumulative
    query end and number of new positions in the original request.
    """
    if tree_width not in TREE_WIDTHS or not 0 <= padded_rows <= MAX_ROWS:
        raise ValueError("Invalid GLM tree width or capture row count")
    entries = []
    cursor = 0
    for request, (width, prefill) in enumerate(zip(widths, prefills, strict=True)):
        if width < 0 or (not prefill and width > tree_width):
            raise ValueError(f"Invalid GLM tree verification width {width}")
        if not prefill and width > 1:
            entries.extend((request, i, cursor + i + 1, width) for i in range(width))
        elif width:
            entries.append((request, -1, cursor + width, width))
        cursor += width
    if len(entries) > MAX_ROWS:
        raise ValueError("GLM tree verification exceeds the maximum row count")
    if padded_rows:
        if padded_rows < len(entries):
            raise ValueError("GLM tree capture has fewer slots than active QLI sequences")
        entries.extend([(0, -1, cursor, 0)] * (padded_rows - len(entries)))
    return torch.tensor(entries, device=device, dtype=torch.int32).view(-1, 4)


def index_plan_width(visibility: torch.Tensor) -> int:
    """Infer the root-inclusive width from the rootless visibility matrix."""
    if visibility.ndim != 3 or visibility.shape[1] != visibility.shape[2]:
        raise ValueError("Expected a square GLM tree visibility matrix per request")
    width = visibility.shape[1] + 1
    if width not in TREE_WIDTHS:
        raise ValueError(f"Unsupported GLM tree verification width {width}")
    return width


@dataclass
class TreeIndexPlan:
    """All tensors have stable addresses for a fixed target graph size."""

    ends: torch.Tensor
    lengths: torch.Tensor
    block_table: torch.Tensor
    sources: torch.Tensor
    prefix: torch.Tensor
    path: torch.Tensor


@dataclass(frozen=True)
class TreeSFARows:
    """QSFA sees one TND query per branch and a single sequence per prefill.

    Only the valid counts and query ends come from QLI. Sparse indices have
    been restored to their packed positions and must use the original MLA
    page IDs, never the indexer's private pages.
    """

    ends: torch.Tensor
    lengths: torch.Tensor
    block_table: torch.Tensor
    ordered_slots: torch.Tensor | None = None

    @classmethod
    def build(
        cls,
        rows: torch.Tensor,
        plan: TreeIndexPlan,
        table: torch.Tensor,
        out: torch.Tensor | None = None,
        *,
        ordered_slots: torch.Tensor | None = None,
    ) -> "TreeSFARows":
        if table.ndim != 2 or rows.shape != (plan.ends.numel(), 4) or plan.ends.shape != plan.lengths.shape:
            raise ValueError("Inconsistent GLM sparse attention row layout")
        # The ACL graph holds this table's pointer. Refresh it on the same
        # stream as the QLI plan before every replay, including slot reuse.
        sizes = (rows.shape[0], table.shape[1])
        if out is None:
            out = table.new_empty(sizes)
        if out.shape != sizes or out.dtype != table.dtype or out.device != table.device:
            raise ValueError("GLM attention table changed inside a capture bucket")
        torch.index_select(table, 0, rows[:, 0].to(torch.int64).contiguous(), out=out)
        return cls(plan.ends, plan.lengths, out, ordered_slots)


def short_tree_possible(batch) -> bool:
    """A5 QLI-V2 emits increasing positions below K, but ranks at equality.

    The host bound includes all speculative slots even on a shallow tree.
    Never use the prompt length alone, or a rejected-token estimate.
    """
    n = batch.num_reqs
    if batch.is_dummy or not 0 < n <= 8 or not batch.num_draft_tokens:
        return False
    upper = batch.seq_lens_cpu_upper_bound
    if upper is None or upper.device.type != "cpu" or upper.ndim != 1 or upper.numel() < n:
        return False
    widths = batch.num_scheduled_tokens[:n]
    return len(widths) == n and all(
        0 < int(w) <= length < 2048 for w, length in zip(widths, upper[:n].tolist(), strict=True)
    )
