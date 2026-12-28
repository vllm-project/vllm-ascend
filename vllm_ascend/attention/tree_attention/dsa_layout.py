# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Branch-local indexer views for GLM DSA.

Only the index keys and scales need private pages. QLI sees ordinary causal
sequences containing exactly the history and the root-to-query path. Convert
the selected logical offsets back to original node positions before IndexShare
and SFA. MLA payloads never leave the scheduler-owned pages.
"""

from dataclasses import dataclass, fields

import torch

WIDTH = 16
PAGE = 128


def index_rows(
    widths: tuple[int, ...], prefills: tuple[bool, ...], padded_rows: int, device: torch.device
) -> torch.Tensor:
    """One TND sequence per tree query, one unexpanded sequence per prefill.

    Columns are request index, node (-1 for an ordinary sequence), cumulative
    query end and number of new positions in the original request.
    """
    entries = []
    cursor = 0
    for request, (width, prefill) in enumerate(zip(widths, prefills, strict=True)):
        if width < 0 or (not prefill and width > WIDTH):
            raise ValueError(f"Invalid GLM tree verification width {width}")
        if not prefill and width > 1:
            entries.extend((request, i, cursor + i + 1, width) for i in range(width))
        elif width:
            entries.append((request, -1, cursor + width, width))
        cursor += width
    if padded_rows:
        if padded_rows < len(entries):
            raise ValueError("GLM tree capture has fewer slots than active QLI sequences")
        entries.extend([(0, -1, cursor, 0)] * (padded_rows - len(entries)))
    return torch.tensor(entries, device=device, dtype=torch.int32).view(-1, 4)


@dataclass
class TreeIndexPlan:
    """All tensors have stable addresses for a fixed target graph size."""

    ends: torch.Tensor
    lengths: torch.Tensor
    block_table: torch.Tensor
    sources: torch.Tensor
    prefix: torch.Tensor
    path: torch.Tensor

    def refresh(self, plan: "TreeIndexPlan") -> None:
        for field in fields(self):
            dst = getattr(self, field.name)
            source = getattr(plan, field.name)
            if source.shape != dst.shape:
                raise RuntimeError("GLM tree plan shape changed inside a capture bucket")
            dst.copy_(source)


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
        cls, rows: torch.Tensor, plan: TreeIndexPlan, table: torch.Tensor, out: torch.Tensor | None = None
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
        return cls(plan.ends, plan.lengths, out)


def make_index_plan(
    rows: torch.Tensor,
    visibility: torch.Tensor,
    seq_lens: torch.Tensor,
    table: torch.Tensor,
    first_private: int,
) -> TreeIndexPlan:
    """Plan bank-to-bank copies once per step, including page-boundary spill.

    Complete prefix pages are aliased. Each node gets two private pages for
    up to 127 history keys and 16 visible nodes. Padded queries have no reads.
    """
    if table.ndim != 2 or table.shape[1] == 0 or visibility.shape[1:] != (WIDTH - 1, WIDTH - 1):
        raise ValueError("Expected a paged GLM indexer and rootless W16 visibility")
    owners, node, ends, widths = rows.unbind(-1)
    owners = owners.long()
    device = table.device
    active = node >= 0
    original = table.index_select(0, owners).int()
    seq = seq_lens.index_select(0, owners).int()
    # The layout stores ancestors and self, excluding the root. Parents
    # are always allocated before children, so increasing IDs are in path order.
    sel = visibility[owners, (node - 1).clamp_min(0).long()] & (node > 0)[:, None]
    visible = torch.cat([active[:, None], sel], dim=1)
    ids = torch.arange(WIDTH, dtype=torch.int32, device=device)[None, :]
    path = torch.sort(torch.where(visible, ids, WIDTH).float(), dim=1).values.int()
    path_len = visible.sum(dim=1, dtype=torch.int32)
    base = (seq - widths).clamp_min(0)
    prefix = torch.where(active, base, -1)
    lengths = torch.where(active, base + path_len, torch.where(widths > 0, seq, 0))

    tail = base % PAGE
    off = torch.arange(PAGE + WIDTH, dtype=torch.int32, device=device)[None, :]
    rank = off - tail[:, None]
    step = path.gather(1, rank.clamp(0, WIDTH - 1).long())
    logical = base[:, None] + torch.where(rank < 0, rank, step)
    src_page = original.gather(1, (logical // PAGE).clamp(0, table.shape[1] - 1).long())
    valid = active[:, None] & (rank < path_len[:, None]) & (src_page > 0) & (src_page < first_private)
    sources = torch.where(valid, src_page * PAGE + logical % PAGE, -1)

    column = torch.arange(table.shape[1], dtype=torch.int32, device=device)[None, :]
    delta = column - (base // PAGE)[:, None]
    scratch = first_private + 2 * torch.arange(rows.shape[0], device=device, dtype=torch.int32)
    own = active[:, None] & (delta >= 0) & (delta < 2)
    block_table = torch.where(own, scratch[:, None] + delta, original)
    return TreeIndexPlan(ends.contiguous(), lengths, block_table, sources, prefix, path)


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
