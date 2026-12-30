# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Shared PyTorch reference for the Triton GLM DSA index plan."""

from dataclasses import fields

import torch

from vllm_ascend.attention.tree_attention.dsa_layout import MAX_PAGE_COUNT, PAGE, TreeIndexPlan, index_plan_width

WIDTH = 16


class ReferenceIndexPlan(TreeIndexPlan):
    def refresh(self, plan: "TreeIndexPlan") -> None:
        pairs = [(getattr(self, f.name), getattr(plan, f.name)) for f in fields(self)]
        if any(source.shape != dst.shape for dst, source in pairs):
            raise RuntimeError("GLM tree plan shape changed inside a capture bucket")
        for dst, source in pairs:
            dst.copy_(source)


def make_index_plan(
    rows: torch.Tensor,
    visibility: torch.Tensor,
    seq_lens: torch.Tensor,
    table: torch.Tensor,
    first_private: int,
) -> ReferenceIndexPlan:
    """Plan bank-to-bank copies once per step, including page-boundary spill.

    Complete prefix pages are aliased. Each node gets two private pages for
    up to 127 history keys and 64 visible nodes. Padded queries have no reads.
    """
    width = index_plan_width(visibility)
    if table.ndim != 2 or table.shape[1] == 0:
        raise ValueError("Expected a paged GLM indexer")
    if not 0 < first_private <= MAX_PAGE_COUNT - 2 * rows.shape[0]:
        raise ValueError("GLM private index page addresses must fit in int32 slots")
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
    ids = torch.arange(width, dtype=torch.int32, device=device)[None, :]
    path = torch.sort(torch.where(visible, ids, width).float(), dim=1).values.int()
    path_len = visible.sum(dim=1, dtype=torch.int32)
    base = (seq - widths).clamp_min(0)
    prefix = torch.where(active, base, -1)
    lengths = torch.where(active, base + path_len, torch.where(widths > 0, seq, 0))

    tail = base % PAGE
    off = torch.arange(PAGE + width, dtype=torch.int32, device=device)[None, :]
    rank = off - tail[:, None]
    step = path.gather(1, rank.clamp(0, width - 1).long())
    logical = base[:, None] + torch.where(rank < 0, rank, step)
    src_page = original.gather(1, (logical // PAGE).clamp(0, table.shape[1] - 1).long())
    valid = active[:, None] & (rank < path_len[:, None]) & (src_page > 0) & (src_page < first_private)
    sources = torch.where(valid, src_page * PAGE + logical % PAGE, -1)

    column = torch.arange(table.shape[1], dtype=torch.int32, device=device)[None, :]
    delta = column - (base // PAGE)[:, None]
    scratch = first_private + 2 * torch.arange(rows.shape[0], device=device, dtype=torch.int32)
    own = active[:, None] & (delta >= 0) & (delta < 2)
    block_table = torch.where(own, scratch[:, None] + delta, original)
    return ReferenceIndexPlan(ends.contiguous(), lengths, block_table, sources, prefix, path)
