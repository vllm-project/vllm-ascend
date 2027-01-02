# SPDX-License-Identifier: Apache-2.0
"""Translate mapped HiSparse slots into the paged QSFA address space."""

import torch
from vllm.triton_utils import tl, triton


@triton.jit
def _resident_write_rows(slots, out, size, pitch, capacity, BLOCK: tl.constexpr):
    i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    slot = tl.load(slots + i, mask=i < size, other=-1)
    valid = (slot >= 0) & (slot < capacity)
    row = tl.where(valid, slot, 0).to(tl.int32)
    mapped = (row >> 7) * pitch + (row & 127)
    tl.store(out + i, tl.where(valid, mapped, -1), mask=i < size)


def resident_write_rows(slots: torch.Tensor, pitch: int, capacity: int) -> torch.Tensor:
    """Map resident 128-token pages into the flat, pitched C8 storage."""
    out = torch.empty(slots.numel(), dtype=torch.int32, device=slots.device)
    _resident_write_rows[(triton.cdiv(slots.numel(), 128),)](slots, out, slots.numel(), pitch, capacity, 128)
    return out


@triton.jit
def _qsfa_page_indices(slots, pages, indices, TOPK: tl.constexpr, PAGE: tl.constexpr):
    col = tl.arange(0, TOPK)
    pos = tl.program_id(0) * TOPK + col
    slot = tl.load(slots + pos)
    # An invalid page skips one column. A negative index ends the entire row.
    lane = slot & (PAGE - 1)
    page = (slot - lane) // PAGE
    tl.store(pages + pos, page)
    tl.store(indices + pos, col * PAGE + lane)


def qsfa_page_indices(slots: torch.Tensor, page_size: int) -> tuple[torch.Tensor, torch.Tensor]:
    """Translate contiguous int32 TopK rows. Both widths are powers of two."""
    pages = torch.empty_like(slots)
    indices = torch.empty_like(slots)
    _qsfa_page_indices[(slots.shape[0],)](slots, pages, indices, slots.shape[1], page_size)
    return pages, indices
