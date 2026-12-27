# SPDX-License-Identifier: Apache-2.0
"""Per-forward device expressions for the native single-query QSA graph."""

from contextlib import contextmanager
from contextvars import ContextVar

import torch

from .native_decode_schedule import GROUP_SIZE

_schedule = ContextVar("qsa_native_schedule", default=None)


@contextmanager
def rope_schedule(schedule):
    # Only indexer projections in this capture may reuse these graph tensors.
    token = _schedule.set(schedule)
    try:
        yield
    finally:
        _schedule.reset(token)


def axis_masks(half, sections, device):
    schedule = _schedule.get()
    key = ("axes", half, sections[1], sections[2], device)
    if schedule is not None and key in schedule:
        return schedule[key]
    columns = torch.arange(half, device=device, dtype=torch.int32)
    lane = columns % 3
    masks = tuple(((lane == i) & (columns < sections[i] * 3)).repeat(2) for i in (1, 2))
    if schedule is not None:
        schedule[key] = masks
    return masks


def native_slots(inputs, ring_width, schedule):
    """All layers in this schedule share page tables, never their KV contents."""
    pos, raw_page, group_rows = inputs.positions, inputs.raw_pages, inputs.group_rows
    page_size = inputs.group_page_size
    key = ("slots", ring_width, page_size)
    if key not in schedule:
        start = pos - (GROUP_SIZE - 1)
        base = raw_page * ring_width
        offsets = torch.arange(GROUP_SIZE - 1, device=pos.device)
        history = (base[:, None] + (start[:, None] + offsets) % ring_width).flatten()
        # Native LI always uses four tokens per group. Reuse the quotient for the remainder.
        position = pos.to(torch.int32)
        quotient = torch.bitwise_right_shift(position, 2)
        complete = position - quotient * GROUP_SIZE == GROUP_SIZE - 1
        index = quotient.long()
        width = group_rows.numel() // pos.numel()
        if page_size is not None:
            # Partial groups must read/write the last live slot, even at a page boundary.
            index = torch.where(complete, index, index - 1).clamp_min(0)
            offset = index % page_size
            index = index // page_size
        index = index.clamp_max(width - 1)
        if pos.numel() > 1:
            index = index + torch.arange(pos.numel(), device=pos.device) * width
        slot = group_rows.index_select(0, index)
        if page_size is not None:
            slot = slot * page_size + offset
        schedule[key] = start, history, complete.view(-1, 1, 1), slot, base + pos % ring_width
    return schedule[key]
