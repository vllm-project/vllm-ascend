# SPDX-License-Identifier: Apache-2.0
"""Typed inputs for the 310P QSA executor."""

from dataclasses import dataclass, field

import torch

from .native_decode_schedule import GROUP_SIZE
from .qsa_cache import _page_major_index_cache, main_pages


@dataclass(frozen=True)
class QSADecodeBatch:
    """Column views into one persistent page buffer, with per-forward schedules."""

    positions: torch.Tensor
    raw_pages: torch.Tensor
    main_slots: torch.Tensor
    kv_rows: torch.Tensor
    group_rows: torch.Tensor
    group_page_size: int
    query_len: int = 1
    schedules: dict = field(default_factory=dict, compare=False)

    def select(self, span, query_len=1):
        return QSADecodeBatch(
            self.positions[span],
            self.raw_pages[span],
            self.main_slots[span],
            self.kv_rows[span],
            self.group_rows[span],
            self.group_page_size,
            query_len,
        )

    def native_slots(self, ring_width):
        """All layers in this schedule share page tables, never their KV contents."""
        pos, raw_page, group_rows = self.positions, self.raw_pages, self.group_rows
        page_size = self.group_page_size
        schedule = self.schedules
        key = ("slots", ring_width)
        if key not in schedule:
            start = pos - (GROUP_SIZE - 1)
            base = raw_page * ring_width
            offsets = torch.arange(GROUP_SIZE - 1, device=pos.device)
            history = (base[:, None] + (start[:, None] + offsets) % ring_width).flatten()
            # Partial rows keep the previous completed group, even across page boundaries.
            length = pos.to(torch.int32) + 1
            groups = length // GROUP_SIZE
            complete = groups * GROUP_SIZE == length
            index = (groups - 1).clamp_min(0).long()
            page = group_rows.gather(1, (index // page_size).unsqueeze(1)).flatten()
            slot = page * page_size + index % page_size
            schedule[key] = start, history, complete.view(-1, 1, 1), slot, base + pos % ring_width
        return schedule[key]


def decode_page_sizes(layer):
    main = main_pages(layer.kv_cache)[0]
    groups = _page_major_index_cache(layer.indexer.compressed_key_cache.kv_cache)
    return main.shape[1], groups.shape[1]


def allocate_decode_rows(capacity, length, ratio, device, *, layers):
    """Allocate page IDs, not one slot per token in the full context."""
    widths = {decode_page_sizes(layer) for layer in layers}
    if len(widths) != 1:
        raise ValueError("Shared QSA page tables require matching main and index page sizes across layers")
    page, group_page = widths.pop()
    main_width = (length + page - 1) // page
    group_width = (max(1, length // ratio) + group_page - 1) // group_page
    storage = torch.zeros((capacity, 3 + main_width + group_width), device=device, dtype=torch.long)
    rows = QSADecodeBatch(
        storage[:, 0],
        storage[:, 1],
        storage[:, 2],
        storage[:, 3 : 3 + main_width],
        storage[:, 3 + main_width :],
        group_page,
    )
    return storage, rows, torch.arange(main_width, device=device), torch.arange(group_width, device=device)


def stage_device_rows(
    storage,
    layer,
    metadata,
    main_cols,
    group_cols,
    ratio,
    *,
    multi_query=False,
    draft_positions=None,
):
    """Write directly into the stable storage backing the captured batch views."""
    main = metadata[layer.layer_name]
    side = metadata[layer.indexer.raw_key_cache.prefix]
    main_table = main.block_table
    raw_table = side.block_table
    group_table = metadata[layer.indexer.compressed_key_cache.prefix].block_table
    page, group_page = decode_page_sizes(layer)
    count = storage.shape[0]
    if multi_query:
        # Verification tokens can share a request but never a logical position.
        req = side.token_to_req[:count].long()
        main_table = main_table.index_select(0, req)
        raw_table = raw_table.index_select(0, req)
        group_table = group_table.index_select(0, req)

    if draft_positions is None:
        positions, slots = side.logical_positions, main.slot_mapping
    else:
        # Draft metadata is reused across steps. Its slot belongs to the first step.
        positions = draft_positions
        slots = main_table[:count].gather(1, (positions // page).view(-1, 1)).flatten().long() * page + positions % page

    split = 3 + main_cols.numel()
    # Limit temporary gather indices at large context sizes.
    tile = max(1, (1 << 18) // main_cols.numel())
    for start in range(0, count, tile):
        span = slice(start, min(count, start + tile))
        pos = positions[span].long().view(-1, 1)
        last_group = ((pos + 1) // ratio - 1).clamp_min(0)
        dst = storage[span]
        dst[:, :1].copy_(pos)
        dst[:, 1].copy_(raw_table[span, 0])
        dst[:, 2].copy_(slots[span])
        for table, cols, last, width, out in (
            (main_table, main_cols, pos, page, dst[:, 3:split]),
            (group_table, group_cols, last_group, group_page, dst[:, split:]),
        ):
            live = torch.minimum(cols, last // width)
            out.copy_(table[span].gather(1, live))
