# SPDX-License-Identifier: Apache-2.0
"""Typed inputs for the 310P QSA executor."""

from dataclasses import dataclass, field

import torch

from .qsa_cache import _page_major_index_cache


@dataclass(frozen=True)
class TorchKVSelection:
    slots: torch.Tensor
    indices: torch.Tensor
    visible: torch.Tensor


@dataclass(frozen=True)
class QSADecodeRow:
    positions: torch.Tensor
    raw_pages: torch.Tensor
    main_slots: torch.Tensor
    kv_rows: torch.Tensor
    group_rows: torch.Tensor
    main_page_table: bool = False
    context_capacity: int | None = None
    group_page_size: int | None = None


def allocate_decode_rows(capacity, main_width, group_width, device, **layout):
    """Keep row views stable across replays. Each manager owns its storage."""
    sizes = (1, 1, 1, main_width, group_width)
    storage = torch.zeros((capacity, sum(sizes)), device=device, dtype=torch.long)
    return storage, tuple(QSADecodeRow(*row.split(sizes), **layout) for row in storage)


@dataclass(frozen=True)
class QSADecodeBatch:
    """Each step supplies either per-query KV selections or indexer rows."""

    rows: tuple[QSADecodeRow, ...] = ()
    use_native: bool = False
    selection: TorchKVSelection | None = None
    # Share derived tensors across QSA layers within one forward or capture.
    schedules: dict[tuple[int, int], tuple[QSADecodeRow, dict]] = field(default_factory=dict, compare=False)

    def __post_init__(self):
        if bool(self.rows) == (self.selection is not None) or (self.use_native and not self.rows):
            raise ValueError("Expected either indexer rows or a Torch KV selection")

    def native_inputs(self, start: int, end: int) -> tuple[QSADecodeRow, dict]:
        tile = (start, end)
        if tile not in self.schedules:
            rows = self.rows[start:end]
            maps = (
                rows[0]
                if len(rows) == 1
                else QSADecodeRow(
                    positions=torch.cat([row.positions for row in rows]),
                    raw_pages=torch.cat([row.raw_pages for row in rows]),
                    main_slots=torch.cat([row.main_slots for row in rows]),
                    kv_rows=torch.cat([row.kv_rows for row in rows]),
                    group_rows=torch.cat([row.group_rows for row in rows]),
                    main_page_table=rows[0].main_page_table,
                    context_capacity=rows[0].context_capacity,
                    group_page_size=rows[0].group_page_size,
                )
            )
            self.schedules[tile] = maps, {}
        return self.schedules[tile]


def stage_device_rows(
    storage,
    layer,
    metadata,
    main_cols,
    group_cols,
    ratio,
    compact_main=False,
    compact_groups=False,
    *,
    multi_query=False,
    draft_positions=None,
):
    """Write directly into the stable storage backing the captured per-token views."""
    main = metadata[layer.layer_name]
    side = metadata[layer.indexer.raw_key_cache.prefix]
    main_table = main.block_table
    raw_table = side.block_table
    compressed = layer.indexer.compressed_key_cache
    group_table = metadata[compressed.prefix].block_table
    page = layer.kv_cache[0].shape[1]
    group_page = _page_major_index_cache(compressed.kv_cache).shape[1]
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
        for table, cols, last, width, compact, out in (
            (main_table, main_cols, pos, page, compact_main, dst[:, 3:split]),
            (group_table, group_cols, last_group, group_page, compact_groups, dst[:, split:]),
        ):
            live = torch.minimum(cols, last // width if compact else last)
            pages = table[span].gather(1, live if compact else live // width)
            out.copy_(pages if compact else pages.long() * width + live % width)
