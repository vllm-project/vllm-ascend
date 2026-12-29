# SPDX-License-Identifier: Apache-2.0
"""Typed inputs for the 310P QSA executor."""

from dataclasses import dataclass, field

import torch

from .qsa_cache import _page_major_index_cache, main_pages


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
    group_page_size: int | None = None


def decode_page_sizes(layer):
    main = main_pages(layer.kv_cache)[0]
    groups = _page_major_index_cache(layer.indexer.compressed_key_cache.kv_cache)
    return main.shape[1], groups.shape[1]


def allocate_decode_rows(capacity, length, ratio, device, *, native_layers=()):
    """Native attention consumes page IDs. Torch needs individual token slots."""
    main_width = length
    group_width = max(1, length // ratio)
    group_page = None
    if native_layers:
        widths = {decode_page_sizes(layer) for layer in native_layers}
        if len(widths) != 1:
            raise ValueError("Shared QSA page tables require matching main and index page sizes across layers")
        page, group_page = widths.pop()
        main_width = (main_width + page - 1) // page
        group_width = (group_width + group_page - 1) // group_page
    sizes = (1, 1, 1, main_width, group_width)
    storage = torch.zeros((capacity, sum(sizes)), device=device, dtype=torch.long)
    rows = tuple(QSADecodeRow(*row.split(sizes), group_page) for row in storage)
    return storage, rows, torch.arange(main_width, device=device), torch.arange(group_width, device=device)


@dataclass(frozen=True)
class QSADecodeBatch:
    """Each step supplies either per-query KV selections or indexer rows."""

    rows: tuple[QSADecodeRow, ...] = ()
    use_native: bool = False
    selection: TorchKVSelection | None = None
    query_len: int = 1
    # Share derived tensors across QSA layers within one forward or capture.
    schedules: dict = field(default_factory=dict, compare=False)

    def __post_init__(self):
        if bool(self.rows) == (self.selection is not None) or (self.use_native and not self.rows):
            raise ValueError("Expected either indexer rows or a Torch KV selection")

    def native_inputs(self) -> tuple[QSADecodeRow, dict]:
        if "rows" not in self.schedules:
            rows = self.rows
            self.schedules["rows"] = (
                rows[0]
                if len(rows) == 1
                else QSADecodeRow(
                    positions=torch.cat([row.positions for row in rows]),
                    raw_pages=torch.cat([row.raw_pages for row in rows]),
                    main_slots=torch.cat([row.main_slots for row in rows]),
                    kv_rows=torch.cat([row.kv_rows for row in rows]),
                    group_rows=torch.cat([row.group_rows for row in rows]),
                    group_page_size=rows[0].group_page_size,
                )
            )
        return self.schedules["rows"], self.schedules


def stage_device_rows(
    storage,
    layer,
    metadata,
    main_cols,
    group_cols,
    ratio,
    *,
    native=False,
    multi_query=False,
    draft_positions=None,
):
    """Write directly into the stable storage backing the captured per-token views."""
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
            live = torch.minimum(cols, last // width if native else last)
            pages = table[span].gather(1, live if native else live // width)
            out.copy_(pages if native else pages.long() * width + live % width)
