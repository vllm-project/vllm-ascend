# SPDX-License-Identifier: Apache-2.0
"""Typed inputs for the 310P QSA executor."""

from dataclasses import dataclass, field

import torch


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


@dataclass(frozen=True)
class QSADecodeBatch:
    """Each step supplies either per-query KV selections or indexer rows."""

    rows: tuple[QSADecodeRow, ...] = ()
    use_native: bool = False
    selection: TorchKVSelection | None = None
    # Share derived tensors across QSA layers within one forward or capture.
    schedules: dict[tuple[int, int], dict] = field(default_factory=dict)

    def __post_init__(self):
        if bool(self.rows) == (self.selection is not None) or (self.use_native and not self.rows):
            raise ValueError("Expected either indexer rows or a Torch KV selection")

    def native_inputs(self, start: int, end: int) -> tuple[QSADecodeRow, dict]:
        schedule = self.schedules.setdefault((start, end), {})
        if "maps" not in schedule:
            rows = self.rows[start:end]
            schedule["maps"] = (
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
        return schedule["maps"], schedule


@dataclass(frozen=True)
class DecodeSnapshot:
    # Tables belong to the runner and are overwritten in place between steps.
    layout: tuple
    lengths: tuple[int, ...]

    @classmethod
    def from_batch(cls, batch, config, groups):
        n = batch.num_reqs
        generation = getattr(batch, "block_table_generation", None)
        if generation is None:
            generation = tuple(table[:n].tobytes() for table in batch.block_tables_np)
        layout = (
            batch.num_tokens_after_padding,
            tuple(batch.req_ids[:n]),
            tuple(map(int, batch.idx_mapping_np[:n])),
            id(config),
            id(groups),
            generation,
        )
        return cls(layout, tuple(map(int, batch.seq_lens_np[:n])))

    def follows(self, previous):
        return self.layout == previous.layout and all(
            now == last + 1 for now, last in zip(self.lengths, previous.lengths, strict=True)
        )


def stage_device_rows(
    rows, layer, metadata, main_cols, group_cols, ratio, compact_main, compact_groups, *, multi_query=False
):
    """Build graph addresses from device metadata when host tables are unavailable."""
    main = metadata[layer.layer_name]
    side = metadata[layer.indexer.raw_key_cache.prefix]
    compressed_table = metadata[layer.indexer.compressed_key_cache.prefix].block_table
    page = layer.kv_cache[0].shape[1]
    group_cache = layer.indexer.compressed_key_cache.kv_cache
    group_page = group_cache.shape[2] if group_cache.shape[1] == 1 else group_cache.shape[1]

    def addresses(table, columns, last, width, compact):
        cols = torch.minimum(columns, last // width if compact else last)
        if compact:
            return table.index_select(0, cols)
        return table.index_select(0, cols // width) * width + cols % width

    # Verification rows are token-major, while all three page tables are
    # request-major. Keep the logical position and write slot per token.
    main_table = main.block_table
    raw_table = side.block_table
    if multi_query:
        req = side.token_to_req[: len(rows)].long()
        main_table = main_table.index_select(0, req)
        raw_table = raw_table.index_select(0, req)
        compressed_table = compressed_table.index_select(0, req)

    for row, (pos, raw_page, main_slot, kv_rows, group_rows) in enumerate(rows):
        pos.copy_(side.logical_positions[row : row + 1])
        raw_page.copy_(raw_table[row, :1])
        main_slot.copy_(main.slot_mapping[row : row + 1])
        kv_rows.copy_(addresses(main_table[row], main_cols, pos, page, compact_main))
        last_group = ((pos + 1) // ratio - 1).clamp_min(0)
        group_rows.copy_(addresses(compressed_table[row], group_cols, last_group, group_page, compact_groups))
