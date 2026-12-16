# SPDX-License-Identifier: Apache-2.0
"""Typed inputs for the 310P QSA executor."""

from dataclasses import dataclass, field

import torch


@dataclass(frozen=True)
class DenseDecodeInputs:
    slots: torch.Tensor
    indices: torch.Tensor
    visible: torch.Tensor


@dataclass(frozen=True)
class SparseDecodeInputs:
    positions: torch.Tensor
    raw_pages: torch.Tensor
    main_slots: torch.Tensor
    kv_rows: torch.Tensor
    group_rows: torch.Tensor
    main_page_table: bool = False
    context_capacity: int | None = None
    group_page_size: int | None = None


@dataclass(frozen=True)
class SparseDecodeBatch:
    rows: tuple[SparseDecodeInputs, ...]
    use_native: bool
    # Share derived tensors across QSA layers within one forward or capture.
    schedules: dict[tuple[int, int], dict] = field(default_factory=dict)

    def native_inputs(self, start: int, end: int) -> tuple[SparseDecodeInputs, dict]:
        schedule = self.schedules.setdefault((start, end), {})
        if "maps" not in schedule:
            rows = self.rows[start:end]
            schedule["maps"] = (
                rows[0]
                if len(rows) == 1
                else SparseDecodeInputs(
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
