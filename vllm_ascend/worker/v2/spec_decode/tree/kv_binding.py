# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""Describe a real cache plane including its offset and physical strides."""

from dataclasses import dataclass


@dataclass(frozen=True)
class CachePlane:
    tensor: object
    table: object
    ratio: int
    rows: int
    scratch_base: int
    folded: bool = False

    def descriptor(self, req, page, lane, start):
        x, table = self.tensor, self.table
        if table.stride(1) != 1 or table.element_size() != 4 or not self.scratch_base <= page < x.shape[0]:
            raise ValueError("Invalid tree page or block table")
        size = x.element_size()
        row_bytes = x[0, 0].numel() * size
        if (
            not x[0, 0].is_contiguous()
            or x.shape[1] * (8 if self.folded else 1) != self.rows
            or x.stride(1) * size < row_bytes
        ):
            raise ValueError("Unsupported packed cache stride")
        # Point directly at this request: a sliced table can have trailing padding.
        return (
            x.data_ptr(),
            x.stride(1) * size,
            row_bytes,
            self.rows,
            table.data_ptr() + req * table.stride(0) * 4,
            table.shape[1],
            self.ratio,
            x.stride(0) * size,
            req,
            page,
            lane,
            start,
        )
