#
# Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# This file is a part of the vllm-ascend project.
#
"""2D core partition and UB tile selection for static per-tensor QINT8 quantization."""

from typing import NamedTuple

# Universal Ascend ND DMA alignment in bytes.
DMA_ALIGNMENT_BYTES = 32

# Conservative UB reserve matching AscendQuantV2 headroom.
UB_RESERVE_BYTES = 2048

# Upper bound on power-of-two BLOCK_ROWS to keep the JIT compile-key set small.
MAX_BLOCK_ROWS = 64


class QuantizeTilingPlan(NamedTuple):
    num_cores: int
    row_factor: int
    column_factor: int
    column_cores: int
    block_rows: int
    block_cols: int
    full_columns: bool


def _align_up(size: int, alignment: int = DMA_ALIGNMENT_BYTES) -> int:
    return (size + alignment - 1) // alignment * alignment


def _quantize_ub_bytes(rows: int, columns: int, element_bytes: int, parameter_bytes: int) -> int:
    """Conservative UB working set for a contiguous 2D [rows, columns] tile with scalar parameters."""
    tile_elems = rows * columns
    # Low-precision inputs need an extra FP32 cast buffer alongside two FP32 arithmetic work buffers.
    fp32_buffers = 3 if element_bytes < 4 else 2
    data = (
        _align_up(tile_elems * element_bytes)
        + fp32_buffers * _align_up(tile_elems * 4)
        + _align_up(tile_elems * 2)  # FP16 rounded carrier before saturating INT8 cast
        + _align_up(tile_elems)  # INT8 output
        + _align_up(tile_elems * 4)  # INT32 tile offsets
        + _align_up(tile_elems)  # predicate mask
    )
    # FP16/BF16 scalar parameters stage two 32-byte DMA blocks.
    # FP32 reads GM scalars directly.
    params = 2 * DMA_ALIGNMENT_BYTES if parameter_bytes < 4 else 0
    return data + params


def _quantize_tile_bounds(
    width: int,
    element_bytes: int,
    parameter_bytes: int,
    ub_bytes: int,
) -> tuple[int, int]:
    """Return ``(block_cols, max_block_rows)`` for a contiguous row width under ``ub_bytes``."""
    available = ub_bytes - UB_RESERVE_BYTES
    if _quantize_ub_bytes(1, DMA_ALIGNMENT_BYTES, element_bytes, parameter_bytes) > available:
        raise RuntimeError("UB cannot hold one aligned static quantization tile")

    max_row_cols = DMA_ALIGNMENT_BYTES
    while _quantize_ub_bytes(1, max_row_cols * 2, element_bytes, parameter_bytes) <= available:
        max_row_cols *= 2

    if width > max_row_cols:
        block_cols = max_row_cols
    else:
        block_cols = max(DMA_ALIGNMENT_BYTES, 1 << (width - 1).bit_length())

    max_block_rows = 1
    while (
        max_block_rows * 2 <= MAX_BLOCK_ROWS
        and _quantize_ub_bytes(max_block_rows * 2, block_cols, element_bytes, parameter_bytes) <= available
    ):
        max_block_rows *= 2
    return block_cols, max_block_rows


def _quantize_tiling(
    rows: int,
    width: int,
    element_bytes: int,
    parameter_bytes: int,
    vector_cores: int,
    ub_bytes: int,
) -> QuantizeTilingPlan:
    """Partition contiguous 2D ``[rows, width]`` work across vector cores and UB tiles.

    Keep small-row inputs (``rows < vector_cores``) from splitting UB-sized rows across
    excess cores; split columns only across whole ``block_cols`` tiles so column offsets
    from each row start are multiples of 32 bytes and ``full_columns`` depends solely on ``(width, block_cols)``.
    """
    block_cols, max_block_rows = _quantize_tile_bounds(width, element_bytes, parameter_bytes, ub_bytes)
    column_units = (width + block_cols - 1) // block_cols

    if rows >= vector_cores:
        row_factor = (rows + vector_cores - 1) // vector_cores
        row_cores = (rows + row_factor - 1) // row_factor
        column_cores = 1
        column_factor = width
    else:
        row_cores = rows
        row_factor = 1
        max_col_cores = min(column_units, vector_cores // rows)
        tiles_per_core = (column_units + max_col_cores - 1) // max_col_cores
        column_cores = (column_units + tiles_per_core - 1) // tiles_per_core
        column_factor = width if column_cores == 1 else tiles_per_core * block_cols

    num_cores = row_cores * column_cores
    block_rows = 1 << (min(max_block_rows, row_factor).bit_length() - 1)
    return QuantizeTilingPlan(
        num_cores=num_cores,
        row_factor=row_factor,
        column_factor=column_factor,
        column_cores=column_cores,
        block_rows=block_rows,
        block_cols=block_cols,
        full_columns=width % block_cols == 0,
    )
