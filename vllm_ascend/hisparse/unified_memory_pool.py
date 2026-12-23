# Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0
"""Stable addressing for the Ascend unified KV memory pool.

The pool has two lookup units. Prefix and PD transfer use a complete logical
block. HiSparse uses selected rows within a tensor block. Both paths resolve
through the same stable block-id namespace, which avoids rebuilding physical
addresses when a request moves between batches.
"""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from enum import StrEnum
from typing import Any

import torch


class RetrievalGranularity(StrEnum):
    BLOCK = "block"
    TENSOR = "tensor"


@dataclass(frozen=True, slots=True)
class TensorRowAddress:
    tensor_name: str
    block_id: int
    row: int
    address: int
    size_bytes: int


@dataclass(frozen=True, slots=True)
class _TensorLayout:
    tensor: torch.Tensor
    rows_per_block: int
    row_stride_bytes: int
    row_bytes: int


class UnifiedMemoryPool:
    """Stable block and tensor-row index over registered KV allocations."""

    def __init__(self, num_blocks: int):
        if num_blocks <= 0:
            raise ValueError("Unified memory pool needs at least one data block")
        self.num_blocks = num_blocks
        self._block_ids: dict[str, int] = {}
        self._block_keys: dict[int, str] = {}
        self._invalidated_blocks: set[int] = set()
        self._tensors: dict[str, _TensorLayout] = {}

    def bind_block(self, key: str, block_id: int | None = None) -> int:
        """Return the stable block id for a prefix key.

        A caller that already owns a shared block id can pass it explicitly.
        A new key receives the first free id and keeps it across later
        requests and batches until the caller removes the binding.
        """
        if not key:
            raise ValueError("Unified memory pool block keys must not be empty")
        existing = self._block_ids.get(key)
        if existing is not None:
            if block_id is not None and block_id != existing:
                raise ValueError(f"Block key {key!r} is already bound to {existing}")
            return existing
        if block_id is None:
            block_id = next(
                (candidate for candidate in range(self.num_blocks) if candidate not in self._block_keys),
                None,
            )
            if block_id is None:
                raise RuntimeError("Unified memory pool has no free block id")
        if not 0 <= block_id < self.num_blocks:
            raise ValueError(f"block_id={block_id} is outside the unified pool")
        previous = self._block_keys.get(block_id)
        if previous is not None and previous != key:
            raise ValueError(f"block_id={block_id} is already bound to {previous!r}")
        self._block_ids[key] = block_id
        self._block_keys[block_id] = key
        return block_id

    def lookup_block(self, key: str) -> int | None:
        return self._block_ids.get(key)

    def lookup_blocks(self, keys: Sequence[str]) -> tuple[int | None, ...]:
        return tuple(self.lookup_block(key) for key in keys)

    def activate_blocks(self, block_ids: Iterable[int]) -> None:
        """Mark recycled block slots usable after their new contents arrive."""
        for block_id in block_ids:
            self._validate_block_id(block_id)
            self._invalidated_blocks.discard(block_id)

    def invalidate_blocks(self, block_ids: Iterable[int]) -> None:
        """Invalidate keys before their backing block slots can be reused."""
        for block_id in block_ids:
            self._validate_block_id(block_id)
            key = self._block_keys.pop(block_id, None)
            if key is not None:
                self._block_ids.pop(key, None)
            self._invalidated_blocks.add(block_id)

    def register_tensor(
        self,
        name: str,
        tensor: torch.Tensor,
        rows_per_block: int,
    ) -> None:
        if not name or name in self._tensors:
            raise ValueError(f"Tensor {name!r} is already registered")
        if rows_per_block <= 0 or tensor.ndim < 2 or tensor.shape[0] < rows_per_block:
            raise ValueError("Tensor rows and rows_per_block are invalid")
        if tensor.shape[0] % rows_per_block:
            raise ValueError(f"Tensor {name!r} does not contain complete blocks")
        if not tensor.is_contiguous():
            raise ValueError(f"Tensor {name!r} must have contiguous rows")
        row_bytes = tensor[0].numel() * tensor.element_size()
        row_stride_bytes = tensor.stride(0) * tensor.element_size()
        if row_bytes <= 0 or row_stride_bytes < row_bytes:
            raise ValueError(f"Tensor {name!r} has invalid row geometry")
        if tensor.device.type not in ("cpu", "npu", "cuda"):
            raise ValueError(f"Tensor {name!r} uses unsupported memory {tensor.device}")
        self._tensors[name] = _TensorLayout(
            tensor=tensor,
            rows_per_block=rows_per_block,
            row_stride_bytes=row_stride_bytes,
            row_bytes=row_bytes,
        )

    def lookup_tensor_rows(
        self,
        name: str,
        block_ids: Sequence[int],
        rows: Sequence[int],
    ) -> tuple[TensorRowAddress, ...]:
        if len(block_ids) != len(rows):
            raise ValueError("block_ids and rows must have equal lengths")
        try:
            layout = self._tensors[name]
        except KeyError as exc:
            raise KeyError(f"Unknown unified-pool tensor {name!r}") from exc
        result = []
        base = layout.tensor.data_ptr()
        for block_id, row in zip(block_ids, rows, strict=True):
            self._validate_block_id(block_id)
            if block_id in self._invalidated_blocks:
                raise RuntimeError(f"block_id={block_id} is no longer active")
            if not 0 <= row < layout.rows_per_block:
                raise ValueError(f"row={row} is outside tensor block {layout.rows_per_block}")
            physical_row = block_id * layout.rows_per_block + row
            if physical_row >= layout.tensor.shape[0]:
                raise ValueError(f"Calculated physical row {physical_row} is out of bounds for tensor {name!r}")
            result.append(
                TensorRowAddress(
                    tensor_name=name,
                    block_id=block_id,
                    row=row,
                    address=base + physical_row * layout.row_stride_bytes,
                    size_bytes=layout.row_bytes,
                )
            )
        return tuple(result)

    def lookup(
        self,
        granularity: RetrievalGranularity,
        *,
        block_keys: Sequence[str] = (),
        tensor_name: str | None = None,
        block_ids: Sequence[int] = (),
        rows: Sequence[int] = (),
    ) -> tuple[Any, ...]:
        if granularity == RetrievalGranularity.BLOCK:
            return self.lookup_blocks(block_keys)
        if granularity == RetrievalGranularity.TENSOR:
            if tensor_name is None:
                raise ValueError("tensor_name is required for tensor lookup")
            return self.lookup_tensor_rows(tensor_name, block_ids, rows)
        raise ValueError(f"Unsupported retrieval granularity: {granularity!r}")

    def _validate_block_id(self, block_id: int) -> None:
        if not 0 <= block_id < self.num_blocks:
            raise ValueError(f"block_id={block_id} is outside the unified pool")
