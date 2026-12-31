# SPDX-License-Identifier: Apache-2.0
"""Map logical token prefixes onto physical pages of two different caches."""

from __future__ import annotations

from collections.abc import Iterator, Sequence
from dataclasses import dataclass

import torch


@dataclass(frozen=True)
class PageGeometry:
    """One cache component addressed as pages of contiguous rows."""

    base_addr: int
    page_stride: int
    rows: int
    row_bytes: int
    num_pages: int

    def validate(self, name: str) -> None:
        if (
            self.num_pages <= 0
            or self.rows <= 0
            or self.row_bytes <= 0
            or self.page_stride < self.rows * self.row_bytes
        ):
            raise RuntimeError(f"Invalid page geometry for {name}: {self}")

    def row_addr(self, page: int, row: int) -> int:
        return self.base_addr + page * self.page_stride + row * self.row_bytes


def iter_block_token_spans(
    remote_block_ids: list[int],
    local_block_ids: list[int],
    remote_block_size: int,
    local_block_size: int,
) -> Iterator[tuple[int, int, int, int, int]]:
    """Map ordered physical block lists through their logical token spans."""
    if remote_block_size <= 0 or local_block_size <= 0:
        raise ValueError("KV block sizes must be positive")
    transfer_tokens = min(
        len(remote_block_ids) * remote_block_size,
        len(local_block_ids) * local_block_size,
    )
    # FIX 20260929: head-alignment (was tail-alignment). When P/D block sizes differ
    # (group 5: A2=32 vs A5=16), tail-alignment skipped the first valid tokens and
    # shifted every KV slot, corrupting accuracy. local slot i must hold prompt
    # token i, so both positions must start at 0.
    remote_pos = 0
    local_pos = 0
    remaining = transfer_tokens
    while remaining:
        remote_index, remote_offset = divmod(remote_pos, remote_block_size)
        local_index, local_offset = divmod(local_pos, local_block_size)
        token_count = min(
            remaining,
            remote_block_size - remote_offset,
            local_block_size - local_offset,
        )
        yield (
            remote_block_ids[remote_index],
            remote_offset,
            local_block_ids[local_index],
            local_offset,
            token_count,
        )
        remote_pos += token_count
        local_pos += token_count
        remaining -= token_count


def span_batches(
    spans: list[tuple[int, int, int, int, int]],
    max_rows: int,
) -> Iterator[list[tuple[int, int, int, int, int]]]:
    """Group spans so that one batch never exceeds the staging row capacity."""
    if max_rows < 1:
        raise ValueError("max_rows must be positive")
    batch: list[tuple[int, int, int, int, int]] = []
    rows = 0
    for span in spans:
        if span[4] > max_rows:
            raise ValueError(f"Span of {span[4]} rows exceeds the staging capacity of {max_rows} rows")
        if rows + span[4] > max_rows:
            yield batch
            batch = []
            rows = 0
        batch.append(span)
        rows += span[4]
    if batch:
        yield batch


def align_page_ids(
    local_block_ids: list[int],
    remote_block_ids: list[int],
    local_full_block_ids: Sequence[int],
    local_page_tokens: int,
    remote_page_tokens: int,
    remote_num_prompt_tokens: int,
    local_num_pages: int,
    remote_num_pages: int,
) -> tuple[list[int], list[int]]:
    """Trim both page lists to the logical prefix both sides still need."""
    if local_page_tokens <= 0 or remote_page_tokens <= 0:
        raise ValueError("Page token counts must be positive")
    if not remote_block_ids:
        raise ValueError("Missing source pages for the heterogeneous layer")
    local_start = len(local_full_block_ids) - len(local_block_ids)
    remote_start = max(0, -(-remote_num_prompt_tokens // remote_page_tokens) - len(remote_block_ids))
    if len(local_block_ids) == len(remote_block_ids) == 1 and not local_start:
        remote_start = 0
    start = max(local_start * local_page_tokens, remote_start * remote_page_tokens)
    if local_start < 0 or start % local_page_tokens or start % remote_page_tokens:
        raise ValueError("Unaligned DSA prefix or sliding-window boundary")
    local_ids = local_block_ids[start // local_page_tokens - local_start :]
    remote_ids = remote_block_ids[start // remote_page_tokens - remote_start :]
    if not local_ids or not remote_ids:
        raise ValueError("No overlapping physical DSA pages")
    if (
        min(local_ids) < 0
        or max(local_ids) >= local_num_pages
        or min(remote_ids) < 0
        or max(remote_ids) >= remote_num_pages
    ):
        raise ValueError("DSA physical page ID is out of bounds")
    return local_ids, remote_ids


def span_addrs(
    local: PageGeometry,
    remote: PageGeometry,
    span: tuple[int, int, int, int, int],
) -> tuple[int, int, int]:
    """Return ``(local addr, remote addr, bytes)`` for one row span."""
    remote_page, remote_row, local_page, local_row, rows = span
    if not (
        0 <= remote_page < remote.num_pages
        and 0 <= local_page < local.num_pages
        and 0 <= remote_row < remote.rows
        and 0 <= local_row < local.rows
        and 0 < rows <= min(remote.rows - remote_row, local.rows - local_row)
    ):
        raise RuntimeError("Row span is out of bounds")
    if local.row_bytes != remote.row_bytes:
        raise RuntimeError(f"Row width mismatch: local={local.row_bytes}, remote={remote.row_bytes}")
    return (
        local.row_addr(local_page, local_row),
        remote.row_addr(remote_page, remote_row),
        rows * local.row_bytes,
    )


def state_transfer_span(
    local_cache: torch.Tensor,
    local: PageGeometry,
    remote: PageGeometry,
    span: tuple[int, int, int, int, int],
) -> tuple[int, int, int]:
    """Copy FP32 compressor state rows, preserving padded physical page strides."""
    if local_cache.dtype != torch.float32:
        raise RuntimeError(f"Incompatible compressor state dtype: {local_cache.dtype}")
    if local_cache.stride(1) * local_cache.element_size() != local.row_bytes:
        raise RuntimeError("Non-contiguous compressor state rows")
    return span_addrs(local, remote, span)
