# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.
"""Pinned host storage shared by sleep-mode allocation backups."""

import torch

# Power-of-two slabs avoid rounding each device allocation independently in
# PyTorch's pinned host allocator. Backups can span slabs without padding.
HOST_BACKUP_SLAB_BYTES = 64 * 1024 * 1024


class HostBackupPool:
    """Pack backups into slabs and reuse freed ranges without moving live data.

    Owned by one CaMemAllocator and used by its serialized sleep/free paths.
    Tensor views retain their slab until the last backup using it is released.
    """

    def __init__(self, slab_bytes: int = HOST_BACKUP_SLAB_BYTES):
        if slab_bytes <= 0 or slab_bytes & (slab_bytes - 1):
            raise ValueError("Host backup slab size must be a positive power of two")
        self.slab_bytes = slab_bytes
        self._slabs: dict[int, torch.Tensor] = {}
        self._free_ranges: dict[int, list[tuple[int, int]]] = {}

    def allocate(self, size: int) -> tuple[torch.Tensor, ...]:
        if size <= 0:
            raise ValueError("Host backup size must be positive")
        chunks: list[torch.Tensor] = []
        remaining = size
        try:
            while remaining:
                if not self._free_ranges:
                    try:
                        slab = torch.empty(self.slab_bytes, dtype=torch.uint8, device="cpu", pin_memory=True)
                    except (RuntimeError, MemoryError):
                        if remaining >= self.slab_bytes:
                            raise
                        # A full slab is preferred for sharing, but must not
                        # prevent sleep when the remaining backup still fits.
                        slab = torch.empty(remaining, dtype=torch.uint8, device="cpu", pin_memory=True)
                    address = slab.data_ptr()
                    self._slabs[address] = slab
                    self._free_ranges[address] = [(0, slab.numel())]
                address = next(iter(self._free_ranges))
                ranges = self._free_ranges[address]
                offset, available = ranges[0]
                count = min(remaining, available)
                chunks.append(self._slabs[address][offset : offset + count])
                if count == available:
                    ranges.pop(0)
                    if not ranges:
                        del self._free_ranges[address]
                else:
                    ranges[0] = (offset + count, available - count)
                remaining -= count
        except Exception:
            self.release(tuple(chunks))
            raise
        return tuple(chunks)

    def release(self, chunks: tuple[torch.Tensor, ...]) -> None:
        for chunk in chunks:
            address = chunk.untyped_storage().data_ptr()
            ranges = self._free_ranges.setdefault(address, [])
            ranges.append((chunk.storage_offset(), chunk.numel()))
            ranges.sort()
            merged: list[tuple[int, int]] = []
            for offset, size in ranges:
                if merged and merged[-1][0] + merged[-1][1] == offset:
                    start, previous_size = merged[-1]
                    merged[-1] = (start, previous_size + size)
                else:
                    merged.append((offset, size))
            if merged == [(0, self._slabs[address].numel())]:
                del self._free_ranges[address]
                del self._slabs[address]
            else:
                self._free_ranges[address] = merged
