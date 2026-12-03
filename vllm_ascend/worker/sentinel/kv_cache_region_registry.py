#
# Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.
# This file is a part of the vllm-ascend project.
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
#
"""Consume allocator-owned KV byte maps for UCE recovery."""

from collections.abc import Iterable
from dataclasses import dataclass, field
from heapq import merge
from typing import Any

import torch
from vllm.logger import logger


@dataclass(frozen=True)
class BlockBytes:
    offset: int
    stride: int
    length: int
    count: int

    def interval(self, block: int) -> tuple[int, int]:
        """Return this block span as a half-open byte interval relative to the allocation."""
        start = self.offset + block * self.stride
        return start, start + self.length

    def intersect(self, start: int, end: int) -> range:
        """Return block IDs whose spans overlap the given allocation-relative byte interval."""
        if self.stride == 0:
            return range(self.count) if self.offset < end and start < self.offset + self.length else range(0)
        first = max(0, (start - self.offset - self.length) // self.stride + 1)
        last = min(self.count - 1, (end - 1 - self.offset) // self.stride)
        return range(first, last + 1)


@dataclass
class CacheAllocation:
    storage: torch.UntypedStorage
    spans: list[BlockBytes] = field(default_factory=list)
    padding: list[tuple[int, int, int]] = field(default_factory=list)
    views: list[torch.Tensor] = field(default_factory=list)

    def owners(self, start: int, end: int) -> set[int]:
        """Return all block IDs owning bytes in the allocation-relative interval, including padding."""
        result = {block for span in self.spans for block in span.intersect(start, end)}
        result.update(block for lo, hi, block in self.padding if lo < end and start < hi)
        return result

    def seal(self) -> None:
        """Assign holes/alignment slack to a neighboring block, never omit bytes.

        Padding has no tensor consumer. Its owner is deliberately conservative;
        alias consumers of data bytes are represented by every span, not deduped.
        """
        if not self.spans:
            raise ValueError("KV allocation has no registered block storage")
        cursor = 0
        previous = 0

        def intervals_for(span):
            return ((*span.interval(block), block) for block in range(span.count))

        # Stream the sorted ownership intervals instead of materializing one
        # Python tuple for every block of every cache plane at startup.
        intervals = merge(*(intervals_for(span) for span in self.spans))
        self.padding.clear()
        for start, end, block in intervals:
            if start > cursor:
                self.padding.append((cursor, start, block))
            if end > cursor:
                cursor, previous = end, block
        if cursor < self.storage.nbytes():
            self.padding.append((cursor, self.storage.nbytes(), previous))


def merge_ranges(ranges: list[tuple[int, int]]) -> list[tuple[int, int]]:
    """Merge overlapping or adjacent half-open byte intervals."""
    merged: list[tuple[int, int]] = []
    for start, end in sorted(ranges):
        if not merged or start > merged[-1][1]:
            merged.append((start, end))
        else:
            merged[-1] = (merged[-1][0], max(end, merged[-1][1]))
    return merged


class CacheAllocationMap:
    """Explicit storage contract built by the KV allocator, before serving."""

    def __init__(self, num_blocks: int):
        if num_blocks <= 0:
            raise ValueError("KV allocation requires a positive scheduler block count")
        self.num_blocks = num_blocks
        self.allocations: dict[tuple[str, int], CacheAllocation] = {}

    def own(self, raw: torch.Tensor) -> None:
        """Declare exclusive KV ownership of an allocator-created backing storage.

        Only dedicated cache buffers may be passed, never arbitrary tensor views
        into weights/metadata. All aliases of the same backing share one record.
        """
        storage = raw.untyped_storage()
        key = (str(raw.device), storage.data_ptr())
        if key not in self.allocations:
            self.allocations[key] = CacheAllocation(storage)
        self.allocations[key].views.append(raw)

    def block_bytes(
        self, raw: torch.Tensor, *, offset_bytes: int, block_stride_bytes: int, block_size_bytes: int
    ) -> None:
        """Register allocator-provided physical geometry, relative to storage.

        This is the layout-independent entry point. An allocator using an opaque
        device format must supply its byte geometry here instead of tensor strides.
        Multiple calls describe K/V/state/scale planes and overlapping views.
        """
        key = (str(raw.device), raw.untyped_storage().data_ptr())
        allocation = self.allocations.get(key)
        if allocation is None:
            raise ValueError("KV block bytes do not belong to an owned allocation")
        span = BlockBytes(offset_bytes, block_stride_bytes, block_size_bytes, self.num_blocks)
        if (
            offset_bytes < 0
            or block_stride_bytes < 0
            or block_size_bytes <= 0
            or span.interval(self.num_blocks - 1)[1] > allocation.storage.nbytes()
        ):
            raise ValueError("Invalid KV block byte geometry")
        if span not in allocation.spans:
            allocation.spans.append(span)
        if not allocation.views or allocation.views[-1] is not raw:
            allocation.views.append(raw)
        raw._hbm_allocation_map = self

    def block_view(self, view: torch.Tensor, *, rows_per_block: int, block_axis: int = 0) -> None:
        """Declare an allocator's block-indexed view; record byte geometry once.

        The caller supplies the block axis and row grouping used by its kernel.
        Inner-axis order and element dtype have no recovery-time significance.
        Record disjoint byte runs separately so gaps occupied by another
        block do not acquire a false owner.
        """
        if view.ndim < 1:
            raise ValueError("KV block view requires a block dimension")
        block_axis %= view.ndim
        storage = view.untyped_storage()
        key = (str(view.device), storage.data_ptr())
        allocation = self.allocations.get(key)
        if allocation is None:
            raise ValueError("KV view does not alias an allocator-owned storage")
        if view.device.type == "npu":
            import torch_npu

            if torch_npu.get_npu_format(view) != 2:
                raise ValueError("Opaque KV format requires allocator-provided block_bytes geometry")
        if rows_per_block <= 0 or view.shape[block_axis] != self.num_blocks * rows_per_block:
            raise ValueError("KV view does not cover the declared scheduler block space")
        if any(step < 0 for step in view.stride()):
            raise ValueError("KV allocation requires nonnegative byte strides")
        elem = view.element_size()
        stride = view.stride(block_axis) * rows_per_block * elem
        # Build the exact byte runs for one logical block. Traverse dimensions
        # in physical stride order so dense inner dimensions stay a single run.
        shape = list(view.shape)
        shape[block_axis] = rows_per_block
        runs = [(0, elem)]
        for step, size in sorted(zip(view.stride(), shape)):
            if size <= 1 or step == 0:
                continue
            step *= elem
            if len(runs) == 1 and step <= runs[0][1]:
                runs = [(0, runs[0][1] + (size - 1) * step)]
            else:
                runs = merge_ranges([(lo + i * step, hi + i * step) for i in range(size) for lo, hi in runs])

        offset = view.data_ptr() - allocation.storage.data_ptr()
        for lo, hi in runs:
            self.block_bytes(view, offset_bytes=offset + lo, block_stride_bytes=stride, block_size_bytes=hi - lo)

    def seal(self) -> None:
        for allocation in self.allocations.values():
            allocation.seal()


def _kv_tensors(value: Any) -> Iterable[torch.Tensor]:
    if isinstance(value, torch.Tensor):
        if value.numel():
            yield value
    elif isinstance(value, dict):
        for part in value.values():
            yield from _kv_tensors(part)
    elif isinstance(value, (tuple, list)):
        for part in value:
            yield from _kv_tensors(part)
    elif value is not None:
        raise ValueError("Allocator returned unregistered KV storage container")


def register_kv_allocations(raw_tensors, kv_caches, num_blocks: int) -> None:
    """Adapter for V1/V2's block-major reshape output contract.

    These allocators materialize exactly num_blocks logical pages per layer;
    splitting/replication produces consecutive rows within each logical page.
    They supply the views while they still own all raw buffers, including scale
    planes and shared slots. No KVCacheSpec/token-compression/model whitelist.
    Other allocators can call own()/block_view() with an explicit different axis.
    """

    mapping = CacheAllocationMap(num_blocks)
    for raw in _kv_tensors(raw_tensors):
        mapping.own(raw)
    for view in _kv_tensors(kv_caches):
        if view.ndim < 1 or view.shape[0] % num_blocks:
            raise ValueError("Block-major allocator returned a non-integral page grouping")
        mapping.block_view(view, rows_per_block=view.shape[0] // num_blocks)
    mapping.seal()


@dataclass(frozen=True)
class KvCacheRegion:
    """One contiguous KV-cache allocation (layer tensor or K/V split)."""

    device_id: int
    rank: int
    layer_name: str
    kind: str
    data_ptr: int
    nbytes: int


class KvCacheRegionRegistry:
    """Bind allocation-time ownership records; never infer layout during retry."""

    def __init__(self) -> None:
        self.regions: list[KvCacheRegion] = []
        self._allocations: list[CacheAllocation] = []
        self.hit_blocks: set[int] = set()
        self.num_blocks: int | None = None

    def register(self, kv_caches: Any, rank: int = 0, device_id: int | None = None) -> None:
        """Bind allocator-owned storage maps and reject incomplete or conflicting ownership."""
        self.regions.clear()
        self._allocations.clear()
        self.hit_blocks.clear()
        self.num_blocks = None
        mappings = set()
        for tensor in _kv_tensors(kv_caches):
            mapping = getattr(tensor, "_hbm_allocation_map", None)
            if mapping is None:
                raise ValueError("KV allocator did not register a cache tensor")
            mappings.add(mapping)
        seen = set()
        for mapping in mappings:
            if self.num_blocks is not None and self.num_blocks != mapping.num_blocks:
                raise ValueError("KV allocations disagree on scheduler block count")
            self.num_blocks = mapping.num_blocks
            for key, allocation in mapping.allocations.items():
                storage = allocation.storage
                if key in seen:
                    raise ValueError("Shared KV storage must have a single complete ownership map")
                seen.add(key)
                dev = device_id if device_id is not None else storage.device.index
                self.regions.append(
                    KvCacheRegion(
                        device_id=dev if dev is not None else -1,
                        rank=rank,
                        layer_name=f"allocation_{len(self.regions)}",
                        kind="backing",
                        data_ptr=storage.data_ptr(),
                        nbytes=storage.nbytes(),
                    )
                )
                self._allocations.append(allocation)
        logger.info("Registered %d KV backing allocations for UCE recovery (rank=%s)", len(self.regions), rank)

    def _covered_allocations(self, start: int, size: int) -> list[int]:
        """Return region indices fully covering the UCE address range, rejecting any gap outside KV memory."""
        if size <= 0:
            raise ValueError("UCE range must have positive size")
        cursor = start
        matches = []
        for index in sorted(range(len(self.regions)), key=lambda i: self.regions[i].data_ptr):
            region = self.regions[index]
            lo, hi = region.data_ptr, region.data_ptr + region.nbytes
            if hi <= cursor or lo >= start + size:
                continue
            if lo > cursor:
                break
            matches.append(index)
            cursor = min(start + size, hi)
            if cursor == start + size:
                return matches
        raise ValueError("UCE range includes memory outside owned KV allocations")

    def recover_uce_addresses(self, addr_entries: list[dict]) -> KvCacheRegion | None:
        """Resolve direct block owners and mark aliases safe only after every range matches."""
        matches = set()
        blocks = set()
        for entry in addr_entries:
            start, size = int(entry["ptr"]), int(entry["size"])
            try:
                indices = self._covered_allocations(start, size)
            except ValueError:
                return None
            for index in indices:
                matches.add(index)
                region = self.regions[index]
                offset = start - region.data_ptr
                blocks.update(self._allocations[index].owners(max(0, offset), min(region.nbytes, offset + size)))
        if not matches:
            return None
        self.hit_blocks = blocks
        for index in sorted(matches):
            allocation = self._allocations[index]
            for tensor in allocation.views:
                self._update_tensor_to_safe(tensor, self.regions[index])
        return self.regions[min(matches)]

    @staticmethod
    def _update_tensor_to_safe(tensor: torch.Tensor, region: KvCacheRegion) -> None:
        """Mark a KV tensor safe through torch_npu recovery without clearing its contents."""
        import torch_npu

        torch_npu.npu._recovery.update_npu_tensor_to_safe(tensor)
        logger.debug("Marked KV storage alias safe: allocation=%s rank=%s", region.layer_name, region.rank)

    def refresh_pointers(self) -> None:
        """Reject allocations whose address or size changed since KV region registration."""
        # A reset must preserve storage identity for retained prefixes. Moving
        # allocations without rebuilding the ownership map cannot be accepted.
        for region, allocation in zip(self.regions, self._allocations):
            storage = allocation.storage
            if storage.data_ptr() != region.data_ptr or storage.nbytes() != region.nbytes:
                raise RuntimeError("KV allocation changed during device recovery")
