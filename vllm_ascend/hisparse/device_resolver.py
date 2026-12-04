# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project
"""Physical Host-to-Hot lookup state for the Ascend A3 decode resolver."""

from __future__ import annotations

import torch

from vllm_ascend.hisparse.cache_ops import HOST_PLAN_BITMAP_PAD_WORDS
from vllm_ascend.ops.triton.hisparse_device_resolver import TILE, build_device_resolve_packets

DEVICE_RESOLVER_TOPK = 2048
DEVICE_RESOLVER_HOT_SIZE = 10240
DEVICE_RESOLVER_MAX_HOST_ROWS = 1 << 24  # Packet compaction moves integer Host IDs through FP32.
_MAX_QUERY_ROWS = 16
_BLOCK_SIZE = 128
_GROUP_WORDS = 8
_STATUS_WORDS = 8
_MARKER_PLANES_PER_QUERY = 2
_MAX_PHYSICAL_ROW = (1 << 31) - 1


class DeviceResolverWorkspace:
    """Own the reverse index and decode scratch for the lifetime of one cache binding."""

    def __init__(self, tags: torch.Tensor, host_rows: int, max_rows: int) -> None:
        self.tags = tags
        self.host_rows = host_rows
        self.max_rows = min(max_rows, _MAX_QUERY_ROWS)
        self.owners = torch.arange(tags.size(0), dtype=torch.int32, device=tags.device)
        self.slots = torch.arange(tags.size(1), dtype=torch.int32, device=tags.device).to(torch.int16).expand_as(tags)
        # Unoccupied tags map to the sentinel column. A separate alignment
        # block keeps that column outside the logical Host address range.
        reverse_width = (host_rows // 32 + 1) * 32
        self.reverse = torch.full((tags.size(0), reverse_width), -1, dtype=torch.int16, device=tags.device)
        self.reseed(tags)

        rows = self.max_rows
        topk = DEVICE_RESOLVER_TOPK
        tiles = topk // TILE

        def tensor(*shape, dtype=torch.int32):
            return torch.empty(shape, device=tags.device, dtype=dtype)

        self.translated = tensor(rows, topk)
        self.hit_slots = tensor(rows, topk, dtype=torch.int16)
        self.miss_count = tensor(rows, tiles)
        self.bad_count = tensor(rows, tiles)
        self.miss_host = tensor(rows, tiles, TILE)
        self.miss_col = tensor(rows, tiles, TILE)
        self.groups = tensor(rows, _GROUP_WORDS)
        self.row_owners = tensor(rows)
        self.flags = tensor(tags.numel() + rows * tiles)
        self.planes = tensor(rows * _MARKER_PLANES_PER_QUERY, DEVICE_RESOLVER_HOT_SIZE, dtype=torch.int16)
        self.status = tensor(rows, _STATUS_WORDS)
        self.fallback_status = tensor(rows, _STATUS_WORDS)
        self.virtual = tensor(rows, topk)

    def reseed(self, tags: torch.Tensor) -> None:
        # Other resolver paths may publish new tags. Publish their live
        # mappings on the same stream. Lookup rejects stale hints by tag.
        if tags.data_ptr() == self.tags.data_ptr():
            live = (tags >= 0) & (tags < self.host_rows)
            self.reverse.scatter_(1, torch.where(live, tags, self.host_rows).long(), self.slots)

    def supports(self, inputs, attention, plan, geometry) -> bool:
        logical, table, requests, states, source, resident, live, tags, _ = inputs
        rows, topk = logical.shape
        host_rows, hot_block, source_block, resident_block, null, stride, max_union, capacity = geometry
        return (
            0 < rows <= self.max_rows
            and topk == DEVICE_RESOLVER_TOPK
            and tags.size(1) == DEVICE_RESOLVER_HOT_SIZE
            and tags.data_ptr() == self.tags.data_ptr()
            and self.host_rows == host_rows
            and 0 < host_rows < DEVICE_RESOLVER_MAX_HOST_ROWS
            and hot_block == source_block == resident_block == _BLOCK_SIZE
            and null == 0
            and _BLOCK_SIZE <= stride <= capacity <= _MAX_PHYSICAL_ROW
            and 0 < max_union <= tags.size(1)
            and attention is not None
            and attention.shape == logical.shape
            and attention.is_contiguous()
            and plan is not None
            and plan.shape == (rows, topk + HOST_PLAN_BITMAP_PAD_WORDS)
            and plan.is_contiguous()
            and all(x is not None and x.numel() > 0 for x in (table, requests, states, source, resident, live))
            and all(x.stride(1) == 1 and x.stride(0) >= x.size(1) for x in (logical, table, source, resident))
            and table.size(0) >= states.numel()
            and table.size(1) * _BLOCK_SIZE >= tags.size(1)
            and resident.size(0) >= tags.size(0)
        )

    def resolve(self, native, inputs, attention, plan, geometry, stats) -> None:
        """Publish a compact C8 plan and update cache state on the consumer stream."""
        logical, table, requests, states, source, resident, live, tags, lru = inputs
        rows = logical.size(0)
        hit_slots = self.hit_slots[:rows]
        miss_count = self.miss_count[:rows]
        bad_count = self.bad_count[:rows]
        miss_host = self.miss_host[:rows]
        miss_col = self.miss_col[:rows]
        groups = self.groups[:rows]
        row_owners = self.row_owners[:rows]
        flags = self.flags[: tags.numel() + miss_count.numel()]
        status = self.status[:rows]
        fallback_status = self.fallback_status[:rows]
        build_device_resolve_packets(
            inputs,
            self.reverse,
            self.owners,
            self.translated[:rows],
            (attention, hit_slots, miss_count, bad_count, miss_host, miss_col, plan, groups, row_owners),
            geometry,
        )
        native.hisparse_device_resolve_a3(
            [
                logical,
                requests,
                states,
                source,
                resident,
                table,
                live,
                groups,
                hit_slots,
                row_owners,
                miss_count,
                bad_count,
                miss_host,
                miss_col,
            ],
            [
                attention,
                plan,
                tags,
                lru,
                self.reverse,
                flags,
                self.planes[: rows * _MARKER_PLANES_PER_QUERY],
                status,
                fallback_status,
                self.virtual[:rows],
            ],
            list(geometry),
        )
        if stats is not None:
            counts = torch.where(status[:, :1] != 0, fallback_status[:, 1:3], status[:, 1:3])
            stats.add_(counts.sum(dim=0, dtype=torch.int64))
