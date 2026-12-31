# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""Describe real cache planes, scratch lane geometry, and per-step tree binding."""

from __future__ import annotations

from dataclasses import dataclass

import torch


@dataclass(frozen=True)
class LaneLayout:
    """Physical scratch geometry. No request or scheduler owns a tail page."""

    rows: int
    width: int

    def __post_init__(self):
        if not 1 <= self.width <= 64 or self.rows % self.stride:
            raise ValueError("Tree lanes must fit within one storage page")

    @property
    def stride(self):
        return max(16, 1 << (self.width - 1).bit_length())

    def pages(self, requests):
        return (requests * self.stride + self.rows - 1) // self.rows

    def address(self, request):
        return divmod(request * self.stride, self.rows)


@dataclass(frozen=True)
class A5PlaneScratch:
    req_pages: torch.Tensor
    req_lane_offsets: torch.Tensor
    req_pages_cpu: tuple[int, ...]
    req_lane_offsets_cpu: tuple[int, ...]
    lane_stride: int
    storage_block_size: int
    pages_used: int


def allocate_a5_scratch_plane(plan, cache, storage_block_size, scratch_base):
    layout = LaneLayout(storage_block_size, plan["width"])
    count = plan["n_req"]
    key = (storage_block_size, scratch_base)
    allocs = plan.setdefault("allocations", {})
    if scratch_base + layout.pages(count) > cache.shape[0]:
        raise ValueError("Tree scratch would exceed the physical cache")
    if key not in allocs:
        offsets = tuple(layout.address(i) for i in range(count))
        pages = tuple(scratch_base + p for p, _ in offsets)
        lanes = tuple(lane for _, lane in offsets)
        rows = torch.arange(count, dtype=torch.int32, device=cache.device) * layout.stride
        allocs[key] = A5PlaneScratch(
            rows // layout.rows + scratch_base,
            rows % layout.rows,
            pages,
            lanes,
            layout.stride,
            storage_block_size,
            layout.pages(count),
        )
    return allocs[key]


def build_a5_verify_block_table(block_table, alloc, n_req):
    """The final logical column names the request's private scratch page."""
    return torch.cat((block_table[:n_req], alloc.req_pages[:, None]), dim=1)


def scratch_write_slots(plan, alloc, ratio):
    """Keep sibling rows distinct, including siblings with the same RoPE position."""
    owners = plan["req_ids"]
    pages = alloc.req_pages[owners].long()
    rows = alloc.req_lane_offsets[owners] + plan["local"]
    valid = plan["req_valid"]
    if ratio != 1:
        valid = valid & ((plan["positions"] + 1) % ratio == 0)
    slots = (pages * alloc.storage_block_size + rows).masked_fill(~valid, -1)
    coords = torch.stack((pages, rows), dim=1).int().masked_fill(~valid[:, None], -1)
    return slots, coords


def window_indices(plan, table_width, alloc, window_size):
    """Read the committed prefix and only this node's ancestors in the tail column."""
    prefix, depth = plan["start"], plan["depths"]
    end = prefix + depth + 1
    columns = torch.arange(window_size, device=end.device)
    pos = (end - window_size).clamp_min(0)[:, None] + columns
    distance = pos - prefix[:, None]
    ancestors = plan["ancestors"].gather(1, distance.clamp(0, plan["max_q"] - 1).long())
    owners = plan["req_ids"]
    base = table_width * alloc.storage_block_size + alloc.req_lane_offsets[owners].long()
    local = ancestors - plan["query_start_loc"][owners, None]
    slots = torch.where(distance >= 0, base[:, None] + local, pos)
    lengths = end.clamp_max(window_size).masked_fill(~plan["req_valid"], 0)
    return slots.masked_fill(columns >= lengths[:, None], -1).int().unsqueeze(1), lengths.int()[:, None]


def attach_tree_plan(plan, metadata):
    """Share one per-step tree plan across the target's metadata groups."""
    from vllm_ascend.attention.dsa_v41 import AscendDSAV41Metadata

    for value in metadata.values():
        if isinstance(value, AscendDSAV41Metadata):
            value.tree_plan = plan


@dataclass(frozen=True)
class CachePlane:
    tensor: object
    table: object
    ratio: int
    rows: int
    scratch_base: int
    folded: bool = False

    def descriptor(self, req, page, lane):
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
        )
