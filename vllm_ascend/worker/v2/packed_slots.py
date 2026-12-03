# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Persistent V4.1 packed slot destinations shared by a producer and its builders."""

from __future__ import annotations

from dataclasses import dataclass

import torch

from vllm_ascend.attention.dsa_v41 import AscendDSAV41MetadataBuilder
from vllm_ascend.core.kv_cache_interface import get_kv_cache_compression_ratio


@dataclass
class PackedSlotBatch:
    query_start_address: int = 0
    positions_address: int = 0
    num_reqs: int = 0
    num_rows: int = 0

    def publish(self, query_start, positions, num_reqs, num_rows):
        self.query_start_address = query_start.data_ptr()
        self.positions_address = positions.data_ptr()
        self.num_reqs = num_reqs
        self.num_rows = num_rows


@dataclass
class PackedSlotGroup:
    raw_address: int
    coordinates: torch.Tensor
    flat: torch.Tensor
    page_shift: int
    ratio: int
    batch: PackedSlotBatch

    def matches(self, common, req, skip_update):
        # Other runners may provide an alternate carrier or repack a subset of
        # queries. The CPU upper bound is already available, including for
        # adaptive verification; do not synchronize a device request length.
        batch = self.batch
        return (
            batch.num_rows >= req.num_input_tokens
            and common.slot_mapping.data_ptr() == self.raw_address
            and common.query_start_loc.data_ptr() == batch.query_start_address
            and req.num_actual_reqs >= batch.num_reqs
            and (
                self.ratio == 1
                or (
                    not skip_update
                    and req.positions is not None
                    and req.positions.data_ptr() == batch.positions_address
                )
            )
            and common.query_start_loc_cpu is not None
            and int(common.query_start_loc_cpu[batch.num_reqs]) <= req.num_actual_tokens
        )


class PackedSlotPlan:
    def __init__(self, groups, descriptors, batch):
        self.batch = batch
        self.groups = groups
        self.descriptors = descriptors
        self.by_address = {g.raw_address: g for g in groups if g is not None}

    @classmethod
    def bind(cls, attn_groups, raw_slots, *, draft=False):
        batch = PackedSlotBatch()
        groups = []
        rows = []
        for idx, attn in enumerate(attn_groups):
            builders = [
                b
                for group in attn
                if isinstance(b := group.get_metadata_builder(0), AscendDSAV41MetadataBuilder)
                and b._uses_a5_packed_cache
                and b._cache_kind in ("swa", "long_kv", "index_k")
            ]
            layouts = {
                (
                    b.kv_cache_spec.num_states,
                    get_kv_cache_compression_ratio(b.kv_cache_spec) if b._cache_kind != "swa" else 1,
                )
                for b in builders
            }
            packed = None
            if len(layouts) == 1:
                page, ratio = layouts.pop()
                owner = builders[0]
                if (
                    page > 0
                    and page & (page - 1) == 0
                    and ratio in (1, 2)
                    and owner._flat_slot_mapping.numel() >= raw_slots.shape[1]
                ):
                    packed = PackedSlotGroup(
                        raw_slots[idx].data_ptr(),
                        owner._slot_mapping_2d,
                        owner._flat_slot_mapping,
                        page.bit_length() - 1,
                        ratio,
                        PackedSlotBatch() if draft else batch,
                    )
                    for b in builders:
                        # Capture and fallback must use these same addresses.
                        b._slot_mapping_2d = packed.coordinates
                        b._flat_slot_mapping = packed.flat
                        b._producer_slots = packed
            groups.append(packed)
            if not draft:
                rows.append(
                    [packed.coordinates.data_ptr(), packed.flat.data_ptr(), 2 * packed.page_shift + packed.ratio]
                    if packed
                    else [0, 0, 0]
                )
        if not any(groups):
            return None
        descriptors = None if draft else torch.tensor(rows, dtype=torch.int64, device=raw_slots.device)
        return cls(groups, descriptors, batch)

    def invalidate(self):
        self.batch.num_rows = 0
        if self.descriptors is None:
            for group in self.by_address.values():
                group.batch.num_rows = 0
