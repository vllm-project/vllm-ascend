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

    def descriptor(self):
        flags = 2 * self.page_shift + self.ratio
        # Signed width selects the pointee of the untyped flat buffer address.
        return [self.coordinates.data_ptr(), self.flat.data_ptr(), -flags if self.flat.dtype == torch.int32 else flags]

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
        outputs_by_group = []
        for idx, attn in enumerate(attn_groups):
            builders_by_layout = {}
            for group in attn:
                builder = group.get_metadata_builder(0)
                if not isinstance(builder, AscendDSAV41MetadataBuilder) or not builder._uses_a5_packed_cache:
                    continue
                if builder._cache_kind not in ("swa", "long_kv", "index_k"):
                    continue
                spec = builder.kv_cache_spec
                ratio = 1 if builder._cache_kind == "swa" else get_kv_cache_compression_ratio(spec)
                builders_by_layout.setdefault((spec.num_states, ratio), []).append(builder)
            outputs = []
            for (page, ratio), builders in builders_by_layout.items():
                owner = builders[0]
                narrow = next((b for b in builders if b._flat_slot_mapping.dtype == torch.int32), None)
                if narrow is not None:
                    # Index consumers can share either width. Other writers own
                    # their slot ABI, including a non-native long writer in a mixed group.
                    if any(b._cache_kind != "index_k" and b._flat_slot_mapping.dtype != torch.int32 for b in builders):
                        continue
                    owner = narrow
                if (
                    (draft and len(builders_by_layout) != 1)
                    or page <= 0
                    or page & (page - 1)
                    or ratio not in (1, 2)
                    or owner._flat_slot_mapping.numel() < raw_slots.shape[1]
                ):
                    continue
                packed = PackedSlotGroup(
                    raw_slots[idx].data_ptr(),
                    owner._slot_mapping_2d,
                    owner._flat_slot_mapping,
                    page.bit_length() - 1,
                    ratio,
                    PackedSlotBatch() if draft else batch,
                )
                for builder in builders:
                    builder._slot_mapping_2d = packed.coordinates
                    builder._flat_slot_mapping = packed.flat
                    builder._producer_slots = packed
                outputs.append(packed)
            # The draft producer identifies its sole destination by the raw address.
            groups.append(outputs[0] if len(outputs) == 1 else None)
            outputs_by_group.append(outputs)
        width = max(map(len, outputs_by_group), default=0)
        if width == 0:
            return None
        descriptors = None
        if not draft:
            # One manager group can have C1 and C2 views of the same raw slot.
            rows = [
                [p.descriptor() for p in outputs] + [[0, 0, 0]] * (width - len(outputs)) for outputs in outputs_by_group
            ]
            descriptors = torch.tensor(rows, dtype=torch.int64, device=raw_slots.device)
        return cls(groups, descriptors, batch)

    def invalidate(self):
        self.batch.num_rows = 0
        if self.descriptors is None:
            for group in self.by_address.values():
                group.batch.num_rows = 0
