# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Bind the draft to target KV and Top-K snapshots through the reuse interface."""

from contextlib import contextmanager

import torch

from vllm_ascend.core.kv_cache_compat import get_group_layer_layouts
from vllm_ascend.models.hy_v4_flash.dfly import target_attention_layers

from .attention_metadata import DFlyAttentionMetadataBuilder


class AscendDFlyTargetReuse:
    def __init__(self, target_model, draft, config, max_num_tokens, capacity, device):
        self.target, self.index_layers, self.kv_layers = target_attention_layers(target_model, draft.config)
        self.unique_index_layers = tuple(dict.fromkeys(self.index_layers))
        self.snapshots = torch.empty(
            (len(self.unique_index_layers), max_num_tokens, draft.config.target_index_topk),
            dtype=torch.int64,
            device=device,
        )
        slots = {source: index for index, source in enumerate(self.unique_index_layers)}
        self.layer_snapshot_slots = torch.tensor(
            [slots[source] for source in self.index_layers], dtype=torch.int32, device=device
        )
        for source, snapshot in zip(self.unique_index_layers, self.snapshots, strict=True):
            source.topk_snapshot = snapshot
        for layer, source in zip(draft.layers, self.kv_layers, strict=True):
            layer.self_attn.bind_target(source)
        self.builder = DFlyAttentionMetadataBuilder(draft, self.kv_layers, capacity, device)
        self.metadata = {}
        self.target_metadata = None
        self.num_reqs = 0
        self.positions = None

    def bind_block_tables(self, config, block_tables):
        tables = {
            name: block_tables.input_block_tables[group_id]
            for group_id, group in enumerate(config.kv_cache_groups)
            for name in get_group_layer_layouts(group)
        }
        self.builder.bind_target_tables(tables[source.layer_name] for source in self.kv_layers)

    @contextmanager
    def use_target_metadata(self, metadata):
        previous = self.target_metadata
        self.target_metadata = metadata
        try:
            yield
        finally:
            self.target_metadata = previous

    @contextmanager
    def use_draft_metadata(self, layers, metadata):
        contexts = [(layer.self_attn, layer.self_attn.context) for layer in layers]
        try:
            for attention, _ in contexts:
                attention.context = metadata[attention.layer_name]
            yield
        finally:
            for attention, previous in contexts:
                attention.context = previous

    def prepare_query(self, num_reqs, positions):
        self.num_reqs = num_reqs
        self.positions = positions

    def validate_storage(self):
        for source in self.kv_layers:
            if source.kv_cache.numel() == 0 or source.kv_cache.ndim != 4:
                raise ValueError("DFly requires allocated paged target KV storage")

    def update_indices(self, active, source_rows, anchors, batch):
        # Target normally writes directly into the slab views. Preserve rebinding
        # at a target reload without stacking/copying snapshots on the hot path.
        for source, snapshot in zip(self.unique_index_layers, self.snapshots, strict=True):
            if source.topk_snapshot.data_ptr() != snapshot.data_ptr():
                snapshot.copy_(source.topk_snapshot)
                source.topk_snapshot = snapshot
        self.metadata = self.builder.build(
            self.positions,
            self.snapshots,
            self.layer_snapshot_slots,
            self.target_metadata,
            active,
            source_rows,
            anchors,
            self.num_reqs,
            batch,
        )
