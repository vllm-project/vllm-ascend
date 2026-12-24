# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Bind the draft to target KV and Top-K snapshots through the reuse interface."""

from typing import Protocol

import torch
from torch import nn
from vllm.transformers_utils.configs.hy_v4 import HYV4Config

from vllm_ascend.attention.kv_cache_compat import get_group_layer_layouts

from .attention_metadata import DFlyAttentionMetadataBuilder


class DFlyTargetAttention(Protocol):
    """Target KV storage and index snapshots shared with the draft."""

    layer_name: str
    kv_cache: torch.Tensor
    cache_width: int
    kv_storage_width: int
    indexer: object | None
    topk_snapshot: torch.Tensor | None


def target_attention_layers(
    target_model: nn.Module, config: HYV4Config
) -> tuple[nn.Module, tuple[DFlyTargetAttention, ...], tuple[DFlyTargetAttention, ...]]:
    """Validate the narrow target contract without importing its implementation."""
    target = getattr(target_model, "language_model", target_model)
    if not hasattr(getattr(target, "model", None), "layers"):
        raise ValueError("HY4 DFly requires an Ascend HY4 target with paged KV and Top-K reuse")
    layers = target.model.layers
    indices = tuple(layers[i].self_attn for i in config.target_index_layer)
    caches = tuple(layers[i].self_attn for i in config.target_kv_layers)
    if any(getattr(layer, "indexer", None) is None for layer in indices):
        raise ValueError("HY4 DFly target index layers must produce sparse Top-K selections")
    for layer in caches:
        if not all(hasattr(layer, field) for field in ("layer_name", "kv_cache", "cache_width", "kv_storage_width")):
            raise ValueError("HY4 DFly requires the Ascend target's paged KV reuse interface")
    return target, indices, caches


class AscendDFlyTargetReuse:
    def __init__(self, target_model, draft, max_num_tokens, capacity, device):
        self.target, self.index_layers, self.kv_layers = target_attention_layers(target_model, draft.config)
        self.unique_index_layers = tuple(dict.fromkeys(self.index_layers))
        self.snapshots = torch.empty(
            (len(self.unique_index_layers), max_num_tokens, draft.config.target_index_topk),
            dtype=torch.int32,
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

    def bind_block_tables(self, config, block_tables):
        tables = {
            name: block_tables.input_block_tables[group_id]
            for group_id, group in enumerate(config.kv_cache_groups)
            for name in get_group_layer_layouts(group)
        }
        self.builder.bind_target_tables(tables[source.layer_name] for source in self.kv_layers)

    def validate_storage(self):
        for source in self.kv_layers:
            if (
                source.kv_cache.numel() == 0
                or source.kv_cache.ndim != 4
                or not source.kv_cache.is_contiguous()
                or source.kv_cache.shape[-1] != source.cache_width
            ):
                raise ValueError("DFly requires allocated contiguous paged target KV storage matching cache_width")

    def update_indices(self, active, source_rows, anchors, batch):
        # Upstream _prepare_query calls this hook with 4 args; Ascend builds
        # full metadata explicitly via build_metadata() right after it.
        return

    def build_metadata(self, positions, target_metadata, active, source_rows, anchors, num_reqs, batch):
        # Target normally writes directly into the slab views. Preserve rebinding
        # at a target reload without stacking/copying snapshots on the hot path.
        for source, snapshot in zip(self.unique_index_layers, self.snapshots, strict=True):
            current = source.topk_snapshot
            if current is None:
                raise RuntimeError("HY4 DFly target index layer has no topk_snapshot bound")
            if current.data_ptr() != snapshot.data_ptr():
                snapshot.copy_(current)
                source.topk_snapshot = snapshot
        self.metadata = self.builder.build(
            positions,
            self.snapshots,
            self.layer_snapshot_slots,
            target_metadata,
            active,
            source_rows,
            anchors,
            num_reqs,
            batch,
        )
        return self.metadata
