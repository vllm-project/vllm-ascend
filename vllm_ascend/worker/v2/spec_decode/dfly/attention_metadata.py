# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Persistent gathered-attention metadata using upstream DFly indices."""

from typing import NamedTuple

import torch
from vllm.models.hy_v4.common.dfly_inputs import build_dfly_reuse_indices


class DFlyAttentionMetadata(NamedTuple):
    """Read-only target page mappings and causal draft selections."""

    block_size: int
    block_table: torch.Tensor
    indices: torch.Tensor
    query_positions: torch.Tensor
    shared_history: torch.Tensor


class DFlyAttentionMetadataBuilder:
    def __init__(self, draft, kv_layers, capacity, device):
        self.config = draft.config
        self.layer_names = tuple(layer.self_attn.layer_name for layer in draft.layers)
        self.kv_layers = kv_layers
        self.query_capacity = capacity
        self.num_query_per_req = draft.query_width
        self.device = device
        self.history_width = self.config.target_index_topk + (self.config.context_local_window or 0)
        candidates = self.history_width + draft.query_width
        self.indices = torch.full(
            (len(kv_layers), capacity * draft.query_width, candidates), -1, dtype=torch.int64, device=device
        )
        self.query_indices = tuple(self.indices.view(len(kv_layers), capacity, draft.query_width, candidates).unbind(0))
        self.query_block_tables: tuple[torch.Tensor, ...] | None = None

    def bind_target_tables(self, tables):
        # set_attn runs after auto-fit, when target table widths are final.
        self.query_block_tables = tuple(
            torch.zeros((self.query_capacity, table.shape[1]), dtype=torch.int32, device=self.device)
            for table in tables
        )

    def build(self, positions, snapshots, layer_slots, target_metadata, active, source_rows, anchors, num_reqs, batch):
        assert self.query_block_tables is not None
        build_dfly_reuse_indices(
            self.indices,
            snapshots,
            layer_slots,
            active,
            source_rows,
            anchors,
            self.config.target_index_topk,
            self.config.context_local_window or 0,
            self.num_query_per_req,
            batch,
        )
        positions = positions[: batch * self.num_query_per_req].view(batch, self.num_query_per_req)
        metadata = {}
        for layer_name, source, table, indices in zip(
            self.layer_names, self.kv_layers, self.query_block_tables, self.query_indices, strict=True
        ):
            if num_reqs:
                target = target_metadata[source.layer_name]
                current = getattr(target, "block_table_tensor", None)
                if current is None:
                    current = target.block_table
                table[:num_reqs].copy_(current[:num_reqs])
            table[num_reqs:batch].zero_()
            # The upstream builder uses one snapshot and anchor per request.
            # Only the causal tail depends on the draft query offset.
            history = indices[:batch, 0, : self.history_width]
            metadata[layer_name] = DFlyAttentionMetadata(
                source.kv_cache.shape[2], table[:batch], indices[:batch], positions, history
            )
        return metadata
