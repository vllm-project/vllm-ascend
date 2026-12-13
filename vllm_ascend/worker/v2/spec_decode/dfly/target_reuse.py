# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Bind the draft to target KV and Top-K snapshots through the reuse interface."""

from contextlib import contextmanager

import torch

from vllm_ascend.models.hy_v4_flash.dfly import target_attention_layers

from .attention_metadata import DFlyAttentionMetadataBuilder, prepare_scratch_storage


class AscendDFlyTargetReuse:
    def __init__(self, target_model, draft, config, max_num_tokens, capacity, device):
        self.target, self.index_layers, self.kv_layers = target_attention_layers(target_model, draft.config)
        for attn in set(self.index_layers):
            attn.topk_snapshot = torch.empty(
                (max_num_tokens, draft.config.target_index_topk), dtype=torch.int64, device=device
            )
        prepare_scratch_storage(config, self.kv_layers, device)
        for layer, source in zip(draft.layers, self.kv_layers, strict=True):
            layer.self_attn.bind_target(source)
        self.builder = DFlyAttentionMetadataBuilder(
            draft, self.kv_layers, capacity, config.model_config.max_model_len, device
        )
        self.metadata = {}
        self.target_metadata = None
        self.num_reqs = 0
        self.positions = None

    @contextmanager
    def use_target_metadata(self, metadata):
        previous = self.target_metadata
        self.target_metadata = metadata
        try:
            yield
        finally:
            self.target_metadata = previous

    def prepare_query(self, num_reqs, positions):
        self.num_reqs = num_reqs
        self.positions = positions

    def validate_storage(self):
        for source in self.kv_layers:
            if source.kv_cache.numel() == 0 or source.kv_cache.ndim != 4:
                raise ValueError("DFly requires allocated paged target KV storage")
        self.builder._init_attention_buffers()

    def update_indices(self, active, source_rows, anchors, batch):
        self.metadata = self.builder.build(
            self.positions,
            tuple(layer.topk_snapshot for layer in self.index_layers),
            self.target_metadata,
            active,
            source_rows,
            anchors,
            self.num_reqs,
            batch,
        )
