# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Ascend project
"""Qwen4-specific tree verification state; PLE is not a GDN layer."""

import numpy as np
import torch

from vllm_ascend.worker.v2.spec_decode.tree_utils.commit import AscendMambaCommit
from vllm_ascend.worker.v2.spec_decode.tree_utils.tree import AscendTreeState


class Qwen4TreeState(AscendTreeState):
    def __init__(self, config, device, slots, depth):
        super().__init__(config, device, slots)
        self.parents_host = tuple([-1] + list(range(depth)) + [depth - 1] * (slots - depth - 1))
        self.depths_host = tuple(range(depth + 1)) + (depth,) * (slots - depth - 1)
        self.batch = None
        self.positions = None
        self.counts_host = ()
        self.ple_transactions = []
        self.qsa_layers = []
        self.gdn_commit = AscendMambaCommit(self)
        self.prefix_caching = config.cache_config.enable_prefix_caching
        self.gdn_layers = []
        self.gdn_metadata = {}
        self.accepted_before = None
        self.spec_accepted_before = None

    def record(self, batch, prefill, num_reqs, capture, slots):
        if capture:
            raise ValueError("Qwen4 MTP tree reference verification requires eager execution")
        counts = np.diff(batch.query_start_loc_np[: num_reqs + 1]).astype(np.int32) - 1
        counts[: batch.num_reqs][prefill] = -1
        self.batch = batch
        self.positions = batch.positions
        self.counts_host = tuple(int(x) for x in counts[: batch.num_reqs])
        self.prepare_step(batch, counts, slots if batch.num_draft_tokens else None)
        for layer in self.qsa_layers:
            layer.prepare_tree_step(batch)
        return torch.from_numpy(counts)

    def commit(self, batch, num_sampled):
        path = batch.spec_tree_path
        if path is None:
            return
        self.path = path
        for transaction in self.ple_transactions:
            transaction.commit(path, num_sampled)
        for layer in self.qsa_layers:
            layer.commit_tree_step(batch, num_sampled)
        if self.prefix_caching:
            self._linearize_gdn_state(batch, path)
        elif self.slot_mappings is None:
            self.history[batch.idx_mapping] = self.initial
        else:
            self.gdn_commit.commit(batch, num_sampled)

    def _linearize_gdn_state(self, batch, path):
        from vllm.model_executor.layers.mamba.mamba_utils import is_conv_state_dim_first

        from .tree_apc import linearize_gdn_tree_state

        for layer in self.gdn_layers:
            metadata = self.gdn_metadata.get(layer.prefix)
            if metadata is None or metadata.spec_state_indices_tensor is None:
                continue
            spec_row = 0
            for row, count in enumerate(self.counts_host):
                if count < 0:
                    continue
                current = spec_row
                spec_row += 1
                if count == 0:
                    continue
                pages = metadata.spec_state_indices_tensor[current, : count + 1]
                # The convolution is stored wholly in the request's first page.
                # index_select/index_copy avoid advanced-index views on padded NPU pages.
                conv, temporal = layer.kv_cache
                index = pages[:1].long()
                page = conv.index_select(0, index)
                canonical = page[0].transpose(0, 1) if is_conv_state_dim_first() else page[0]
                linearize_gdn_tree_state(canonical, temporal, pages, path[row, : count + 1], self.width)
                conv.index_copy_(0, index, page)
