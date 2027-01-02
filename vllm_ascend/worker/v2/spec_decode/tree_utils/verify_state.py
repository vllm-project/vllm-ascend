# SPDX-License-Identifier: Apache-2.0
"""Bind recurrent verification and both cache commits to one target tree."""

from typing import TYPE_CHECKING

import numpy as np
import torch
from vllm.model_executor.layers.attention import Attention
from vllm.model_executor.layers.mamba.abstract import MambaBase

from vllm_ascend.ops.triton.spec_decode.tree import GROUPED_VALUE_HEADS_PER_KEY

from .commit import AscendKeyValueCommit, AscendMambaCommit
from .tree import AscendTreeState

if TYPE_CHECKING:
    from vllm_ascend.worker.v2.model_states.mamba_hybrid import AscendMambaHybridModelState

    _TreeVerifyBase = AscendMambaHybridModelState
else:
    _TreeVerifyBase = object


# TODO(vllm-project/vllm#71962): [PATCH] Reuse TreeVerifyMixin layer grouping once it supports early GDN binding.
class AscendTreeVerifyMixin(_TreeVerifyBase):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.tree = AscendTreeState(
            self.vllm_config, self.num_accepted_tokens_gpu.device, self.vllm_config.num_speculative_tokens + 1
        )
        # The static context also contains the drafter. Only visit target modules.
        layers = self.vllm_config.compilation_config.static_forward_context
        names = {id(layer): name for name, layer in layers.items()}
        kv_layers = []
        mamba_layers = []
        for layer in self.model.modules():
            if id(layer) not in names:
                continue
            if isinstance(layer, MambaBase):
                # GDN selects its backend before KV cache initialization.
                layer.tree_state = self.tree
                mamba_layers.append(names[id(layer)])
            elif isinstance(layer, Attention):
                kv_layers.append(names[id(layer)])
        commits = (
            (AscendKeyValueCommit(self.tree), kv_layers),
            (AscendMambaCommit(self.tree), mamba_layers),
        )
        self._tree_commits = [(commit, names) for commit, names in commits if names]

    # TODO(vllm-project/vllm#71962): [PATCH] Share cache binding once GDN can omit per-layer cache views.
    def initialize_kv_cache(self, kv_cache_config, block_tables):
        super().initialize_kv_cache(kv_cache_config, block_tables)
        layers = self.vllm_config.compilation_config.static_forward_context
        for commit, names in self._tree_commits:
            if isinstance(commit, AscendMambaCommit) and self.tree.recover is not None:
                # Only share a key when every participating layer has the same 3:1 grouping.
                grouped = all(
                    getattr(layers[name], "num_v_heads", -1)
                    == GROUPED_VALUE_HEADS_PER_KEY * getattr(layers[name], "num_k_heads", 0)
                    for name in names
                )
                self.tree.recover.bind([layers[name].kv_cache[1] for name in names], grouped=grouped)
                for index, name in enumerate(names):
                    layers[name].tree_recover_index = index
            if isinstance(commit, AscendKeyValueCommit):
                commit.bind_kv_caches(kv_cache_config, {name: layers[name].kv_cache for name in names})

    # TODO(vllm-project/vllm#71962): [PATCH] Delegate request reset once upstream restores GDN history on slot reuse.
    def add_request(self, req_index, new_req_data):
        super().add_request(req_index, new_req_data)
        self.tree.history[req_index].copy_(self.tree.initial)

    # TODO(vllm-project/vllm#71962): [PATCH] Reuse record_tree_step once it handles mixed prefill and batched GDN.
    def record_tree_step(self, batch, prefill, num_reqs, capture, slots):
        counts = np.diff(batch.query_start_loc_np[: num_reqs + 1]).astype(np.int32) - 1
        slot_mappings = None
        if capture or batch.is_dummy:
            counts[counts != self.tree.slots - 1] = -1
        else:
            counts[: batch.num_reqs][prefill] = -1
            # Root-only batches bypass rejection sampling and have no KV rows to move.
            slot_mappings = slots if batch.num_draft_tokens else None
        self.tree.prepare_step(batch, counts, slot_mappings)
        return torch.from_numpy(counts)

    # TODO(vllm-project/vllm#71962): [PATCH] Share commit dispatch once it accepts the live batch and sampled counts.
    def commit_tree_step(self, input_batch, num_sampled):
        idx_mapping = input_batch.idx_mapping
        path = input_batch.spec_tree_path
        if self.tree.recover is not None and not input_batch.num_draft_tokens:
            # No rejection sampler and no draft compaction. Only decode roots
            # have records. Keep the public path unset on this branch.
            for commit, _ in self._tree_commits:
                if isinstance(commit, AscendMambaCommit):
                    commit.commit_roots()
            self.tree.history[idx_mapping] = self.tree.initial
            return
        if path is None:
            return
        if self.tree.slot_mappings is None:
            # Root-only convolution has already shifted history in place.
            self.tree.history[idx_mapping] = self.tree.initial
            return
        self.tree.path = path
        for commit, _ in self._tree_commits:
            commit.commit(input_batch, num_sampled)
