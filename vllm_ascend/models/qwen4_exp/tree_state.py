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
        if self.slot_mappings is None:
            self.history[batch.idx_mapping] = self.initial
        else:
            self.gdn_commit.commit(batch, num_sampled)
