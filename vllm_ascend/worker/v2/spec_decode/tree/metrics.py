# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Per-worker device counters, with no host reads on the decode path."""

import torch


class TreeMetrics:
    def __init__(self, device):
        self.totals = torch.zeros(3, dtype=torch.long, device=device)

    def record(self, batch, acceptance):
        tree = batch.tree_layout.num_nodes
        self.totals.add_(torch.stack(((tree > 0).sum(), tree.sum(), acceptance.num_accepted.sum())))
