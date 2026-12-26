# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Keep proposal storage separate from the request-indexed verification state."""

from dataclasses import fields

import torch

from .layout import TreeLayout


def allocate_layout(rows, budget, device):
    def zeros(*shape, dtype=torch.int32):
        return torch.zeros((rows, *shape), dtype=dtype, device=device)

    return TreeLayout(
        zeros(budget, dtype=torch.long),
        zeros(budget),
        zeros(budget),
        zeros(),
        zeros(budget, budget, dtype=torch.bool),
        zeros(budget + 1),
        zeros(budget + 1),
    )


def select_layout(layout, index):
    return TreeLayout(*(getattr(layout, f.name)[index] for f in fields(layout)))


def publish(layout, proposals, index):
    # Core publishes token IDs after propose. Its copy must be the sole writer.
    for f in fields(layout):
        if f.name != "tokens":
            getattr(layout, f.name)[index] = getattr(proposals, f.name)[: index.shape[0]]
