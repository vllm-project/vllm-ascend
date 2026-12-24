# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project

"""Greedy shallow-prefix decisions for LoopMax."""

import torch


def shallow_extension(
    ids: torch.Tensor, predictions: torch.Tensor, stops: torch.Tensor, min_match: int
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Return retained rows, the next anchor, and whether the prefix permits a refill."""
    agreement = (ids[1:] == predictions[:-1]).to(torch.int32).cumprod(0).bool()
    matched = agreement.sum()
    next_anchor = predictions.gather(0, matched.reshape(1))
    stop_match = ((ids[1:, None] == stops).any(dim=-1) & agreement).any()
    next_stop = (next_anchor == stops).any()
    return matched + 1, next_anchor, (matched >= min_match) & ~stop_match & ~next_stop
