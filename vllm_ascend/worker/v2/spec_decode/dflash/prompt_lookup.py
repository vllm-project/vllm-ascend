# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project

"""Bounded, request-local prompt lookup for greedy DFlash proposals."""

import torch

# Bound the scratch space independently of the model's maximum context.
WINDOW = 1024
MIN_MATCH = 8
MAX_BATCH = 32


def apply_prompt_lookup(
    drafts: torch.Tensor,
    history: torch.Tensor,
    lengths: torch.Tensor,
    slots: torch.Tensor,
    num_sampled: torch.Tensor,
    offsets: torch.Tensor,
    vocab_size: int,
) -> torch.Tensor:
    """Replace whole blocks following the latest match of the committed suffix.

    The model runner updates history before proposing. Only consume positions
    below each slot's logical length, even when the slot has been recycled.
    Never append proposals to history or mutate the graph-owned draft buffer.
    """
    batch, width = drafts.shape
    window = offsets.numel()
    if not batch or batch > MAX_BATCH or not width or window < MIN_MATCH + width:
        return drafts

    # A masked row (-1) must never borrow the last request's continuation.
    active = slots[:batch] >= 0
    slots = slots[:batch].long().clamp_min(0)
    ends = lengths[slots].long()
    # Right-align the suffix. Mask duplicated left padding out of the search.
    positions = ends[:, None] - window + offsets
    tokens = history[slots[:, None], positions.clamp(0, history.shape[1] - 1)]
    # A match must have an entire continuation already in committed history.
    spans = tokens[:, :-width].unfold(1, MIN_MATCH, 1)
    matches = (spans == tokens[:, None, -MIN_MATCH:]).all(dim=-1)
    starts = offsets[: matches.shape[1]]
    matches = matches & (positions[:, : matches.shape[1]] >= 0)
    best = torch.where(matches, starts, -1).amax(dim=1)
    indices = best.clamp_min(0)[:, None] + MIN_MATCH + offsets[:width]
    replacement = tokens.gather(1, indices)
    # In particular, never propose a multimodal placeholder as a vocabulary ID.
    valid = ((replacement >= 0) & (replacement < vocab_size)).all(dim=1)
    hit = active & (best >= 0) & (num_sampled[:batch] > 0) & (ends <= history.shape[1]) & valid
    return torch.where(hit[:, None], replacement.to(drafts.dtype), drafts)
