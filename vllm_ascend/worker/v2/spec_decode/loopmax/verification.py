# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project

"""Token decisions shared by LoopMax model adapters.

The adapter supplies the greedy prediction after the anchor and after each
proposed token. The anchor itself is excluded from ``draft_tokens``.
"""

from collections.abc import Sequence, Set
from dataclasses import dataclass

import torch


@dataclass(frozen=True)
class DraftExtension:
    next_anchor: int
    rows_to_keep: int


def _matching_prefix(
    draft_tokens: Sequence[int], predictions: Sequence[int], stop_token_ids: Set[int]
) -> tuple[int, bool]:
    if len(predictions) != len(draft_tokens) + 1:
        raise ValueError("LoopMax needs a prediction after the anchor and after every draft token")

    for index, proposed in enumerate(draft_tokens):
        if proposed != predictions[index]:
            return index, False
        if proposed in stop_token_ids:
            return index + 1, True
    return len(draft_tokens), False


def extend_draft_window(
    draft_tokens: Sequence[int],
    predictions: Sequence[int],
    stop_token_ids: Set[int],
    *,
    block_size: int,
    min_match: int,
    remaining_window: int,
    remaining_context: int,
) -> DraftExtension | None:
    """Decide whether a shallow check justifies drafting another block.

    Both remaining lengths are measured from the current block's anchor.
    ``rows_to_keep`` includes that anchor so the adapter can retain exactly
    the corresponding shallow states and KV rows before staging another block.
    """
    if len(draft_tokens) + 1 != block_size:
        return None
    matched, stopped = _matching_prefix(draft_tokens, predictions, stop_token_ids)
    rows = matched + 1
    if stopped or matched < min_match or rows >= remaining_window or rows + block_size > remaining_context:
        return None
    next_anchor = predictions[matched]
    if next_anchor in stop_token_ids:
        return None
    return DraftExtension(next_anchor, rows)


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
