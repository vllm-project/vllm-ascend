# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project

"""Token decisions shared by LoopMax model adapters.

The adapter supplies the greedy prediction after the anchor and after each
proposed token. The anchor itself is excluded from ``draft_tokens``.
"""

from collections.abc import Sequence, Set
from dataclasses import dataclass


@dataclass(frozen=True)
class DraftExtension:
    next_anchor: int
    rows_to_keep: int


@dataclass(frozen=True)
class VerificationResult:
    token_ids: tuple[int, ...]
    accepted_draft_tokens: int
    recheck_next_token: bool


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


def verify_draft_window(
    draft_tokens: Sequence[int],
    predictions: Sequence[int],
    stop_token_ids: Set[int],
    *,
    margins: Sequence[float],
    min_logit_margin: float,
) -> VerificationResult:
    """Return the final target's commit prefix and whether to replay one token.

    The runner supplies a logit gap from each full-depth prediction. An
    ambiguous first token returns an empty prefix and asks the runner to
    evaluate that position with its single-token reference path.
    """
    matched, stopped = _matching_prefix(draft_tokens, predictions, stop_token_ids)
    if len(margins) != len(predictions):
        raise ValueError("LoopMax needs a logit margin for every prediction")

    # The next target prediction is the correction at the first disagreement,
    # or a bonus token if every draft matched and the request is still active.
    count = matched if stopped else matched + 1
    for index in range(count):
        if not margins[index] > min_logit_margin:
            return VerificationResult(tuple(predictions[:index]), index, True)
    return VerificationResult(tuple(predictions[:count]), matched, False)
