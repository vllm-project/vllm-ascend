# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project

import unittest
from collections.abc import Sequence, Set
from dataclasses import dataclass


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


def reference_draft_extension(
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


class TestLoopMaxVerification(unittest.TestCase):
    def test_shallow_extension_stays_within_window_and_context(self):
        cases = (
            ("keep the matched prefix", (2, 3, 9, 0), 6, 7, DraftExtension(9, 3)),
            ("block exceeds context", (2, 3, 9, 0), 6, 6, None),
            ("window exhausted", (2, 3, 9, 0), 3, 7, None),
            ("too few matches", (2, 9, 4, 0), 6, 7, None),
            ("shallow next token stops", (2, 3, 5, 0), 6, 7, None),
        )
        for label, predictions, window, context, expected in cases:
            with self.subTest(label=label):
                result = reference_draft_extension(
                    (2, 3, 4),
                    predictions,
                    {5},
                    block_size=4,
                    min_match=2,
                    remaining_window=window,
                    remaining_context=context,
                )
                self.assertEqual(result, expected)
