# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project

import unittest

from vllm_ascend.worker.v2.spec_decode.loopmax.verification import (
    DraftExtension,
    VerificationResult,
    extend_draft_window,
    verify_draft_window,
)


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
                result = extend_draft_window(
                    (2, 3, 4),
                    predictions,
                    {5},
                    block_size=4,
                    min_match=2,
                    remaining_window=window,
                    remaining_context=context,
                )
                self.assertEqual(result, expected)

    def test_full_verification_commits_greedy_prefix(self):
        cases = (
            ("first mismatch", (2, 3), (9, 3, 8), VerificationResult((9,), 0, False)),
            ("correction", (2, 3), (2, 9, 8), VerificationResult((2, 9), 1, False)),
            ("bonus token", (2, 3), (2, 3, 8), VerificationResult((2, 3, 8), 2, False)),
            ("accepted stop", (2, 5, 4), (2, 5, 4, 8), VerificationResult((2, 5), 2, False)),
        )
        for label, drafted, predictions, expected in cases:
            with self.subTest(label=label):
                result = verify_draft_window(
                    drafted, predictions, {5}, margins=(1.0,) * len(predictions), min_logit_margin=0.125
                )
                self.assertEqual(result, expected)

    def test_ambiguous_position_requests_reference_replay(self):
        for margins, expected in (
            ((0.125, 1.0, 1.0), VerificationResult((), 0, True)),
            ((1.0, 0.0, 1.0), VerificationResult((2,), 1, True)),
        ):
            with self.subTest(margins=margins):
                result = verify_draft_window((2, 3), (2, 3, 8), set(), margins=margins, min_logit_margin=0.125)
                self.assertEqual(result, expected)

    def test_rejects_missing_predictions_or_margins(self):
        for predictions, margins in (((2,), (1.0,)), ((2, 3), (1.0,))):
            with self.subTest(predictions=predictions, margins=margins), self.assertRaises(ValueError):
                verify_draft_window((2,), predictions, set(), margins=margins, min_logit_margin=0.125)
