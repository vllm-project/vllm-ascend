# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project

import unittest

from vllm_ascend.worker.v2.spec_decode.loopmax.verification import (
    DraftExtension,
    extend_draft_window,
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
