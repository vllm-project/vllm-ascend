# SPDX-License-Identifier: Apache-2.0

import math
import unittest
from collections import namedtuple

from tests.e2e.common.spec_decode import read_spec_decode_counts
from tests.e2e.pull_request.one_card.model_runner_v2.utils import calculate_acceptance_per_pos

Counter = namedtuple("Counter", ["name", "value"])
Vector = namedtuple("Vector", ["name", "values"])


class TestSpecDecodeMetricsReader(unittest.TestCase):
    def test_acceptance_from_engine_vectors(self):
        metrics = [
            Counter("vllm:spec_decode_num_drafts", 10),
            Counter("vllm:spec_decode_num_drafts", 10),
            Counter("vllm:spec_decode_num_accepted_tokens", 7),
            Counter("vllm:spec_decode_num_accepted_tokens", 9),
            Vector("vllm:spec_decode_num_accepted_tokens_per_pos", [5, 2, 0]),
            Vector("vllm:spec_decode_num_accepted_tokens_per_pos", [7, 2, 0]),
        ]
        self.assertEqual(calculate_acceptance_per_pos(metrics, 3, Counter, Vector), [0.6, 0.2, 0.0])

        metrics.extend(
            [
                Vector("vllm:spec_decode_num_draft_tokens_per_pos", [10, 2, 0]),
                Vector("vllm:spec_decode_num_draft_tokens_per_pos", [10, 8, 0]),
            ]
        )
        rates = calculate_acceptance_per_pos(metrics, 3, Counter, Vector)
        self.assertEqual(rates[:2], [0.6, 0.4])
        self.assertTrue(math.isnan(rates[2]))
        rounds, accepted, _, _ = read_spec_decode_counts(metrics, 3, Counter, Vector)
        self.assertEqual((rounds, accepted), (20, 16))
