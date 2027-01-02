# SPDX-License-Identifier: Apache-2.0

import math
import unittest
from unittest.mock import patch

from tools import spec_decode_metrics as metrics


def _scrape(rounds, accepted, drafted=None, verified=None):
    lines = ["# TYPE vllm:spec_decode_num_drafts_total counter", f"vllm:spec_decode_num_drafts_total {rounds}"]
    for kind, counts in (("accepted", accepted), ("draft", drafted), ("verified", verified)):
        if counts is None:
            continue
        name = f"vllm:spec_decode_num_{kind}_tokens_per_pos_total"
        lines.append(f"# TYPE {name} counter")
        lines.extend(f'{name}{{position="{i}"}} {count}' for i, count in enumerate(counts))
    return "\n".join(lines) + "\n"


class TestSpecDecodeMetrics(unittest.TestCase):
    def test_mismatched_position_counts_are_not_truncated(self):
        with self.assertRaisesRegex(ValueError, "same positions"):
            metrics.acceptance_rates_per_pos([3, 1], [5])

        server = metrics.MetricsEndpoint("a", 8000)
        samples = [_scrape(2, [1, 0], [2, 1]), _scrape(5, [3], [5])]
        with patch.object(metrics, "fetch_metrics", side_effect=samples):
            baseline = metrics.capture_baseline(server, 2)
            with self.assertRaisesRegex(ValueError, "position count changed on a:8000"):
                metrics.measure_acceptance_rate(server, 1, baseline)

    def test_warmup_excluded_before_aggregating_mixed_draft_lengths(self):
        a, b = metrics.MetricsEndpoint("a", 8000), metrics.MetricsEndpoint("b", 8000)
        samples = {
            a: _scrape(4, [3, 2, 1], [4, 3, 1]),
            b: _scrape(5, [4, 2, 0], [5, 4, 0]),
        }
        with patch.object(metrics, "fetch_metrics", side_effect=samples.__getitem__):
            baseline = metrics.capture_baseline([a, b], 3)
            samples[a] = _scrape(14, [10, 4, 1], [14, 5, 1])
            samples[b] = _scrape(15, [12, 4, 0], [15, 12, 0])
            pos0, rates = metrics.measure_acceptance_rate([b, a], 3, baseline)

        self.assertEqual(pos0, 15 / 20)
        # Position 1 saw 2/2 on a and 2/8 on b. Only warmup reached position 2.
        self.assertEqual(rates[1], 4 / 10)
        self.assertTrue(math.isnan(rates[2]))
        metrics.validate_acceptance_rates(rates, 0.75)
        metrics.validate_acceptance_rates(rates, "0.75")
        with self.assertRaisesRegex(AssertionError, "insufficient coverage.*pos2"):
            metrics.validate_acceptance_rates(rates, [0.75, 0.4, 0.0])

    def test_fallback_is_per_endpoint_and_verification_does_not_change_the_denominator(self):
        a, b = metrics.MetricsEndpoint("a", 8000), metrics.MetricsEndpoint("b", 8000)
        for drafted, expected in (([10, 10], 4 / 20), (None, 4 / 20), ([10, 5], 4 / 15)):
            with self.subTest(drafted=drafted):
                samples = [_scrape(10, [8, 2], drafted, verified=[10, 3]), _scrape(10, [7, 2])]
                with patch.object(metrics, "fetch_metrics", side_effect=samples):
                    _, rates = metrics.measure_acceptance_rate([a, b], 2, metrics.Baseline(0, []))
                self.assertEqual(rates, [0.75, expected])

    def test_counter_family_can_appear_after_an_empty_baseline(self):
        server = metrics.MetricsEndpoint("a", 8000)
        after = _scrape(10, [7, 0], [10, 2])
        with patch.object(metrics, "fetch_metrics", side_effect=["", after]):
            baseline = metrics.capture_baseline(server, 2)
            _, rates = metrics.measure_acceptance_rate(server, 2, baseline)
        self.assertEqual(rates, [0.7, 0.0])

        # A nonempty baseline without matching counters cannot exclude warmup.
        with patch.object(metrics, "fetch_metrics", side_effect=[_scrape(5, [3, 0]), after]):
            baseline = metrics.capture_baseline(server, 2)
            with self.assertRaisesRegex(AssertionError, "draft counters changed availability"):
                metrics.measure_acceptance_rate(server, 2, baseline)
