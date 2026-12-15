# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
import unittest

from examples.rl.compare_logprobs import check_trajectory, compare, make_prompts


class TestCompareLogprobs(unittest.TestCase):
    def test_prompts_straddle_cache_blocks(self):
        prompts = make_prompts(lambda text: list(text.encode()))
        lengths = [len(p["prompt_token_ids"]) for p in prompts]
        self.assertEqual(lengths[-5:], [127, 128, 129, 255, 257])

    def test_response_alignment_and_largest_difference(self):
        rows = [
            {"prompt": [1, 2, 3], "response": [4, 5], "scores": [-2.0, -1.25]},
            {"prompt": [6], "response": [7], "scores": [-3.5]},
        ]
        # Prefix scores and the unused final position must not affect the comparison.
        result = compare([[-11.0, -12.0, -2.0, -1.0, -7.0], [-3.0, -10.0]], rows)
        self.assertEqual(result["response_tokens"], 3)
        self.assertEqual(result["mean_abs_diff"], 0.25)
        self.assertEqual(result["max_abs_diff"], 0.5)
        self.assertEqual((result["prompt"], result["position"], result["token_id"]), (2, 1, 7))

    def test_reject_different_tokens_before_reusing_trainer_scores(self):
        trace = [{"prompt": [1, 2], "response": [3]}]
        for key in ("prompt", "response"):
            with self.subTest(key=key), self.assertRaises(ValueError):
                check_trajectory([{**trace[0], key: trace[0][key][:-1] + [4]}], trace)

    def test_reject_incomplete_or_nonfinite_scores(self):
        rows = [{"prompt": [1], "response": [2], "scores": [-1.0]}]
        for scores in ([-1.0], [float("nan"), 0.0]):
            with self.subTest(scores=scores), self.assertRaises(ValueError):
                compare([scores], rows)
