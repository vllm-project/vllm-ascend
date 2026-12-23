# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Ascend project

"""CPU checks for experiment command construction and timed metric accounting."""

import json
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace

import experiment


class ExperimentTest(unittest.TestCase):
    def setUp(self):
        self.args = SimpleNamespace(
            model="/target model",
            draft="/draft",
            port=18440,
            max_model_len=9216,
            concurrency=[1, 8],
            max_batch_tokens=4096,
            memory=0.9,
            profile_dir=None,
            output_len=256,
        )

    def test_commands(self):
        for mode in experiment.MODES:
            with self.subTest(mode=mode):
                command = experiment.serve_command(self.args, mode)
                self.assertEqual(command[:3], [sys.executable, "-m", "vllm.entrypoints.cli.main"])
                self.assertIn(self.args.model, command)
                if mode == "ar":
                    self.assertNotIn("--speculative-config", command)
                    continue
                config = json.loads(command[command.index("--speculative-config") + 1])
                av = mode.startswith("av")
                self.assertEqual(config["enable_adaptive_verification"], av)
                self.assertEqual(config["num_speculative_tokens"], int(mode[-1]))
                self.assertEqual("--worker-cls" in command, av)
        for name, expected in (("measure", "0"), ("warmup", "600"), ("diagnostic", "600")):
            command = experiment.bench_command(self.args, 8, 1024, 16, 42, Path("/results"), name)
            self.assertEqual(command[command.index("--ready-check-timeout-sec") + 1], expected)

    def test_timed_counts_exclude_outer_traffic(self):
        before = self.snapshot(10, 70, 35, 50)
        after = self.snapshot(20, 140, 70, 100)
        data = {
            "spec_decode_num_drafts": 8,
            "spec_decode_draft_tokens": 56,
            "spec_decode_accepted_tokens": 28,
            "spec_decode_verified_tokens": 40,
        }
        self.assertEqual(
            experiment.measured_counters("av7", data, before, after),
            {
                "num_drafts": 8,
                "num_draft_tokens": 56,
                "num_verified_tokens": 40,
                "num_accepted_tokens": 28,
            },
        )
        self.assertEqual(experiment.measured_counters("ar", {}, "", ""), {})
        for invalid in ({}, {**data, "spec_decode_verified_tokens": 27}, {**data, "spec_decode_draft_tokens": 0}):
            with self.subTest(invalid=invalid), self.assertRaises(RuntimeError):
                experiment.measured_counters("av7", invalid, before, after)
        with self.assertRaises(RuntimeError):
            experiment.measured_counters("av7", data, after, before)
        with self.assertRaises(RuntimeError):
            experiment.measured_counters("av7", data, before, "")

    @staticmethod
    def snapshot(rounds, drafted, accepted, verified):
        return "\n".join(
            f'vllm:spec_decode_{key}_total{{engine="0"}} {value}'
            for key, value in zip(experiment.METRICS, (rounds, drafted, accepted, verified))
        )


if __name__ == "__main__":
    unittest.main()
