# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""CPU tests for benchmark configuration, state restoration and measurement.

These tests never import the Ascend runtime or emulate its arithmetic.
"""

import importlib.util
import json
import math
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

REPO_ROOT = Path(__file__).resolve().parents[3]


def load_benchmark():
    path = REPO_ROOT / "benchmarks/benchmark_deepseek_v41_fusions.py"
    spec = importlib.util.spec_from_file_location("_dsv41_benchmark_under_test", path)
    module = importlib.util.module_from_spec(spec)
    with patch.dict("sys.modules", {spec.name: module}):
        spec.loader.exec_module(module)
    return module


class TestFusionBenchmark(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.module = load_benchmark()

    def setUp(self):
        self.config = dict(index_head_dim=128, qk_rope_head_dim=64, head_dim=512, rms_norm_eps=1e-6)

    def load_config(self, value):
        with tempfile.TemporaryDirectory(dir=REPO_ROOT) as directory:
            path = Path(directory) / "config.json"
            path.write_text(json.dumps(value))
            return self.module.load_dimensions(path)

    def test_flat_and_nested_model_configs(self):
        for config in (self.config, {"text_config": self.config}):
            with self.subTest(config=config):
                dimensions = self.load_config(config)
                self.assertEqual(dimensions.index_head_dim, 128)
                self.assertEqual(dimensions.qk_rope_head_dim, 64)
                self.assertEqual(dimensions.head_dim, 512)
                self.assertEqual(dimensions.rms_norm_eps, 1e-6)

    def test_invalid_configs_do_not_initialize_a_device(self):
        configs = [[], {}, {"text_config": None}]
        for name, value in (
            ("index_head_dim", 96),
            ("index_head_dim", True),
            ("head_dim", 0),
            ("qk_rope_head_dim", 3),
            ("qk_rope_head_dim", 256),
            ("rms_norm_eps", 0),
            ("rms_norm_eps", math.nan),
            ("rms_norm_eps", True),
        ):
            configs.append({**self.config, name: value})
        with patch.object(self.module, "_load_runtime") as runtime:
            for config in configs:
                with self.subTest(config=config), self.assertRaises(ValueError):
                    self.load_config(config)
        runtime.assert_not_called()

    def test_corrupt_json_is_reported(self):
        with tempfile.TemporaryDirectory(dir=REPO_ROOT) as directory:
            path = Path(directory) / "config.json"
            path.write_text("{")
            with self.assertRaises(ValueError):
                self.module.load_dimensions(path)

    def test_percentiles_and_raw_samples(self):
        summary = self.module.summarize([4, 1, 3, 2])
        self.assertEqual(summary["median_us"], 2.5)
        self.assertAlmostEqual(summary["p95_us"], 3.85)
        self.assertEqual(summary["raw_us"], [4, 1, 3, 2])
        self.assertEqual(self.module.percentile([7], 0.95), 7)

    def test_invalid_timing_samples_are_rejected(self):
        for values in ([], [0], [-1], [math.nan], [math.inf]):
            with self.subTest(values=values), self.assertRaises(ValueError):
                self.module.summarize(values)
        with self.assertRaises(ValueError):
            self.module.percentile([1], 1.1)

    def make_case(self, events, check=None):
        state = {"baseline": 0, "fused": 0}

        def reset(label):
            state[label] = 7
            events.append(("reset", label))

        def call(label):
            self.assertEqual(state[label], 7)  # Every call must restore mutable state.
            state[label] += 1
            events.append(("call", label))
            return state[label]

        def verify(actual, expected):
            self.assertEqual(actual, expected)
            events.append(("check", "both"))

        return self.module.BenchmarkCase(
            "test",
            {"tokens": 1},
            lambda: call("baseline"),
            lambda: call("fused"),
            lambda: reset("baseline"),
            lambda: reset("fused"),
            check or verify,
        )

    def test_correctness_and_warmup_precede_abba_measurements(self):
        events, measured = [], []
        case = self.make_case(events)

        def measure(call, reset):
            reset()
            call()
            label = events[-1][1]
            measured.append(label)
            events.append(("measure", label))
            return 4.0 if label == "baseline" else 2.0

        result = self.module.benchmark_case(case, measure, warmup=2, rounds=3)
        self.assertEqual(measured, ["baseline", "fused", "fused", "baseline"] * 3)
        self.assertEqual(result["baseline"]["raw_us"], [4.0] * 6)
        self.assertEqual(result["fused"]["raw_us"], [2.0] * 6)
        self.assertEqual(result["speedup"], 2)
        self.assertEqual(result["latency_reduction_percent"], 50)
        self.assertLess(events.index(("check", "both")), events.index(("measure", "baseline")))
        self.assertEqual(sum(event == ("call", "baseline") for event in events), 1 + 2 + 6)

    def test_correctness_failure_prevents_performance_reporting(self):
        measure = MagicMock()
        case = self.make_case([], check=MagicMock(side_effect=AssertionError("incorrect output")))
        with self.assertRaisesRegex(AssertionError, "incorrect output"):
            self.module.benchmark_case(case, measure, warmup=1, rounds=1)
        measure.assert_not_called()

    def test_invalid_rounds_do_not_execute_the_case(self):
        case = self.make_case([])
        for warmup, rounds in ((0, 1), (1, 0), (-1, 1)):
            with self.subTest(warmup=warmup, rounds=rounds), self.assertRaises(ValueError):
                self.module.benchmark_case(case, MagicMock(), warmup=warmup, rounds=rounds)

    def test_state_restore_and_synchronization_are_outside_event_interval(self):
        events = []
        start = SimpleNamespace(
            record=lambda: events.append("start"),
            elapsed_time=lambda end: 0.125,
        )
        end = SimpleNamespace(record=lambda: events.append("end"), synchronize=lambda: events.append("wait"))
        npu = SimpleNamespace(
            Event=MagicMock(side_effect=[start, end]),
            synchronize=lambda: events.append("sync"),
        )
        value = self.module.measure_once(npu, lambda: events.append("op"), lambda: events.append("reset"))
        self.assertEqual(events, ["reset", "sync", "start", "op", "end", "wait"])
        self.assertEqual(value, 125)

    def test_request_layout_covers_all_tokens_without_overlapping_pages(self):
        layout = self.module.request_layout(17, 3, 31)
        self.assertEqual(layout, [[31, 31, 31], [6, 6, 5], [0, 0, 0], [0, 6, 12], [1, 2, 3]])
        for tokens, requests, start in ((0, 1, 0), (1, 2, 0), (1, 1, -1)):
            with self.subTest(tokens=tokens, requests=requests, start=start), self.assertRaises(ValueError):
                self.module.request_layout(tokens, requests, start)

    def test_cli_rejects_invalid_bounds(self):
        required = ["--model-config", "config.json", "--output", "result.json"]
        for extra in (
            ["--tokens", "0"],
            ["--tokens", "1", "--requests", "2"],
            ["--tokens", "1", "--c2-start", "-1"],
            ["--tokens", "1", "--rounds", "0"],
        ):
            with self.subTest(extra=extra), patch("sys.stderr"), self.assertRaises(SystemExit):
                self.module.parse_args(required + extra)

    def test_cli_accepts_explicit_observed_shapes(self):
        args = self.module.parse_args(
            [
                "--model-config",
                "config.json",
                "--tokens",
                "16",
                "128",
                "--requests",
                "2",
                "--bias-dtypes",
                "none",
                "fp32",
                "--output",
                "result.json",
            ]
        )
        self.assertEqual(args.tokens, [16, 128])
        self.assertEqual(args.requests, 2)
        self.assertEqual(args.bias_dtypes, ["none", "fp32"])


if __name__ == "__main__":
    unittest.main()
