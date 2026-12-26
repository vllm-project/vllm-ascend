# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any
from unittest.mock import Mock, patch

import pandas as pd
import yaml

from tests.e2e.common import prefix_cache as apc
from tests.e2e.common.multi_node.external_dp import runner
from tests.e2e.common.multi_node.external_dp.external_dp_config import ExternalDPConfigLoader, RankResolver
from tools.aisbench import AisbenchRunner

CONFIG = (
    Path(__file__).resolve().parents[3] / "tests/SIT/cases/models/configs/Kimi/Kimi-K3.1-Pro-W4A8-E256-A3-1P1D.yaml"
)


def window(hits):
    return {
        "P": {"prefix_cache_queries_total": 100, "prefix_cache_hits_total": hits},
        "D": {
            "prefix_cache_queries_total": 100,
            "prefix_cache_hits_total": 75,
            "external_prefix_cache_queries_total": 25,
            "external_prefix_cache_hits_total": 24,
            "spec_decode_num_drafts_total": 4,
            "spec_decode_num_draft_tokens_total": 12,
            "spec_decode_num_accepted_tokens_total": 7,
        },
    }


class TestCacheWindows(unittest.TestCase):
    config: Any
    ranks: list
    cases: list[dict]
    formal: list[dict]

    @classmethod
    def setUpClass(cls):
        cls.config = ExternalDPConfigLoader.from_yaml(str(CONFIG), cluster_ips=["192.0.2.1", "192.0.2.2"])
        cls.ranks = RankResolver(cls.config).resolve()
        cls.cases = cls.config.benchmark_cases
        cls.formal = [case for case in cls.cases if case["benchmark_name"].endswith("_formal")]

    def test_cache_boundaries(self):
        for case, minimum in zip(self.formal, (0, 85, 0, 90, 95), strict=True):
            options = case["prefix_cache_validation"]
            apc.validate_prefix_cache_window(window(minimum), options)
            with self.assertRaisesRegex(AssertionError, "P cold|P local"):
                apc.validate_prefix_cache_window(window(minimum - 1 if minimum else 1), options)
            for role, family in (("P", "prefix_cache"), ("D", "external_prefix_cache")):
                for field, value in (("queries", 0), ("queries", None), ("hits", None), ("hits", 101)):
                    report = window(minimum)
                    report[role][f"{family}_{field}_total"] = value
                    with self.assertRaises(AssertionError):
                        apc.validate_prefix_cache_window(report, options)
            report = window(minimum)
            report["D"]["external_prefix_cache_hits_total"] = 0
            with self.assertRaisesRegex(AssertionError, "external KV"):
                apc.validate_prefix_cache_window(report, options)

    def test_speculation_is_required_only_for_long_outputs(self):
        for case, hits in zip(self.formal, (0, 85, 0, 90, 95), strict=True):
            options = case["prefix_cache_validation"]
            for field in ("drafts", "draft_tokens", "accepted_tokens"):
                for value in (0, None, 13 if field != "draft_tokens" else 3):
                    report = window(hits)
                    report["D"][f"spec_decode_num_{field}_total"] = value
                    if case["max_out_len"] == 1:
                        apc.validate_prefix_cache_window(report, options)
                    else:
                        with self.assertRaisesRegex(AssertionError, "speculative"):
                            apc.validate_prefix_cache_window(report, options)

    def test_unconfigured_group_is_passed_through(self):
        cases = [case for case in self.cases if "prefix_cache_validation" not in case]
        expected = [case["benchmark_name"] for case in cases]

        def run(**kwargs):
            return [c["benchmark_name"] for c in kwargs["aisbench_cases"]]

        with patch.object(runner, "run_aisbench_cases", side_effect=run) as execute:
            self.assertEqual(runner._run_aisbench_group_ext(self.config, [], cases, "plain"), expected)
            self.assertEqual(execute.call_count, 1)

    def test_runner_brackets_only_formal_work_and_preserves_order(self):
        events = []
        scrapes = []
        for hits in (0, 85, 0, 90, 95):
            for phase in (0, 1):
                for values in window(hits).values():
                    scrapes.append(
                        "".join(f'vllm:{key}{{engine="0"}} {1000 + phase * v}\n' for key, v in values.items())
                    )

        def fetch(server):
            events.append(server.url_for("metrics"))
            return scrapes.pop(0)

        def run(**kwargs):
            results = []
            for case in kwargs["aisbench_cases"]:
                name = case["benchmark_name"]
                events.append(name)
                results.append([pd.DataFrame({"P90": ["100 ms"]}, index=["TTFT"]), name])
            return results

        with (
            TemporaryDirectory() as tmp,
            patch.object(runner, "run_aisbench_cases", side_effect=run),
            patch.object(apc, "fetch_metrics", side_effect=fetch),
        ):
            with patch.object(apc, "OUTPUT_ROOT", Path(tmp)):
                results = runner._run_aisbench_group_ext(self.config, self.ranks[::-1], self.cases, "APC")
            self.assertEqual([row[1] for row in results], [c["benchmark_name"] for c in self.cases])
            self.assertEqual(len(events), len(self.cases) + 20)
            self.assertEqual(len(self.cases), 10)
            endpoints = ["http://192.0.2.1:8080/metrics", "http://192.0.2.2:8080/metrics"]
            for case in self.formal:
                index = events.index(case["benchmark_name"])
                self.assertEqual(events[index - 2 : index], endpoints)
                self.assertEqual(events[index + 1 : index + 3], endpoints)
            saved = json.loads((Path(tmp) / "kimi31-cache/s5_r1.json").read_text())
            self.assertEqual(saved["P"]["prefix_cache_hit_rate"], 0.95)
            self.assertEqual(saved["D"]["spec_decode_num_accepted_tokens_total"], 7)

    def test_invalid_deltas_leave_evidence_and_fail(self):
        options = self.formal[-1]["prefix_cache_validation"]
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "window.json"
            for end in (9, float("inf"), float("nan"), None):
                before = {"P": {"vllm:prefix_cache_hits_total": 10, "vllm:prefix_cache_queries_total": 0}, "D": {}}
                after = {"P": {"vllm:prefix_cache_hits_total": end, "vllm:prefix_cache_queries_total": 100}, "D": {}}
                report = apc.save_prefix_cache_window(before, after, 1.0, path)
                self.assertIsNone(json.loads(path.read_text())["P"]["prefix_cache_hits_total"])
                with self.assertRaisesRegex(AssertionError, "missing or reset"):
                    apc.validate_prefix_cache_window(report, options)

    def test_validation_failure_does_not_skip_following_cases(self):
        formal = self.formal[-1]
        plain = self.cases[-1]

        def run(group):
            return [[pd.DataFrame({"P90": ["1801 ms"]}, index=["TTFT"]), {}]]

        with (
            patch.object(apc, "capture_prefix_cache_metrics", return_value={}),
            patch.object(apc, "save_prefix_cache_window", return_value=window(95)) as save,
        ):
            execute = Mock(side_effect=run)
            with self.assertRaisesRegex(AssertionError, "s5_r1_formal.*TTFT P90"):
                runner._run_prefix_cache_windows(self.ranks, [formal, plain], execute)
            self.assertEqual(execute.call_args.args[0], [plain])
            with self.assertRaisesRegex(AssertionError, "TPOT"):
                runner._run_prefix_cache_windows(self.ranks, [formal], Mock(side_effect=AssertionError("TPOT")))
            self.assertEqual(save.call_count, 2)
            execute = Mock(side_effect=runner.AisbenchCleanupError("cleanup failed"))
            with self.assertRaises(runner.AisbenchCleanupError):
                runner._run_prefix_cache_windows(self.ranks, [formal, plain], execute)
            self.assertEqual(execute.call_count, 1)

    def test_reject_invalid_scope_or_thresholds(self):
        valid = self.formal[0]["prefix_cache_validation"]
        for overrides in (
            {"min_cache_hit_ratio": 0.8},
            {"expect_cold": False},
            {"check_spec_decode": "false"},
            {"max_p90_ttft_ms": float("inf")},
            {"max_p90_ttft_ms": None},
            {"max_p90_ttft_ms": True},
            {"report": "../outside.json"},
            {"unknown": 1},
        ):
            with self.assertRaises(ValueError):
                apc.validate_prefix_cache_options("performance", dict(valid, **overrides))
        with self.assertRaises(ValueError):
            apc.validate_prefix_cache_options("accuracy", valid)
        with self.assertRaisesRegex(ValueError, "one Prefill"):
            runner._run_prefix_cache_windows(self.ranks[:1], self.formal, Mock())


class TestKimi31Performance(unittest.TestCase):
    cases: dict[str, dict]

    @classmethod
    def setUpClass(cls):
        cls.cases = yaml.safe_load(CONFIG.read_text(encoding="utf-8"))["benchmarks"]

    def verify(self, name, ttft, *, output_tps=400, input_tps=60000, tpot=31):
        """Run the normal config and result checks against local AISBench files."""
        with TemporaryDirectory() as tmp:
            directory = Path(tmp)
            csv = f"Performance Parameters,Stage,Average,P90\nTPOT,total,{tpot} ms,40 ms\n"
            if ttft is not None:
                csv += f"TTFT,total,100 ms,{ttft}\n"
            (directory / "gsm8k.csv").write_text(csv, encoding="utf-8")
            metrics = {
                "Input Token Throughput": {"total": f"{input_tps} token/s"},
                "Output Token Throughput": {"total": f"{output_tps} token/s"},
            }
            (directory / "gsm8k.json").write_text(json.dumps(metrics), encoding="utf-8")

            def use_files(runner):
                runner.work_dir = directory.resolve()
                runner.result_line = f"Performance Result files located in {directory}."

            config = dict(self.cases[name], benchmark_name=name, dataset_path_local=tmp)
            with patch.multiple(
                AisbenchRunner,
                _init_dataset_conf=Mock(),
                _init_request_conf=Mock(),
                _run_aisbench_task=Mock(),
                _wait_for_task=use_files,
            ):
                result = AisbenchRunner("kimi", 8080, config).result
                if "prefix_cache_validation" in config:
                    apc.validate_prefix_cache_ttft(result, config["prefix_cache_validation"]["max_p90_ttft_ms"])

    def test_formal_ttft_uses_p90_and_accepts_the_limit(self):
        for scene, limit in enumerate((3700, 8500, 21200, 4700, 1800), start=1):
            name = f"perf_kimi31_s{scene}_r1_formal"
            with self.subTest(name=name):
                self.verify(name, f"{limit} ms")
                with self.assertRaisesRegex(AssertionError, "TTFT P90"):
                    self.verify(name, f"{limit + 0.1} ms")

    def test_missing_or_invalid_ttft_fails(self):
        for value in (None, "NaN ms", "0 ms", "1.8 s"):
            with self.subTest(value=value), self.assertRaisesRegex(AssertionError, "TTFT P90"):
                self.verify("perf_kimi31_s5_r1_formal", value)

    def test_output_throughput_and_average_tpot_are_both_checked(self):
        for scene, minimum in ((4, 330), (5, 185)):
            name = f"perf_kimi31_s{scene}_r1_formal"
            with self.subTest(name=name):
                self.verify(name, "1000 ms", output_tps=minimum)
                with self.assertRaisesRegex(AssertionError, "Output Token Throughput"):
                    self.verify(name, "1000 ms", output_tps=minimum - 0.1)
                with self.assertRaisesRegex(AssertionError, "TPOT"):
                    self.verify(name, "1000 ms", tpot=31.1)

    def test_input_throughput_and_warmup_scope(self):
        for scene in (1, 2, 3):
            with self.assertRaisesRegex(AssertionError, "Input Token Throughput"):
                self.verify(f"perf_kimi31_s{scene}_r1_formal", "1000 ms", input_tps=1)
        for scene in (2, 4, 5):
            self.verify(f"perf_kimi31_s{scene}_r1_warmup", None, input_tps=1, output_tps=1, tpot=100)
