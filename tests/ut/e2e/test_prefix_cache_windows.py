# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import Mock, patch

import yaml

from tests.e2e.common import prefix_cache as apc
from tests.e2e.common.multi_node.external_dp.external_dp_config import ExternalDPConfig, ExternalDPConfigLoader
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
    config: ExternalDPConfig
    cases: list[dict]
    formal: list[dict]

    @classmethod
    def setUpClass(cls):
        cls.config = ExternalDPConfigLoader.from_yaml(str(CONFIG), cluster_ips=["192.0.2.1", "192.0.2.2"])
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

    def test_only_formal_benchmarks_have_matching_commands(self):
        hooks = [c for c in self.cases if c["case_type"] == "curl_cmd" and "prefix_cache" in str(c["cmds"])]
        self.assertEqual(len(hooks), 10)
        self.assertEqual([c for c in self.cases if "prefix_cache_validation" in c], self.formal)
        for case in self.formal:
            index = self.cases.index(case)
            for offset, action in ((-1, "snapshot"), (1, "validate")):
                hook = self.cases[index + offset]
                self.assertIn(hook, hooks)
                self.assertEqual(
                    hook["cmds"], [f"python3 -m tests.e2e.common.prefix_cache {action} {case['benchmark_name']}"]
                )

    def test_cli_uses_fresh_results_and_preserves_failure_evidence(self):
        case = self.formal[-1]
        name = case["benchmark_name"]

        def metrics():
            for phase in (0, 1):
                for values in window(95).values():
                    yield "".join(f'vllm:{key}{{engine="0"}} {1000 + phase * v}\n' for key, v in values.items())

        with (
            TemporaryDirectory() as tmp,
            patch.object(apc, "OUTPUT_ROOT", Path(tmp)),
            patch.object(ExternalDPConfigLoader, "from_yaml", return_value=self.config),
            patch.object(apc, "fetch_metrics") as fetch,
        ):
            runs = Path(tmp) / "aisbench_runs"
            prefix = case["benchmark_artifact_name"]
            stale = runs / f"{prefix}-old/exp/performances/model"
            stale.mkdir(parents=True)
            header = "Performance Parameters,Stage,P90,N\n"
            (stale / "gsm8k.csv").write_text(header + "TTFT,total,100 ms,48\n")
            for count, failure in ((0, "one new"), (2, "one new"), (1, "TTFT P90")):
                fetch.side_effect = metrics()
                apc.run_prefix_cache_command("snapshot", name)
                for i in range(count):
                    current = runs / f"{prefix}-{count}-{i}/exp/performances/model"
                    current.mkdir(parents=True)
                    (current / "gsm8k.csv").write_text(header + "TTFT,total,1801 ms,48\n")
                with self.assertRaisesRegex(AssertionError, failure):
                    apc.run_prefix_cache_command("validate", name)
                report = json.loads((Path(tmp) / "kimi31-cache/s5_r1.json").read_text())
                self.assertEqual(report["P"]["prefix_cache_hit_rate"], 0.95)
                self.assertEqual(report["D"]["spec_decode_num_accepted_tokens_total"], 7)
                with self.assertRaises(FileNotFoundError):
                    apc.run_prefix_cache_command("validate", name)
            self.assertEqual([c.args[0].host for c in fetch.call_args_list], ["192.0.2.1", "192.0.2.2"] * 6)

    def test_failed_snapshot_invalidates_previous_baseline(self):
        name = self.formal[0]["benchmark_name"]
        with (
            TemporaryDirectory() as tmp,
            patch.object(apc, "OUTPUT_ROOT", Path(tmp)),
            patch.object(ExternalDPConfigLoader, "from_yaml", return_value=self.config),
            patch.object(apc, "capture_prefix_cache_metrics", side_effect=[{}, TimeoutError()]),
        ):
            apc.run_prefix_cache_command("snapshot", name)
            with self.assertRaises(TimeoutError):
                apc.run_prefix_cache_command("snapshot", name)
            with self.assertRaises(FileNotFoundError):
                apc.run_prefix_cache_command("validate", name)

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


class TestKimi31Performance(unittest.TestCase):
    cases: dict[str, dict]

    @classmethod
    def setUpClass(cls):
        cls.cases = yaml.safe_load(CONFIG.read_text(encoding="utf-8"))["benchmarks"]

    def verify(self, name, ttft, *, output_tps=400, input_tps=60000, tpot=31):
        """Run the normal config and result checks against local AISBench files."""
        with TemporaryDirectory() as tmp:
            directory = Path(tmp) / "exp/performances/model"
            directory.mkdir(parents=True)
            n = self.cases[name]["num_prompts"]
            csv = f"Performance Parameters,Stage,Average,P90,N\nTPOT,total,{tpot} ms,40 ms,{n}\n"
            if ttft is not None:
                csv += f"TTFT,total,100 ms,{ttft},{n}\n"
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
                AisbenchRunner("kimi", 8080, config)
                if "prefix_cache_validation" in config:
                    apc.validate_prefix_cache_ttft(config, Path(tmp))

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

    def test_csv_identity_and_sample_count(self):
        case = self.cases["perf_kimi31_s1_r1_formal"]
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "exp/performances/model/gsm8k.csv"
            path.parent.mkdir(parents=True)
            header = "Performance Parameters,Stage,P90,N\n"
            for rows, error in (
                ("TTFT,total,100 ms,1\n", "sample count"),
                ("TTFT,total,100 ms,8\n" * 2, "one total"),
                ("TTFT,prefill,100 ms,8\n", "one total"),
            ):
                path.write_text(header + rows)
                with self.assertRaisesRegex(AssertionError, error):
                    apc.validate_prefix_cache_ttft(case, Path(tmp))
            other = Path(tmp) / "other/performances/model/gsm8k.csv"
            other.parent.mkdir(parents=True)
            other.write_text(header + "TTFT,total,100 ms,8\n")
            with self.assertRaisesRegex(AssertionError, "one gsm8k"):
                apc.validate_prefix_cache_ttft(case, Path(tmp))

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
