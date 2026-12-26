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
from tools.aisbench import AisbenchRunner, get_TTFT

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

    def test_cli_saves_cache_deltas_without_reading_aisbench_artifacts(self):
        name = self.formal[-1]["benchmark_name"]

        def metrics(hits):
            for phase in (0, 1):
                for values in window(hits).values():
                    yield "".join(f'vllm:{key}{{engine="0"}} {1000 + phase * v}\n' for key, v in values.items())

        with (
            TemporaryDirectory() as tmp,
            patch.object(apc, "OUTPUT_ROOT", Path(tmp)),
            patch.object(ExternalDPConfigLoader, "from_yaml", return_value=self.config),
            patch.object(apc, "fetch_metrics") as fetch,
        ):
            for hits in (95, 94):
                fetch.side_effect = metrics(hits)
                apc.run_prefix_cache_command("snapshot", name)
                if hits == 95:
                    apc.run_prefix_cache_command("validate", name)
                else:
                    with self.assertRaisesRegex(AssertionError, "P local hit rate"):
                        apc.run_prefix_cache_command("validate", name)
                report = json.loads((Path(tmp) / "kimi31-cache/s5_r1.json").read_text())
                self.assertEqual(report["P"]["prefix_cache_hit_rate"], hits / 100)
                self.assertEqual(report["D"]["spec_decode_num_accepted_tokens_total"], 7)
                with self.assertRaises(FileNotFoundError):
                    apc.run_prefix_cache_command("validate", name)
            self.assertEqual([c.args[0].host for c in fetch.call_args_list], ["192.0.2.1", "192.0.2.2"] * 4)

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

    def verify(self, name, *, output_tps=400, input_tps=60000, tpot=31):
        """Run the normal config and result checks against local AISBench files."""
        with TemporaryDirectory() as tmp:
            directory = Path(tmp)
            csv = f"Performance Parameters,Stage,Average\nTPOT,total,{tpot} ms\nTTFT,total,22000.5 ms\n"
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
                return AisbenchRunner("kimi", 8080, config).result

    def test_formal_cases_retain_aisbench_average_ttft_without_a_latency_gate(self):
        results = [self.verify(f"perf_kimi31_s{i}_r1_formal") for i in range(1, 6)]
        self.assertEqual(get_TTFT(results), [22000.5] * 5)

    def test_output_throughput_and_average_tpot_are_both_checked(self):
        for scene, minimum in ((4, 330), (5, 185)):
            name = f"perf_kimi31_s{scene}_r1_formal"
            with self.subTest(name=name):
                self.verify(name, output_tps=minimum)
                with self.assertRaisesRegex(AssertionError, "Output Token Throughput"):
                    self.verify(name, output_tps=minimum - 0.1)
                with self.assertRaisesRegex(AssertionError, "TPOT"):
                    self.verify(name, tpot=31.1)

    def test_input_throughput_and_warmup_scope(self):
        for scene in (1, 2, 3):
            with self.assertRaisesRegex(AssertionError, "Input Token Throughput"):
                self.verify(f"perf_kimi31_s{scene}_r1_formal", input_tps=1)
        for scene in (2, 4, 5):
            self.verify(f"perf_kimi31_s{scene}_r1_warmup", input_tps=1, output_tps=1, tpot=100)
