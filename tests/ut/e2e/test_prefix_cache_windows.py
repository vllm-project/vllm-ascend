# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import io
import json
import os
import unittest
from contextlib import ExitStack
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import Mock, patch

import yaml

from tests.e2e.common import prefix_cache as apc
from tests.e2e.common.multi_node.external_dp.external_dp_config import ExternalDPConfig, ExternalDPConfigLoader
from tools import kimi31_nightly_helper as helper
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
                for field, value in (
                    ("queries", 0),
                    ("queries", None),
                    ("hits", None),
                    ("hits", 101),
                    ("queries", float("inf")),
                    ("hits", float("nan")),
                ):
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
        self.assertEqual([c for c in self.cases if "prefix_cache_validation" in c], self.formal)
        for case, (name, *_) in zip(self.formal, helper.ROUNDS, strict=True):
            index = self.cases.index(case)
            before = [f"python3 -m tools.kimi31_nightly_helper snapshot {name} before"]
            if case["max_out_len"] > 1:
                before.append(f"python3 -m tests.e2e.common.prefix_cache spec-snapshot {name}")
            self.assertEqual(self.cases[index - 1]["cmds"], before)
            self.assertEqual(
                self.cases[index + 1]["cmds"],
                [
                    f"python3 -m tools.kimi31_nightly_helper snapshot {name} after",
                    f"python3 -m tests.e2e.common.prefix_cache validate-report {case['benchmark_name']}",
                ],
            )

    def setUp(self):
        self.stack = ExitStack()
        self.addCleanup(self.stack.close)

    def prepare_window(self, name):
        root = Path(self.stack.enter_context(TemporaryDirectory()))
        config = ExternalDPConfigLoader.from_yaml(str(CONFIG), cluster_ips=["192.0.2.1", "192.0.2.2"])
        dataset = root / f"{name}_formal"
        dataset.mkdir()
        (dataset / "test.jsonl").touch()
        case = next(c for c in config.benchmark_cases if c["benchmark_name"] == f"perf_kimi31_{name}_formal")
        case["dataset_path"] = str(dataset)
        self.stack.enter_context(patch.object(ExternalDPConfigLoader, "from_yaml", return_value=config))
        self.stack.enter_context(patch.object(helper, "WORK_ROOT", root))
        self.stack.enter_context(patch.object(helper, "OUTPUT_ROOT", root / "kimi31-cache"))
        self.stack.enter_context(patch.object(helper, "get_cluster_ips", return_value=config.cluster_ips))
        self.stack.enter_context(patch.object(apc, "OUTPUT_ROOT", root))
        return case["benchmark_name"]

    def test_helper_report_and_decode_only_speculation(self):
        for name, hits in (("s1_r1", 0), ("s2_r1", 85), ("s3_r1", 0), ("s4_r1", 90), ("s5_r1", 95)):
            benchmark = self.prepare_window(name)

            def metrics(values, phase):
                return "".join(f'vllm:{key}{{engine="0"}} {1000 + phase * v}\n' for key, v in values.items())

            samples = [
                io.BytesIO(metrics(values, phase).encode()) for phase in (0, 1) for values in window(hits).values()
            ]
            with (
                patch.object(helper, "urlopen", side_effect=samples) as scrape,
                patch.object(apc, "fetch_metrics") as spec,
            ):
                spec.side_effect = [metrics(window(hits)["D"], phase) for phase in (0, 1)]
                helper.snapshot(name, "before")
                if name in ("s4_r1", "s5_r1"):
                    apc.run_prefix_cache_command("spec-snapshot", name)
                helper.snapshot(name, "after")
                path = helper.OUTPUT_ROOT / f"{name}.json"
                original = json.loads(path.read_text())
                apc.run_prefix_cache_command("validate-report", benchmark)
                report = json.loads(path.read_text())
                self.assertEqual(report["P"]["prefix_cache_hit_rate"], hits / 100)
                self.assertEqual(scrape.call_count, 4)
                if name in ("s4_r1", "s5_r1"):
                    self.assertEqual([c.args[0].host for c in spec.call_args_list], ["192.0.2.2"] * 2)
                    self.assertEqual(report["D"]["spec_decode_num_accepted_tokens_total"], 7)
                else:
                    spec.assert_not_called()
                    self.assertEqual(report, original)
                with self.assertRaises(FileNotFoundError):
                    apc.run_prefix_cache_command("validate-report", benchmark)

    def test_stale_helper_snapshot_and_report_fail(self):
        benchmark = self.prepare_window("s2_r1")
        checkpoint = helper.WORK_ROOT / "s2_r1_before.json"
        report = helper.OUTPUT_ROOT / "s2_r1.json"
        report.parent.mkdir()
        report.write_text(json.dumps(window(90)))
        checkpoint.write_text('{"time": 1}')
        os.utime(checkpoint, (1, 1))
        with self.assertRaisesRegex(AssertionError, "Stale cache snapshot"):
            apc.run_prefix_cache_command("validate-report", benchmark)
        checkpoint.touch()
        os.utime(report, (1, 1))
        with self.assertRaisesRegex(AssertionError, "Stale cache report"):
            apc.run_prefix_cache_command("validate-report", benchmark)

    def test_spec_snapshot_is_bound_to_helper_and_invalidated_before_fetch(self):
        name = "s4_r1"
        benchmark = self.prepare_window(name)
        checkpoint = helper.WORK_ROOT / "s4_r1_before.json"
        checkpoint.write_text('{"time": 1}')
        report = helper.OUTPUT_ROOT / "s4_r1.json"
        with patch.object(apc, "fetch_metrics", side_effect=["", "", TimeoutError()]):
            apc.run_prefix_cache_command("spec-snapshot", name)
            checkpoint.write_text('{"time": 2}')
            report.write_text(json.dumps(window(95)))
            with self.assertRaisesRegex(AssertionError, "identity changed"):
                apc.run_prefix_cache_command("validate-report", benchmark)
            checkpoint.write_text('{"time": 3}')
            apc.run_prefix_cache_command("spec-snapshot", name)
            with self.assertRaises(TimeoutError):
                apc.run_prefix_cache_command("spec-snapshot", name)
            report.write_text(json.dumps(window(95)))
            with self.assertRaises(FileNotFoundError):
                apc.run_prefix_cache_command("validate-report", benchmark)

    def test_reset_spec_counters_leave_failure_evidence(self):
        name = "s5_r1"
        benchmark = self.prepare_window(name)
        (helper.WORK_ROOT / "s5_r1_before.json").write_text('{"time": 1}')
        report = helper.OUTPUT_ROOT / "s5_r1.json"
        key = "spec_decode_num_drafts_total"
        with patch.object(apc, "fetch_metrics", side_effect=[f"vllm:{key} 8\n", f"vllm:{key} 7\n"]):
            apc.run_prefix_cache_command("spec-snapshot", name)
            report.write_text(json.dumps(window(95)))
            with self.assertRaisesRegex(AssertionError, "invalid speculative"):
                apc.run_prefix_cache_command("validate-report", benchmark)
            self.assertIsNone(json.loads(report.read_text())["D"][key])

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
