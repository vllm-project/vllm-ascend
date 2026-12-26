# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import io
import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import Mock, patch

import yaml

from tools import kimi31_nightly_helper as helper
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


class TestKimi31Nightly(unittest.TestCase):
    def test_cold_requires_queries_and_zero_local_hits(self):
        for name in ("s1_r1", "s3_r1"):
            helper.validate_cache(name, window(0))
            with self.assertRaisesRegex(AssertionError, f"{name} P cold"):
                helper.validate_cache(name, window(1))
            for queries in (0, None):
                report = window(0)
                report["P"]["prefix_cache_queries_total"] = queries
                with self.assertRaisesRegex(AssertionError, "invalid prefix_cache"):
                    helper.validate_cache(name, report)

    def test_warm_thresholds_are_inclusive(self):
        for name, hits in (("s2_r1", 85), ("s4_r1", 90), ("s5_r1", 95)):
            helper.validate_cache(name, window(hits))
            with self.assertRaisesRegex(AssertionError, f"{name} P local hit rate"):
                helper.validate_cache(name, window(hits - 1))

    def test_local_decode_hits_cannot_substitute_for_external_hits(self):
        for name, hits in (("s1_r1", 0), ("s2_r1", 90), ("s5_r1", 100)):
            for field, value in (("hits", 0), ("hits", None), ("hits", 26), ("queries", 0), ("queries", None)):
                report = window(hits)
                report["D"][f"external_prefix_cache_{field}_total"] = value
                with self.assertRaisesRegex(AssertionError, f"{name} D"):
                    helper.validate_cache(name, report)

    def test_dspark_requires_decode_activity_only_for_long_outputs(self):
        for name in ("s1_r1", "s2_r1", "s3_r1"):
            helper.validate_dspark(name, {"D": {}})
        for name in ("s4_r1", "s5_r1"):
            helper.validate_dspark(name, window(99))
            for field in ("drafts", "draft_tokens", "accepted_tokens"):
                for value in (0, None):
                    report = window(99)
                    report["D"][f"spec_decode_num_{field}_total"] = value
                    with self.assertRaisesRegex(AssertionError, f"{name} D invalid DSpark"):
                        helper.validate_dspark(name, report)
            report = window(99)
            report["D"]["spec_decode_num_accepted_tokens_total"] = 13
            with self.assertRaisesRegex(AssertionError, "DSpark"):
                helper.validate_dspark(name, report)

    def test_snapshot_uses_window_deltas_and_keeps_failure_evidence(self):
        def scrape(values):
            return io.BytesIO("".join(f'vllm:{key}{{engine="0"}} {value}\n' for key, value in values.items()).encode())

        report = window(95)
        before = [{key: 1000 for key in counters} for counters in report.values()]
        after = [{key: 1000 + value for key, value in counters.items()} for counters in report.values()]
        with (
            TemporaryDirectory() as tmp,
            patch.object(helper, "WORK_ROOT", Path(tmp)),
            patch.object(helper, "OUTPUT_ROOT", Path(tmp)),
            patch.object(helper, "get_cluster_ips", return_value=["p", "d"]),
            patch.object(helper, "urlopen") as fetch,
        ):
            fetch.side_effect = [scrape(counters) for counters in before + after]
            helper.snapshot("s5_r1", "before")
            helper.snapshot("s5_r1", "after")
            path = Path(tmp) / "s5_r1.json"
            stored = json.loads(path.read_text())
            self.assertEqual(stored["P"]["prefix_cache_hit_rate"], 0.95)
            self.assertEqual(stored["D"]["spec_decode_num_accepted_tokens_total"], 7)
            self.assertEqual(
                [c.args[0] for c in fetch.call_args_list], ["http://p:8080/metrics", "http://d:8080/metrics"] * 2
            )
            # A nonzero lifetime counter must not mask zero acceptance in this window.
            stale = dict(after[1], spec_decode_num_accepted_tokens_total=1000)
            fetch.side_effect = [scrape(after[0]), scrape(stale)]
            with self.assertRaisesRegex(AssertionError, "DSpark"):
                helper.snapshot("s5_r1", "after")
            self.assertEqual(json.loads(path.read_text())["D"]["spec_decode_num_accepted_tokens_total"], 0)
            for value in (999, float("nan"), float("inf"), None):
                broken = dict(after[0], prefix_cache_hits_total=value)
                if value is None:
                    del broken["prefix_cache_hits_total"]
                fetch.side_effect = [scrape(broken), scrape(after[1])]
                with self.assertRaisesRegex(AssertionError, "invalid prefix_cache"):
                    helper.snapshot("s5_r1", "after")
                self.assertIsNone(json.loads(path.read_text())["P"]["prefix_cache_hits_total"])

    def test_snapshots_bracket_only_the_existing_formal_cases(self):
        cases = yaml.safe_load(CONFIG.read_text(encoding="utf-8"))["benchmarks"]
        names = list(cases)
        for name, _, _, warmup, count, mode in helper.ROUNDS:
            formal = f"perf_kimi31_{name}_formal"
            index = names.index(formal)
            self.assertEqual(cases[formal]["num_prompts"], count)
            self.assertEqual(name in helper.MIN_PREFIX_HIT_RATES, mode != "cold")
            self.assertEqual(name in helper.DSPARK_ROUNDS, cases[formal]["max_out_len"] > 1)
            if warmup:
                self.assertEqual(cases[names[index - 2]]["num_prompts"], warmup)
            for offset, phase in ((-1, "before"), (1, "after")):
                self.assertEqual(
                    cases[names[index + offset]],
                    {
                        "case_type": "curl_cmd",
                        "cmds": [f"python3 -m tools.kimi31_nightly_helper snapshot {name} {phase}"],
                    },
                )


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
                AisbenchRunner("kimi", 8080, config)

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
