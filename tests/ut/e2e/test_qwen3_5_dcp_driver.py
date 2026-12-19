# SPDX-License-Identifier: Apache-2.0
"""Exercise the manual DCP driver's report and exit code without an engine."""

import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from tests.e2e.common import qwen3_5_dcp as driver


class TestQwenDCPDriver(unittest.TestCase):
    def run_matrix(self, scenario, *, strict=False):
        def launch(job, root):
            dcp = job["dcp"]
            keys = json.loads((root / "summary.json").read_text(encoding="utf-8"))["case_keys"]
            if dcp == 1 and scenario == "missing baseline":
                return {"status": "PROCESS_ERROR", "cases": {}}
            if dcp == 4:
                status = "ERROR" if scenario == "bad topology error" else "TOPOLOGY_REJECTED"
                return {"status": status, "stage": "startup", "cases": {}}
            if dcp == 2 and scenario == "missing baseline" and not strict:
                return {"status": "PLATFORM_REJECTED", "stage": "startup", "cases": {}}
            if dcp == 2 and scenario == "TIMEOUT":
                return {"status": "TIMEOUT", "cases": {}}
            if dcp == 2 and scenario in ("PLATFORM_REJECTED", "ERROR"):
                return {"status": scenario, "stage": "startup", "cases": {}}
            if dcp == 2 and scenario == "partial":
                keys = keys[:-1]
            digest = "other" if dcp == 2 and scenario == "prompt mismatch" else "same"
            tokens = [1, 2, 3] if dcp == 2 and scenario == "extra token" else [1, 2]
            cases = {k: {"prompt_sha256": digest, "generated": tokens} for k in keys}
            return {"status": "GENERATED", "stage": "done", "cases": cases}

        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "run"
            args = SimpleNamespace(run=True, cards=4, dcp=[2, 4], lengths=[4096], out=out, require_generation=strict)
            jobs = list(driver.plan(["dense"], 4, [4], args.dcp, False, strict))
            with patch.object(driver, "parse", return_value=(args, jobs)), patch.object(driver, "launch", launch):
                code = driver.main()
            report = json.loads((out / "summary.json").read_text(encoding="utf-8"))
        self.assertEqual(len(report["results"]), 3)
        self.assertIs(report["passed"], code == 0)
        return code, report["results"]

    def test_regression_requires_baseline_and_specific_rejections(self):
        for scenario in ("PLATFORM_REJECTED", "TIMEOUT", "ERROR", "missing baseline", "unexpected generation"):
            with self.subTest(scenario=scenario):
                code, results = self.run_matrix(scenario)
                self.assertEqual(code, 0 if scenario == "PLATFORM_REJECTED" else 1)
                self.assertIs(results[1]["passed"], scenario == "PLATFORM_REJECTED")
                self.assertNotIn("vs_dcp1", results[1])

    def test_strict_mode_still_expects_topology_rejection(self):
        for scenario in ("match", "PLATFORM_REJECTED", "bad topology error"):
            with self.subTest(scenario=scenario):
                code, results = self.run_matrix(scenario, strict=True)
                self.assertEqual(code, 0 if scenario == "match" else 1)
                self.assertEqual(results[2]["expected_status"], "TOPOLOGY_REJECTED")
                self.assertNotIn("vs_dcp1", results[2])

    def test_incomparable_cases_have_no_score(self):
        for scenario in ("missing baseline", "partial", "prompt mismatch"):
            with self.subTest(scenario=scenario):
                code, results = self.run_matrix(scenario, strict=True)
                self.assertEqual(code, 1)
                comparisons = results[1]["vs_dcp1"]
                self.assertEqual(len(comparisons), 12)
                for comparison in comparisons.values():
                    self.assertEqual(comparison, {"status": "NOT_COMPARABLE"})

    def test_extra_generated_token_is_a_mismatch(self):
        code, results = self.run_matrix("extra token", strict=True)
        self.assertEqual(code, 1)
        comparison = results[1]["vs_dcp1"]["en/short/greedy"]
        self.assertEqual(comparison["status"], "MISMATCH")
        self.assertEqual(comparison["first_difference_0based"], 2)
        self.assertAlmostEqual(comparison["positional_match_rate"], 2 / 3)

    def test_only_the_matching_configuration_error_is_expected(self):
        jobs = list(driver.plan(["dense"], 8, [4], [2, 4], False))
        base, candidate, topology = jobs
        error = ValueError(
            "`--decode-context-parallel-size` (4) exceeds the maximum supported value (2) for "
            "`--tensor-parallel-size` (4), `--prefill-context-parallel-size` (1), and 2 model KV heads."
        )
        self.assertEqual(driver.startup_status(topology, error), "TOPOLOGY_REJECTED")
        self.assertEqual(driver.startup_status(candidate, error), "ERROR")
        self.assertEqual(driver.startup_status(base, ValueError(driver.REJECTION)), "ERROR")
        self.assertEqual(driver.startup_status(candidate, ValueError(driver.REJECTION)), "PLATFORM_REJECTED")
        self.assertEqual(driver.startup_status(candidate, RuntimeError(driver.REJECTION)), "ERROR")
        self.assertEqual(driver.startup_status(topology, ValueError("unrelated error")), "ERROR")
