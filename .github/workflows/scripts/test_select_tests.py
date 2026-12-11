#
# Copyright (c) 2026 vLLM Ascend contributors.
# Licensed under the Apache License, Version 2.0.
#
"""Exercise A5 allowlist routing through the test selector CLI."""

import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import yaml

SCRIPT = Path(__file__).with_name("select_tests.py").resolve()
A5_RUNNER = "linux-aarch64-a5-4"
A2_RUNNER = "linux-aarch64-a2b1b3-1-hk-001"


class TestA5Allowlist(unittest.TestCase):
    def test_allowlist_only_registration_routes_in_every_mode(self):
        with tempfile.TemporaryDirectory() as workdir:
            root = Path(workdir)
            (root / "tests/ut").mkdir(parents=True)
            a5_test = "tests/e2e/pull_request/one_card/test_a5_only.py"
            shared_test = "tests/e2e/pull_request/one_card/test_shared.py"
            for path in (a5_test, shared_test):
                (root / path).parent.mkdir(parents=True, exist_ok=True)
                (root / path).touch()
            config = {
                "curated_tests": {"a5": [shared_test]},
                "runner_mapping": {"tests/e2e/pull_request/one_card": {"default": "a2-1"}},
                "partition": {
                    "a2-1": {"runner_label": A2_RUNNER},
                    "a5-4": {"runner_label": A5_RUNNER},
                },
            }
            (root / "test_config.yaml").write_text(yaml.safe_dump(config), encoding="utf-8")
            (root / "a5_tests.yaml").write_text(yaml.safe_dump({"a5_only": [a5_test]}), encoding="utf-8")
            nodeid = f"{a5_test}::test_feature"
            (root / "recommended.txt").write_text(f"{nodeid}\n{shared_test}\n", encoding="utf-8")

            for args, expected in (
                (["--all-tests"], {a5_test: A5_RUNNER, shared_test: A2_RUNNER}),
                (["--explicit-e2e-tests", nodeid], {nodeid: A5_RUNNER}),
                (["--test-list-file", "recommended.txt"], {nodeid: A5_RUNNER, shared_test: A2_RUNNER}),
                (["--test-list-file", "recommended.txt", "--skip-a5"], {shared_test: A2_RUNNER}),
                (
                    ["--curated", "a5", "--runner-label-override", A5_RUNNER],
                    {a5_test: A5_RUNNER, shared_test: A5_RUNNER},
                ),
            ):
                with self.subTest(args=args):
                    result = subprocess.run(
                        [sys.executable, str(SCRIPT), "--config", "test_config.yaml", *args],
                        cwd=root,
                        env={**os.environ, "GITHUB_OUTPUT": ""},
                        check=True,
                        capture_output=True,
                        text=True,
                    )
                    outputs = dict(line.split("=", 1) for line in result.stdout.splitlines())
                    groups = json.loads(outputs["test_groups"])
                    actual = {
                        test.replace("\\", "/"): group["runner"] for group in groups for test in group["tests"].split()
                    }
                    self.assertEqual(actual, expected)
