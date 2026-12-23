# SPDX-License-Identifier: Apache-2.0

import hashlib
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import Mock, patch

import yaml

from tests.e2e.common.single_node import deepseek_1m


class TestDeepSeek1M(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.output = self.root / "1m"
        config = Path(__file__).parents[2] / "SIT/cases/models/configs/DeepSeek/DeepSeek_V4_Flash_A5.yaml"
        self.benchmarks = yaml.safe_load(config.read_text())["test_cases"][0]["benchmarks"]

    def test_prefers_cached_dataset(self):
        result = deepseek_1m.prepare_deepseek_1m(self.benchmarks, self.output, Mock(return_value=str(self.root)))
        self.assertEqual(result["perf"]["dataset_path_local"], str(self.root))
        self.assertFalse(self.output.exists())

    def test_offline_recovery_checks_exact_bytes(self):
        def resolve(name, *, repo_type):
            self.assertEqual(repo_type, "dataset")
            if name == self.benchmarks["perf"]["dataset_path"]:
                raise ValueError(
                    "Cannot find the requested files in the cached path and outgoing traffic has been disabled."
                )
            self.assertEqual(name, self.benchmarks["perf_128"]["dataset_path"])
            return str(self.root)

        # A short corpus exercises UTF-8, the partial last repetition and an unrelated suffix.
        source = self.root / "test.jsonl"
        source.write_text('{"question": "甲bcsuffix"}\n', encoding="utf-8")
        expected = ('{"question": "甲bc甲bc甲", "answer": ""}\n' * 2).encode()
        with patch.multiple(
            deepseek_1m, _CORPUS_CHARS=3, _QUESTION_CHARS=7, _ROWS=2, _TEST_SHA256=hashlib.sha256(expected).hexdigest()
        ):
            result = deepseek_1m.prepare_deepseek_1m(self.benchmarks, self.output, resolve)
            self.assertEqual(result["perf"]["dataset_path_local"], str(self.output))
            self.assertEqual((self.output / "test.jsonl").read_bytes(), expected)
            self.assertEqual((self.output / "train.jsonl").read_bytes(), b"")
            self.assertNotIn("dataset_path_local", self.benchmarks["perf"])

            source.write_text('{"question": "changed"}\n')
            with self.assertRaisesRegex(ValueError, "SHA-256 mismatch"):
                deepseek_1m.prepare_deepseek_1m(self.benchmarks, self.root / "bad", resolve)

    def test_unrelated_errors_propagate(self):
        with self.assertRaisesRegex(ValueError, "invalid revision"):
            deepseek_1m.prepare_deepseek_1m(
                self.benchmarks, self.output, Mock(side_effect=ValueError("invalid revision"))
            )
