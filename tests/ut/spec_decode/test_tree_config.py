# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
import runpy
import unittest
from pathlib import Path
from types import SimpleNamespace

Config = runpy.run_path(str(Path(__file__).resolve().parents[3] / "vllm_ascend/tree_config.py"))["TreeSpecDecodeConfig"]


class TestTreeConfig(unittest.TestCase):
    def test_disabled(self):
        self.assertFalse(Config.parse({}).enabled)
        Config().validate_backend(None)

    def test_backend(self):
        config = Config.parse(dict(enabled=True, budget=15, topk=8))
        for method in ("dflash", "dspark"):
            config.validate_backend(SimpleNamespace(method=method, num_speculative_tokens=7))
        for spec in (
            None,
            SimpleNamespace(method="mtp"),
            SimpleNamespace(method="dflash", num_speculative_tokens=16),
            SimpleNamespace(method="dspark", num_speculative_tokens=1),
        ):
            with self.assertRaises(ValueError):
                config.validate_backend(spec)

    def test_schema(self):
        for bad in (
            None,
            [],
            {"enabled": "false"},
            {"enabled": True},
            {"budget": True},
            {"budget": 64},
            {"topk": 0},
            {"topk": 17},
            {"topk": 1.5},
            {"method": "old"},
            {"depth_penalty": -1},
            {"depth_penalty": float("nan")},
            {"keep_origin_chain": 1},
        ):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                Config.parse(bad)
