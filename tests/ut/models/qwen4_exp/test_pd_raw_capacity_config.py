# SPDX-License-Identifier: Apache-2.0
import importlib.util
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace

SOURCE = Path(__file__).resolve().parents[4] / "vllm_ascend/models/qwen4_exp/pd_cache_config.py"
SPEC = importlib.util.spec_from_file_location("qwen4_pd_cache_config_test", SOURCE)
MODULE = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = MODULE
SPEC.loader.exec_module(MODULE)


class RawCapacityConfigTest(unittest.TestCase):
    def test_explicit_contract_covers_both_ratios_and_all_planned_draft_kinds(self):
        config = MODULE.QSARawCacheConfig(capacities_by_ratio={4: 16, "128": 256})
        for ratio in (4, 128):
            for verify_budget in (0, 1, 2, 4, 7):
                native = 1 << (ratio + verify_budget - 1).bit_length()
                self.assertEqual(config.resolve(ratio, native), 16 if ratio == 4 else 256)
        with self.assertRaisesRegex(ValueError, "native required"):
            config.resolve(4, 32)

    def test_common_minimum_and_disabled_defaults_never_shrink_native(self):
        for native in (4, 8, 128, 256, 512):
            self.assertEqual(MODULE.QSARawCacheConfig().resolve(4, native), native)
            self.assertEqual(MODULE.QSARawCacheConfig(minimum_capacity=256).resolve(4, native), max(256, native))

    def test_strict_types_power_of_two_and_ratio_keys(self):
        for bad in (True, False, 8.0, "8", 0, -8, 3):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                MODULE.QSARawCacheConfig(minimum_capacity=bad)
            with self.subTest(mapping=bad), self.assertRaises(ValueError):
                MODULE.QSARawCacheConfig(capacities_by_ratio={"4": bad})
        for key in (True, False, 0, -1, "04", "4.0", "-4", ""):
            with self.subTest(key=key), self.assertRaises(ValueError):
                MODULE.QSARawCacheConfig(capacities_by_ratio={key: 16})
        with self.assertRaises(ValueError):
            MODULE.QSARawCacheConfig(capacities_by_ratio={4: 16, "4": 16})
        with self.assertRaises(ValueError):
            MODULE.QSARawCacheConfig(capacities_by_ratio={"4": 16}, minimum_capacity=32).resolve(4, 8)

    def test_early_typed_reader_uses_same_user_contract(self):
        cfg = SimpleNamespace(
            additional_config={"qsa_raw_cache_config": {"capacities_by_ratio": {"4": 16, "128": 256}}}
        )
        self.assertEqual(MODULE.get_qsa_raw_cache_config(cfg).resolve(128, 256), 256)
        with self.assertRaises(ValueError):
            MODULE.get_qsa_raw_cache_config(
                SimpleNamespace(additional_config={"qsa_raw_cache_config": {"capacity": 8}})
            )


if __name__ == "__main__":
    unittest.main()
