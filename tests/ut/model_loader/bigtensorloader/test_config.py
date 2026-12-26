# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project
"""Typed --model-loader-extra-config parsing gates for bigtensorloader."""

import unittest

from vllm_ascend.model_loader.bigtensorloader.config import (
    DEFAULT_VERIFY_MODE,
    KNOWN_EXTRA_CONFIG_KEYS,
    BigTensorConfig,
    BigTensorConfigurationError,
    _bool_value,
    _positive_int_or_none,
    unknown_extra_config_keys,
)


class TestUnknownExtraConfigKeys(unittest.TestCase):
    def test_non_dict_returns_empty(self):
        for raw in (None, "fast_restore", 42, ["verify"]):
            with self.subTest(raw=raw):
                self.assertEqual(unknown_extra_config_keys(raw), [])

    def test_sorted_unknown_keys_only(self):
        raw = {"zzz": 1, "verify": "size", "aaa": 2, "fast_restore": True}
        self.assertEqual(unknown_extra_config_keys(raw), ["aaa", "zzz"])

    def test_known_keys_report_nothing(self):
        self.assertEqual(unknown_extra_config_keys(dict.fromkeys(KNOWN_EXTRA_CONFIG_KEYS)), [])


class TestScalarValidators(unittest.TestCase):
    def test_bool_value_accepts_real_bools(self):
        self.assertTrue(_bool_value({"k": True}, "k", False))
        self.assertFalse(_bool_value({"k": False}, "k", True))
        # missing key falls back to the default
        self.assertTrue(_bool_value({}, "k", True))

    def test_bool_value_rejects_non_bool(self):
        # JSON 1/0 and strings must not be silently coerced
        for value in (1, 0, "true", None):
            with self.subTest(value=value):
                with self.assertRaises(BigTensorConfigurationError):
                    _bool_value({"k": value}, "k", False)

    def test_positive_int_or_none(self):
        self.assertIsNone(_positive_int_or_none({}, "k"))
        self.assertEqual(_positive_int_or_none({"k": 8}, "k"), 8)

    def test_positive_int_rejects_bad_values(self):
        for value in (0, -4, True, False, 1.5, "8"):
            with self.subTest(value=value):
                with self.assertRaises(BigTensorConfigurationError):
                    _positive_int_or_none({"k": value}, "k")


class TestBigTensorConfigPostInit(unittest.TestCase):
    def test_defaults_are_safe_and_opt_in(self):
        config = BigTensorConfig()
        self.assertFalse(config.fast_restore)
        self.assertIsNone(config.checkpoint_path)
        self.assertEqual(config.verify, DEFAULT_VERIFY_MODE)
        self.assertFalse(config.bulk_h2d)
        self.assertIsNone(config.bulk_chunk_mb)

    def test_verify_mode_whitelist(self):
        for mode in ("size", "sha256", "none"):
            with self.subTest(mode=mode):
                self.assertEqual(BigTensorConfig(verify=mode).verify, mode)
        for mode in ("SHA256", "", "md5", None):
            with self.subTest(mode=mode):
                with self.assertRaises(BigTensorConfigurationError):
                    BigTensorConfig(verify=mode)

    def test_fast_restore_requires_checkpoint_path(self):
        with self.assertRaises(BigTensorConfigurationError):
            BigTensorConfig(fast_restore=True)
        with self.assertRaises(BigTensorConfigurationError):
            BigTensorConfig(fast_restore=True, checkpoint_path="")
        # with a path it is accepted
        self.assertEqual(BigTensorConfig(fast_restore=True, checkpoint_path="/tmp/snap").checkpoint_path, "/tmp/snap")

    def test_error_type_is_not_recoverable(self):
        # The loader falls back to a fresh load on ValueError/RuntimeError;
        # a configuration error must abort startup instead.
        self.assertFalse(issubclass(BigTensorConfigurationError, (ValueError, RuntimeError)))


class TestFromExtraConfig(unittest.TestCase):
    def test_none_yields_defaults(self):
        config = BigTensorConfig.from_extra_config(None)
        self.assertEqual(config, BigTensorConfig())

    def test_dict_is_parsed(self):
        config = BigTensorConfig.from_extra_config(
            {
                "fast_restore": True,
                "checkpoint_path": "/tmp/snap",
                "verify": "sha256",
                "bulk_h2d": True,
                "bulk_chunk_mb": 512,
            }
        )
        self.assertTrue(config.fast_restore)
        self.assertEqual(config.checkpoint_path, "/tmp/snap")
        self.assertEqual(config.verify, "sha256")
        self.assertTrue(config.bulk_h2d)
        self.assertEqual(config.bulk_chunk_mb, 512)

    def test_non_dict_raw_config_rejected(self):
        for raw in ("{}", 7, ["fast_restore"]):
            with self.subTest(raw=raw):
                with self.assertRaises(BigTensorConfigurationError):
                    BigTensorConfig.from_extra_config(raw)

    def test_checkpoint_path_must_be_string(self):
        for bad in (7, True, ["/tmp/snap"]):
            with self.subTest(bad=bad):
                with self.assertRaises(BigTensorConfigurationError):
                    BigTensorConfig.from_extra_config({"checkpoint_path": bad})

    def test_invalid_bool_propagates(self):
        with self.assertRaises(BigTensorConfigurationError):
            BigTensorConfig.from_extra_config({"fast_restore": "yes"})


if __name__ == "__main__":
    unittest.main()