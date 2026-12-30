#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# This file is a part of the vllm-ascend project.
#

import dataclasses
import json
import math
import os
import subprocess
import sys
from collections.abc import Callable
from copy import copy, deepcopy
from importlib.util import find_spec as real_find_spec
from statistics import NormalDist
from types import SimpleNamespace
from typing import Any
from unittest.mock import patch

from pydantic import ValidationError
from vllm import envs
from vllm.config import DeviceConfig, KernelConfig, KVTransferConfig
from vllm.config import VllmConfig as _VllmConfig
from vllm.config.compilation import CUDAGraphMode

from tests.ut.base import TestBase
from tests.ut.kvpp_utils import make_kvpp_config
from vllm_ascend.ascend_config import (
    AscendCompilationConfig,
    AscendConfig,
    AscendFusionConfig,
    AscendLogConfig,
    AscendWarmupConfig,
    DyntraLBConfig,
    EplbConfig,
    FinegrainedTPConfig,
    KVPPConfig,
    LogFileConfig,
    QuantizedAllReduceConfig,
    RejectionSamplerConfig,
    RlConfig,
    SchedulerConfig,
    SharedEngramConfig,
    ShortRequestFirstConfig,
    SparseKVOffloadConfig,
    _is_routed_expert_param,
    clear_ascend_config,
    draft_config_context,
    get_ascend_config,
    init_ascend_config,
    is_mega_moe_supported,
)
from vllm_ascend.device.hardware import AscendDeviceType
from vllm_ascend.device.hardware_profile import get_hardware_profile
from vllm_ascend.feature_validation import _validate_parallel_config
from vllm_ascend.logger import _LOG_DIR, _LOG_MAX_BYTES, _LOG_MAX_COUNT
from vllm_ascend.platform import _fix_upstream_eplb_config
from vllm_ascend.utils import clear_enable_sp, enable_sp, shared_expert_dp_enabled


def test_shared_engram_config_schema():
    import pytest
    from pydantic import TypeAdapter

    config = SharedEngramConfig(backend="a3", endpoints=["owner:29500"])
    assert config.backend == "a3" and config.endpoints == ["owner:29500"]
    # `endpoint` remains accepted as the legacy single-owner spelling.
    assert SharedEngramConfig(backend="a3", endpoint="owner:29500").endpoints == ["owner:29500"]
    for values in (
        {"endpoint": "owner:29500"},
        {"backend": "a3"},
        {"backend": "unknown", "endpoints": ["owner:29500"]},
        {"backend": "a3", "endpoints": ["owner:0"]},
        {"backend": "a3", "endpoints": []},
        {"backend": "a3", "endpoints": ["owner:29500", "owner:29500"]},
        {"backend": "a3", "endpoints": ["owner:29500"], "endpoint": "other:29500"},
        {"backend": "a3", "endpoint": ["owner:29500", "other:29500"]},
        {"backend": "a3", "endpoints": ["owner:29500"], "unexpected": True},
    ):
        with pytest.raises(ValueError):
            TypeAdapter(SharedEngramConfig).validate_python(values)


def VllmConfig(*args: Any, **kwargs: Any) -> _VllmConfig:
    """Build a test config with the model metadata required by AscendConfig."""
    config = _VllmConfig(*args, **kwargs)
    if config.model_config is None:
        config.model_config = SimpleNamespace(
            is_moe=False,
            is_deepseek_mla=False,
            use_mla=False,
            enforce_eager=True,
            architectures=[],
            hf_text_config=SimpleNamespace(),
            get_total_num_kv_heads=lambda: 0,
            get_num_experts=lambda: 0,
            get_hidden_size=lambda: 0,
        )
    return config


def test_config_modules_do_not_load_vllm_config():
    """Keep platform discovery from recursing into a partial vllm.config."""
    code = (
        "import sys; import vllm_ascend.config_utils; "
        "assert 'vllm.config' not in sys.modules; "
        "import vllm_ascend.ascend_config; "
        "assert 'vllm.config' not in sys.modules"
    )
    subprocess.run([sys.executable, "-c", code], check=True)


class TestAscendLogConfig(TestBase):
    @staticmethod
    def _test_ascend_config_init(vllm_config: _VllmConfig) -> tuple[AscendLogConfig, str]:
        # call the same step as in init_ascend_config()
        additional_config = vllm_config.additional_config if vllm_config.additional_config is not None else {}
        kwargs = {k: v for k, v in additional_config.items()}
        # init_ascend_config() always fills this required kw-only field with {}
        # when the user does not provide it; mirror that here.
        kwargs.setdefault("sparse_kv_offload_config", {})
        new_config = AscendConfig(**kwargs)
        return new_config.ascend_log_config, new_config.ascend_log_path

    @staticmethod
    def _test_from_config_func(vllm_config: _VllmConfig) -> tuple[AscendLogConfig, str]:
        return AscendLogConfig.from_config(vllm_config)

    def _test_functions(self) -> list[Callable[[Any], Any]]:
        return [self._test_ascend_config_init, self._test_from_config_func]

    def _check_log_config_is_default(self, log_config: AscendLogConfig):
        # AscendLogConfig 本身只声明 config_enabled/file 两个字段，默认值在
        # LogFileConfig._validate 中被补全，因此这里逐项校验最终生效的默认值。
        self.assertIsInstance(log_config, AscendLogConfig)
        self.assertFalse(log_config.config_enabled)
        self.assertIsInstance(log_config.file, LogFileConfig)
        self.assertTrue(log_config.file.enable)
        self.assertEqual(log_config.file.path, _LOG_DIR)
        self.assertEqual(log_config.file.level, envs.VLLM_LOGGING_LEVEL)
        self.assertEqual(log_config.file.max_bytes, _LOG_MAX_BYTES)
        self.assertEqual(log_config.file.backup_count, _LOG_MAX_COUNT)

    def test_without_additional_config(self):
        vllm_config = VllmConfig()
        for f in self._test_functions():
            with self.subTest(source=f.__name__):
                log_config, log_path = f(vllm_config)
                self._check_log_config_is_default(log_config)
                self.assertEqual(log_path, _LOG_DIR)

    def test_ascend_log_path(self):
        # 1: an explicit empty string resolves to the default log directory in
        # both the AscendConfig schema default and AscendLogConfig.from_config.
        vllm_config = VllmConfig()
        vllm_config.additional_config = {
            "ascend_log_path": "",
        }
        for f in self._test_functions():
            with self.subTest(source=f.__name__):
                log_config, log_path = f(vllm_config)
                self._check_log_config_is_default(log_config)
                self.assertEqual(log_path, _LOG_DIR)

        # 2: test ascend_log_path is custom path
        vllm_config.additional_config = {
            "ascend_log_path": "/tmp/ascend-log",
        }
        for f in self._test_functions():
            with self.subTest(source=f.__name__):
                log_config, log_path = f(vllm_config)
                self._check_log_config_is_default(log_config)
                self.assertEqual(log_path, "/tmp/ascend-log")

        # 3: a non-string path is rejected by both entry points.
        vllm_config.additional_config = {
            "ascend_log_path": 123,
        }
        for f in self._test_functions():
            with self.subTest(source=f.__name__), self.assertRaises((TypeError, ValueError)):
                f(vllm_config)

    def test_ascend_log_config(self):
        # 1: test ascend_log_config is empty dict
        vllm_config = VllmConfig()
        vllm_config.additional_config = {
            "ascend_log_config": {},
        }
        for f in self._test_functions():
            with self.subTest(source=f.__name__):
                log_config, log_path = f(vllm_config)
                self._check_log_config_is_default(log_config)
                self.assertEqual(log_path, _LOG_DIR)

        # 2: test ascend_log_config contains an unknown keyword
        vllm_config.additional_config = {
            "ascend_log_config": {"unknown": 1},
        }
        for f in self._test_functions():
            with self.subTest(source=f.__name__), self.assertRaises(ValueError):
                f(vllm_config)

        # 3: test ascend_log_config is not a dict
        vllm_config.additional_config = {
            "ascend_log_config": [],
        }
        for f in self._test_functions():
            with self.subTest(source=f.__name__), self.assertRaises((TypeError, ValueError)):
                f(vllm_config)

    def test_ascend_log_config_config_enabled(self):
        # 1: config_enabled=False keeps ascend_log_path effective
        vllm_config = VllmConfig()
        vllm_config.additional_config = {
            "ascend_log_path": "/tmp/ascend-log",
            "ascend_log_config": {"config_enabled": False},
        }
        for f in self._test_functions():
            with self.subTest(source=f.__name__):
                log_config, log_path = f(vllm_config)
                self.assertIsInstance(log_config, AscendLogConfig)
                self.assertFalse(log_config.config_enabled)
                self.assertEqual(log_path, "/tmp/ascend-log")

        # 2: config_enabled=True switches the effective log directory to
        # ascend_log_config.file; the deprecated ascend_log_path is still
        # passed through unchanged by both entry points.
        vllm_config.additional_config = {
            "ascend_log_path": "/tmp/legacy-log",
            "ascend_log_config": {"config_enabled": True},
        }
        for f in self._test_functions():
            with self.subTest(source=f.__name__):
                log_config, log_path = f(vllm_config)
                self.assertTrue(log_config.config_enabled)
                self.assertEqual(log_path, "/tmp/legacy-log")

        # 3: config_enabled is not a bool
        invalid_enabled: object
        for invalid_enabled in ("invalid", []):
            vllm_config.additional_config = {
                "ascend_log_config": {"config_enabled": invalid_enabled},
            }
            for f in self._test_functions():
                with (
                    self.subTest(source=f.__name__, config_enabled=invalid_enabled),
                    self.assertRaises((TypeError, ValueError)),
                ):
                    f(vllm_config)

    def test_ascend_log_config_file(self):
        # 1: test ascend_log_config.file is empty dict
        vllm_config = VllmConfig()
        vllm_config.additional_config = {
            "ascend_log_config": {"file": {}},
        }
        for f in self._test_functions():
            with self.subTest(source=f.__name__):
                log_config, log_path = f(vllm_config)
                self._check_log_config_is_default(log_config)
                self.assertEqual(log_path, _LOG_DIR)

        # 2: test ascend_log_config.file is not a dict
        vllm_config.additional_config = {
            "ascend_log_config": {"file": []},
        }
        for f in self._test_functions():
            with self.subTest(source=f.__name__), self.assertRaises((TypeError, ValueError)):
                f(vllm_config)

    def test_ascend_log_config_file_enable(self):
        # 1: test file.enable is absent, so it falls back to the default value
        vllm_config = VllmConfig()
        vllm_config.additional_config = {
            "ascend_log_config": {"file": {}},
        }
        for f in self._test_functions():
            with self.subTest(source=f.__name__):
                log_config, _ = f(vllm_config)
                self._check_log_config_is_default(log_config)

        # 2: test file.enable is True, defaults are filled in
        vllm_config.additional_config = {
            "ascend_log_config": {"file": {"enable": True}},
        }
        for f in self._test_functions():
            with self.subTest(source=f.__name__):
                log_config, _ = f(vllm_config)
                self.assertIsInstance(log_config.file, LogFileConfig)
                self.assertTrue(log_config.file.enable)
                self.assertEqual(log_config.file.path, _LOG_DIR)
                self.assertEqual(log_config.file.level, envs.VLLM_LOGGING_LEVEL)
                self.assertEqual(log_config.file.max_bytes, _LOG_MAX_BYTES)
                self.assertEqual(log_config.file.backup_count, _LOG_MAX_COUNT)

        # 3: test file.enable is False, runtime defaults must not be filled in
        vllm_config.additional_config = {
            "ascend_log_config": {"file": {"enable": False}},
        }
        for f in self._test_functions():
            with self.subTest(source=f.__name__):
                log_config, _ = f(vllm_config)
                self.assertFalse(log_config.file.enable)
                self.assertEqual(log_config.file.path, "")
                self.assertEqual(log_config.file.level, "")
                self.assertEqual(log_config.file.max_bytes, 0)
                self.assertEqual(log_config.file.backup_count, 0)

        # 4: test file.enable is not a bool
        vllm_config.additional_config = {
            "ascend_log_config": {"file": {"enable": "maybe"}},
        }
        for f in self._test_functions():
            with self.subTest(source=f.__name__), self.assertRaises((TypeError, ValueError)):
                f(vllm_config)

    def test_ascend_log_config_file_path(self):
        # 1: test file.path is empty str
        vllm_config = VllmConfig()
        vllm_config.additional_config = {
            "ascend_log_config": {"file": {"enable": True, "path": ""}},
        }
        for f in self._test_functions():
            with self.subTest(source=f.__name__):
                log_config, _ = f(vllm_config)
                self.assertEqual(log_config.file.path, _LOG_DIR)

        # 2: test file.path is a custom path
        vllm_config.additional_config = {
            "ascend_log_config": {
                "file": {"enable": True, "path": "/tmp/ascend-file-log"},
            },
        }
        for f in self._test_functions():
            with self.subTest(source=f.__name__):
                log_config, _ = f(vllm_config)
                self.assertEqual(log_config.file.path, "/tmp/ascend-file-log")

        # 3: test file.path is not a str
        vllm_config.additional_config = {
            "ascend_log_config": {"file": {"enable": True, "path": 123}},
        }
        for f in self._test_functions():
            with self.subTest(source=f.__name__), self.assertRaises((TypeError, ValueError)):
                f(vllm_config)

    def test_ascend_log_config_file_level(self):
        # 1: test file.level is empty str
        vllm_config = VllmConfig()
        vllm_config.additional_config = {
            "ascend_log_config": {"file": {"enable": True, "level": ""}},
        }
        for f in self._test_functions():
            with self.subTest(source=f.__name__):
                log_config, _ = f(vllm_config)
                self.assertEqual(log_config.file.level, envs.VLLM_LOGGING_LEVEL)

        # 2: test file.level is normalized to the upper-case name
        for value, expected in (
            ("critical", "CRITICAL"),
            ("error", "ERROR"),
            ("warning", "WARNING"),
            ("info", "INFO"),
            ("debug", "DEBUG"),
            ("notset", "NOTSET"),
            ("INFO", "INFO"),
        ):
            vllm_config.additional_config = {
                "ascend_log_config": {"file": {"enable": True, "level": value}},
            }
            for f in self._test_functions():
                with self.subTest(source=f.__name__, level=value):
                    log_config, _ = f(vllm_config)
                    self.assertEqual(log_config.file.level, expected)

        # 3: test file.level is an invalid string
        for invalid_level in ("VERBOSE", "FATAL", "WARN"):
            vllm_config.additional_config = {
                "ascend_log_config": {"file": {"enable": True, "level": invalid_level}},
            }
            for f in self._test_functions():
                with (
                    self.subTest(source=f.__name__, level=invalid_level),
                    self.assertRaisesRegex(
                        ValueError,
                        "ascend_log_config.file.level must be one of",
                    ),
                ):
                    f(vllm_config)

        # 4: test file.level is not a str
        vllm_config.additional_config = {
            "ascend_log_config": {"file": {"enable": True, "level": 10}},
        }
        for f in self._test_functions():
            with self.subTest(source=f.__name__), self.assertRaises((TypeError, ValueError)):
                f(vllm_config)

    def test_ascend_log_config_file_max_bytes(self):
        # 1: test file.max_bytes is 0, so the default is filled in
        vllm_config = VllmConfig()
        vllm_config.additional_config = {
            "ascend_log_config": {"file": {"enable": True, "max_bytes": 0}},
        }
        for f in self._test_functions():
            with self.subTest(source=f.__name__):
                log_config, _ = f(vllm_config)
                self.assertEqual(log_config.file.max_bytes, _LOG_MAX_BYTES)

        # 2: test file.max_bytes is a positive number
        vllm_config.additional_config = {
            "ascend_log_config": {"file": {"enable": True, "max_bytes": 1048576}},
        }
        for f in self._test_functions():
            with self.subTest(source=f.__name__):
                log_config, _ = f(vllm_config)
                self.assertEqual(log_config.file.max_bytes, 1048576)

        # 3: test file.max_bytes is negative
        vllm_config.additional_config = {
            "ascend_log_config": {"file": {"enable": True, "max_bytes": -1}},
        }
        for f in self._test_functions():
            with (
                self.subTest(source=f.__name__),
                self.assertRaisesRegex(
                    ValueError,
                    "ascend_log_config.file.max_bytes must be non-negative",
                ),
            ):
                f(vllm_config)

        # 4: test file.max_bytes is not a number
        vllm_config.additional_config = {
            "ascend_log_config": {"file": {"enable": True, "max_bytes": "abc"}},
        }
        for f in self._test_functions():
            with self.subTest(source=f.__name__), self.assertRaises((TypeError, ValueError)):
                f(vllm_config)

    def test_ascend_log_config_file_backup_count(self):
        # 1: test file.backup_count is 0, so the default is filled in
        vllm_config = VllmConfig()
        vllm_config.additional_config = {
            "ascend_log_config": {"file": {"enable": True, "backup_count": 0}},
        }
        for f in self._test_functions():
            with self.subTest(source=f.__name__):
                log_config, _ = f(vllm_config)
                self.assertEqual(log_config.file.backup_count, _LOG_MAX_COUNT)

        # 2: test file.backup_count is a positive number
        vllm_config.additional_config = {
            "ascend_log_config": {"file": {"enable": True, "backup_count": 5}},
        }
        for f in self._test_functions():
            with self.subTest(source=f.__name__):
                log_config, _ = f(vllm_config)
                self.assertEqual(log_config.file.backup_count, 5)

        # 3: test file.backup_count is negative
        vllm_config.additional_config = {
            "ascend_log_config": {"file": {"enable": True, "backup_count": -1}},
        }
        for f in self._test_functions():
            with (
                self.subTest(source=f.__name__),
                self.assertRaisesRegex(
                    ValueError,
                    "ascend_log_config.file.backup_count must be non-negative",
                ),
            ):
                f(vllm_config)

        # 4: test file.backup_count is not a number
        vllm_config.additional_config = {
            "ascend_log_config": {"file": {"enable": True, "backup_count": "abc"}},
        }
        for f in self._test_functions():
            with self.subTest(source=f.__name__), self.assertRaises((TypeError, ValueError)):
                f(vllm_config)


class TestRlConfig(TestBase):
    def test_defaults_and_explicit_values(self):
        defaults = RlConfig()
        enabled = RlConfig(
            enabled=True,
            sleep_mode_extra_cleanup=True,
            enable_training_consistency=True,
            enable_batch_invariant=True,
        )

        self.assertFalse(defaults.enabled)
        self.assertFalse(defaults.sleep_mode_extra_cleanup)
        self.assertTrue(enabled.enabled)
        self.assertTrue(enabled.sleep_mode_extra_cleanup)
        self.assertTrue(enabled.enable_training_consistency)
        self.assertTrue(enabled.enable_batch_invariant)

    def test_lax_bool_and_unknown_key(self):
        config = RlConfig(  # type: ignore[arg-type]
            enabled="true", sleep_mode_extra_cleanup="false"
        )

        self.assertTrue(config.enabled)
        self.assertFalse(config.sleep_mode_extra_cleanup)
        with self.assertRaises(ValueError):
            RlConfig(refresh=False)  # type: ignore[call-arg]


class TestQuantizedAllReduceConfig(TestBase):
    """Validate communication settings without initializing the upstream runtime."""

    def test_defaults(self):
        for is_a5, expected_dtype in ((False, "int8"), (True, "mxfp8")):
            with self.subTest(is_a5=is_a5), patch("vllm_ascend.ascend_config.is_950", return_value=is_a5):
                config = QuantizedAllReduceConfig()
                self.assertFalse(config.enable)
                # None means "pick the per-TP int8 default measured on A2".
                self.assertIsNone(config.min_numel)
                self.assertEqual(config.quant_dtype, expected_dtype)
                self.assertEqual(dataclasses.asdict(config)["quant_dtype"], expected_dtype)

    def test_auto_min_numel_accepts_null(self):
        config = QuantizedAllReduceConfig(enable=True, min_numel=None)
        self.assertTrue(config.enable)
        self.assertIsNone(config.min_numel)

    def test_explicit_values_and_lax_bool(self):
        config = QuantizedAllReduceConfig(enable="true", min_numel="2097152")  # type: ignore[arg-type]
        self.assertTrue(config.enable)
        self.assertEqual(config.min_numel, 2097152)

    def test_rejects_unknown_key(self):
        for option in ("min_numels", "enable_pipeline", "pipeline_min_numel", "pipeline_chunks"):
            with self.subTest(option=option), self.assertRaises(ValueError):
                QuantizedAllReduceConfig(**{option: 1})  # type: ignore[arg-type]

    def test_rejects_non_positive_min_numel(self):
        for value in (0, -1):
            with self.subTest(value=value), self.assertRaises(ValueError):
                QuantizedAllReduceConfig(min_numel=value)

    def test_quant_dtype_selection(self):
        for is_a5 in (False, True):
            for quant_dtype in ("int8", "mxfp8"):
                with (
                    self.subTest(is_a5=is_a5, quant_dtype=quant_dtype),
                    patch("vllm_ascend.ascend_config.is_950", return_value=is_a5),
                ):
                    config = QuantizedAllReduceConfig(quant_dtype=quant_dtype)
                    self.assertEqual(config.quant_dtype, quant_dtype)
        for value in ("fp16", "alltoall", "auto"):
            with self.subTest(quant_dtype=value), self.assertRaises(ValueError):
                QuantizedAllReduceConfig(quant_dtype=value)

    def test_mxfp8_requires_a5(self):
        config = QuantizedAllReduceConfig(enable=True, quant_dtype="mxfp8")
        vllm_config = SimpleNamespace(parallel_config=SimpleNamespace(tensor_parallel_size=2))
        with (
            patch("vllm_ascend.ascend_config.is_950", return_value=False),
            self.assertRaisesRegex(ValueError, "requires Atlas A5"),
        ):
            config._validate_preconditions(vllm_config)

    def test_mxfp8_tp_validation(self):
        config = QuantizedAllReduceConfig(enable=True, quant_dtype="mxfp8")
        vllm_config = SimpleNamespace(parallel_config=SimpleNamespace(tensor_parallel_size=1))
        with patch("vllm_ascend.ascend_config.is_950", return_value=True):
            for tp_size in (1, 2, 4, 8):
                vllm_config.parallel_config.tensor_parallel_size = tp_size
                config._validate_preconditions(vllm_config)
            vllm_config.parallel_config.tensor_parallel_size = 3
            with self.assertRaisesRegex(ValueError, "TP=2/4/8"):
                config._validate_preconditions(vllm_config)

    def test_rejects_tp_above_common_limit(self):
        config = QuantizedAllReduceConfig(enable=True, quant_dtype="int8")
        vllm_config = SimpleNamespace(parallel_config=SimpleNamespace(tensor_parallel_size=16))
        with self.assertRaisesRegex(ValueError, "tensor_parallel_size <= 8"):
            config._validate_preconditions(vllm_config)

    def test_accepts_same_tp_sizes_on_a5(self):
        with patch("vllm_ascend.ascend_config.is_950", return_value=True):
            config = QuantizedAllReduceConfig(enable=True)
            self.assertEqual(config.quant_dtype, "mxfp8")
            for tp_size in (1, 2, 4, 8):
                vllm_config = SimpleNamespace(parallel_config=SimpleNamespace(tensor_parallel_size=tp_size))
                config._validate_preconditions(vllm_config)
            vllm_config.parallel_config.tensor_parallel_size = 3
            with self.assertRaisesRegex(ValueError, "TP=2/4/8"):
                config._validate_preconditions(vllm_config)

    def test_disabled_defaults_bypass_tp_validation(self):
        for is_a5 in (False, True):
            with self.subTest(is_a5=is_a5), patch("vllm_ascend.ascend_config.is_950", return_value=is_a5):
                config = QuantizedAllReduceConfig()
                vllm_config = SimpleNamespace(parallel_config=SimpleNamespace(tensor_parallel_size=16))
                config._validate_preconditions(vllm_config)


class TestAscendConfig(TestBase):
    @staticmethod
    def _clean_up_ascend_config(func):
        def wrapper(*args, **kwargs):
            clear_ascend_config()
            clear_enable_sp()
            try:
                func(*args, **kwargs)
            finally:
                clear_ascend_config()
                clear_enable_sp()

        return wrapper

    @staticmethod
    def _make_model_config(
        total_num_attention_heads: int = 32,
        total_num_kv_heads: int = 8,
        is_deepseek_mla: bool = False,
    ):
        return SimpleNamespace(
            is_moe=False,
            is_deepseek_mla=is_deepseek_mla,
            use_mla=is_deepseek_mla,
            enforce_eager=True,
            model_arch_config=SimpleNamespace(total_num_attention_heads=total_num_attention_heads),
            get_total_num_kv_heads=lambda: total_num_kv_heads,
        )

    @staticmethod
    def _make_sparse_li_c8_config(quant_description):
        quant_config = SimpleNamespace(quant_description=quant_description)
        # Use object.__new__ to bypass pydantic dataclass validation; this
        # helper only needs a partial AscendConfig to test sparse-li-c8 layer
        # filtering, not a fully constructed instance.
        config = object.__new__(AscendConfig)
        config.enable_sparse_li_c8 = True
        (
            config._sparse_li_c8_layer_ids,
            config._sparse_li_c8_layer_names,
        ) = AscendConfig._parse_sparse_li_layers_from_quant_config(quant_config, ("INT8_DYNAMIC", "W8A8_MXFP8"))
        config._sparse_li_layer_filter_enabled = AscendConfig._has_sparse_li_layer_config(quant_config)
        return config

    @_clean_up_ascend_config
    @patch("vllm_ascend.platform.NPUPlatform.check_and_update_config")
    def test_oproj_recompute_scheduler_required_only_for_sharding(self, mock_fix_incompatible_config):
        for otp_size, mlp_size in ((0, 0), (1, 0), (2, 0), (8, 0), (0, 1), (1, 1), (0, 2), (1, 2)):
            with self.subTest(otp_size=otp_size, mlp_size=mlp_size):
                clear_ascend_config()
                config = VllmConfig()
                config.model_config.is_moe = True
                config.additional_config = {
                    "finegrained_tp_config": {
                        "oproj_tensor_parallel_size": otp_size,
                        "mlp_tensor_parallel_size": mlp_size,
                    },
                    "scheduler_config": {"recompute_scheduler_enable": False},
                }
                if otp_size > 1 or mlp_size > 1:
                    with self.assertRaisesRegex((AssertionError, ValueError), "recompute_scheduler_enable=true"):
                        init_ascend_config(config)
                else:
                    result = init_ascend_config(config)
                    self.assertFalse(result.scheduler_config.recompute_scheduler_enable)
                    self.assertEqual(result.finegrained_tp_config.oproj_tensor_parallel_size, otp_size)

    def test_sparse_li_c8_layer_filter_uses_indexer_quant_type(self):
        config = self._make_sparse_li_c8_config(
            {
                "model.layers.1.self_attn.indexer.quant_type": "INT8_DYNAMIC",
                "model.layers.2.self_attn.indexer.quant_type": "BF16",
            }
        )

        self.assertTrue(config.is_sparse_li_c8_layer("model.layers.1.self_attn.indexer.k_cache"))
        self.assertFalse(config.is_sparse_li_c8_layer("model.layers.2.self_attn.indexer.k_cache"))

    def test_sparse_li_c8_layer_filter_uses_indexer_wq_b_weight(self):
        config = self._make_sparse_li_c8_config(
            {
                "model.layers.3.self_attn.indexer.wq_b.weight": "W8A8_MXFP8",
                "model.layers.4.self_attn.indexer.wq_b.weight": "W8A8_DYNAMIC",
            }
        )

        self.assertTrue(config.is_sparse_li_c8_layer("model.layers.3.self_attn.indexer.k_cache"))
        self.assertFalse(config.is_sparse_li_c8_layer("model.layers.4.self_attn.indexer.k_cache"))

    def test_sparse_li_c8_without_layer_metadata_applies_to_all_indexers(self):
        config = self._make_sparse_li_c8_config({"indexer_quant_type": "INT8_DYNAMIC"})

        self.assertTrue(config.is_sparse_li_c8_layer("model.layers.1.self_attn.indexer.k_cache"))
        self.assertTrue(config.is_sparse_li_c8_layer("model.layers.2.self_attn.indexer.k_cache"))

    def test_vllm_independent_subconfigs_are_not_required(self):
        config = AscendConfig(sparse_kv_offload_config=SimpleNamespace(enabled=False))

        self.assertEqual(config.kvpp_config.size, 1)
        self.assertFalse(config.xlite_graph_config.enabled)
        self.assertEqual(config.finegrained_tp_config.oproj_tensor_parallel_size, 1)
        self.assertFalse(config.scheduler_config.short_request_first_config.enabled)
        self.assertFalse(config.rl_config.enabled)

    def test_npu_op_timeout_seconds_requires_at_least_one(self):
        sparse_kv_offload_config = SimpleNamespace(enabled=False)
        self.assertEqual(
            AscendConfig(sparse_kv_offload_config=sparse_kv_offload_config).npu_op_timeout_seconds,
            60,
        )
        AscendConfig(sparse_kv_offload_config=sparse_kv_offload_config, npu_op_timeout_seconds=1)
        with self.assertRaises(ValueError):
            AscendConfig(sparse_kv_offload_config=sparse_kv_offload_config, npu_op_timeout_seconds=0)

    def test_eplb_load_collection_phase_defaults_to_all(self):
        self.assertEqual(EplbConfig().load_collection_phase, "all")

    def test_eplb_static_configuration(self):
        self.assertEqual(EplbConfig().mode, "dynamic")
        self.assertEqual(
            EplbConfig(expert_placement_path="  /tmp/deployment.json  ").expert_placement_path,
            "/tmp/deployment.json",
        )
        self.assertEqual(
            EplbConfig(
                mode="static",
                expert_placement_path="deployment.json",
                load_collection_phase="decode",
            ).load_collection_phase,
            "decode",
        )
        # A static config without a placement path is rejected in
        # AscendConfig.derive_and_validate, where --enable-eplb is known.
        invalid_cases: tuple[dict[str, Any], ...] = (
            {"mode": "auto"},
            {"expert_placement_path": ""},
            {"expert_placement_path": "   "},
            {"expert_placement_path": ".json"},
            {"expert_placement_path": "/tmp/.json"},
            {"expert_placement_path": "/tmp/placement.txt"},
        )
        for kwargs in invalid_cases:
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                EplbConfig(**kwargs)

    def test_eplb_load_collection_phase_validation(self):
        self.assertEqual(
            EplbConfig(load_collection_phase="prefill").load_collection_phase,
            "prefill",
        )
        self.assertEqual(
            EplbConfig(load_collection_phase="decode").load_collection_phase,
            "decode",
        )
        with self.assertRaisesRegex(ValueError, "load_collection_phase must be one of"):
            EplbConfig(load_collection_phase="prompt")

    def test_eplb_expert_placement_path_validation(self):
        self.assertIsNone(EplbConfig().expert_placement_path)
        self.assertEqual(
            EplbConfig(expert_placement_path="  /tmp/placement.json  ").expert_placement_path,
            "/tmp/placement.json",
        )
        for invalid_path in ("", "   ", ".json", "/tmp/.json", "/tmp/placement.txt"):
            with self.subTest(path=invalid_path), self.assertRaisesRegex(ValueError, "expert_placement_path"):
                EplbConfig(expert_placement_path=invalid_path)

    def test_stair_config_defaults_and_overrides(self):
        defaults = EplbConfig().stair_config
        config = EplbConfig(stair_config={"rank_transfer_limit": 2, "load_risk_quantile": 0.9})

        self.assertEqual(
            dataclasses.asdict(defaults),
            {
                "load_window_bins": 64,
                "load_risk_quantile": 0.75,
                "relative_balance_threshold": 0.95,
                "absolute_balance_threshold": 0.90,
                "rank_transfer_limit": -1,
                "cross_node_transfer_limit": -1,
                "replica_search_num_stages": 4,
                "replica_search_radius": 8,
                "replica_search_beam_size": 64,
                "placement_search_backtrack_limit": 32,
            },
        )
        self.assertEqual(config.stair_config.rank_transfer_limit, 2)
        self.assertEqual(config.stair_config.z_score, NormalDist().inv_cdf(0.9))

    def test_stair_config_default_factory_and_frozen_contract(self):
        first = EplbConfig().stair_config
        second = EplbConfig().stair_config

        self.assertIsNot(first, second)
        with self.assertRaises(dataclasses.FrozenInstanceError):
            first.load_window_bins = 2

    def test_stair_config_accepts_boundaries(self):
        for value in (
            {"load_window_bins": 2},
            {"load_window_bins": 256},
            {"load_risk_quantile": 0.500001},
            {"load_risk_quantile": 0.999999},
            {"relative_balance_threshold": 0.000001},
            {"relative_balance_threshold": 1},
            {"absolute_balance_threshold": 0.000001},
            {"absolute_balance_threshold": 1},
            {"rank_transfer_limit": 1},
            {"rank_transfer_limit": -1},
            {"cross_node_transfer_limit": 0},
            {"cross_node_transfer_limit": -1},
            {"replica_search_num_stages": 1},
            {"replica_search_num_stages": 8},
            {"replica_search_radius": 0},
            {"replica_search_radius": 32},
            {"replica_search_beam_size": 1},
            {"replica_search_beam_size": 128},
            {"placement_search_backtrack_limit": 0},
            {"placement_search_backtrack_limit": 64},
        ):
            with self.subTest(value=value):
                EplbConfig(stair_config=value)

    def test_stair_config_rejects_invalid_values(self):
        for value in (
            {"load_window_bins": 1},
            {"load_window_bins": 257},
            {"load_risk_quantile": 0.5},
            {"load_risk_quantile": 1},
            {"relative_balance_threshold": 0},
            {"relative_balance_threshold": 1.001},
            {"absolute_balance_threshold": 0},
            {"absolute_balance_threshold": 1.001},
            {"rank_transfer_limit": 0},
            {"cross_node_transfer_limit": -2},
            {"replica_search_num_stages": 0},
            {"replica_search_num_stages": 9},
            {"replica_search_radius": -1},
            {"replica_search_radius": 33},
            {"replica_search_beam_size": 0},
            {"replica_search_beam_size": 129},
            {"placement_search_backtrack_limit": -1},
            {"placement_search_backtrack_limit": 65},
        ):
            with self.subTest(value=value), self.assertRaises(ValueError):
                EplbConfig(stair_config=value)

    def test_stair_config_rejects_boolean_and_non_finite_numbers(self):
        names = dataclasses.asdict(EplbConfig().stair_config)
        for name in names:
            with self.subTest(name=name, value=True), self.assertRaisesRegex(ValueError, "must not be booleans"):
                EplbConfig(stair_config={name: True})
            for value in (math.nan, math.inf, -math.inf):
                with self.subTest(name=name, value=value), self.assertRaises(ValueError):
                    EplbConfig(stair_config={name: value})

    def test_eplb_config_rejects_algorithm_selection(self):
        for algorithm in ("default", "stair"):
            with self.subTest(algorithm=algorithm), self.assertRaises(ValueError):
                EplbConfig(**{"algorithm": algorithm})

    def test_stair_config_rejects_removed_options(self):
        for name in (
            "flash_tree_depth",
            "flash_tree_width",
            "hysteresis_absolute",
            "hysteresis_relative",
            "imbalance_threshold",
            "lpt_max_backtracks",
            "max_load_window_bins",
            "max_candidates_per_layer",
            "max_expert_transfers_per_rank_pair",
            "min_relative_score_improvement",
            "min_absolute_score_improvement",
            "p95_regression_tolerance",
            "risk_quantile",
            "sample_size",
            "score_tie_tolerance",
        ):
            with self.subTest(name=name), self.assertRaises(ValueError):
                EplbConfig(stair_config={name: 0})

    def test_eplb_config_rejects_policy_selection(self):
        for policy in ("default", "stair"):
            with self.subTest(policy=policy), self.assertRaises(ValueError):
                EplbConfig(**{"policy": policy})

    def test_stair_config_rejects_unknown_option(self):
        with self.assertRaises(ValueError):
            EplbConfig(stair_config={"unknown_option": 0})

    def test_stair_config_rejects_internal_policy_controls(self):
        for name in ("z_score", "use_covariance", "hysteresis_enabled"):
            with self.subTest(name=name), self.assertRaises(ValueError):
                EplbConfig(stair_config={name: 0})

    @_clean_up_ascend_config
    @patch("vllm_ascend.platform.NPUPlatform.check_and_update_config")
    def test_init_ascend_config_quantized_all_reduce(self, mock_fix_incompatible_config):
        test_vllm_config = VllmConfig()
        test_vllm_config.additional_config = {"quantized_all_reduce_config": {"enable": True, "min_numel": 2097152}}
        ascend_config = init_ascend_config(test_vllm_config)
        self.assertTrue(ascend_config.quantized_all_reduce_config.enable)
        self.assertEqual(ascend_config.quantized_all_reduce_config.min_numel, 2097152)

    @_clean_up_ascend_config
    @patch("vllm_ascend.platform.NPUPlatform.check_and_update_config")
    def test_init_ascend_config_rejects_mooncake_staging_override(self, mock_fix_incompatible_config):
        test_vllm_config = VllmConfig()
        test_vllm_config.additional_config = {"mooncake_staging_config": {"window_chunks": 8, "bank_count": 2}}
        with self.assertRaisesRegex(ValueError, "mooncake_staging_config"):
            init_ascend_config(test_vllm_config)

    @_clean_up_ascend_config
    @patch("vllm_ascend.platform.NPUPlatform.check_and_update_config")
    def test_init_ascend_config_rejects_bad_quantized_all_reduce(self, mock_fix_incompatible_config):
        test_vllm_config = VllmConfig()
        test_vllm_config.additional_config = {"quantized_all_reduce_config": {"min_numel": 0}}
        with self.assertRaises(ValueError):
            init_ascend_config(test_vllm_config)

    @_clean_up_ascend_config
    @patch("vllm_ascend.platform.NPUPlatform.check_and_update_config")
    @patch("vllm_ascend.ascend_config.is_950", return_value=True)
    def test_quantized_all_reduce_requires_explicit_min_numel_on_a5(self, mock_is_950, mock_fix_incompatible_config):
        # The per-TP gates are A2 measurements; A5 int8 has no calibration, so
        # None must fail at config time instead of silently reusing an A2 gate.
        test_vllm_config = VllmConfig()
        test_vllm_config.parallel_config.tensor_parallel_size = 4
        test_vllm_config.additional_config = {"quantized_all_reduce_config": {"enable": True, "quant_dtype": "int8"}}
        with self.assertRaisesRegex(ValueError, "measured on Atlas A2 only"):
            init_ascend_config(test_vllm_config)

    @_clean_up_ascend_config
    @patch("vllm_ascend.platform.NPUPlatform.check_and_update_config")
    @patch("vllm_ascend.ascend_config.is_950", return_value=True)
    def test_quantized_all_reduce_accepts_explicit_min_numel_on_a5(self, mock_is_950, mock_fix_incompatible_config):
        test_vllm_config = VllmConfig()
        test_vllm_config.parallel_config.tensor_parallel_size = 4
        test_vllm_config.additional_config = {
            "quantized_all_reduce_config": {
                "enable": True,
                "quant_dtype": "int8",
                "min_numel": 16777216,
            }
        }
        ascend_config = init_ascend_config(test_vllm_config)
        self.assertEqual(ascend_config.quantized_all_reduce_config.min_numel, 16777216)

    @_clean_up_ascend_config
    @patch("vllm_ascend.platform.NPUPlatform.check_and_update_config")
    def test_quantized_all_reduce_rejects_unsupported_tp_at_config_time(self, mock_fix_incompatible_config):
        # The TP degree is validated here, not when a parallel group is built:
        # an EP/MC2 group of DP x PCP x TP ranks must never gate the feature.
        test_vllm_config = VllmConfig()
        test_vllm_config.parallel_config.tensor_parallel_size = 16
        test_vllm_config.additional_config = {"quantized_all_reduce_config": {"enable": True}}
        with self.assertRaisesRegex(ValueError, "tensor_parallel_size <= 8"):
            init_ascend_config(test_vllm_config)

    @_clean_up_ascend_config
    @patch("vllm_ascend.platform.NPUPlatform.check_and_update_config")
    def test_quantized_all_reduce_unsupported_tp_ok_when_disabled(self, mock_fix_incompatible_config):
        test_vllm_config = VllmConfig()
        test_vllm_config.parallel_config.tensor_parallel_size = 16
        test_vllm_config.additional_config = {"quantized_all_reduce_config": {"enable": False}}
        ascend_config = init_ascend_config(test_vllm_config)
        self.assertFalse(ascend_config.quantized_all_reduce_config.enable)

    @_clean_up_ascend_config
    @patch("vllm_ascend.platform.NPUPlatform.check_and_update_config")
    def test_quantized_all_reduce_disabled_with_flashcomm1_sp(self, mock_fix_incompatible_config):
        # SP replaces TP all-reduce with all-gather/reduce-scatter, so the int8
        # all-reduce wrapper would never be invoked. Warn and disable it.
        test_vllm_config = VllmConfig()
        test_vllm_config.parallel_config.tensor_parallel_size = 4
        test_vllm_config.parallel_config.data_parallel_size = 2
        test_vllm_config.parallel_config.enable_expert_parallel = True
        test_vllm_config.additional_config = {
            "enable_flashcomm1": True,
            "quantized_all_reduce_config": {"enable": True},
        }
        with patch("vllm_ascend.ascend_config.logger.warning_once") as mock_warning:
            ascend_config = init_ascend_config(test_vllm_config)
        self.assertFalse(ascend_config.quantized_all_reduce_config.enable)
        self.assertTrue(any("FlashComm1/SP" in str(call) for call in mock_warning.call_args_list))

    @_clean_up_ascend_config
    @patch("vllm_ascend.platform.NPUPlatform.check_and_update_config")
    def test_init_ascend_config_without_additional_config(self, mock_fix_incompatible_config):
        test_vllm_config = VllmConfig()
        # No additional config given, check the default value here.
        ascend_config = init_ascend_config(test_vllm_config)
        self.assertFalse(ascend_config.multistream_overlap_shared_expert)
        self.assertEqual(ascend_config.weight_nz_mode, 1)
        # 0 = let the MegaMoe operator auto-compute the receive capacity.
        self.assertEqual(ascend_config.mega_moe_max_tokens, 0)

        ascend_compilation_config = ascend_config.ascend_compilation_config
        self.assertTrue(ascend_compilation_config.fuse_norm_quant)

        ascend_fusion_config = ascend_config.ascend_fusion_config
        self.assertTrue(ascend_fusion_config.fusion_ops_gmmswigluquant)
        self.assertFalse(ascend_config.rl_config.enabled)
        self.assertEqual(ascend_config.fp8_mode, "mxfp8")

    @_clean_up_ascend_config
    @patch("vllm_ascend.platform.NPUPlatform.check_and_update_config")
    def test_init_ascend_config_accepts_native_fp8_mode(self, mock_fix_incompatible_config):
        test_vllm_config = VllmConfig()
        test_vllm_config.additional_config = {"fp8_mode": "native"}
        ascend_config = init_ascend_config(test_vllm_config)
        self.assertEqual(ascend_config.fp8_mode, "native")

    @_clean_up_ascend_config
    @patch("vllm_ascend.ascend_config.logger")
    @patch("vllm_ascend.platform.NPUPlatform.check_and_update_config")
    def test_init_ascend_config_warns_unsupported_prefill_backend(self, mock_fix_incompatible_config, mock_logger):
        # Upstream EngineArgs injects --gdn-prefill-backend / --kda-prefill-backend
        # into additional_config. Only the 'triton' value (FLA kernels run via
        # triton-ascend) exists on Ascend, so CUDA-only values must be stripped
        # with a warning instead of being rejected as typos by extra="forbid".
        test_vllm_config = VllmConfig()
        test_vllm_config.additional_config = {
            "gdn_prefill_backend": "flashinfer",
            "kda_prefill_backend": "flashkda",
        }
        # extra="forbid" would raise if the injected keys reached AscendConfig.
        ascend_config = init_ascend_config(test_vllm_config)
        self.assertIsNotNone(ascend_config)

        prefill_warnings = [
            call for call in mock_logger.warning_once.call_args_list if "does not support" in str(call.args[0])
        ]
        warned_text = " ".join(str(call.args) for call in prefill_warnings)
        self.assertIn("gdn_prefill_backend", warned_text)
        self.assertIn("flashinfer", warned_text)
        self.assertIn("kda_prefill_backend", warned_text)
        self.assertIn("flashkda", warned_text)

    @_clean_up_ascend_config
    @patch("vllm_ascend.ascend_config.logger")
    @patch("vllm_ascend.platform.NPUPlatform.check_and_update_config")
    def test_init_ascend_config_silent_triton_prefill_backend(self, mock_fix_incompatible_config, mock_logger):
        # 'triton'/'auto' are the Ascend-supported values; they are stripped
        # silently (equivalent to the default) without any warning.
        test_vllm_config = VllmConfig()
        test_vllm_config.additional_config = {
            "gdn_prefill_backend": "triton",
            "kda_prefill_backend": "auto",
        }
        ascend_config = init_ascend_config(test_vllm_config)
        self.assertIsNotNone(ascend_config)

        prefill_warnings = [
            call for call in mock_logger.warning_once.call_args_list if "does not support" in str(call.args[0])
        ]
        self.assertEqual(prefill_warnings, [])

    @_clean_up_ascend_config
    @patch("vllm_ascend.ascend_config.logger")
    @patch("vllm_ascend.platform.NPUPlatform.check_and_update_config")
    def test_init_ascend_config_without_prefill_backend_keys(self, mock_fix_incompatible_config, mock_logger):
        # Without the injected keys, initialization succeeds and emits no
        # "does not support" warning.
        test_vllm_config = VllmConfig()
        test_vllm_config.additional_config = {"mega_moe_max_tokens": 65536}
        ascend_config = init_ascend_config(test_vllm_config)
        self.assertIsNotNone(ascend_config)

        prefill_warnings = [
            call for call in mock_logger.warning_once.call_args_list if "does not support" in str(call.args[0])
        ]
        self.assertEqual(prefill_warnings, [])

    @_clean_up_ascend_config
    @patch("vllm_ascend.platform.NPUPlatform.check_and_update_config")
    def test_rl_config_enabled_applies_runtime_defaults(self, mock_fix_incompatible_config):
        test_vllm_config = VllmConfig()
        test_vllm_config.additional_config = {"rl_config": {"enabled": True}}
        with patch.dict(os.environ, {}, clear=True):
            ascend_config = init_ascend_config(test_vllm_config)

            self.assertTrue(ascend_config.rl_config.enabled)
            self.assertEqual(ascend_config.weight_nz_mode, 0)
            self.assertNotIn("VLLM_ASCEND_ENABLE_NZ", os.environ)
            self.assertEqual(os.environ["VLLM_SERVER_DEV_MODE"], "1")

    @_clean_up_ascend_config
    @patch("vllm_ascend.platform.NPUPlatform.check_and_update_config")
    def test_rl_config_enabled_refreshes_cached_config(self, mock_fix_incompatible_config):
        test_vllm_config = VllmConfig()
        test_vllm_config.additional_config = {"rl_config": {"enabled": True}}

        self.assertIsNot(init_ascend_config(test_vllm_config), init_ascend_config(test_vllm_config))

    @_clean_up_ascend_config
    @patch("vllm_ascend.platform.NPUPlatform.check_and_update_config")
    def test_init_ascend_config_with_additional_config(self, mock_fix_incompatible_config):
        test_vllm_config = VllmConfig()
        test_vllm_config.parallel_config.enable_eplb = True
        test_vllm_config.additional_config = {
            "ascend_compilation_config": {
                "fuse_norm_quant": False,
            },
            "ascend_fusion_config": {
                "fusion_ops_gmmswigluquant": False,
            },
            "multistream_overlap_shared_expert": True,
            "enable_force_eplb": True,
            "eplb_config": {"load_collection_phase": "decode"},
            "refresh": True,
            "xlite_graph_config": {"enabled": False, "full_mode": True},
            "finegrained_tp_config": {"lmhead_tensor_parallel_size": "0"},
            "mega_moe_max_tokens": 32768,
        }
        ascend_config = init_ascend_config(test_vllm_config)
        self.assertEqual(ascend_config.eplb_config.load_collection_phase, "decode")
        self.assertTrue(ascend_config.multistream_overlap_shared_expert)
        self.assertTrue(ascend_config.enable_force_eplb)
        self.assertEqual(ascend_config.mega_moe_max_tokens, 32768)

        ascend_compilation_config = ascend_config.ascend_compilation_config
        self.assertFalse(ascend_compilation_config.fuse_norm_quant)
        self.assertTrue(ascend_compilation_config.enable_npugraph_ex)
        self.assertFalse(ascend_compilation_config.enable_static_kernel)

        ascend_fusion_config = ascend_config.ascend_fusion_config
        self.assertFalse(ascend_fusion_config.fusion_ops_gmmswigluquant)
        self.assertTrue(ascend_config.xlite_graph_config.full_mode)
        self.assertEqual(ascend_config.finegrained_tp_config.lmhead_tensor_parallel_size, 0)

    @_clean_up_ascend_config
    @patch("vllm_ascend.platform.NPUPlatform.check_and_update_config")
    def test_init_ascend_config_accepts_synthetic_rank_skew(self, mock_fix_incompatible_config):
        config = VllmConfig()
        config.model_config.is_moe = True
        config.parallel_config.enable_expert_parallel = True
        config.additional_config = {"enable_force_eplb": True, "force_eplb_peak_to_mean": 1.5}

        self.assertEqual(init_ascend_config(config).force_eplb_peak_to_mean, 1.5)

    @_clean_up_ascend_config
    @patch("vllm_ascend.platform.NPUPlatform.check_and_update_config")
    def test_init_ascend_config_rejects_invalid_synthetic_rank_skew(self, mock_fix_incompatible_config):
        config = VllmConfig()
        for value in (0.9, float("inf"), float("nan"), "1.5", True):
            with self.subTest(value=value), self.assertRaisesRegex(ValueError, "force_eplb_peak_to_mean"):
                config.additional_config = {"enable_force_eplb": True, "force_eplb_peak_to_mean": value}
                init_ascend_config(config)

        config.additional_config = {"force_eplb_peak_to_mean": 1.5}
        with self.assertRaisesRegex(ValueError, "requires enable_force_eplb=true"):
            init_ascend_config(config)

        config.model_config.is_moe = True
        config.parallel_config.enable_expert_parallel = True
        config.parallel_config.enable_eplb = True
        config.additional_config["enable_force_eplb"] = True
        with self.assertRaisesRegex(ValueError, "requires linear expert placement without EPLB"):
            init_ascend_config(config)

    @_clean_up_ascend_config
    @patch("vllm_ascend.platform.NPUPlatform.check_and_update_config")
    def test_enable_force_eplb_logs_production_warning(self, mock_fix_incompatible_config):
        test_vllm_config = VllmConfig()
        test_vllm_config.additional_config = {"enable_force_eplb": True}
        with patch("vllm_ascend.ascend_config.logger") as mock_logger:
            ascend_config = init_ascend_config(test_vllm_config)

        self.assertTrue(ascend_config.enable_force_eplb)
        warnings = [str(call.args[0]) for call in mock_logger.warning.call_args_list]
        self.assertTrue(
            any("must not be used in production" in message for message in warnings),
            f"expected a production warning, got {warnings}",
        )

    def test_invalid_options_rejected_at_construction(self):
        for options, message in (
            ({"mega_moe_max_tokens": -1}, "mega_moe_max_tokens must be a non-negative integer"),
            ({"enable_fused_mc2": 4}, "enable_fused_mc2 must be one of"),
            (
                {"mlapo_keep_prefill_weights": True, "enable_mlapo": False},
                "mlapo_keep_prefill_weights=True requires enable_mlapo=True",
            ),
        ):
            with self.subTest(options=options), self.assertRaisesRegex(ValueError, message):
                AscendConfig(sparse_kv_offload_config=SparseKVOffloadConfig(), **options)

    @_clean_up_ascend_config
    @patch("vllm_ascend.platform.NPUPlatform.check_and_update_config")
    def test_mlapo_keep_prefill_weights_requires_mla_model(self, _check_config):
        config = VllmConfig()
        config.additional_config = {"mlapo_keep_prefill_weights": True}
        config.model_config = self._make_model_config(is_deepseek_mla=False)
        with self.assertRaisesRegex(ValueError, "only supported for MLA models"):
            init_ascend_config(config)

        config.model_config = self._make_model_config(is_deepseek_mla=True)
        self.assertTrue(init_ascend_config(config).mlapo_keep_prefill_weights)

    @_clean_up_ascend_config
    @patch("vllm_ascend.platform.NPUPlatform.check_and_update_config")
    def test_kv_transfer_tp_checked_before_ratio_derivation(self, _check_config):
        config = VllmConfig()
        config.model_config = self._make_model_config()
        config.kv_transfer_config = KVTransferConfig(
            kv_connector="MooncakeConnectorV2",
            kv_role="kv_consumer",
            kv_connector_extra_config={"prefill": {"tp_size": 2}, "decode": {"tp_size": 0}},
        )
        with self.assertRaisesRegex(ValueError, "conflicting tensor parallel size"):
            init_ascend_config(config)

        extra = config.kv_transfer_config.kv_connector_extra_config
        extra["decode"]["tp_size"] = 1
        extra["prefill"]["tp_size"] = 0
        with self.assertRaisesRegex(ValueError, "TP sizes must be positive"):
            init_ascend_config(config)

        extra["prefill"]["tp_size"] = 2
        self.assertEqual(init_ascend_config(config).pd_tp_ratio, 2)

        # A cache hit must still reject a mismatched local TP size.
        extra["decode"]["tp_size"] = 2
        with self.assertRaisesRegex(ValueError, "conflicting tensor parallel size"):
            init_ascend_config(config)

    @_clean_up_ascend_config
    @patch("vllm_ascend.platform.NPUPlatform.check_and_update_config")
    def test_init_ascend_config_with_nested_scheduler_config(self, mock_fix_incompatible_config):
        test_vllm_config = VllmConfig()
        test_vllm_config.additional_config = {
            "scheduler_config": {
                "enable_balance_scheduling": True,
                "recompute_scheduler_enable": True,
                "short_request_first_config": {"enabled": True, "threshold": 512},
            }
        }

        scheduler_config = init_ascend_config(test_vllm_config).scheduler_config

        self.assertTrue(scheduler_config.enable_balance_scheduling)
        self.assertTrue(scheduler_config.recompute_scheduler_enable)
        self.assertTrue(scheduler_config.short_request_first_config.enabled)
        self.assertEqual(scheduler_config.short_request_first_config.threshold, 512)

    @_clean_up_ascend_config
    @patch("vllm_ascend.platform.NPUPlatform.check_and_update_config")
    def test_init_ascend_config_with_legacy_scheduler_keys(self, mock_fix_incompatible_config):
        test_vllm_config = VllmConfig()
        test_vllm_config.additional_config = {
            "recompute_scheduler_enable": "false",
            "short_request_first_config": {"enabled": "true", "threshold": "512"},
            "batch_job_sched_config": {"enabled": "false"},
        }

        scheduler_config = init_ascend_config(test_vllm_config).scheduler_config

        self.assertFalse(scheduler_config.recompute_scheduler_enable)
        self.assertTrue(scheduler_config.short_request_first_config.enabled)
        self.assertEqual(scheduler_config.short_request_first_config.threshold, 512)
        self.assertFalse(scheduler_config.batch_job_sched_config.enabled)

    @_clean_up_ascend_config
    @patch("vllm_ascend.platform.NPUPlatform.check_and_update_config")
    def test_init_ascend_config_resolves_npugraph_ex(self, mock_fix_incompatible_config):
        for breakable in (False, True):
            with (
                self.subTest(breakable=breakable),
                patch.dict(os.environ, {"VLLM_USE_BREAKABLE_CUDAGRAPH": str(int(breakable))}),
            ):
                test_vllm_config = VllmConfig()
                test_vllm_config.additional_config = {
                    "ascend_compilation_config": {"enable_npugraph_ex": True, "enable_static_kernel": True},
                    "refresh": True,
                }
                ascend_compilation_config = init_ascend_config(test_vllm_config).ascend_compilation_config
                self.assertEqual(ascend_compilation_config.enable_npugraph_ex, not breakable)
                self.assertTrue(ascend_compilation_config.enable_static_kernel)
                self.assertTrue(ascend_compilation_config.enable_super_kernel)

    @_clean_up_ascend_config
    @patch("vllm_ascend.platform.NPUPlatform.check_and_update_config")
    def test_init_ascend_config_super_kernel_explicit_disable(self, mock_fix_incompatible_config):
        test_vllm_config = VllmConfig()
        test_vllm_config.additional_config = {
            "ascend_compilation_config": {
                "enable_npugraph_ex": True,
                "enable_static_kernel": True,
                "enable_super_kernel": False,
            },
            "refresh": True,
        }
        ascend_compilation_config = init_ascend_config(test_vllm_config).ascend_compilation_config
        self.assertTrue(ascend_compilation_config.enable_static_kernel)
        self.assertFalse(ascend_compilation_config.enable_super_kernel)

    @patch(
        "vllm_ascend.device.hardware_profile.get_current_hardware_profile",
        return_value=get_hardware_profile(AscendDeviceType.A3),
    )
    def test_ascend_compilation_config_super_kernel_defaults_to_static_kernel(self, _mock_profile):
        cfg = AscendCompilationConfig(enable_static_kernel=True)
        self.assertTrue(cfg.enable_static_kernel)
        self.assertTrue(cfg.enable_super_kernel)

        cfg = AscendCompilationConfig(enable_static_kernel=False)
        self.assertFalse(cfg.enable_static_kernel)
        self.assertFalse(cfg.enable_super_kernel)

        cfg = AscendCompilationConfig(enable_static_kernel=True, enable_super_kernel=False)
        self.assertTrue(cfg.enable_static_kernel)
        self.assertFalse(cfg.enable_super_kernel)

        cfg = AscendCompilationConfig(enable_static_kernel="true")
        self.assertTrue(cfg.enable_super_kernel)

        cfg = AscendCompilationConfig()
        self.assertFalse(cfg.enable_static_kernel)
        self.assertFalse(cfg.enable_super_kernel)

    @patch(
        "vllm_ascend.device.hardware_profile.get_current_hardware_profile",
        return_value=get_hardware_profile(AscendDeviceType.A3),
    )
    def test_ascend_compilation_config_rejects_super_kernel_without_static_kernel(self, _mock_profile):
        with self.assertRaisesRegex(ValueError, "Super kernel generation requires static kernel to be enabled"):
            AscendCompilationConfig(enable_static_kernel=False, enable_super_kernel=True)

    @_clean_up_ascend_config
    @patch("vllm_ascend.platform.NPUPlatform.check_and_update_config")
    def test_init_ascend_config_mooncake_c8_kv_cache_role_matrix(self, mock_fix_incompatible_config):
        """Mooncake C8 KV cache: which connector/role/model combinations pass.

        Plain Mooncake V1 (directly or via MultiConnector) with a latent-MLA
        model is rejected for every role; the layerwise connector and an MHA
        model are allowed.
        """
        multi_connector_consumer = dict(
            kv_connector="MultiConnector",
            kv_role="kv_consumer",
            kv_connector_extra_config={
                "connectors": [
                    {
                        "kv_connector": "MooncakeConnectorV1",
                        "kv_role": "kv_consumer",
                    }
                ]
            },
        )
        cases = [
            ("mooncake_v1_consumer", dict(kv_connector="MooncakeConnectorV1", kv_role="kv_consumer"), None, True),
            ("multi_connector_consumer", multi_connector_consumer, None, True),
            ("producer", dict(kv_connector="MooncakeConnectorV1", kv_role="kv_producer"), None, True),
            ("both_role", dict(kv_connector="MooncakeConnectorV1", kv_role="kv_both"), None, True),
            (
                "layerwise_consumer_allowed",
                dict(kv_connector="MooncakeLayerwiseConnector", kv_role="kv_consumer"),
                None,
                False,
            ),
            ("mha_consumer_allowed", dict(kv_connector="MooncakeConnectorV1", kv_role="kv_consumer"), (8, 8), False),
        ]
        for name, connector_kwargs, mha_heads, expect_reject in cases:
            with self.subTest(case=name):
                test_vllm_config = VllmConfig()
                test_vllm_config.kv_transfer_config = KVTransferConfig(**connector_kwargs)
                test_vllm_config.quant_config = SimpleNamespace(enable_c8_quant=True)
                if mha_heads is not None:
                    test_vllm_config.model_config = self._make_model_config(
                        total_num_attention_heads=mha_heads[0],
                        total_num_kv_heads=mha_heads[1],
                    )
                else:
                    test_vllm_config.model_config = self._make_model_config()
                if expect_reject:
                    with self.assertRaisesRegex(ValueError, "does not support C8 KV cache quantization"):
                        init_ascend_config(test_vllm_config)
                else:
                    self.assertIsNotNone(init_ascend_config(test_vllm_config))

    @_clean_up_ascend_config
    @patch("vllm_ascend.ascend_config.logger.warning")
    @patch(
        "vllm_ascend.device.hardware_profile.get_current_hardware_profile",
        return_value=get_hardware_profile(AscendDeviceType._310P),
    )
    @patch("vllm_ascend.platform.NPUPlatform.check_and_update_config")
    def test_init_ascend_config_disable_npugraph_ex_on_310p(
        self, mock_fix_incompatible_config, mock_hardware_profile, mock_warning
    ):
        test_vllm_config = VllmConfig()
        test_vllm_config.additional_config = {
            "ascend_compilation_config": {"enable_npugraph_ex": True, "enable_static_kernel": True},
            "refresh": True,
        }

        ascend_compilation_config = init_ascend_config(test_vllm_config).ascend_compilation_config

        self.assertFalse(ascend_compilation_config.enable_npugraph_ex)
        self.assertFalse(ascend_compilation_config.enable_static_kernel)
        self.assertFalse(ascend_compilation_config.enable_super_kernel)
        warning_messages = [call.args[0] for call in mock_warning.call_args_list]
        self.assertIn("Disabling npugraph_ex for the current hardware profile.", warning_messages)
        self.assertIn("Disabling static kernel compilation for the current hardware profile.", warning_messages)
        self.assertIn("Disabling SuperKernel for the current hardware profile.", warning_messages)

    @_clean_up_ascend_config
    @patch("vllm_ascend.platform.NPUPlatform.check_and_update_config")
    def test_msmonitor_daemon_uses_additional_config(self, mock_fix_incompatible_config):
        test_vllm_config = VllmConfig()
        test_vllm_config.additional_config = {"msmonitor_use_daemon": True}

        ascend_config = init_ascend_config(test_vllm_config)

        self.assertTrue(ascend_config.msmonitor_use_daemon)

    @_clean_up_ascend_config
    @patch("vllm_ascend.platform.NPUPlatform.check_and_update_config")
    def test_torch_npu_profiler_with_stack_defaults_off(self, mock_fix_incompatible_config):
        test_vllm_config = VllmConfig()

        ascend_config = init_ascend_config(test_vllm_config)

        self.assertFalse(ascend_config.torch_npu_profiler_with_stack)

    @_clean_up_ascend_config
    @patch("vllm_ascend.platform.NPUPlatform.check_and_update_config")
    def test_torch_npu_profiler_with_stack_uses_additional_config(self, mock_fix_incompatible_config):
        test_vllm_config = VllmConfig()
        test_vllm_config.additional_config = {"torch_npu_profiler_with_stack": True}

        ascend_config = init_ascend_config(test_vllm_config)

        self.assertTrue(ascend_config.torch_npu_profiler_with_stack)

    @_clean_up_ascend_config
    @patch("vllm_ascend.platform.NPUPlatform.check_and_update_config")
    def test_sequence_parallel_and_shared_expert_dp_are_independent(self, mock_check_and_update_config):
        for use_sequence_parallel_moe, enable_shared_expert_dp in (
            (False, False),
            (True, False),
            (False, True),
            (True, True),
        ):
            with self.subTest(
                use_sequence_parallel_moe=use_sequence_parallel_moe,
                enable_shared_expert_dp=enable_shared_expert_dp,
            ):
                clear_ascend_config()
                clear_enable_sp()
                test_vllm_config = VllmConfig()
                test_vllm_config.parallel_config.tensor_parallel_size = 2
                test_vllm_config.parallel_config.data_parallel_size = 2
                test_vllm_config.parallel_config.enable_expert_parallel = True
                test_vllm_config.parallel_config.all2all_backend = (
                    "allgather_reducescatter" if use_sequence_parallel_moe else "flashinfer_all2allv"
                )
                test_vllm_config.additional_config = {
                    "enable_shared_expert_dp": enable_shared_expert_dp,
                    # Keep the explicitly assigned all2all_backend: without an
                    # explicit flashcomm switch, derive_and_validate forces
                    # flashinfer_all2allv and would clobber the SP setup above.
                    "enable_flashcomm1": True,
                }

                ascend_config = init_ascend_config(test_vllm_config)

                self.assertEqual(enable_sp(test_vllm_config), use_sequence_parallel_moe)
                self.assertEqual(ascend_config.enable_shared_expert_dp, enable_shared_expert_dp)
                self.assertEqual(shared_expert_dp_enabled(), enable_shared_expert_dp)

    @_clean_up_ascend_config
    @patch("vllm_ascend.platform.NPUPlatform.check_and_update_config")
    def test_get_ascend_config(self, mock_fix_incompatible_config):
        test_vllm_config = VllmConfig()
        ascend_config = init_ascend_config(test_vllm_config)
        self.assertEqual(get_ascend_config(), ascend_config)

    @_clean_up_ascend_config
    def test_get_ascend_config_without_init(self):
        with self.assertRaises(RuntimeError):
            get_ascend_config()

    @_clean_up_ascend_config
    @patch("vllm_ascend.platform.NPUPlatform.check_and_update_config")
    def test_clear_ascend_config(self, mock_fix_incompatible_config):
        test_vllm_config = VllmConfig()
        ascend_config = init_ascend_config(test_vllm_config)
        self.assertEqual(get_ascend_config(), ascend_config)
        clear_ascend_config()
        with self.assertRaises(RuntimeError):
            get_ascend_config()

    @_clean_up_ascend_config
    @patch("vllm_ascend.platform.NPUPlatform.check_and_update_config")
    def test_init_ascend_config_with_dump_config_materializes_fixed_file(self, mock_fix_incompatible_config):
        test_vllm_config = VllmConfig()
        dump_config = {"task": "tensor", "level": "L1", "dump_path": "/tmp/msprobe_dump"}
        test_vllm_config.additional_config = {"dump_config": dump_config}

        ascend_config = init_ascend_config(test_vllm_config)
        self.assertIsNotNone(ascend_config.dump_config_path)
        assert ascend_config.dump_config_path is not None
        expected_path = os.path.join(os.getcwd(), ".vllm_ascend", "msprobe", "msprobe_dump_config.json")
        self.assertEqual(ascend_config.dump_config_path, expected_path)
        self.assertTrue(os.path.exists(ascend_config.dump_config_path))
        with open(ascend_config.dump_config_path, encoding="utf-8") as file:
            persisted = json.load(file)
        self.assertEqual(persisted, dump_config)

    @_clean_up_ascend_config
    @patch("vllm_ascend.platform.NPUPlatform.check_and_update_config")
    def test_init_ascend_config_dump_config_and_path_conflict(self, mock_fix_incompatible_config):
        test_vllm_config = VllmConfig()
        test_vllm_config.additional_config = {"dump_config_path": "/tmp/config.json", "dump_config": {"task": "tensor"}}
        with self.assertRaises(ValueError):
            init_ascend_config(test_vllm_config)

    @_clean_up_ascend_config
    @patch("vllm_ascend.platform.NPUPlatform.check_and_update_config")
    def test_init_ascend_config_dump_config_type_validation(self, mock_fix_incompatible_config):
        test_vllm_config = VllmConfig()
        test_vllm_config.additional_config = {"dump_config": "/tmp/config.json"}
        with self.assertRaises(ValueError):
            init_ascend_config(test_vllm_config)

    @_clean_up_ascend_config
    @patch("vllm_ascend.platform.NPUPlatform.check_and_update_config")
    def test_init_ascend_config_recreates_for_new_vllm_config(self, mock_fix_incompatible_config):
        first_vllm_config = VllmConfig()
        first_vllm_config.additional_config = {
            "ascend_compilation_config": {
                "enable_npugraph_ex": False,
            },
        }
        first_ascend_config = init_ascend_config(first_vllm_config)
        self.assertFalse(first_ascend_config.ascend_compilation_config.enable_npugraph_ex)

        second_vllm_config = VllmConfig()
        second_ascend_config = init_ascend_config(second_vllm_config)
        self.assertIsNot(first_ascend_config, second_ascend_config)
        self.assertTrue(second_ascend_config.ascend_compilation_config.enable_npugraph_ex)


class TestShortRequestFirstConfig(TestBase):
    def test_default_is_disabled(self):
        cfg = ShortRequestFirstConfig()
        self.assertFalse(cfg.enabled)
        self.assertEqual(cfg.short_queue_policy, "fcfs")
        self.assertEqual(cfg.threshold, 256)
        self.assertEqual(cfg.long_max_wait_ms, 0.0)

    def test_explicit_config(self):
        cfg = ShortRequestFirstConfig(
            **{
                "enabled": True,
                "threshold": 512,
                "long_max_wait_ms": 2000,
                "short_queue_policy": "sjf",
            }
        )
        self.assertTrue(cfg.enabled)
        self.assertEqual(cfg.short_queue_policy, "sjf")
        self.assertEqual(cfg.threshold, 512)
        self.assertEqual(cfg.long_max_wait_ms, 2000.0)

    def test_unknown_key_rejected(self):
        with self.assertRaises(ValueError):
            ShortRequestFirstConfig(**{"foo": 1})

    def test_validation_rejects_out_of_range(self):
        with self.assertRaisesRegex(ValueError, "short_queue_policy"):
            ShortRequestFirstConfig(**{"short_queue_policy": "priority"})
        with self.assertRaises(ValueError):
            ShortRequestFirstConfig(**{"long_token_reservation": 1.5})
        with self.assertRaises(ValueError):
            ShortRequestFirstConfig(**{"threshold": -1})
        with self.assertRaises(ValueError):
            ShortRequestFirstConfig(**{"long_max_wait_ms": -1})


class TestSparseKVOffloadConfig(TestBase):
    @patch("vllm_ascend.ascend_config.is_950", return_value=True)
    def test_950_rejects_sparse_offload(self, mock_is_950):
        for keep_device_kv_cache in (False, True):
            for use_fused_overlap in (False, True):
                with (
                    self.subTest(keep_device_kv_cache=keep_device_kv_cache, use_fused_overlap=use_fused_overlap),
                    self.assertRaisesRegex(ValueError, "not supported on 950PR&950DT Products"),
                ):
                    SparseKVOffloadConfig.from_additional_config(
                        SimpleNamespace(speculative_config=None),
                        {
                            "enabled": True,
                            "keep_device_kv_cache": keep_device_kv_cache,
                            "use_fused_overlap": use_fused_overlap,
                        },
                    )
        mock_is_950.assert_called()

    @patch("vllm_ascend.ascend_config.is_950", return_value=True)
    def test_a5_allows_sparse_offload_disabled(self, mock_is_950):
        config = SparseKVOffloadConfig.from_additional_config(SimpleNamespace(speculative_config=None), {})
        self.assertFalse(config.enabled)
        mock_is_950.assert_not_called()

    def test_preempt_offload_is_mutually_exclusive(self):
        for multi_connector in (False, True):
            transfer_config = KVTransferConfig(
                kv_connector="MultiConnector" if multi_connector else "PreemptOffloadConnector",
                kv_role="kv_consumer",
                kv_connector_extra_config={
                    "connectors": [
                        {"kv_connector": "SfaRemoteD2HConnector", "kv_role": "kv_consumer"},
                        {"kv_connector": "PreemptOffloadConnector", "kv_role": "kv_consumer"},
                    ]
                }
                if multi_connector
                else {},
            )
            vllm_config = SimpleNamespace(kv_transfer_config=transfer_config, speculative_config=None)
            for keep_device_kv_cache in (False, True):
                with (
                    self.subTest(multi_connector=multi_connector, keep_device_kv_cache=keep_device_kv_cache),
                    self.assertRaisesRegex(ValueError, "cannot be combined with PreemptOffloadConnector"),
                ):
                    SparseKVOffloadConfig.from_additional_config(
                        vllm_config, {"enabled": True, "keep_device_kv_cache": keep_device_kv_cache}
                    )
            # Preempt offload alone remains supported.
            self.assertFalse(SparseKVOffloadConfig.from_additional_config(vllm_config, {}).enabled)

    def test_topk_buffer_default_is_unset(self):
        self.assertEqual(SparseKVOffloadConfig().topk_buffer_size, -1)

    def test_topk_buffer_auto_size_and_explicit_override(self):
        for draft_tokens in (0, 1, 3, 8):
            vllm_config = SimpleNamespace(
                speculative_config=(SimpleNamespace(num_speculative_tokens=draft_tokens) if draft_tokens else None)
            )
            for user_config in ({}, {"topk_buffer_size": -1}, {"topk_buffer_size": "-1"}):
                with self.subTest(draft_tokens=draft_tokens, user_config=user_config):
                    config = SparseKVOffloadConfig.from_additional_config(vllm_config, user_config)
                    self.assertEqual(config.topk_buffer_size, (1 + draft_tokens) * 2048)
            config = SparseKVOffloadConfig.from_additional_config(vllm_config, {"topk_buffer_size": 4096})
            self.assertEqual(config.topk_buffer_size, 4096)

    def test_topk_buffer_rejects_other_nonpositive_sizes(self):
        for size in (0, -2):
            with self.subTest(size=size), self.assertRaises(ValueError):
                SparseKVOffloadConfig(topk_buffer_size=size)

    def test_default_operator_selection_requires_enabled_offload(self):
        self.assertFalse(SparseKVOffloadConfig().use_fused_copy_sfa)
        config = SparseKVOffloadConfig(enabled=True)
        self.assertTrue(config.use_fused_copy_sfa)
        self.assertFalse(config.use_fused_overlap)

    def test_overlap_selects_alternative_operator(self):
        config = SparseKVOffloadConfig(enabled=True, use_fused_overlap=True)
        self.assertTrue(config.use_fused_overlap)
        self.assertFalse(config.use_fused_copy_sfa)

    def test_disabled_string_false_does_not_enter_enabled_path(self):
        config = SparseKVOffloadConfig.from_additional_config(SimpleNamespace(), {"enabled": "false"})

        self.assertFalse(config.enabled)

    def test_enabled_fields_are_typed_before_consumption(self):
        vllm_config = SimpleNamespace(
            model_config=SimpleNamespace(hf_text_config=SimpleNamespace(index_topk=128)),
            parallel_config=SimpleNamespace(
                prefill_context_parallel_size=1,
                decode_context_parallel_size=1,
                pipeline_parallel_size=1,
            ),
            kv_transfer_config=KVTransferConfig(kv_connector="SfaRemoteD2HConnector", kv_role="kv_consumer"),
        )

        config = SparseKVOffloadConfig.from_additional_config(
            vllm_config,
            {
                "enabled": "true",
                "topk_buffer_size": "256",
                "dram_size_per_dp_GB": "64",
                "keep_device_kv_cache": "false",
                "use_fused_overlap": "true",
            },
        )

        self.assertTrue(config.enabled)
        self.assertEqual(config.topk_buffer_size, 256)
        self.assertEqual(config.dram_size_per_dp_GB, 64)
        self.assertFalse(config.keep_device_kv_cache)
        self.assertTrue(config.use_fused_overlap)

    def test_v2_decode_offload_allows_p_side_pp(self):
        vllm_config = SimpleNamespace(
            model_config=SimpleNamespace(hf_text_config=SimpleNamespace(index_topk=128)),
            parallel_config=SimpleNamespace(
                prefill_context_parallel_size=1,
                decode_context_parallel_size=1,
                pipeline_parallel_size=1,
            ),
            kv_transfer_config=KVTransferConfig(kv_connector="SfaRemoteD2HConnector", kv_role="kv_consumer"),
            speculative_config=None,
        )

        config = SparseKVOffloadConfig.from_additional_config(vllm_config, {"enabled": True})
        self.assertTrue(config.enabled)
        self.assertEqual(config.topk, 128)

        # P-side PP does not enable offload; D-side PP remains unsupported.
        vllm_config.parallel_config.pipeline_parallel_size = 2
        with self.assertRaisesRegex(ValueError, "Sparse KV offload don't support pipeline parallel"):
            SparseKVOffloadConfig.from_additional_config(vllm_config, {"enabled": True})

    def test_v2_offload_accepts_v1_fused_and_mtp_combinations(self):
        vllm_config = SimpleNamespace(
            model_config=SimpleNamespace(hf_text_config=SimpleNamespace(index_topk=2048)),
            parallel_config=SimpleNamespace(
                prefill_context_parallel_size=1,
                decode_context_parallel_size=1,
                pipeline_parallel_size=1,
            ),
            kv_transfer_config=KVTransferConfig(kv_connector="SfaRemoteD2HConnector", kv_role="kv_consumer"),
            speculative_config=None,
        )
        fused = SparseKVOffloadConfig.from_additional_config(vllm_config, {"enabled": True, "topk_buffer_size": 4096})
        self.assertTrue(fused.use_fused_copy_sfa)

        vllm_config.speculative_config = SimpleNamespace(method="mtp", num_speculative_tokens=1)
        self.assertTrue(SparseKVOffloadConfig.from_additional_config(vllm_config, {"enabled": True}).enabled)
        fused_mtp = SparseKVOffloadConfig.from_additional_config(
            vllm_config, {"enabled": True, "topk_buffer_size": 4096}
        )
        self.assertTrue(fused_mtp.use_fused_copy_sfa)

        vllm_config.speculative_config.num_speculative_tokens = 2
        fused_mtp2 = SparseKVOffloadConfig.from_additional_config(
            vllm_config, {"enabled": True, "topk_buffer_size": 6144}
        )
        self.assertTrue(fused_mtp2.use_fused_copy_sfa)

    def test_remote_dspark_does_not_restrict_fused_copy(self):
        vllm_config = SimpleNamespace(
            model_config=SimpleNamespace(hf_text_config=SimpleNamespace(index_topk=2048)),
            parallel_config=SimpleNamespace(
                prefill_context_parallel_size=1,
                decode_context_parallel_size=1,
                pipeline_parallel_size=1,
            ),
            kv_transfer_config=KVTransferConfig(kv_connector="SfaRemoteD2HConnector", kv_role="kv_consumer"),
            speculative_config=SimpleNamespace(method="dspark", num_speculative_tokens=3),
        )
        fused = SparseKVOffloadConfig.from_additional_config(
            vllm_config,
            {"enabled": True, "topk_buffer_size": 8192},
        )
        self.assertTrue(fused.use_fused_copy_sfa)
        config = SparseKVOffloadConfig.from_additional_config(vllm_config, {"enabled": True})
        self.assertTrue(config.use_fused_copy_sfa)
        vllm_config.speculative_config.method = "mtp"
        config = SparseKVOffloadConfig.from_additional_config(
            vllm_config,
            {"enabled": True, "topk_buffer_size": 8192},
        )
        self.assertTrue(config.use_fused_copy_sfa)

    def test_unknown_key_is_rejected_even_when_disabled(self):
        with self.assertRaises(ValueError):
            SparseKVOffloadConfig.from_additional_config(SimpleNamespace(), {"unknown_option": False})

    def test_non_dict_config_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "sparse_kv_offload_config must be a dict"):
            SparseKVOffloadConfig.from_additional_config(SimpleNamespace(), [])


class TestSchedulerConfig(TestBase):
    def test_defaults(self):
        config = SchedulerConfig.from_additional_config({})

        self.assertFalse(config.enable_balance_scheduling)
        self.assertFalse(config.recompute_scheduler_enable)
        self.assertFalse(config.decoder_append_prefill_enable)
        self.assertFalse(config.short_request_first_config.enabled)
        self.assertFalse(hasattr(config, "_additional_config"))
        self.assertFalse(hasattr(config, "_balance_env_value"))

    def test_decoder_append_prefill_switch(self):
        config = SchedulerConfig.from_additional_config({"scheduler_config": {"decoder_append_prefill_enable": True}})
        self.assertTrue(config.decoder_append_prefill_enable)
        self.assertFalse(config.recompute_scheduler_enable)

    def test_enabled_balance_scheduling_warns_without_disabling(self):
        for additional_config in (
            {"scheduler_config": {"enable_balance_scheduling": True}},
            {"enable_balance_scheduling": True},
            {"scheduler_config": {"enable_balance_scheduling": "true"}},
            {
                "scheduler_config": {"enable_balance_scheduling": True},
                "enable_balance_scheduling": False,
            },
        ):
            with self.subTest(additional_config=additional_config):
                with patch("vllm_ascend.ascend_config.logger.warning_once") as warning:
                    config = SchedulerConfig.from_additional_config(additional_config)

                self.assertTrue(config.enable_balance_scheduling)
                messages = [call.args[0] for call in warning.call_args_list if "Balance scheduling" in call.args[0]]
                self.assertEqual(len(messages), 1)
                self.assertIn("deprecated as of vLLM Ascend v0.33.0", messages[0])
                self.assertIn("removed in a future release", messages[0])
                self.assertIn("remains active while enabled", messages[0])
                self.assertIn("additional_config.scheduler_config.enable_balance_scheduling=false", messages[0])
                self.assertIn("https://github.com/vllm-project/vllm-ascend/issues/23229", messages[0])

    def test_disabled_balance_scheduling_does_not_warn_about_feature_deprecation(self):
        for additional_config in (
            {},
            {"scheduler_config": {"enable_balance_scheduling": False}},
            {"enable_balance_scheduling": False},
            {"scheduler_config": {"enable_balance_scheduling": "false"}},
            {
                "scheduler_config": {"enable_balance_scheduling": False},
                "enable_balance_scheduling": True,
            },
            {
                "scheduler_config": {"enable_balance_scheduling": "false"},
                "enable_balance_scheduling": True,
            },
        ):
            with self.subTest(additional_config=additional_config):
                with patch("vllm_ascend.ascend_config.logger.warning_once") as warning:
                    config = SchedulerConfig.from_additional_config(additional_config)

                self.assertFalse(config.enable_balance_scheduling)
                self.assertFalse(any("Balance scheduling" in call.args[0] for call in warning.call_args_list))

    @patch("vllm_ascend.ascend_config.logger.warning_once")
    def test_none_config_uses_defaults_and_legacy_fallback(self, mock_warning_once):
        config = SchedulerConfig.from_additional_config(
            {
                "scheduler_config": None,
                "recompute_scheduler_enable": True,
            },
        )

        self.assertTrue(config.recompute_scheduler_enable)
        self.assertEqual(mock_warning_once.call_count, 1)

    def test_non_dict_config_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "scheduler_config must be a dict, got list"):
            SchedulerConfig.from_additional_config({"scheduler_config": []})

    def test_unknown_nested_scheduler_key_is_rejected(self):
        with self.assertRaises(ValueError):
            SchedulerConfig.from_additional_config({"scheduler_config": {"unknown_option": {"enabled": True}}})

    def test_unknown_batch_job_key_is_rejected(self):
        with self.assertRaises(ValueError):
            SchedulerConfig.from_additional_config({"scheduler_config": {"batch_job_sched_config": {"max_job": 2}}})

    def test_recompute_scheduler_switch_gets_bool_validation(self):
        config = SchedulerConfig.from_additional_config(
            {
                "scheduler_config": {
                    "recompute_scheduler_enable": "false",
                }
            }
        )

        self.assertFalse(config.recompute_scheduler_enable)
        with self.assertRaises(ValueError):
            SchedulerConfig.from_additional_config({"scheduler_config": {"recompute_scheduler_enable": 2}})

    def test_nested_config_overrides_all_scheduler_settings(self):
        config = SchedulerConfig.from_additional_config(
            {
                "scheduler_config": {
                    "enable_balance_scheduling": True,
                    "recompute_scheduler_enable": True,
                    "short_request_first_config": {
                        "enabled": True,
                        "threshold": 512,
                        "long_max_wait_ms": 2000,
                    },
                }
            },
        )

        self.assertTrue(config.enable_balance_scheduling)
        self.assertTrue(config.recompute_scheduler_enable)
        self.assertTrue(config.short_request_first_config.enabled)
        self.assertEqual(config.short_request_first_config.threshold, 512)
        self.assertEqual(config.short_request_first_config.long_max_wait_ms, 2000.0)

    @patch("vllm_ascend.ascend_config.logger.warning_once")
    def test_legacy_top_level_config_warns_and_remains_supported(self, mock_warning_once):
        config = SchedulerConfig.from_additional_config(
            {
                "enable_balance_scheduling": True,
                "recompute_scheduler_enable": True,
                "short_request_first_config": {"enabled": True},
            },
        )

        self.assertTrue(config.enable_balance_scheduling)
        self.assertTrue(config.recompute_scheduler_enable)
        self.assertTrue(config.short_request_first_config.enabled)
        self.assertEqual(mock_warning_once.call_count, 4)

    @patch("vllm_ascend.ascend_config.logger.warning_once")
    def test_nested_config_wins_and_legacy_fields_fill_missing_values(self, mock_warning_once):
        config = SchedulerConfig.from_additional_config(
            {
                "scheduler_config": {
                    "recompute_scheduler_enable": True,
                    "short_request_first_config": {"enabled": True},
                },
                "recompute_scheduler_enable": False,
                "enable_balance_scheduling": True,
                "short_request_first_config": {"enabled": False},
            },
        )

        self.assertTrue(config.recompute_scheduler_enable)
        self.assertTrue(config.short_request_first_config.enabled)
        self.assertTrue(config.enable_balance_scheduling)
        self.assertEqual(mock_warning_once.call_count, 4)


class TestSubconfigPydanticTypeValidation(TestBase):
    """Verify @config migration gives sub-configs lax bool/int coercion and forbid.

    These tests construct sub-configs directly (no vllm_config / init_ascend_config)
    so they run on CPU-only UT runners.
    """

    def test_ascend_fusion_config_string_false_disables(self):
        # bool("false") is True in Python; pydantic lax must resolve to False.
        self.assertFalse(AscendFusionConfig(fusion_ops_gmmswigluquant="false").fusion_ops_gmmswigluquant)
        self.assertTrue(AscendFusionConfig(fusion_ops_gmmswigluquant="true").fusion_ops_gmmswigluquant)

    def test_ascend_fusion_config_forbids_unknown_key(self):
        with self.assertRaises(ValueError):
            AscendFusionConfig(unknown_key=1)

    def test_ascend_warmup_config_bool_lax_and_forbid(self):
        cfg = AscendWarmupConfig(enable_early_kernel_warmup="true", enable_early_nz_warmup="false")
        self.assertTrue(cfg.enable_early_kernel_warmup)
        self.assertFalse(cfg.enable_early_nz_warmup)
        with self.assertRaises(ValueError):
            AscendWarmupConfig(unknown_key=1)

    def test_ascend_compilation_config_bool_lax_and_forbid(self):
        cfg = AscendCompilationConfig(enable_npugraph_ex="false")
        self.assertFalse(cfg.enable_npugraph_ex)
        with self.assertRaises(ValueError):
            AscendCompilationConfig(unknown_key=1)

    def test_short_request_first_config_unknown_key_forbidden(self):
        # Was hand-written unknown-key check; now extra="forbid".
        with self.assertRaises(ValueError):
            ShortRequestFirstConfig(foo=1)

    def test_dyntra_lb_config_lax_types_and_forbid(self):
        cfg = DyntraLBConfig(  # type: ignore[call-arg]
            enabled="true", start_step="10", bubble_threshold="2.5"
        )
        self.assertTrue(cfg.enabled)
        self.assertEqual(cfg.start_step, 10)
        self.assertEqual(cfg.bubble_threshold, 2.5)
        with self.assertRaises(ValueError):
            DyntraLBConfig(unknown_key=True)  # type: ignore[call-arg]

    def test_dyntra_lb_config_range_checks_preserved(self):
        with self.assertRaisesRegex(ValueError, "end_step must be greater than start_step"):
            DyntraLBConfig(start_step=10, end_step=10)  # type: ignore[call-arg]

    def test_rejection_sampler_config_range_check_preserved(self):
        with self.assertRaises(ValueError):
            RejectionSamplerConfig(posterior_threshold=1.5)

    def test_finegrained_tp_config_rejects_negative_size(self):
        with self.assertRaisesRegex(ValueError, "lmhead_tensor_parallel_size must be non-negative"):
            FinegrainedTPConfig(lmhead_tensor_parallel_size=-1)

    def test_finegrained_tp_config_defaults_to_one(self):
        # 1 is vLLM's "size 1 = no sharding" default; every knob starts disabled.
        config = FinegrainedTPConfig()
        self.assertEqual(
            (
                config.oproj_tensor_parallel_size,
                config.lmhead_tensor_parallel_size,
                config.embedding_tensor_parallel_size,
                config.mlp_tensor_parallel_size,
                config.qkv_iproj_tensor_parallel_size,
            ),
            (1, 1, 1, 1, 1),
        )

    def test_finegrained_tp_rejects_pipeline_parallelism(self):
        for field_name in (
            "oproj_tensor_parallel_size",
            "lmhead_tensor_parallel_size",
            "embedding_tensor_parallel_size",
            "mlp_tensor_parallel_size",
        ):
            with self.subTest(field_name=field_name):
                config = FinegrainedTPConfig(**{field_name: 2})
                with self.assertRaisesRegex(ValueError, "not supported with pipeline_parallel_size > 1"):
                    config._validate_preconditions(self._oproj_tp_vllm_config(pipeline_parallel_size=2))

    def test_finegrained_tp_allows_pipeline_parallelism_when_disabled(self):
        vc = self._oproj_tp_vllm_config(pipeline_parallel_size=2)
        FinegrainedTPConfig()._validate_preconditions(vc)
        FinegrainedTPConfig(embedding_tensor_parallel_size=0, lmhead_tensor_parallel_size=0)._validate_preconditions(vc)

    def test_finegrained_tp_pipeline_check_uses_effective_sizes(self):
        vc = self._oproj_tp_vllm_config(pipeline_parallel_size=2, max_cudagraph_capture_size=128)
        config = FinegrainedTPConfig(oproj_tensor_parallel_size=2, mlp_tensor_parallel_size=2)
        config._validate_preconditions(vc)
        self.assertEqual(config.oproj_tensor_parallel_size, 1)
        self.assertEqual(config.mlp_tensor_parallel_size, 1)

        config = FinegrainedTPConfig(oproj_tensor_parallel_size=2, embedding_tensor_parallel_size=2)
        with self.assertRaisesRegex(ValueError, "not supported with pipeline_parallel_size > 1"):
            config._validate_preconditions(vc)

    def _oproj_tp_vllm_config(
        self,
        max_num_batched_tokens=8192,
        max_num_seqs=256,
        num_speculative_tokens=0,
        max_cudagraph_capture_size=512,
        cudagraph_capture_sizes=None,
        cudagraph_mode=CUDAGraphMode.FULL_DECODE_ONLY,
        prefill_context_parallel_size=1,
        pipeline_parallel_size=1,
    ):
        speculative_config = None
        if num_speculative_tokens:
            speculative_config = SimpleNamespace(num_speculative_tokens=num_speculative_tokens)
        return SimpleNamespace(
            parallel_config=SimpleNamespace(
                tensor_parallel_size=1,
                data_parallel_size=8,
                prefill_context_parallel_size=prefill_context_parallel_size,
                pipeline_parallel_size=pipeline_parallel_size,
            ),
            compilation_config=SimpleNamespace(
                cudagraph_mode=cudagraph_mode,
                max_cudagraph_capture_size=max_cudagraph_capture_size,
                cudagraph_capture_sizes=cudagraph_capture_sizes,
            ),
            scheduler_config=SimpleNamespace(max_num_batched_tokens=max_num_batched_tokens, max_num_seqs=max_num_seqs),
            speculative_config=speculative_config,
            kv_transfer_config=SimpleNamespace(is_kv_consumer=True),
            model_config=SimpleNamespace(is_moe=True),
        )

    def test_oproj_tp_requires_graph_mode(self):
        config = FinegrainedTPConfig(oproj_tensor_parallel_size=2)
        # VllmConfig.__post_init__ normalizes enforce_eager into NONE, so this
        # single check covers both spellings of "no graph mode".
        with self.assertRaisesRegex(AssertionError, "only supported in graph mode"):
            config._validate_preconditions(self._oproj_tp_vllm_config(cudagraph_mode=CUDAGraphMode.NONE))

    def test_qkv_iproj_tp_preconditions(self):
        def deployment():
            vc = self._oproj_tp_vllm_config()
            vc.parallel_config.pipeline_parallel_size = 1
            vc.model_config.hf_text_config = SimpleNamespace(model_type="glm5_next_text", linear_num_heads=64)
            vc.model_config.hf_config = vc.model_config.hf_text_config
            return vc

        for size in (2, 4, 8):
            config = FinegrainedTPConfig(qkv_iproj_tensor_parallel_size=size)
            config._validate_preconditions(deployment())
            self.assertEqual(config.qkv_iproj_tensor_parallel_size, size)
        for field in ("tensor_parallel_size", "prefill_context_parallel_size", "pipeline_parallel_size"):
            vc = deployment()
            setattr(vc.parallel_config, field, 2)
            with self.assertRaisesRegex(ValueError, "TP=1, PCP=1 and PP=1"):
                FinegrainedTPConfig(qkv_iproj_tensor_parallel_size=2)._validate_preconditions(vc)
        vc = deployment()
        vc.kv_transfer_config.is_kv_consumer = False
        with self.assertRaisesRegex(ValueError, "PD decode node"):
            FinegrainedTPConfig(qkv_iproj_tensor_parallel_size=2)._validate_preconditions(vc)
        vc = deployment()
        vc.model_config.hf_text_config.model_type = "other"
        with self.assertRaisesRegex(ValueError, "supports GLM-5.3-Flash and Kimi-K3.1 only"):
            FinegrainedTPConfig(qkv_iproj_tensor_parallel_size=2)._validate_preconditions(vc)
        for size in (0, 1):
            FinegrainedTPConfig(qkv_iproj_tensor_parallel_size=size)._validate_preconditions(vc)
        with self.assertRaisesRegex(ValueError, "divide the KDA head count"):
            FinegrainedTPConfig(qkv_iproj_tensor_parallel_size=3)._validate_preconditions(deployment())
        vc = deployment()
        vc.parallel_config.data_parallel_size = 6
        with self.assertRaisesRegex(AssertionError, "divide by data_parallel_size"):
            FinegrainedTPConfig(qkv_iproj_tensor_parallel_size=4)._validate_preconditions(vc)
        with self.assertRaisesRegex(ValueError, "qkv_iproj_tensor_parallel_size must be non-negative"):
            FinegrainedTPConfig(qkv_iproj_tensor_parallel_size=-1)

    def test_gproj_tp_rejects_models_without_gate_sharding(self):
        vc = self._oproj_tp_vllm_config()
        for model_type in ("glm5_next", "kimi_linear", "other"):
            with self.subTest(model_type=model_type):
                vc.model_config.hf_config = SimpleNamespace(model_type=model_type)
                with self.assertRaisesRegex(ValueError, "supported only on Kimi K3.1 Pro"):
                    FinegrainedTPConfig(gproj_tensor_parallel_size=2)._validate_preconditions(vc)
                for size in (0, 1):
                    FinegrainedTPConfig(gproj_tensor_parallel_size=size)._validate_preconditions(vc)

    def test_oproj_tp_rejects_pcp(self):
        config = FinegrainedTPConfig(oproj_tensor_parallel_size=2)
        with self.assertRaisesRegex(AssertionError, "not supported with prefill_context_parallel_size"):
            config._validate_preconditions(self._oproj_tp_vllm_config(prefill_context_parallel_size=2))

    def test_oproj_tp_size_one_skips_the_checks(self):
        # Size 1 requests no split: no exchange groups to align, so the preconditions do not apply.
        config = FinegrainedTPConfig(oproj_tensor_parallel_size=1)
        config._validate_preconditions(self._oproj_tp_vllm_config(cudagraph_mode=CUDAGraphMode.NONE))
        self.assertEqual(config.oproj_tensor_parallel_size, 1)

    def test_oproj_tp_capture_bound_check(self):
        config = FinegrainedTPConfig(oproj_tensor_parallel_size=2)
        config._validate_preconditions(self._oproj_tp_vllm_config())
        # max_num_batched_tokens can cap the step below the capture bound.
        config._validate_preconditions(self._oproj_tp_vllm_config(max_num_batched_tokens=512))
        self.assertEqual(config.oproj_tensor_parallel_size, 2)
        # 300 reqs x decode_query_len 2 (spec window) = 600 > 512: disabled with a warning.
        config._validate_preconditions(self._oproj_tp_vllm_config(max_num_seqs=300, num_speculative_tokens=1))
        self.assertEqual(config.oproj_tensor_parallel_size, 1)
        # An explicit capture size that covers the step keeps the knob on.
        config = FinegrainedTPConfig(oproj_tensor_parallel_size=2)
        config._validate_preconditions(
            self._oproj_tp_vllm_config(max_num_seqs=300, num_speculative_tokens=1, max_cudagraph_capture_size=1024)
        )
        self.assertEqual(config.oproj_tensor_parallel_size, 2)
        # Before _set_cudagraph_sizes backfills it, an explicit sizes list is the bound.
        config = FinegrainedTPConfig(oproj_tensor_parallel_size=2)
        config._validate_preconditions(
            self._oproj_tp_vllm_config(max_cudagraph_capture_size=None, cudagraph_capture_sizes=[8, 16, 512])
        )
        self.assertEqual(config.oproj_tensor_parallel_size, 2)

    def test_mlp_tp_capture_bound_check(self):
        config = FinegrainedTPConfig(mlp_tensor_parallel_size=2)
        config._validate_preconditions(self._oproj_tp_vllm_config())
        self.assertEqual(config.mlp_tensor_parallel_size, 2)
        # The step bound is knob-independent, so an oversized step disables both knobs together.
        config = FinegrainedTPConfig(oproj_tensor_parallel_size=2, mlp_tensor_parallel_size=4)
        config._validate_preconditions(self._oproj_tp_vllm_config(max_num_seqs=300, num_speculative_tokens=1))
        self.assertEqual(config.oproj_tensor_parallel_size, 1)
        self.assertEqual(config.mlp_tensor_parallel_size, 1)


class TestUpstreamConfigCompatibility(TestBase):
    @patch(
        "vllm_ascend.ascend_config.get_current_hardware_profile",
        return_value=get_hardware_profile(AscendDeviceType.A5),
    )
    def test_a5_megamoe_minimax_config_and_existing_guards(self, _mock_profile):
        text_config = SimpleNamespace(hidden_size=6144, intermediate_size=3072, num_experts_per_tok=4)
        model_config = SimpleNamespace(
            architectures=["MiniMaxM3SparseForCausalLM"],
            hf_text_config=text_config,
            get_num_experts=lambda: 128,
        )
        parallel_config = SimpleNamespace(world_size_across_dp=8, pipeline_parallel_size=1)
        vc = SimpleNamespace(model_config=model_config, parallel_config=parallel_config)
        self.assertTrue(AscendConfig._is_megamoe_supported_by_config(vc))

        for field, value in (("hidden_size", 896), ("intermediate_size", 4224), ("num_experts_per_tok", 33)):
            with self.subTest(field=field), patch.object(text_config, field, value):
                self.assertFalse(AscendConfig._is_megamoe_supported_by_config(vc))
        for world_size in (1, 3):
            with self.subTest(world_size=world_size), patch.object(parallel_config, "world_size_across_dp", world_size):
                self.assertFalse(AscendConfig._is_megamoe_supported_by_config(vc))

        model_config.architectures = ["Qwen3_5MoeForConditionalGeneration"]
        self.assertFalse(AscendConfig._is_megamoe_supported_by_config(vc))
        # The intermediate-size check is a plain range + alignment rule now, so
        # 6144-wide first projections are accepted for every architecture.
        text_config.moe_intermediate_size = 3072
        self.assertTrue(AscendConfig._is_megamoe_supported_by_config(vc))
        text_config.moe_intermediate_size = 4608
        self.assertFalse(AscendConfig._is_megamoe_supported_by_config(vc))
        text_config.moe_intermediate_size = 1024
        self.assertTrue(AscendConfig._is_megamoe_supported_by_config(vc))

    @patch(
        "vllm_ascend.ascend_config.get_current_hardware_profile",
        return_value=get_hardware_profile(AscendDeviceType.A5),
    )
    def test_a5_megamoe_k3_uses_routed_dimensions_and_top_k(self, _mock_profile):
        text_config = SimpleNamespace(
            hidden_size=7168,
            routed_expert_hidden_size=3584,
            moe_intermediate_size=3072,
            num_experts_per_token=16,
        )
        vc = SimpleNamespace(
            model_config=SimpleNamespace(hf_text_config=text_config, get_num_experts=lambda: 896),
            parallel_config=SimpleNamespace(world_size_across_dp=32, pipeline_parallel_size=1),
        )
        for architecture in ("KimiK3ForCausalLM", "KimiLinearForCausalLM", "KimiK3ForConditionalGeneration"):
            with self.subTest(architecture=architecture):
                vc.model_config.architectures = [architecture]
                self.assertTrue(AscendConfig._is_megamoe_supported_by_config(vc))
                with patch.object(text_config, "hidden_size", 896):
                    self.assertTrue(AscendConfig._is_megamoe_supported_by_config(vc))
                with patch.object(text_config, "routed_expert_hidden_size", None):
                    self.assertTrue(AscendConfig._is_megamoe_supported_by_config(vc))
                for field, value in (
                    ("routed_expert_hidden_size", 896),
                    ("num_experts_per_token", 33),
                ):
                    with self.subTest(field=field), patch.object(text_config, field, value):
                        self.assertFalse(AscendConfig._is_megamoe_supported_by_config(vc))
                # The unified check uses range + alignment, so 1536 (a multiple
                # of 512 inside [1024, 8192]) is now accepted even though the
                # legacy A5 whitelist rejected it.
                with (
                    self.subTest(field="routed_expert_hidden_size", value=1536),
                    patch.object(text_config, "routed_expert_hidden_size", 1536),
                ):
                    self.assertTrue(AscendConfig._is_megamoe_supported_by_config(vc))
                # Dense MLP dimensions must not substitute for missing K3
                # routed-expert dimensions, even if the shape looks supported.
                with (
                    patch.object(text_config, "moe_intermediate_size", None),
                    patch.object(text_config, "intermediate_size", 3072, create=True),
                ):
                    self.assertFalse(AscendConfig._is_megamoe_supported_by_config(vc))
                # The unified lookup chain prefers num_experts_per_tok when
                # both spellings are present (K3 configs only carry
                # num_experts_per_token, so the chain order is irrelevant for
                # real checkpoints).
                with (
                    patch.object(text_config, "num_experts_per_token", 33),
                    patch.object(text_config, "num_experts_per_tok", 4, create=True),
                ):
                    self.assertTrue(AscendConfig._is_megamoe_supported_by_config(vc))

    @patch(
        "vllm_ascend.ascend_config.get_current_hardware_profile",
        return_value=get_hardware_profile(AscendDeviceType.A5),
    )
    def test_a5_megamoe_other_models_keep_legacy_config_rules(self, _mock_profile):
        # The unified check reads routed_expert_hidden_size unconditionally, so
        # the fixture must not plant a K3-only field with a non-K3 value (real
        # non-K3 configs do not carry that field at all).
        text_config = SimpleNamespace(
            hidden_size=4096,
            moe_intermediate_size=1024,
            intermediate_size=1024,
            num_experts_per_tok=4,
            num_experts_per_token=33,
        )
        model_config = SimpleNamespace(hf_text_config=text_config, get_num_experts=lambda: 128)
        vc = SimpleNamespace(
            model_config=model_config,
            parallel_config=SimpleNamespace(world_size_across_dp=8, pipeline_parallel_size=1),
        )
        for architectures in (
            ["Qwen3_5MoeForConditionalGeneration"],
            ["DeepseekV3ForCausalLM"],
            ["DeepseekV2ForCausalLM"],
            ["KimiK25ForConditionalGeneration"],
            ["KimiK3MTPModel"],
            ["K3DSparkModel"],
            [],
            None,
        ):
            with self.subTest(architectures=architectures):
                model_config.architectures = architectures
                # K3-specific fields must not change the legacy decision.
                self.assertTrue(AscendConfig._is_megamoe_supported_by_config(vc))
                for field, value in (
                    ("moe_intermediate_size", 4608),
                    ("moe_intermediate_size", None),
                    ("num_experts_per_tok", 33),
                ):
                    with self.subTest(field=field), patch.object(text_config, field, value):
                        self.assertFalse(AscendConfig._is_megamoe_supported_by_config(vc))
                # hidden_size=3584 (a multiple of 512 inside [1024, 8192]) was
                # rejected by the legacy A5 whitelist but passes the unified
                # range + alignment rule.
                with self.subTest(field="hidden_size", value=3584), patch.object(text_config, "hidden_size", 3584):
                    self.assertTrue(AscendConfig._is_megamoe_supported_by_config(vc))

    def test_megamoe_model_config_constraints(self):
        supported = SimpleNamespace(
            model_config=SimpleNamespace(
                hf_text_config=SimpleNamespace(
                    hidden_size=4096,
                    moe_intermediate_size=1536,
                    moe_quantize="w8a8",
                ),
                get_num_experts=lambda: 128,
            ),
            parallel_config=SimpleNamespace(world_size_across_dp=8, pipeline_parallel_size=1),
        )
        unsupported = SimpleNamespace(
            model_config=SimpleNamespace(
                hf_text_config=SimpleNamespace(
                    hidden_size=896,
                    moe_intermediate_size=1536,
                ),
                get_num_experts=lambda: 128,
            ),
            parallel_config=SimpleNamespace(world_size_across_dp=8, pipeline_parallel_size=1),
        )

        self.assertTrue(AscendConfig._is_megamoe_supported_by_config(supported))
        self.assertFalse(AscendConfig._is_megamoe_supported_by_config(unsupported))

        minimax_m3 = SimpleNamespace(
            model_config=SimpleNamespace(
                architectures=["MiniMaxM3SparseForCausalLM"],
                hf_text_config=SimpleNamespace(
                    hidden_size=6144,
                    intermediate_size=3072,
                ),
                get_num_experts=lambda: 128,
            ),
            parallel_config=SimpleNamespace(world_size_across_dp=8, pipeline_parallel_size=1),
        )
        self.assertTrue(AscendConfig._is_megamoe_supported_by_config(minimax_m3))

    def test_kimi_k3_megamoe_uses_routed_expert_dimensions(self):
        kimi_k3 = SimpleNamespace(
            model_config=SimpleNamespace(
                hf_text_config=SimpleNamespace(
                    hidden_size=8193,
                    routed_expert_hidden_size=3584,
                    moe_intermediate_size=3072,
                    moe_quantize="w4a8",
                ),
                get_num_experts=lambda: 64,
            ),
            parallel_config=SimpleNamespace(world_size_across_dp=8, pipeline_parallel_size=1),
        )

        self.assertTrue(AscendConfig._is_megamoe_supported_by_config(kimi_k3))
        kimi_k3.model_config.hf_text_config.routed_expert_hidden_size = 8193
        self.assertFalse(AscendConfig._is_megamoe_supported_by_config(kimi_k3))

    @patch(
        "vllm_ascend.device.hardware_profile.get_current_hardware_profile",
        return_value=get_hardware_profile(AscendDeviceType.A2),
    )
    def test_mc2_hierarchy_comm_rejects_more_than_512_experts(self, _mock_profile):
        config = AscendConfig(
            sparse_kv_offload_config=SimpleNamespace(enabled=False),
            mc2_comm_alg="hierarchy",
        )
        vllm_config = SimpleNamespace(model_config=SimpleNamespace(get_num_experts=lambda: 513))

        with self.assertRaisesRegex(ValueError, "supports at most 512 experts"):
            config._validate_mc2_comm_alg(vllm_config)

    @patch(
        "vllm_ascend.device.hardware_profile.get_current_hardware_profile",
        return_value=get_hardware_profile(AscendDeviceType.A5),
    )
    def test_mc2_hierarchy_comm_accepts_a5(self, _mock_profile):
        vllm_config = SimpleNamespace(model_config=SimpleNamespace(get_num_experts=lambda: 512))

        config = AscendConfig(
            sparse_kv_offload_config=SimpleNamespace(enabled=False),
            mc2_comm_alg="hierarchy",
        )

        config._validate_mc2_comm_alg(vllm_config)
        self.assertEqual(config.enable_fused_mc2, 0)
        self.assertEqual(config.get_mc2_comm_alg(), "hierarchy")

    @patch(
        "vllm_ascend.device.hardware_profile.get_current_hardware_profile",
        return_value=get_hardware_profile(AscendDeviceType._310P),
    )
    def test_mc2_hierarchy_comm_rejects_unsupported_device(self, _mock_profile):
        config = AscendConfig(
            sparse_kv_offload_config=SimpleNamespace(enabled=False),
            mc2_comm_alg="hierarchy",
        )
        vllm_config = SimpleNamespace(model_config=SimpleNamespace(get_num_experts=lambda: 1))

        with self.assertRaisesRegex(NotImplementedError, "not supported by the current hardware profile"):
            config._validate_mc2_comm_alg(vllm_config)

    @patch(
        "vllm_ascend.device.hardware_profile.get_current_hardware_profile",
        return_value=get_hardware_profile(AscendDeviceType.A5),
    )
    def test_mc2_fullmesh_v2_rejects_unsupported_device(self, _mock_profile):
        config = AscendConfig(
            sparse_kv_offload_config=SimpleNamespace(enabled=False),
            mc2_comm_alg="fullmesh_v2",
        )

        with self.assertRaisesRegex(NotImplementedError, "not supported by the current hardware profile"):
            config._validate_mc2_comm_alg(SimpleNamespace())

    @patch(
        "vllm_ascend.device.hardware_profile.get_current_hardware_profile",
        return_value=get_hardware_profile(AscendDeviceType.A3),
    )
    def test_mc2_fullmesh_uses_a3_operator_alias(self, _mock_profile):
        config = AscendConfig(
            sparse_kv_offload_config=SimpleNamespace(enabled=False),
            mc2_comm_alg="fullmesh",
        )

        self.assertEqual(config.get_mc2_comm_alg(), "fullmesh_v1")


class TestTopLevelSwitchTypeValidation(TestBase):
    """Verify @config migration gives top-level AscendConfig switches type validation.

    These tests exercise the full ``init_ascend_config`` path (vllm_config +
    factory + before/after validators), so they require a constructible
    VllmConfig. Run on NPU/Linux UT runners (Windows lacks torch_npu).
    """

    @staticmethod
    def _clean_up(func):
        def wrapper(*args, **kwargs):
            clear_ascend_config()
            clear_enable_sp()
            try:
                func(*args, **kwargs)
            finally:
                clear_ascend_config()
                clear_enable_sp()

        return wrapper

    @_clean_up
    @patch("vllm_ascend.platform.NPUPlatform.check_and_update_config")
    @patch.dict(os.environ, {"VLLM_ASCEND_KVPOOL_RANGE_DEBUG": "1"})
    def test_kv_pool_range_debug_defaults_off_without_env_fallback(self, mock_fix):
        vc = VllmConfig()
        vc.additional_config = {}
        self.assertIs(init_ascend_config(vc).kv_pool_range_debug, False)

    @_clean_up
    @patch("vllm_ascend.platform.NPUPlatform.check_and_update_config")
    def test_kv_pool_range_debug_additional_config_is_typed(self, mock_fix):
        for value, expected in ((True, True), (False, False), ("false", False), ("0", False), (1, True)):
            with self.subTest(value=value):
                vc = VllmConfig()
                vc.additional_config = {"kv_pool_range_debug": value}
                self.assertIs(init_ascend_config(vc).kv_pool_range_debug, expected)

    @_clean_up
    @patch("vllm_ascend.platform.NPUPlatform.check_and_update_config")
    def test_kv_pool_range_debug_rejects_invalid_values(self, mock_fix):
        for value in (2, "invalid", None):
            with self.subTest(value=value):
                vc = VllmConfig()
                vc.additional_config = {"kv_pool_range_debug": value}
                with self.assertRaises(ValueError):
                    init_ascend_config(vc)

    @_clean_up
    @patch("vllm_ascend.platform.NPUPlatform.check_and_update_config")
    def test_enable_cpu_binding_string_false_disables(self, mock_fix):
        # Core regression: bool("false") is True in Python, so
        # {"enable_cpu_binding": "false"} previously left CPU binding enabled.
        # Pydantic lax coercion must resolve "false" to False.
        vc = VllmConfig()
        vc.additional_config = {"enable_cpu_binding": "false"}
        self.assertFalse(init_ascend_config(vc).enable_cpu_binding)

    @_clean_up
    @patch("vllm_ascend.platform.NPUPlatform.check_and_update_config")
    def test_enable_prefill_mc2_string_false_disables(self, mock_fix):
        vc = VllmConfig()
        vc.additional_config = {"enable_prefill_mc2": "false"}
        self.assertFalse(init_ascend_config(vc).enable_prefill_mc2)

    @_clean_up
    @patch("vllm_ascend.platform.NPUPlatform.check_and_update_config")
    def test_a_family_additional_config_gets_typed_validation(self, mock_fix):
        vc = VllmConfig()
        vc.additional_config = {
            "enable_fused_mc2": "0",
            "enable_mlapo": "false",
            "msmonitor_use_daemon": "false",
            "enable_transpose_kv_cache_by_block": "false",
            "weight_nz_mode": "2",
        }

        config = init_ascend_config(vc)

        self.assertEqual(config.enable_fused_mc2, 0)
        self.assertFalse(config.enable_mlapo)
        self.assertFalse(config.msmonitor_use_daemon)
        self.assertFalse(config.enable_transpose_kv_cache_by_block)
        self.assertEqual(config.weight_nz_mode, 2)

    @_clean_up
    @patch("vllm_ascend.platform.NPUPlatform.check_and_update_config")
    def test_weight_nz_mode_rejects_unknown_mode(self, mock_fix):
        vc = VllmConfig()
        vc.additional_config = {"weight_nz_mode": 3}

        with self.assertRaisesRegex(ValueError, "weight_nz_mode must be one of 0, 1, or 2"):
            init_ascend_config(vc)

    @_clean_up
    @patch("vllm_ascend.platform.NPUPlatform.check_and_update_config")
    def test_enable_cpu_binding_rejects_invalid_int(self, mock_fix):
        # JSON booleans should be true/false; an int 2 is neither 0 nor 1 and
        # must fail fast rather than being coerced into unexpected truthiness.
        vc = VllmConfig()
        vc.additional_config = {"enable_cpu_binding": 2}
        with self.assertRaises(ValueError):
            init_ascend_config(vc)

    @_clean_up
    @patch("vllm_ascend.platform.NPUPlatform.check_and_update_config")
    def test_mega_moe_max_tokens_int_lax(self, mock_fix):
        # int string "131072" coerces to 131072 (fixes str-vs-int silent failure).
        vc = VllmConfig()
        vc.additional_config = {"mega_moe_max_tokens": "131072"}
        self.assertEqual(init_ascend_config(vc).mega_moe_max_tokens, 131072)

    @_clean_up
    @patch("vllm_ascend.ascend_config._MEGA_MOE_SUPPORTED", True)
    @patch.object(AscendConfig, "_is_megamoe_supported_by_config", return_value=True)
    @patch("vllm_ascend.platform.NPUPlatform.check_and_update_config")
    def test_fused_mc2_rolls_back_even_when_config_supported(self, mock_fix, mock_megamoe_supported):
        # After the megamoe op rollback (#15267), enable_fused_mc2=1 short-circuits
        # the published MegaMoE flag to False, regardless
        # of whether the model config supports megamoe. So even when
        # _is_megamoe_supported_by_config() is True, is_mega_moe_supported() ends
        # up False and the fused path routes to dispatch_ffn_combine instead of
        # mega_moe.
        vc = VllmConfig()
        vc.additional_config = {"enable_fused_mc2": 1}

        config = init_ascend_config(vc)
        self.assertEqual(config.enable_fused_mc2, 1)
        # The rollback forces _MEGA_MOE_SUPPORTED=False, so the fused path
        # routes to dispatch_ffn_combine instead of mega_moe.
        self.assertFalse(is_mega_moe_supported())

    @_clean_up
    @patch("vllm_ascend.ascend_config._MEGA_MOE_SUPPORTED", None)
    @patch.object(AscendConfig, "_is_megamoe_supported_by_config", return_value=True)
    @patch(
        "vllm_ascend.ascend_config.importlib.util.find_spec",
        side_effect=lambda name, *args: object() if name == "cann_ops_transformer" else real_find_spec(name, *args),
    )
    @patch("vllm_ascend.platform.NPUPlatform.check_and_update_config")
    def test_fused_mc2_falls_back_for_per_layer_swiglu_limit(self, mock_fix, mock_find_spec, mock_megamoe_config):
        # A target or draft model with per-layer limits takes the regular path
        # and keeps the requested overlap, including when MegaMoe is available.
        for fused_mc2, target_limits, draft_limits, expected in (
            (1, [0, 4], None, (0, True, False)),
            (1, [0, None], [0, 4], (0, True, False)),
            (1, [0, None], None, (1, False, False)),
            (2, [0, 4], None, (0, True, False)),
            (2, [0, None], [0, 4], (0, True, False)),
            (2, [0, None], None, (1, False, True)),
            (2, None, None, (1, False, True)),
            (2, [], None, (1, False, True)),
            (3, [0, 4], None, (0, True, False)),
        ):
            with self.subTest(fused_mc2=fused_mc2, target_limits=target_limits, draft_limits=draft_limits):
                clear_ascend_config()
                vc = VllmConfig()
                vc.additional_config = {"enable_fused_mc2": fused_mc2, "multistream_overlap_shared_expert": True}
                vc.model_config.hf_text_config = SimpleNamespace(expert_swiglu_limit_list=target_limits)
                if draft_limits is not None:
                    draft_text_config = SimpleNamespace(expert_swiglu_limit_list=draft_limits)
                    vc.speculative_config = SimpleNamespace(
                        method="mtp",
                        num_speculative_tokens=1,
                        draft_model_config=SimpleNamespace(hf_text_config=draft_text_config),
                    )

                device_type = AscendDeviceType.A5 if fused_mc2 == 3 else AscendDeviceType.A3
                with patch(
                    "vllm_ascend.ascend_config.get_current_hardware_profile",
                    return_value=get_hardware_profile(device_type),
                ):
                    config = init_ascend_config(vc)

                actual = (config.enable_fused_mc2, config.multistream_overlap_shared_expert, is_mega_moe_supported())
                self.assertEqual(actual, expected)
                self.assertFalse(config.megamoe_shared_expert_fusion)

    @_clean_up
    @patch("vllm_ascend.platform.NPUPlatform.check_and_update_config")
    def test_minimax_m3_rejects_fused_mc2_dispatch_ffn_combine(self, mock_fix):
        vc = VllmConfig()
        vc.model_config.architectures = ["MiniMaxM3SparseForCausalLM"]
        vc.additional_config = {"enable_fused_mc2": 1}

        with self.assertRaisesRegex(AssertionError, "MiniMax M3 does not support enable_fused_mc2=1"):
            init_ascend_config(vc)

    @_clean_up
    @patch("vllm_ascend.platform.NPUPlatform.check_and_update_config")
    def test_minimax_m3_allows_fused_mc2_mode_2_megamoe(self, mock_fix):
        def _fake_find_spec(name, *args, **kwargs):
            if name == "cann_ops_transformer":
                return object()
            return real_find_spec(name, *args, **kwargs)

        vc = VllmConfig()
        vc.model_config.architectures = ["MiniMaxM3SparseForCausalLM"]
        vc.model_config.hf_text_config = SimpleNamespace(
            hidden_size=6144,
            intermediate_size=3072,
        )
        # MegaMoe requires an EP group >= 2 for its symmetric-memory dispatch
        # layout; the default single-rank parallel config would roll back.
        vc.parallel_config.world_size = 8
        vc.additional_config = {"enable_fused_mc2": 2}

        with patch("vllm_ascend.ascend_config.importlib.util.find_spec", side_effect=_fake_find_spec):
            config = init_ascend_config(vc)

        self.assertEqual(config.enable_fused_mc2, 1)
        self.assertTrue(is_mega_moe_supported())

    @_clean_up
    @patch("vllm_ascend.platform.NPUPlatform.check_and_update_config")
    def test_unsupported_megamoe_downgrade_clears_flags_and_preserves_mode3_validation(self, mock_fix):
        def _fake_find_spec(name, *args, **kwargs):
            if name == "cann_ops_transformer":
                return object()
            return real_find_spec(name, *args, **kwargs)

        # Unsupported model config on A3 downgrades mode 2 and clears derived MegaMoE flags.
        vc = VllmConfig()
        vc.additional_config = {"enable_fused_mc2": 2}
        with (
            patch("vllm_ascend.ascend_config.importlib.util.find_spec", side_effect=_fake_find_spec),
            patch(
                "vllm_ascend.ascend_config.get_current_hardware_profile",
                return_value=get_hardware_profile(AscendDeviceType.A3),
            ),
        ):
            config = init_ascend_config(vc)

        self.assertEqual(config.enable_fused_mc2, 0)
        self.assertFalse(is_mega_moe_supported())
        self.assertFalse(config.megamoe_shared_expert_fusion)

        # Mode 3 on unsupported hardware must still fail fast instead of being silently downgraded.
        clear_ascend_config()
        vc_mode3 = VllmConfig()
        vc_mode3.additional_config = {"enable_fused_mc2": 3}
        with (
            patch("vllm_ascend.ascend_config.importlib.util.find_spec", side_effect=_fake_find_spec),
            patch(
                "vllm_ascend.ascend_config.get_current_hardware_profile",
                return_value=get_hardware_profile(AscendDeviceType._310P),
            ),
            self.assertRaisesRegex(NotImplementedError, "enable_fused_mc2=3"),
        ):
            init_ascend_config(vc_mode3)

    @_clean_up
    @patch("vllm_ascend.platform.NPUPlatform.check_and_update_config")
    def test_minimax_m3_draft_validates_its_own_mc2_mode(self, mock_fix):
        vc = VllmConfig()
        vc.model_config.architectures = ["MiniMaxM3SparseForCausalLM"]
        vc.parallel_config.world_size = 8
        vc.additional_config = {"enable_fused_mc2": 2}

        with (
            patch("vllm_ascend.ascend_config.importlib.util.find_spec", return_value=object()),
            patch.object(AscendConfig, "_is_megamoe_supported_by_config", return_value=True),
            patch("vllm_ascend.ascend_config._MEGA_MOE_SUPPORTED", None),
        ):
            target = init_ascend_config(vc)
            self.assertTrue(is_mega_moe_supported())
            draft_vc = copy(vc)
            draft_vc.additional_config = {"enable_fused_mc2": 1}

            with (
                draft_config_context(),
                self.assertRaisesRegex(AssertionError, "MiniMax M3 does not support enable_fused_mc2=1"),
            ):
                init_ascend_config(draft_vc)

            self.assertIs(get_ascend_config(), target)
            self.assertTrue(is_mega_moe_supported())

    @_clean_up
    @patch("vllm_ascend.platform.NPUPlatform.check_and_update_config")
    @patch.object(AscendConfig, "derive_and_validate")
    def test_deepgemm_uses_mode_3_without_cann(self, _derive, _platform):
        for options in ({}, {"enable_fused_mc2": 0}, {"enable_fused_mc2": 3}):
            with self.subTest(options=options):
                vc = VllmConfig(kernel_config=KernelConfig(moe_backend="deep_gemm_mega_moe"))
                vc.additional_config = options
                with patch("vllm_ascend.ascend_config.importlib.util.find_spec", return_value=None):
                    config = init_ascend_config(vc)
                self.assertTrue(config.megamoe_shared_expert_fusion)
                self.assertEqual(config.enable_fused_mc2, 1)
                self.assertFalse(config._megamoe_supported)

    @_clean_up
    @patch("vllm_ascend.platform.NPUPlatform.check_and_update_config")
    def test_deepgemm_is_an_unknown_additional_config_key(self, _platform):
        vc = VllmConfig()
        vc.additional_config = {"deepgemm_mega_moe": True}
        with (
            patch("vllm_ascend.ascend_config.importlib.util.find_spec", return_value=None),
            self.assertRaises(ValidationError) as caught,
        ):
            init_ascend_config(vc)
        (error,) = caught.exception.errors()
        self.assertEqual(error["loc"], ("deepgemm_mega_moe",))
        self.assertEqual(error["type"], "unexpected_keyword_argument")

    @_clean_up
    @patch(
        "vllm_ascend.ascend_config.get_current_hardware_profile",
        return_value=get_hardware_profile(AscendDeviceType.A3),
    )
    def test_fused_mc2_mode_3_allows_a3_int8(self, _mock_profile):
        # A3 (arch22) supports the INT8 shared-expert fusion path, so mode 3
        # must pass validation on A3 as well.
        config = AscendConfig(
            sparse_kv_offload_config=SimpleNamespace(enabled=False),
            enable_fused_mc2=3,
        )
        self.assertTrue(config.megamoe_shared_expert_fusion)
        vllm_config = SimpleNamespace(
            model_config=SimpleNamespace(hf_text_config=SimpleNamespace(hidden_size=4096)),
        )
        config._validate_megamoe_shared_expert_fusion(vllm_config)

    @_clean_up
    @patch(
        "vllm_ascend.ascend_config.get_current_hardware_profile",
        return_value=get_hardware_profile(AscendDeviceType.A5),
    )
    def test_fused_mc2_mode_3_rejects_latent_moe(self, _mock_profile):
        config = AscendConfig(
            sparse_kv_offload_config=SimpleNamespace(enabled=False),
            enable_fused_mc2=3,
        )
        vllm_config = SimpleNamespace(
            model_config=SimpleNamespace(
                hf_text_config=SimpleNamespace(hidden_size=7168, routed_expert_hidden_size=3584),
            ),
        )
        with self.assertRaisesRegex(NotImplementedError, "does not support latent-MoE"):
            config._validate_megamoe_shared_expert_fusion(vllm_config)

    @_clean_up
    @patch(
        "vllm_ascend.ascend_config.get_current_hardware_profile",
        return_value=get_hardware_profile(AscendDeviceType.A5),
    )
    def test_fused_mc2_mode_3_allows_a5_non_latent(self, _mock_profile):
        config = AscendConfig(
            sparse_kv_offload_config=SimpleNamespace(enabled=False),
            enable_fused_mc2=3,
        )
        vllm_config = SimpleNamespace(
            model_config=SimpleNamespace(hf_text_config=SimpleNamespace(hidden_size=4096)),
        )
        # A5 with a non-latent (shared residual width) model must not raise.
        config._validate_megamoe_shared_expert_fusion(vllm_config)

    @_clean_up
    @patch(
        "vllm_ascend.ascend_config.get_current_hardware_profile",
        return_value=get_hardware_profile(AscendDeviceType.A3),
    )
    def test_fused_mc2_mode_2_still_allowed_on_a3(self, _mock_profile):
        config = AscendConfig(
            sparse_kv_offload_config=SimpleNamespace(enabled=False),
            enable_fused_mc2=2,
        )
        self.assertFalse(config.megamoe_shared_expert_fusion)
        vllm_config = SimpleNamespace(
            model_config=SimpleNamespace(hf_text_config=SimpleNamespace(hidden_size=4096)),
        )
        # Plain MegaMoe (=2) is not the shared-expert fusion and stays allowed on A3.
        config._validate_megamoe_shared_expert_fusion(vllm_config)

    @_clean_up
    def test_is_routed_expert_param(self):
        cases = [
            # Routed experts, whatever the model calls the FusedMoE container.
            ("model.layers.0.mlp.experts.w13_weight", True),
            ("model.layers.0.mlp.experts.3.gate_proj.weight", True),
            ("model.layers.0.block_sparse_moe.experts.0.w1.weight", True),
            # ModelSlim Step5/Step5-VL fuse routed experts under "moe.{...}_proj".
            ("model.layers.2.moe.gate_proj.weight", True),
            ("model.layers.2.moe.up_proj.weight_scale", True),
            ("model.layers.2.moe.down_proj.input_scale", True),
            # Shared experts are dense MLPs, not routed experts.
            ("model.layers.0.mlp.shared_experts.gate_proj.weight", False),
            ("model.layers.0.moe.share_expert.gate_proj.weight", False),
            # Attention and dense MLP projections are unrelated to the MoE kernel.
            ("model.layers.0.self_attn.o_proj.weight", False),
            ("model.layers.0.mlp.gate_proj.weight", False),
        ]
        for name, expected in cases:
            with self.subTest(name=name):
                self.assertIs(_is_routed_expert_param(name), expected)

    @_clean_up
    def test_fused_mc2_w4a8_guard(self):
        cases = [
            # (label, profile, enable_fused_mc2, quant_description, quantization, megamoe_supported, raises)
            (
                "reject_routed_experts_w4a8_on_a2",
                AscendDeviceType.A2,
                1,
                {"model.layers.0.mlp.experts.w13_weight": "W4A8_DYNAMIC"},
                "ascend",
                False,
                True,
            ),
            (
                "allow_routed_experts_w4a8_on_a3",
                AscendDeviceType.A3,
                1,
                {"model.layers.0.mlp.experts.w13_weight": "W4A8_DYNAMIC"},
                "ascend",
                False,
                False,
            ),
            (
                "allow_attn_w4a8_with_w8a8_experts_on_a2",
                AscendDeviceType.A2,
                1,
                {
                    "model.layers.0.self_attn.o_proj.weight": "W4A8_DYNAMIC",
                    "model.layers.0.mlp.experts.w13_weight": "W8A8_DYNAMIC",
                    "model.layers.0.mlp.experts.w2_weight": "W8A8_DYNAMIC",
                },
                "ascend",
                False,
                False,
            ),
            (
                "allow_shared_expert_w4a8_with_w8a8_experts_on_a2",
                AscendDeviceType.A2,
                1,
                {
                    "model.layers.0.mlp.shared_experts.gate_proj.weight": "W4A8_DYNAMIC",
                    "model.layers.0.mlp.experts.w13_weight": "W8A8_DYNAMIC",
                },
                "ascend",
                False,
                False,
            ),
            (
                "reject_routed_w4a8_with_attn_w8a8_on_a2",
                AscendDeviceType.A2,
                1,
                {
                    "model.layers.0.self_attn.o_proj.weight": "W8A8_DYNAMIC",
                    "model.layers.0.mlp.experts.w13_weight": "W4A8_DYNAMIC",
                },
                "ascend",
                False,
                True,
            ),
            (
                "reject_step5_fused_routed_w4a8_on_a2",
                AscendDeviceType.A2,
                1,
                {"model.layers.2.moe.gate_proj.weight": "W4A8_DYNAMIC"},
                "ascend",
                False,
                True,
            ),
            (
                "reject_whole_model_w4a8_without_description_on_a2",
                AscendDeviceType.A2,
                1,
                None,
                "W4A8",
                False,
                True,
            ),
            (
                # Per-layer description is authoritative: W8A8 experts win over
                # a global W4A8 method name, so the guard is bypassed.
                "allow_description_authoritative_over_method_name_on_a2",
                AscendDeviceType.A2,
                1,
                {"model.layers.0.mlp.experts.w13_weight": "W8A8_DYNAMIC"},
                "W4A8",
                False,
                False,
            ),
            (
                # MegaMoe support short-circuits the W4A8 guard even in mode 1.
                "allow_megamoe_supported_short_circuit_on_a2",
                AscendDeviceType.A2,
                1,
                {"model.layers.0.mlp.experts.w13_weight": "W4A8_DYNAMIC"},
                "ascend",
                True,
                False,
            ),
            (
                # An empty description is falsy, so the method name decides.
                "reject_empty_description_falls_back_to_method_on_a2",
                AscendDeviceType.A2,
                1,
                {},
                "W4A8",
                False,
                True,
            ),
            (
                # Non-string keys and values are skipped, never treated as W4A8.
                "allow_non_string_values_are_skipped_on_a2",
                AscendDeviceType.A2,
                1,
                {"model.layers.0.mlp.experts.w13_weight": None, "_meta": {"x": 1}},
                "ascend",
                False,
                False,
            ),
        ]
        for label, profile, mode, description, quantization, megamoe, raises in cases:
            with self.subTest(label):
                config = AscendConfig(
                    sparse_kv_offload_config=SimpleNamespace(enabled=False),
                    enable_fused_mc2=mode,
                )
                # Pin the MegaMoe-support short-circuit so the case is
                # deterministic on a CPU host without cann_ops_transformer.
                config._megamoe_supported = megamoe
                quant_config = (
                    SimpleNamespace() if description is None else SimpleNamespace(quant_description=description)
                )
                vllm_config = SimpleNamespace(
                    quant_config=quant_config,
                    model_config=SimpleNamespace(quantization=quantization),
                )
                with patch(
                    "vllm_ascend.ascend_config.get_current_hardware_profile",
                    return_value=get_hardware_profile(profile),
                ):
                    if raises:
                        with self.assertRaisesRegex(NotImplementedError, "DispatchFFNCombineW4A8"):
                            config._validate_fused_mc2_w4a8(vllm_config)
                    else:
                        config._validate_fused_mc2_w4a8(vllm_config)

    @_clean_up
    def test_fused_mc2_w4a8_guard_quant_config_type_name(self):
        class W4A8QuantConfig:
            quant_description = None

        config = AscendConfig(
            sparse_kv_offload_config=SimpleNamespace(enabled=False),
            enable_fused_mc2=1,
        )
        vllm_config = SimpleNamespace(
            quant_config=W4A8QuantConfig(),
            model_config=SimpleNamespace(quantization="ascend"),
        )
        with patch(
            "vllm_ascend.ascend_config.get_current_hardware_profile",
            return_value=get_hardware_profile(AscendDeviceType.A2),
        ):
            with self.assertRaisesRegex(NotImplementedError, "DispatchFFNCombineW4A8"):
                config._validate_fused_mc2_w4a8(vllm_config)

    @_clean_up
    @patch("vllm_ascend.platform.NPUPlatform.check_and_update_config")
    def test_converged_bypass_fields_are_validated(self, mock_fix):
        vc = VllmConfig()
        vc.additional_config = {
            "enable_pcp_o_proj_weight_sharding": "true",
        }

        config = init_ascend_config(vc)

        self.assertTrue(config.enable_pcp_o_proj_weight_sharding)

    @_clean_up
    @patch("vllm_ascend.platform.NPUPlatform.check_and_update_config")
    def test_flashcomm_enabled_keeps_sp_when_conditions_met(self, mock_fix):
        """Case 1: flashcomm on + SP conditions met -> SP stays on."""
        with patch.dict(os.environ, {}, clear=False):
            os.environ.pop("VLLM_ASCEND_ENABLE_FLASHCOMM1", None)
            vc = VllmConfig()
            vc.parallel_config.enable_expert_parallel = True
            vc.parallel_config.tensor_parallel_size = 2
            vc.parallel_config.data_parallel_size = 2
            vc.parallel_config.all2all_backend = "allgather_reducescatter"
            vc.additional_config = {"enable_flashcomm1": True}

            init_ascend_config(vc)

            self.assertTrue(vc.parallel_config.use_sequence_parallel_moe)
            self.assertEqual(vc.parallel_config.all2all_backend, "allgather_reducescatter")
            self.assertTrue(enable_sp(vc))

    @_clean_up
    @patch("vllm_ascend.platform.NPUPlatform.check_and_update_config")
    def test_flashcomm_disabled_forces_sp_off_when_conditions_met(self, mock_fix):
        """Case 2: flashcomm off + SP conditions met -> SP still forced off."""
        with patch.dict(os.environ, {}, clear=False):
            os.environ.pop("VLLM_ASCEND_ENABLE_FLASHCOMM1", None)
            vc = VllmConfig()
            vc.parallel_config.enable_expert_parallel = True
            vc.parallel_config.tensor_parallel_size = 2
            vc.parallel_config.data_parallel_size = 2
            vc.parallel_config.all2all_backend = "allgather_reducescatter"
            vc.additional_config = {}

            init_ascend_config(vc)

            self.assertEqual(vc.parallel_config.all2all_backend, "flashinfer_all2allv")
            self.assertFalse(enable_sp(vc))

    @_clean_up
    @patch("vllm_ascend.utils.model_uses_sfa_sparse", return_value=False)
    @patch("vllm_ascend.utils.enable_sp", return_value=True)
    @patch("vllm_ascend.platform.NPUPlatform.check_and_update_config")
    def test_factory_resolves_shared_expert_dp_and_ignores_retired_sp_pass(self, mock_fix, mock_enable_sp, mock_sparse):
        vc = VllmConfig()
        vc.parallel_config.enable_expert_parallel = True
        vc.parallel_config.tensor_parallel_size = 2
        vc.additional_config = {"enable_shared_expert_dp": True, "enable_sp_by_pass": True}

        config = init_ascend_config(vc)

        self.assertTrue(config.enable_shared_expert_dp)
        self.assertFalse(config.enable_sp_by_pass)

    @_clean_up
    @patch("vllm_ascend.platform.NPUPlatform.check_and_update_config")
    def test_vllm_config_is_factory_dependency_not_config_field(self, mock_fix):
        vc = VllmConfig()

        config = init_ascend_config(vc)

        self.assertNotIn("vllm_config", config.__pydantic_fields__)
        self.assertFalse(hasattr(config, "vllm_config"))

    @_clean_up
    @patch("vllm_ascend.utils.model_uses_sfa_sparse", return_value=True)
    @patch("vllm_ascend.platform.NPUPlatform.check_and_update_config")
    def test_private_sparse_layer_state_is_derived_on_factory_path(self, mock_fix, mock_sparse):
        vc = VllmConfig()
        vc.quant_config = SimpleNamespace(
            quant_description={"model.layers.3.self_attn.indexer.quant_type": "INT8_DYNAMIC"}
        )
        # enable_sparse_li_c8 is derived from indexer_kv_dtype (see
        # init_ascend_config): indexer_kv_dtype "int8" makes it active.
        vc.attention_config.indexer_kv_dtype = "int8"

        config = init_ascend_config(vc)

        self.assertTrue(config.is_sparse_li_c8_layer("model.layers.3.self_attn.indexer.k_cache"))
        self.assertFalse(config.is_sparse_li_c8_layer("model.layers.4.self_attn.indexer.k_cache"))

    @staticmethod
    def _init_sparse_li_config(quant_description, *, indexer_kv_dtype="int8", native_int8_sparse=True, use_sparse=True):
        """Derive a real AscendConfig from a delivered quant description."""
        profile = get_hardware_profile(AscendDeviceType.A3 if native_int8_sparse else AscendDeviceType.A5)
        vc = VllmConfig()
        vc.quant_config = SimpleNamespace(quant_description=quant_description)
        vc.attention_config.indexer_kv_dtype = indexer_kv_dtype
        with (
            patch("vllm_ascend.ascend_config.get_current_hardware_profile", return_value=profile),
            patch("vllm_ascend.utils.model_uses_sfa_sparse", return_value=use_sparse),
            patch("vllm_ascend.platform.NPUPlatform.check_and_update_config"),
        ):
            return init_ascend_config(vc)

    @_clean_up
    def test_native_int8_sparse_profile_gates_projection_only_selection(self):
        description = {"model.layers.3.self_attn.indexer.wq_b.weight": "W8A8_DYNAMIC"}
        # Without the native-int8-sparse capability (e.g. A5) a bare W8A8
        # projection must not select the C8 cache; an explicit indexer
        # quant_type still does.
        config = self._init_sparse_li_config(description, native_int8_sparse=False)
        self.assertFalse(config.is_sparse_li_c8_layer("model.layers.3.self_attn.indexer.k_cache"))
        config = self._init_sparse_li_config(
            {"model.layers.3.self_attn.indexer.quant_type": "INT8_DYNAMIC"}, native_int8_sparse=False
        )
        self.assertTrue(config.is_sparse_li_c8_layer("model.layers.3.self_attn.indexer.k_cache"))
        # With the capability the bare projection selects the layer.
        config = self._init_sparse_li_config(description)
        self.assertTrue(config.is_sparse_li_c8_layer("model.layers.3.self_attn.indexer.k_cache"))

    @_clean_up
    def test_delivered_int8_checkpoint_selects_all_dynamic_indexers(self):
        layers = [*range(3, 92, 4), 92]
        description = {
            f"language_model.model.layers.{layer}.self_attn.indexer.wq_b.weight": "W8A8_DYNAMIC" for layer in layers
        }
        config = self._init_sparse_li_config(description)
        for layer in layers:
            with self.subTest(layer=layer):
                self.assertTrue(
                    config.is_sparse_li_c8_layer(f"language_model.model.layers.{layer}.self_attn.indexer.k_cache")
                )
        self.assertEqual(len(config._sparse_li_c8_layer_ids), 24)
        self.assertEqual(config._sparse_li_c4_layer_ids, set())

    @_clean_up
    def test_float_rollbacks_and_unlisted_layers_remain_unquantized(self):
        config = self._init_sparse_li_config(
            {
                "model.layers.3.self_attn.indexer.wq_b.weight": "W8A8_DYNAMIC",
                "model.layers.7.self_attn.indexer.wq_b.weight": "FLOAT",
                "model.layers.11.self_attn.indexer.quant_type": "BF16",
            }
        )
        self.assertTrue(config.is_sparse_li_c8_layer("model.layers.3.self_attn.indexer.k_cache"))
        for layer in (7, 11, 15):
            with self.subTest(layer=layer):
                self.assertFalse(config.is_sparse_li_c8_layer(f"model.layers.{layer}.self_attn.indexer.k_cache"))

    @_clean_up
    def test_explicit_indexer_quant_type_overrides_projection_type(self):
        prefix = "model.layers.3.self_attn.indexer"
        for explicit_type in ("FLOAT", "BF16"):
            for projection_type in ("W8A8_DYNAMIC", "W8A8_MXFP8"):
                for explicit_first in (False, True):
                    with self.subTest(explicit_type=explicit_type, projection_type=projection_type):
                        entries = [(f"{prefix}.quant_type", explicit_type), (f"{prefix}.wq_b.weight", projection_type)]
                        config = self._init_sparse_li_config(dict(entries if explicit_first else reversed(entries)))
                        self.assertFalse(config.is_sparse_li_c8_layer(f"{prefix}.k_cache"))
                        self.assertFalse(config.is_sparse_li_c4_layer(f"{prefix}.k_cache"))
        config = self._init_sparse_li_config({f"{prefix}.quant_type": "INT8_DYNAMIC", f"{prefix}.wq_b.weight": "FLOAT"})
        self.assertTrue(config.is_sparse_li_c8_layer(f"{prefix}.k_cache"))

    @_clean_up
    def test_projection_type_does_not_enable_an_unrequested_cache_dtype(self):
        description = {"model.layers.3.self_attn.indexer.wq_b.weight": "W8A8_DYNAMIC"}
        # W8A8_DYNAMIC only joins the C8 parse list for int8 on capable
        # hardware, so the other indexer dtypes must not select it.
        for dtype in ("auto", "bfloat16", "fp8", "mxfp4"):
            with self.subTest(dtype=dtype):
                config = self._init_sparse_li_config(description, indexer_kv_dtype=dtype)
                self.assertFalse(config.is_sparse_li_c8_layer("model.layers.3.self_attn.indexer.k_cache"))
                self.assertFalse(config.is_sparse_li_c4_layer("model.layers.3.self_attn.indexer.k_cache"))
        # Sparse LI off entirely (model without a LightningIndexer).
        config = self._init_sparse_li_config(description, use_sparse=False)
        self.assertFalse(config.is_sparse_li_c8_layer("model.layers.3.self_attn.indexer.k_cache"))

    @_clean_up
    def test_mxfp4_checkpoint_routes_mxfp8_projections_to_c4_only(self):
        config = self._init_sparse_li_config(
            {"model.layers.3.self_attn.indexer.wq_b.weight": "W8A8_MXFP8"}, indexer_kv_dtype="mxfp4"
        )
        self.assertTrue(config.is_sparse_li_c4_layer("model.layers.3.self_attn.indexer.k_cache"))
        self.assertFalse(config.is_sparse_li_c8_layer("model.layers.3.self_attn.indexer.k_cache"))

    @_clean_up
    @patch("vllm_ascend.utils.model_uses_sfa_sparse", return_value=True)
    @patch("vllm_ascend.platform.NPUPlatform.check_and_update_config")
    def test_sparse_sfa_user_input_is_derived_on_factory_path(self, mock_fix, mock_sparse):
        vc = VllmConfig()
        vc.cache_config.cache_dtype = "fp8"

        config = init_ascend_config(vc)

        self.assertTrue(config.enable_sparse_sfa_c8)

    @_clean_up
    @patch("vllm_ascend.platform.NPUPlatform.check_and_update_config")
    def test_rejection_sampler_config_survives_factory(self, mock_fix):
        vc = VllmConfig()
        vc.additional_config = {
            "rejection_sampler_config": {
                "enable_block_verify": "false",
                "posterior_threshold": "0.8",
            }
        }

        config = init_ascend_config(vc)

        self.assertFalse(config.rejection_sampler_config.enable_block_verify)
        self.assertEqual(config.rejection_sampler_config.posterior_threshold, 0.8)

    @_clean_up
    @patch("vllm_ascend.platform.NPUPlatform.check_and_update_config")
    def test_rejection_sampler_config_rejects_block_verify(self, mock_fix):
        vc = VllmConfig()
        vc.additional_config = {"rejection_sampler_config": {"enable_block_verify": True}}

        with self.assertRaisesRegex(ValueError, "enable_block_verify is no longer supported"):
            init_ascend_config(vc)

    @_clean_up
    @patch("vllm_ascend.platform.NPUPlatform.check_and_update_config")
    def test_enable_kv_nz_is_deprecated_noop_with_27q1_warning(self, mock_fix):
        with patch("vllm_ascend.ascend_config.logger.warning_once") as mock_warning:
            # Omitting enable_kv_nz must not emit a deprecation warning.
            vc = VllmConfig()
            vc.additional_config = {}
            config = init_ascend_config(vc)
            self.assertFalse(config.enable_kv_nz)
            self.assertFalse(
                any("enable_kv_nz" in str(call.args[0]) for call in mock_warning.call_args_list),
                f"Unexpected enable_kv_nz warning: {mock_warning.call_args_list}",
            )

            # Passing enable_kv_nz is accepted as a no-op and warns of 27Q1 removal.
            for value in (True, False, "true"):
                with self.subTest(value=value):
                    clear_ascend_config()
                    mock_warning.reset_mock()
                    vc = VllmConfig()
                    vc.additional_config = {"enable_kv_nz": value}
                    config = init_ascend_config(vc)
                    self.assertFalse(config.enable_kv_nz)
                    kv_nz_warnings = [
                        str(call.args[0]) for call in mock_warning.call_args_list if "enable_kv_nz" in str(call.args[0])
                    ]
                    self.assertEqual(len(kv_nz_warnings), 1)
                    self.assertIn("27Q1", kv_nz_warnings[0])

            # Non-boolean values still fail fast.
            clear_ascend_config()
            vc = VllmConfig()
            vc.additional_config = {"enable_kv_nz": "invalid"}
            with self.assertRaisesRegex(ValueError, "additional_config.enable_kv_nz must be a boolean"):
                init_ascend_config(vc)

    @_clean_up
    @patch("vllm_ascend.platform.NPUPlatform.check_and_update_config")
    def test_refresh_string_false_reuses_cached_config(self, mock_fix):
        vc = VllmConfig()
        vc.additional_config = {"refresh": "false"}

        first = init_ascend_config(vc)
        second = init_ascend_config(vc)

        self.assertIs(first, second)

    @_clean_up
    @patch("vllm_ascend.platform.NPUPlatform.check_and_update_config")
    def test_refresh_rejects_non_boolean_integer(self, mock_fix):
        vc = VllmConfig()
        vc.additional_config = {"refresh": 2}

        with self.assertRaises(ValueError):
            init_ascend_config(vc)

    @_clean_up
    @patch("vllm_ascend.platform.NPUPlatform.check_and_update_config")
    def test_sparse_kv_offload_string_false_survives_factory(self, mock_fix):
        vc = VllmConfig()
        vc.additional_config = {"sparse_kv_offload_config": {"enabled": "false"}}

        config = init_ascend_config(vc)

        self.assertFalse(config.sparse_kv_offload_config.enabled)

    @_clean_up
    @patch("vllm_ascend.platform.NPUPlatform.check_and_update_config")
    def test_unknown_top_level_key_is_rejected(self, mock_fix):
        # A typo'd top-level key (not a declared field, not a bypass key) flows
        # into kwargs and extra="forbid" catches it. Previously the factory
        # filtered by __pydantic_fields__ which stripped typos silently; now
        # only _NON_USER_INPUT_KEYS is stripped, so typos reach pydantic and are rejected.
        vc = VllmConfig()
        vc.additional_config = {"unknown_option": True}
        with (
            patch("vllm_ascend.ascend_config.importlib.util.find_spec", return_value=None),
            self.assertRaises(ValueError),
        ):
            init_ascend_config(vc)

    @_clean_up
    @patch("vllm_ascend.ascend_config.logger.warning")
    @patch(
        "vllm_ascend.ascend_config.importlib.util.find_spec",
        side_effect=lambda name, *args, **kwargs: (
            object() if name == "vllm_omni" else real_find_spec(name, *args, **kwargs)
        ),
    )
    def test_omni_additional_config_warns_and_is_preserved(self, _mock_find_spec, mock_warning):
        vllm_config = VllmConfig()
        vllm_config.additional_config = {"vllm_omni_option": True}

        init_ascend_config(vllm_config)

        self.assertIs(vllm_config.additional_config["vllm_omni_option"], True)
        mock_warning.assert_any_call(
            "The following additional_config keys are invalid for vLLM-Ascend: %s. "
            "They may be used by vLLM-Omni or another project. "
            "Please remove them if they are not needed for your use case.",
            ["vllm_omni_option"],
        )

    @_clean_up
    @patch("vllm_ascend.platform.NPUPlatform.check_and_update_config")
    def test_combine_quant_mode_parsing(self, mock_fix):
        """Literal[0, 2, 3, 4] whitelist for combine_quant_mode.

        Unlike the plain-int top-level switches (e.g. weight_nz_mode), int
        strings ("4") and non-integers ("true") are rejected rather than
        lax-coerced, so a JSON-parsed value cannot sneak in a wrong mode.
        """
        cases = [
            ("unset_defaults_zero", None, False, 0),
            ("whitelisted_0", 0, False, 0),
            ("whitelisted_2", 2, False, 2),
            ("whitelisted_4", 4, False, 4),
            ("int_string_rejected", "4", True, None),
            ("non_integer_rejected", "true", True, None),
        ]
        for name, value, expect_error, expected in cases:
            with self.subTest(case=name):
                vc = VllmConfig()
                if value is not None:
                    vc.additional_config = {"combine_quant_mode": value}
                if expect_error:
                    with self.assertRaises(ValueError):
                        init_ascend_config(vc)
                else:
                    self.assertEqual(init_ascend_config(vc).combine_quant_mode, expected)


class TestKVPPConfig(TestBase):
    def test_graph_modes(self):
        for mode in CUDAGraphMode:
            with self.subTest(mode=mode):
                config = make_kvpp_config()
                config.model_config.enforce_eager = False
                config.compilation_config = SimpleNamespace(cudagraph_mode=mode)
                if mode == CUDAGraphMode.PIECEWISE:
                    kvpp = KVPPConfig.from_vllm_config(config)
                    kvpp.validate(config)
                    self.assertEqual(kvpp.size, 3)
                else:
                    with self.assertRaisesRegex(ValueError, "PIECEWISE"):
                        KVPPConfig.from_vllm_config(config).validate(config)

    def test_kv_transfer_connectors(self):
        mooncake = {"kv_connector": "MooncakeConnectorV2", "kv_role": "kv_producer"}
        push = {**mooncake, "kv_connector": "MooncakePushConnector"}
        store = {"kv_connector": "AscendStoreConnector", "kv_role": "kv_both"}

        def multi(children):
            return {
                "kv_connector": "MultiConnector",
                "kv_role": "kv_producer",
                "kv_connector_extra_config": {"connectors": children},
            }

        supported = (mooncake, push, store, multi([mooncake, store]), multi([store, mooncake]))
        consumer = {**mooncake, "kv_role": "kv_consumer"}
        unsupported = {**mooncake, "kv_connector": "MooncakeConnectorV1"}
        cases = (
            (consumer, "decode-only"),
            ({**push, "kv_role": "kv_consumer"}, "decode-only"),
            (multi([store, consumer]), "decode-only"),
            (unsupported, "MooncakeConnectorV1"),
            (multi([mooncake, unsupported]), "MooncakeConnectorV1"),
            (multi([]), "non-empty"),
            (multi([multi([mooncake])]), "MultiConnector"),
        )
        for transfer, message in (*((transfer, None) for transfer in supported), *cases):
            with self.subTest(transfer=transfer):
                config = make_kvpp_config()
                config.kv_transfer_config = KVTransferConfig(**deepcopy(transfer))
                kvpp = KVPPConfig.from_vllm_config(config)
                if message:
                    with self.assertRaisesRegex(ValueError, message):
                        kvpp.validate(config)
                else:
                    kvpp.validate(config)
                    self.assertEqual(kvpp.size, config.parallel_config.tensor_parallel_size)

    def test_replica_domain_excludes_pp_and_dp(self):
        for additional, tp, pcp, expected in (
            (None, 4, 2, 1),
            ({}, 4, 2, 1),
            ({"enable_kvpp": False}, 4, 2, 1),
            ({"enable_kvpp": "false"}, 4, 2, 1),
            ({"enable_kvpp": True}, 4, 1, 4),
            ({"enable_kvpp": "true"}, 4, 1, 4),
            ({"enable_kvpp": True}, 1, 1, 1),
            ({"enable_kvpp": True}, 1, 4, 4),
            ({"enable_kvpp": True}, 2, 2, 4),
            ({"enable_kvpp": True}, 4, 2, 8),
        ):
            with self.subTest(additional=additional, tp=tp, pcp=pcp):
                config = make_kvpp_config(tp, pcp)
                config.parallel_config.pipeline_parallel_size = 2
                config.parallel_config.data_parallel_size = 2
                config.additional_config = additional
                self.assertEqual(KVPPConfig.from_vllm_config(config).size, expected)
        config.additional_config = {"enable_kvpp": "invalid"}
        with self.assertRaisesRegex(ValueError, "enable_kvpp"):
            KVPPConfig.from_vllm_config(config)

    def test_platform_rejects_incompatible_layouts(self):
        for pcp, dcp, mla, hybrid, error in (
            (1, 2, True, False, "DCP"),
            (2, 2, True, False, "DCP"),
            (2, 4, True, False, "DCP"),
            (1, 1, False, False, "MLA"),
            (1, 1, True, True, "MLA"),
        ):
            with self.subTest(pcp=pcp, dcp=dcp, mla=mla, hybrid=hybrid):
                config = make_kvpp_config(tp=2, pcp=pcp)
                config.parallel_config.decode_context_parallel_size = dcp
                config.model_config.use_mla = mla
                config.model_config.is_hybrid = hybrid
                kvpp = KVPPConfig.from_vllm_config(config)
                # Validation must use the resolved layout even without the original switch.
                config.additional_config = {}
                with self.assertRaisesRegex(ValueError, error):
                    _validate_parallel_config(config, kvpp)

    @patch("vllm_ascend.platform.NPUPlatform.check_and_update_config")
    def test_config_factory_keeps_kvpp_enabled(self, _check_config):
        clear_ascend_config()
        self.addCleanup(clear_ascend_config)
        self.addCleanup(clear_enable_sp)
        config = VllmConfig(device_config=DeviceConfig(device="cpu"))
        config.parallel_config.tensor_parallel_size = 4
        config.additional_config = {"enable_kvpp": True}
        actual = init_ascend_config(config)
        self.assertEqual(actual.kvpp_config.size, 4)


class TestEngramSharedMemoryDefaults(TestBase):
    def test_deepseek_cpu_tables_require_sharing_with_dp_or_pcp(self):
        from vllm.config import EngramConfig

        import vllm_ascend.patch.platform.patch_engram_config  # noqa: F401

        for dp, pcp in ((2, 1), (1, 2)):
            for shared in (None, False, True):
                with self.subTest(dp=dp, pcp=pcp, shared=shared):
                    config = VllmConfig(device_config=DeviceConfig(device="cpu"))
                    assert isinstance(config.model_config, SimpleNamespace)
                    config.model_config.architecture = "DeepseekV41ForCausalLM"
                    config.model_config.hf_text_config.engram_layer_ids = [1]
                    config.parallel_config.data_parallel_size = dp
                    config.parallel_config.prefill_context_parallel_size = pcp
                    config.engram_config = None if shared is None else EngramConfig(dp_shared_memory=shared)
                    config._resolve_and_verify_engram_config()
                    ascend_config = AscendConfig(sparse_kv_offload_config=SparseKVOffloadConfig())
                    if shared is False:
                        with self.assertRaisesRegex(ValueError, rf"dp_shared_memory=true.*DP={dp}, PCP={pcp}"):
                            ascend_config.derive_and_validate(config)
                    else:
                        assert config.engram_config is not None
                        self.assertTrue(config.engram_config.dp_shared_memory)
                        ascend_config.derive_and_validate(config)

    def test_dp_shared_memory_not_set_when_cpu_offload_false(self):
        """dp_shared_memory requires cpu_offload=True (upstream constraint).

        When cpu_offload=False (e.g. ETP path with embedding_across_dp=True),
        derive_and_validate must NOT auto-enable dp_shared_memory, otherwise
        the upstream _validate_shared_memory raises ValueError.
        """
        topologies = (
            (1, 1, False),
            (2, 1, True),
            (1, 2, True),
            (2, 4, True),
        )
        for dp, pcp, _auto_shared in topologies:
            for shared in (False, True):
                with self.subTest(dp=dp, pcp=pcp, shared=shared):
                    config = VllmConfig(device_config=DeviceConfig(device="cpu"))
                    config.parallel_config.data_parallel_size = dp
                    config.parallel_config.prefill_context_parallel_size = pcp
                    config.engram_config = SimpleNamespace(cpu_offload=False, dp_shared_memory=shared)
                    ascend_config = AscendConfig(sparse_kv_offload_config=SparseKVOffloadConfig())
                    ascend_config.derive_and_validate(config)
                    # dp_shared_memory must remain unchanged when cpu_offload=False.
                    self.assertEqual(config.engram_config.dp_shared_memory, shared)

    def test_no_engram_config_is_preserved(self):
        config = VllmConfig(device_config=DeviceConfig(device="cpu"))
        config.engram_config = None
        AscendConfig(sparse_kv_offload_config=SparseKVOffloadConfig()).derive_and_validate(config)
        self.assertIsNone(config.engram_config)


class TestEplbPhaseForcing(TestBase):
    def test_phase_forced_to_all_with_data_parallel(self):
        config = VllmConfig(device_config=DeviceConfig(device="cpu"))
        config.parallel_config.data_parallel_size = 4
        config.parallel_config.enable_eplb = True
        config.additional_config = {"eplb_config": {"load_collection_phase": "prefill"}}
        ascend_config = AscendConfig(
            sparse_kv_offload_config=SparseKVOffloadConfig(),
            eplb_config=EplbConfig(load_collection_phase="prefill"),
        )

        with patch("vllm_ascend.ascend_config.logger.warning_once") as warning:
            ascend_config.derive_and_validate(config)

        self.assertEqual(ascend_config.eplb_config.load_collection_phase, "all")
        warning.assert_called_once()
        rendered_warning = warning.call_args.args[0] % warning.call_args.args[1:]
        self.assertIn("load_collection_phase", rendered_warning)
        self.assertIn("data_parallel_size", rendered_warning)
        # additional_config stays as the user wrote it: the forcing is applied
        # to the derived AscendConfig, not to the user's input dict.
        expected_config = {"eplb_config": {"load_collection_phase": "prefill"}}
        self.assertEqual(config.additional_config, expected_config)

    def test_phase_kept_with_single_data_parallel_rank(self):
        config = VllmConfig(device_config=DeviceConfig(device="cpu"))
        config.parallel_config.data_parallel_size = 1
        config.parallel_config.enable_eplb = True
        config.additional_config = {"eplb_config": {"load_collection_phase": "prefill"}}
        ascend_config = AscendConfig(
            sparse_kv_offload_config=SparseKVOffloadConfig(),
            eplb_config=EplbConfig(load_collection_phase="prefill"),
        )

        with patch("vllm_ascend.ascend_config.logger.warning_once") as warning:
            ascend_config.derive_and_validate(config)

        self.assertEqual(ascend_config.eplb_config.load_collection_phase, "prefill")
        warning.assert_not_called()
        expected_config = {"eplb_config": {"load_collection_phase": "prefill"}}
        self.assertEqual(config.additional_config, expected_config)


class TestEplbConfig(TestBase):
    """additional_config.eplb_config is validated on the derived AscendConfig."""

    @staticmethod
    def _build(eplb_config):
        return AscendConfig(
            sparse_kv_offload_config=SparseKVOffloadConfig(),
            eplb_config=EplbConfig.from_additional_config(eplb_config),
        )

    @staticmethod
    def _validate(eplb_config, vllm_config):
        # Same order as NPUPlatform.check_and_update_config.
        ascend_config = TestEplbConfig._build(eplb_config)
        ascend_config.derive_and_validate(vllm_config)
        _fix_upstream_eplb_config(vllm_config, ascend_config)
        return ascend_config

    @staticmethod
    def _vllm_config(enable_eplb=True):
        config = VllmConfig(device_config=DeviceConfig(device="cpu"))
        config.parallel_config.enable_eplb = enable_eplb
        return config

    def test_static_config(self):
        config = self._vllm_config()
        config.parallel_config.pipeline_parallel_size = 2
        config.parallel_config.eplb_config.use_async = False
        config.parallel_config.eplb_config.__dict__["_vllm_ascend_eplb_auto_selected"] = True

        with (
            patch("vllm_ascend.ascend_config.logger.warning") as derive_warning,
            patch("vllm_ascend.platform.logger.warning") as platform_warning,
        ):
            ascend_config = self._validate(
                {"mode": "static", "load_collection_phase": "decode", "expert_placement_path": "  deployment.json  "},
                config,
            )

        derive_warning.assert_not_called()
        platform_warning.assert_not_called()
        self.assertNotIn("_vllm_ascend_eplb_auto_selected", config.parallel_config.eplb_config.__dict__)
        self.assertEqual(ascend_config.eplb_config.expert_placement_path, "deployment.json")

        # Dynamic mode also accepts expert_placement_path (for placement export).
        self._validate({"mode": "dynamic", "expert_placement_path": "deployment.json"}, config)

    def test_static_rejects_incomplete_or_unsupported_config(self):
        for failure in ("disabled", "missing_path", "bad_mode", "bad_json", "sharded_state", "bigtensorloader"):
            with self.subTest(failure=failure):
                config = self._vllm_config()
                config.parallel_config.pipeline_parallel_size = 1
                fields = {"mode": "static", "expert_placement_path": "deployment.json"}
                if failure == "disabled":
                    config.parallel_config.enable_eplb = False
                elif failure == "missing_path":
                    fields.pop("expert_placement_path")
                elif failure == "bad_mode":
                    fields["mode"] = "auto"
                elif failure == "bad_json":
                    fields["expert_placement_path"] = "/tmp/.json"
                else:
                    config.load_config.load_format = failure
                with self.assertRaises(ValueError):
                    self._validate(fields, config)

    def test_rejects_eplb_settings_without_enable_eplb(self):
        config = self._vllm_config(enable_eplb=False)
        for fields in (
            {"mode": "static", "expert_placement_path": "deployment.json"},
            {"load_collection_phase": "prefill"},
            {"expert_placement_path": "/tmp/placement.json"},
        ):
            with self.subTest(fields=fields), self.assertRaisesRegex(ValueError, "requires --enable-eplb"):
                self._validate(fields, config)

        # Disabled drafts inherit the target-only settings and stay allowed.
        config.additional_config = {"eplb_config": {"load_collection_phase": "prefill"}}
        with draft_config_context():
            self._validate({"load_collection_phase": "prefill"}, config)

    def test_static_without_path_reports_enable_eplb_first(self):
        config = self._vllm_config(enable_eplb=False)

        # The problem to report is that EPLB is off, not that the placement path is missing.
        with self.assertRaisesRegex(ValueError, r"mode='static' requires --enable-eplb"):
            self._validate({"mode": "static"}, config)

        # With EPLB on, the missing placement path is what gets reported.
        config.parallel_config.enable_eplb = True
        with self.assertRaisesRegex(
            ValueError, "Static EPLB requires additional_config.eplb_config.expert_placement_path"
        ):
            self._validate({"mode": "static"}, config)

    def test_allows_v2_load_collection_phase(self):
        config = self._vllm_config()
        self._validate({"load_collection_phase": "prefill"}, config)
        self.assertIsNone(config.parallel_config.eplb_config.communicator)

    def test_allows_v2_stair_config(self):
        eplb_config = EplbConfig.from_additional_config({"stair_config": {"rank_transfer_limit": 2}})
        self.assertEqual(eplb_config.stair_config.rank_transfer_limit, 2)

    def test_expert_placement_path(self):
        config = self._vllm_config()
        config.parallel_config.pipeline_parallel_size = 2
        ascend_config = self._validate({"expert_placement_path": "/tmp/placement.json"}, config)
        self.assertEqual(ascend_config.eplb_config.expert_placement_path, "/tmp/placement.json")

        config.parallel_config.enable_eplb = False
        with self.assertRaisesRegex(ValueError, "requires --enable-eplb"):
            self._build({"expert_placement_path": "/tmp/placement.json"}).derive_and_validate(config)

        with self.assertRaisesRegex(ValueError, "must point to a .json file"):
            self._build({"expert_placement_path": "/tmp/.json"})

    def test_allows_load_collection_phase_with_dbo_and_spec_decode(self):
        config = self._vllm_config()
        config.parallel_config.enable_dbo = True
        config.speculative_config = SimpleNamespace(num_speculative_tokens=2)
        self._validate({"load_collection_phase": "decode"}, config)

    def test_warns_and_forces_async_mode(self):
        config = self._vllm_config()
        config.parallel_config.eplb_config.communicator = "torch_gloo"
        config.parallel_config.eplb_config.use_async = False

        with patch("vllm_ascend.platform.logger.warning") as warning:
            self._validate({}, config)

        self.assertTrue(config.parallel_config.eplb_config.use_async)
        self.assertEqual(config.parallel_config.eplb_config.communicator, "torch_gloo")
        warning.assert_called_once()

    def test_keeps_explicit_hixl_when_forcing_async(self):
        config = self._vllm_config()
        config.parallel_config.eplb_config.communicator = "hixl"
        config.parallel_config.eplb_config.use_async = False

        with patch("vllm_ascend.platform.logger.warning") as warning:
            self._validate({}, config)

        self.assertTrue(config.parallel_config.eplb_config.use_async)
        self.assertEqual(config.parallel_config.eplb_config.communicator, "hixl")
        warning.assert_called_once()

    def test_rejects_nccl_before_sync_normalization(self):
        config = self._vllm_config()
        config.parallel_config.eplb_config.communicator = "torch_nccl"
        config.parallel_config.eplb_config.use_async = False

        with self.assertRaisesRegex(ValueError, "torch_gloo"):
            self._validate({}, config)
        self.assertFalse(config.parallel_config.eplb_config.use_async)

    def test_async_keeps_gloo_auto_select(self):
        config = self._vllm_config()
        config.parallel_config.eplb_config.communicator = None
        config.parallel_config.eplb_config.use_async = True

        with patch("vllm_ascend.platform.logger.warning") as warning:
            self._validate({}, config)

        self.assertIsNone(config.parallel_config.eplb_config.communicator)
        warning.assert_not_called()

    def test_async_rejects_nccl_communicator(self):
        config = self._vllm_config()
        config.parallel_config.eplb_config.communicator = "torch_nccl"

        with self.assertRaisesRegex(ValueError, "torch_gloo"):
            self._validate({}, config)

    def test_async_rejects_nixl_communicator(self):
        config = self._vllm_config()
        config.parallel_config.eplb_config.communicator = "nixl"

        with self.assertRaisesRegex(ValueError, "got 'nixl'"):
            self._validate({}, config)

    def test_async_allows_hixl_communicator(self):
        config = self._vllm_config()
        config.parallel_config.eplb_config.communicator = "hixl"
        self._validate({}, config)
        self.assertEqual(config.parallel_config.eplb_config.communicator, "hixl")

    def test_from_additional_config_warns_and_ignores_unsupported_fields(self):
        eplb_config = {
            "load_collection_phase": "prefill",
            "unsupported_option": True,
            "policy": "stair",
            "not_a_v2_parameter": 1,
        }
        original = deepcopy(eplb_config)

        with patch("vllm_ascend.ascend_config.logger.warning_once") as warning:
            typed = EplbConfig.from_additional_config(eplb_config)

        self.assertEqual(typed, EplbConfig(load_collection_phase="prefill"))
        # The user's input is left exactly as written.
        self.assertEqual(eplb_config, original)
        warning.assert_called_once()
        rendered_warning = warning.call_args.args[0] % warning.call_args.args[1:]
        for supported_field in ("load_collection_phase", "stair_config", "rank_transfer_limit"):
            self.assertIn(supported_field, rendered_warning)
        for ignored_field in ("unsupported_option", "policy", "not_a_v2_parameter"):
            self.assertIn(ignored_field, rendered_warning)

    def test_from_additional_config_warns_and_ignores_unsupported_stair_fields(self):
        eplb_config = {"stair_config": {"rank_transfer_limit": 2, "hysteresis_relative": 0.1, "unknown_option": 1}}
        original = deepcopy(eplb_config)

        with patch("vllm_ascend.ascend_config.logger.warning_once") as warning:
            typed = EplbConfig.from_additional_config(eplb_config)

        self.assertEqual(typed, EplbConfig(stair_config={"rank_transfer_limit": 2}))
        self.assertEqual(eplb_config, original)
        warning.assert_called_once()
        rendered_warning = warning.call_args.args[0] % warning.call_args.args[1:]
        self.assertIn("placement_search_backtrack_limit", rendered_warning)
        self.assertIn("stair_config.hysteresis_relative", rendered_warning)
        self.assertIn("stair_config.unknown_option", rendered_warning)

    def test_from_additional_config_rejects_non_dict_input(self):
        with self.assertRaisesRegex(TypeError, "must be a dictionary"):
            EplbConfig.from_additional_config("static")

    def test_init_ascend_config_keeps_user_eplb_input(self):
        test_vllm_config = VllmConfig()
        test_vllm_config.parallel_config.enable_eplb = True
        additional_config = {"eplb_config": {"load_collection_phase": "prefill", "unsupported_option": True}}
        test_vllm_config.additional_config = additional_config
        self.addCleanup(clear_ascend_config)
        with patch("vllm_ascend.platform.NPUPlatform.check_and_update_config"):
            ascend_config = init_ascend_config(test_vllm_config)

        self.assertEqual(ascend_config.eplb_config, EplbConfig(load_collection_phase="prefill"))
        self.assertEqual(test_vllm_config.additional_config, additional_config)
