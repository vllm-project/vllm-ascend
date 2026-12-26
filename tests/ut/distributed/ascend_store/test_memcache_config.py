#
# Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.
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

import os
import sys
import tempfile
import types
import unittest
from collections.abc import Callable
from contextlib import contextmanager
from typing import Any
from unittest.mock import patch

import regex as re

import tests.ut.distributed.ascend_store._mock_deps  # noqa: F401, E402
from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.backend import (
    memcache_backend as memcache_module,
)


@contextmanager
def _without_env(*keys):
    with patch.dict(os.environ):
        for key in keys:
            os.environ.pop(key, None)
        yield


class _TempConfigMixin:
    addCleanup: Callable[..., None]

    def write_config(self, content):
        with tempfile.NamedTemporaryFile("w", suffix=".conf", delete=False, encoding="utf-8") as handle:
            handle.write(content)
        self.addCleanup(os.unlink, handle.name)
        return handle.name


class TestMemcacheConfigHelpers(_TempConfigMixin, unittest.TestCase):
    DRAM_KEY = "ock.mmc.local_service.dram.size"
    HBM_KEY = "ock.mmc.local_service.hbm.size"
    STORAGE_KEY = "ock.mmc.local_service.storage.enabled"
    PROTOCOL_KEY = "ock.mmc.local_service.protocol"

    def test_read_local_settings_filters_comments_and_duplicates(self):
        path = self.write_config(
            """
            # comment
            ; another comment
            unrelated.key=1
            ock.mmc.local_service.protocol = host_tcp
            malformed line
            ock.mmc.local_service.dram.size=0GB
            """
        )
        with patch.dict(os.environ, {"MMC_LOCAL_CONFIG_PATH": path}):
            settings = memcache_module.read_memcache_local_settings(self.PROTOCOL_KEY, self.DRAM_KEY)
        self.assertEqual(settings, {self.PROTOCOL_KEY: "host_tcp", self.DRAM_KEY: "0GB"})

    def test_read_local_settings_rejects_or_keeps_first_duplicate(self):
        path = self.write_config(f"{self.PROTOCOL_KEY}=host_tcp\n{self.PROTOCOL_KEY}=other\n")
        with patch.dict(os.environ, {"MMC_LOCAL_CONFIG_PATH": path}):
            with self.assertRaisesRegex(ValueError, "duplicate"):
                memcache_module.read_memcache_local_settings(self.PROTOCOL_KEY)
            settings = memcache_module.read_memcache_local_settings(self.PROTOCOL_KEY, reject_duplicates=False)
        self.assertEqual(settings[self.PROTOCOL_KEY], "host_tcp")

    def test_read_local_settings_requires_env_var(self):
        with _without_env("MMC_LOCAL_CONFIG_PATH"), self.assertRaisesRegex(ValueError, "MMC_LOCAL_CONFIG_PATH"):
            memcache_module.read_memcache_local_settings(self.PROTOCOL_KEY)

    def test_meta_prefetch_configuration(self):
        with _without_env("MMC_META_CONFIG_PATH"):
            self.assertFalse(memcache_module.memcache_meta_prefetch_configured())
        with patch.dict(os.environ, {"MMC_META_CONFIG_PATH": "/nonexistent/meta.conf"}):
            self.assertFalse(memcache_module.memcache_meta_prefetch_configured())
        path = self.write_config("ock.mmc.storage.prefetch.enabled = true # inline comment\n")
        with patch.dict(os.environ, {"MMC_META_CONFIG_PATH": path}):
            self.assertTrue(memcache_module.memcache_meta_prefetch_configured())
        path = self.write_config("ock.mmc.storage.prefetch.enabled = false\n")
        with patch.dict(os.environ, {"MMC_META_CONFIG_PATH": path}):
            self.assertFalse(memcache_module.memcache_meta_prefetch_configured())

    def test_validate_standalone_worker_config_accepts_zero_capacity(self):
        cases = [
            f"{self.DRAM_KEY}=0GB",
            f"{self.DRAM_KEY}=0.0\n{self.HBM_KEY}=0",
            f"{self.DRAM_KEY}=0b\n{self.HBM_KEY}=.0\n{self.STORAGE_KEY}=false",
            f"{self.DRAM_KEY}=0\n{self.STORAGE_KEY}=FALSE",
        ]
        for content in cases:
            with self.subTest(content=content):
                path = self.write_config(content)
                with patch.dict(os.environ, {"MMC_LOCAL_CONFIG_PATH": path}):
                    memcache_module.validate_standalone_memcache_worker_config()

    def test_validate_standalone_worker_config_rejects_nonzero_or_missing_fields(self):
        cases = [
            (
                "missing dram",
                f"Missing required field {self.DRAM_KEY}",
                f"{self.HBM_KEY}=0",
            ),
            (
                "nonzero dram",
                f"Set {self.DRAM_KEY}=0GB",
                f"{self.DRAM_KEY}=1GB",
            ),
            (
                "nonzero hbm",
                f"Set {self.HBM_KEY}=0GB",
                f"{self.DRAM_KEY}=0\n{self.HBM_KEY}=1GB",
            ),
            (
                "storage enabled",
                f"Set {self.STORAGE_KEY}=false",
                f"{self.DRAM_KEY}=0\n{self.STORAGE_KEY}=true",
            ),
        ]
        for name, expected_message, content in cases:
            with self.subTest(case=name):
                path = self.write_config(content)
                with (
                    patch.dict(os.environ, {"MMC_LOCAL_CONFIG_PATH": path}),
                    self.assertRaisesRegex(ValueError, re.escape(expected_message)),
                ):
                    memcache_module.validate_standalone_memcache_worker_config()

    def test_validate_standalone_worker_config_wraps_config_read_errors(self):
        with _without_env("MMC_LOCAL_CONFIG_PATH"), self.assertRaisesRegex(ValueError, "standalone MemCache"):
            memcache_module.validate_standalone_memcache_worker_config()

    def test_memcache_protocol_and_hisparse_guard(self):
        path = self.write_config(f"{self.PROTOCOL_KEY}=host_tcp\n")
        with patch.dict(os.environ, {"MMC_LOCAL_CONFIG_PATH": path}):
            self.assertEqual(memcache_module._get_memcache_protocol(), "host_tcp")
            memcache_module.require_hisparse_host_tcp()
        path = self.write_config(f"{self.PROTOCOL_KEY}=device_sdma\n")
        with (
            patch.dict(os.environ, {"MMC_LOCAL_CONFIG_PATH": path}),
            self.assertRaisesRegex(ValueError, "host_tcp"),
        ):
            memcache_module.require_hisparse_host_tcp()
        path = self.write_config("")
        with patch.dict(os.environ, {"MMC_LOCAL_CONFIG_PATH": path}):
            self.assertIsNone(memcache_module._get_memcache_protocol())
            with self.assertRaisesRegex(ValueError, "got None"):
                memcache_module.require_hisparse_host_tcp()

    def test_validate_device_ub_qos(self):
        for value in (None, "", "  "):
            with self.subTest(value=value), _without_env("MF_DEVICE_UB_QOS"):
                if value is not None:
                    os.environ["MF_DEVICE_UB_QOS"] = value
                memcache_module._validate_device_ub_qos()
        for value in ("abc", "-1", "8"):
            with (
                self.subTest(value=value),
                patch.dict(os.environ, {"MF_DEVICE_UB_QOS": value}),
                self.assertRaises(ValueError),
            ):
                memcache_module._validate_device_ub_qos()
        with (
            patch.dict(os.environ, {"MF_DEVICE_UB_QOS": "5"}),
            patch.object(memcache_module.logger, "warning") as warning,
        ):
            memcache_module._validate_device_ub_qos()
            warning.assert_called_once()
        with (
            patch.dict(os.environ, {"MF_DEVICE_UB_QOS": "4"}),
            patch.object(memcache_module.logger, "warning") as warning,
        ):
            memcache_module._validate_device_ub_qos()
            warning.assert_not_called()

    def test_read_driver_innerversion(self):
        with patch.object(memcache_module, "ASCEND_DRIVER_VERSION_INFO_PATH", "/nonexistent/version.info"):
            self.assertIsNone(memcache_module._read_driver_innerversion())
        path = self.write_config("Innerversion=24.1.0\nVersion=23.0.0\n")
        with patch.object(memcache_module, "ASCEND_DRIVER_VERSION_INFO_PATH", path):
            self.assertEqual(memcache_module._read_driver_innerversion(), "24.1.0")
        path = self.write_config("Version = 23.0.0\nignored\n")
        with patch.object(memcache_module, "ASCEND_DRIVER_VERSION_INFO_PATH", path):
            self.assertEqual(memcache_module._read_driver_innerversion(), "23.0.0")
        path = self.write_config("Innerversion=\nVersion=\n")
        with patch.object(memcache_module, "ASCEND_DRIVER_VERSION_INFO_PATH", path):
            self.assertIsNone(memcache_module._read_driver_innerversion())


class TestMemcacheSessionPlacement(unittest.TestCase):
    def _fake_memcache_module(self, *, supports_session_ids):
        class ReplicateConfig:
            def __init__(self):
                if supports_session_ids:
                    self.sessionIds = None

        module: Any = types.ModuleType("memcache_hybrid")
        module.ReplicateConfig = ReplicateConfig
        return module

    def test_make_session_replicate_config_copies_session_ids(self):
        session_ids = ["session-a", "session-b"]
        fake = self._fake_memcache_module(supports_session_ids=True)
        with patch.dict(sys.modules, {"memcache_hybrid": fake}):
            config = memcache_module._make_session_replicate_config(session_ids)
        session_ids.append("session-c")
        self.assertEqual(config.sessionIds, ["session-a", "session-b"])

    def test_call_with_session_placement_uses_config_when_supported(self):
        calls = []

        def func(*args, **kwargs):
            calls.append((args, kwargs))
            return "ok"

        with (
            patch.object(memcache_module, "_probe_session_placement", return_value=True),
            patch.object(memcache_module, "_make_session_replicate_config", return_value="cfg"),
        ):
            self.assertEqual(memcache_module._call_with_session_placement(["s"], func, 1), "ok")
        self.assertEqual(calls, [((1, "cfg"), {})])

    def test_call_with_session_placement_falls_back_for_legacy_sdk(self):
        calls = []

        def func(*args, **kwargs):
            calls.append((args, kwargs))
            if len(args) > 1:
                raise TypeError("legacy SDK")
            return "legacy"

        with (
            patch.object(memcache_module, "_probe_session_placement", return_value=True),
            patch.object(memcache_module, "_make_session_replicate_config", return_value="cfg"),
            patch.object(memcache_module, "_disable_session_placement") as disable,
        ):
            self.assertEqual(memcache_module._call_with_session_placement(["s"], func, 1), "legacy")
            disable.assert_called_once()
        self.assertEqual(len(calls), 2)
        self.assertEqual(calls[-1], ((1,), {}))

    def test_call_with_session_placement_skips_config_when_unsupported(self):
        calls = []

        def func(*args):
            calls.append(args)
            return "ok"

        with patch.object(memcache_module, "_probe_session_placement", return_value=False):
            self.assertEqual(memcache_module._call_with_session_placement(["s"], func, 1), "ok")
        self.assertEqual(calls, [(1,)])

    def test_disable_session_placement_marks_unsupported(self):
        with patch.object(memcache_module, "_session_placement_supported", None):
            with patch.object(memcache_module.logger, "warning") as warning:
                memcache_module._disable_session_placement(TypeError("old sdk"))
            warning.assert_called_once()
            self.assertFalse(memcache_module._session_placement_supported)


if __name__ == "__main__":
    unittest.main()
