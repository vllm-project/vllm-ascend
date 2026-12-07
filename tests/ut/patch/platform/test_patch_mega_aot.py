# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.
"""Exercise the startup override without importing device-dependent patches."""

import functools
import os
import runpy
import sys
import unittest
from collections.abc import Callable
from pathlib import Path
from types import ModuleType
from unittest.mock import Mock, patch

PATCH_FILE = Path(__file__).resolve().parents[4] / "vllm_ascend/patch/platform/patch_mega_aot.py"
MEGA_AOT_ENV = "VLLM_USE_MEGA_AOT_ARTIFACT"


class _EnvModule(ModuleType):
    def __init__(self, registry: dict[str, Callable]):
        super().__init__("vllm.envs")
        self.environment_variables = registry

    def __getattr__(self, name):
        if name not in self.environment_variables:
            raise AttributeError(name)
        return self.environment_variables[name]()


class TestMegaAotPatch(unittest.TestCase):
    def setUp(self):
        self.aot_getter = Mock(return_value=True)
        self.standalone_getter = Mock(return_value=True)
        self.registry: dict[str, Callable] = {
            MEGA_AOT_ENV: lambda: os.environ.get(MEGA_AOT_ENV, "1") == "1",
            "VLLM_USE_AOT_COMPILE": self.aot_getter,
            "VLLM_USE_STANDALONE_COMPILE": self.standalone_getter,
        }
        self.envs = _EnvModule(self.registry)

    def _load_patch(self):
        with patch.dict(sys.modules, {"vllm": Mock(envs=self.envs), "vllm.envs": self.envs}):
            return runpy.run_path(str(PATCH_FILE))

    def test_default_and_explicit_mega_settings_use_fx_cache(self):
        for value in (None, "0", "1"):
            with self.subTest(value=value), patch.dict(os.environ):
                if value is None:
                    os.environ.pop(MEGA_AOT_ENV, None)
                else:
                    os.environ[MEGA_AOT_ENV] = value
                self.registry[MEGA_AOT_ENV] = lambda: os.environ.get(MEGA_AOT_ENV, "1") == "1"
                self.assertEqual(self.envs.VLLM_USE_MEGA_AOT_ARTIFACT, value != "0")
                before = dict(os.environ)
                self._load_patch()
                self.assertFalse(self.envs.VLLM_USE_MEGA_AOT_ARTIFACT)
                # compile_factors() reads registry getters directly, whereas
                # backend selection reads module attributes. Both must agree.
                self.assertFalse(self.registry[MEGA_AOT_ENV]())
                self.assertEqual(dict(os.environ), before)

    def test_preserves_other_compilation_controls(self):
        self._load_patch()
        self.assertIs(self.registry["VLLM_USE_AOT_COMPILE"], self.aot_getter)
        self.assertIs(self.registry["VLLM_USE_STANDALONE_COMPILE"], self.standalone_getter)
        self.assertTrue(self.envs.VLLM_USE_AOT_COMPILE)
        self.aot_getter.return_value = False
        self.assertFalse(self.envs.VLLM_USE_AOT_COMPILE)

    def test_invalidates_previously_cached_setting(self):
        getter = functools.cache(self.envs.__getattr__)
        with patch.object(self.envs, "__getattr__", getter), patch.dict(os.environ, {MEGA_AOT_ENV: "1"}):
            self.assertTrue(getter(MEGA_AOT_ENV))
            self._load_patch()
            self.assertFalse(getter(MEGA_AOT_ENV))
            self.assertIs(self.envs.__getattr__, getter)
            self.assertTrue(getter("VLLM_USE_AOT_COMPILE"))

    def test_repeated_installation_is_idempotent(self):
        module = self._load_patch()
        getter = self.registry[MEGA_AOT_ENV]
        module["_apply_patch"]()
        self.assertIs(self.registry[MEGA_AOT_ENV], getter)
        self.assertFalse(getter())

    def test_older_vllm_without_mega_artifacts_is_unchanged(self):
        del self.registry[MEGA_AOT_ENV]
        before = self.registry.copy()
        self._load_patch()
        self.assertEqual(self.registry, before)


if __name__ == "__main__":
    unittest.main()
