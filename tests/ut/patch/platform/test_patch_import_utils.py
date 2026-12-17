# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.
"""Exercise the optional-module probe patch without an NPU or torchcodec."""

import importlib
import importlib.util
import os
import runpy
import sys
import tempfile
import unittest
from pathlib import Path
from types import ModuleType
from unittest.mock import patch

PATCH_FILE = Path(__file__).resolve().parents[4] / "vllm_ascend/patch/platform/patch_import_utils.py"
MISSING_PKG = "_vllm_ascend_ut_missing_parent_pkg"


def _make_import_utils():
    """A fake ``vllm.utils.import_utils`` with vLLM 0.35's unpatched probe."""
    module = ModuleType("vllm.utils.import_utils")
    records = []

    class _Logger:
        def warning(self, msg, *args, **kwargs):
            records.append(("warning", msg, args, kwargs.get("exc_info")))

        def debug(self, msg, *args, **kwargs):
            records.append(("debug", msg, args))

    def _has_module(module_name: str) -> bool:
        try:
            if importlib.util.find_spec(module_name) is None:
                return False
            importlib.import_module(module_name)
        except Exception:
            module.logger.warning("Module %s was found but failed to import", module_name, exc_info=True)
            return False
        return True

    module._has_module = _has_module
    module.logger = _Logger()
    module.records = records
    return module


class TestImportUtilsPatch(unittest.TestCase):
    def setUp(self):
        self.import_utils = _make_import_utils()
        self.sys_modules = {
            "vllm": ModuleType("vllm"),
            "vllm.utils": ModuleType("vllm.utils"),
            "vllm.utils.import_utils": self.import_utils,
        }
        self.patcher = patch.dict(sys.modules, self.sys_modules)
        self.patcher.start()
        self.addCleanup(self.patcher.stop)
        self.ns = runpy.run_path(str(PATCH_FILE))

    def _patched(self, module_name: str) -> bool:
        return self.import_utils._has_module(module_name)

    def _warnings(self):
        return [record for record in self.import_utils.records if record[0] == "warning"]

    def test_missing_parent_is_silent(self):
        # find_spec("torchcodec.decoders") raises ModuleNotFoundError for the
        # absent parent instead of returning None; the patch treats that as
        # "not installed" without a warning.
        self.assertFalse(self._patched(f"{MISSING_PKG}.child"))
        self.assertEqual(self._warnings(), [])

    def test_absent_plain_module_stays_silent(self):
        self.assertFalse(self._patched(MISSING_PKG))
        self.assertEqual(self._warnings(), [])

    def test_installed_module_still_resolves(self):
        self.assertTrue(self._patched("json"))

    def test_missing_submodule_of_installed_parent_stays_silent(self):
        self.assertFalse(self._patched("json.no_such_submodule"))
        self.assertEqual(self._warnings(), [])

    def test_broken_install_still_warns(self):
        # The parent package exists but its import fails on a missing native
        # dependency: the upstream probe must still report it.
        with tempfile.TemporaryDirectory() as tmp:
            pkg = os.path.join(tmp, "broken_pkg")
            os.makedirs(pkg)
            with open(os.path.join(pkg, "__init__.py"), "w", encoding="utf-8") as f:
                f.write("import _vllm_ascend_ut_nonexistent_dependency\n")
            sys.path.insert(0, tmp)
            self.addCleanup(sys.path.remove, tmp)
            try:
                self.assertFalse(self._patched("broken_pkg"))
            finally:
                sys.modules.pop("broken_pkg", None)
                sys.modules.pop("_vllm_ascend_ut_nonexistent_dependency", None)
            self.assertEqual(len(self._warnings()), 1)

    def test_reapplying_is_idempotent(self):
        first = self.import_utils._has_module
        self.ns["_apply_patch"]()
        self.assertIs(self.import_utils._has_module, first)


if __name__ == "__main__":
    unittest.main()
