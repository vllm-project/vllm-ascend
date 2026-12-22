#
# Copyright (c) 2025 Huawei Technologies Co., Ltd. All Rights Reserved.
# This file is a part of the vllm-ascend project.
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

# mypy: ignore-errors
"""Regression: detector / catalog modules are importable as a first entry.

The ``runtime_config`` package used to eagerly import ``config.py`` in its
``__init__``, transitively pulling ``_defaults`` -> ``detector_catalog`` ->
every detector. Any detector module that imported a ``runtime_config``
submodule as the process's FIRST ``vllm_ascend`` import therefore hit a
circular import (the catalog re-imported the partially-initialized detector).
The fix: leaf constants moved to the dependency-free ``_constants`` module
(detectors import from there) and the package ``__init__`` lazily re-exports
``config.py`` names via PEP 562.
"""

import subprocess
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[4]

# Modules that used to (or could) sit on the import cycle: each must import
# cleanly as the very first ``vllm_ascend`` module of a fresh interpreter.
FIRST_ENTRY_MODULES = [
    "vllm_ascend.observability.runtime_config._constants",
    "vllm_ascend.observability.runtime_config.detector_catalog",
    "vllm_ascend.observability.runtime_guard.detector.spec_acceptance",
    "vllm_ascend.observability.runtime_guard.detector.logits_finite",
    "vllm_ascend.observability.runtime_guard.action.queue",
]


def test_modules_importable_as_first_vllm_ascend_entry():
    for mod in FIRST_ENTRY_MODULES:
        r = subprocess.run(
            [sys.executable, "-c", f"import {mod}"],
            capture_output=True,
            text=True,
            cwd=REPO_ROOT,
        )
        assert r.returncode == 0, f"direct import of {mod} failed:\n{r.stderr[-2000:]}"


def test_constants_module_is_dependency_free():
    """_constants is the cycle breaker: it must never import vllm_ascend."""
    import vllm_ascend.observability.runtime_config._constants as constants

    src = Path(constants.__file__).read_text(encoding="utf-8")
    # No vllm_ascend dependency in either import style (import / from-import).
    assert not any(line.strip().startswith(("import vllm_ascend", "from vllm_ascend")) for line in src.splitlines())
    assert not getattr(constants, "__path__", None)


def test_package_facade_still_exports_config_names():
    """The lazy __init__ keeps the public façade (PEP 562) working."""
    from vllm_ascend.observability.runtime_config import (
        ADDITIONAL_CONFIG_STRIP_KEYS,
        RuntimeConfig,
        build_runtime_config_from_additional,
        resolve_runtime_config_path,
        resolve_runtime_report_dir,
    )

    assert ADDITIONAL_CONFIG_STRIP_KEYS
    assert callable(build_runtime_config_from_additional)
    assert callable(resolve_runtime_config_path)
    assert callable(resolve_runtime_report_dir)
    assert RuntimeConfig is not None
