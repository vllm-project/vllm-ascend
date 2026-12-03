#
# Copyright (c) 2025 Huawei Technologies Co., Ltd.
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
#

# mypy: ignore-errors
"""Import-order robustness: every deep module must import standalone.

Regression for the module cycle
``rare_chars -> runtime_config.__init__ -> config -> _defaults ->
detector_catalog -> rare_chars`` (and the logits_finite / spec_acceptance /
action edges via ``_defaults`` constants). Fixed by moving internal knobs to
the leaf module ``runtime_config._internal`` and resolving the package
façade's ``.config`` re-exports lazily (PEP 562).

Each case runs in a fresh subprocess so ``sys.modules`` ordering matches a
cold deep import — the order the engine, users, or tooling may hit.
"""

from __future__ import annotations

import subprocess
import sys

import pytest

# Every module that participates in (or guards against) the config/detector
# cycle. First-import-wins: each entry must succeed with an empty sys.modules.
_MODULES = [
    "vllm_ascend.observability.runtime_config",
    "vllm_ascend.observability.runtime_config._internal",
    "vllm_ascend.observability.runtime_config.schema",
    "vllm_ascend.observability.runtime_config.detector_catalog",
    "vllm_ascend.observability.runtime_config._defaults",
    "vllm_ascend.observability.runtime_config.config",
    "vllm_ascend.observability.runtime_guard.detector.rare_chars",
    "vllm_ascend.observability.runtime_guard.detector.logits_finite",
    "vllm_ascend.observability.runtime_guard.detector.spec_acceptance",
    "vllm_ascend.observability.runtime_guard.detector.token_repeat",
    "vllm_ascend.observability.runtime_guard.action.queue",
    "vllm_ascend.observability.runtime_guard.report",
]


@pytest.mark.parametrize("module", _MODULES)
def test_cold_deep_import(module: str) -> None:
    proc = subprocess.run(
        [sys.executable, "-c", f"import {module}"],
        capture_output=True,
        text=True,
        timeout=180,
    )
    assert proc.returncode == 0, (
        f"cold import of {module} failed (module cycle?):\n{proc.stderr[-2000:]}"
    )
