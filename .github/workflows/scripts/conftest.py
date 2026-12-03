#
# Copyright (c) 2025 Huawei Technologies Co., Ltd. All Rights Reserved.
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
"""Pytest configuration for ``scripts/`` unit tests.

The ``select_tests`` module stores the per-file runner manifest in a
module-level global that is normally populated by ``main()`` from
``e2e_runners.yaml``. Tests that exercise the routing internals directly
need this global to be set. The :func:`_load_e2e_runners` autouse fixture
loads the real manifest once before each test, so internal-function tests
work in isolation.
"""

from __future__ import annotations

import importlib
import sys
from pathlib import Path

import pytest
import regex as re

_SCRIPT_DIR = Path(__file__).parent
if str(_SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(_SCRIPT_DIR))

sys.modules.setdefault("regex", re)
select_tests = importlib.import_module("select_tests")


@pytest.fixture(autouse=True)
def _load_e2e_runners():
    """Pre-populate ``select_tests._E2E_RUNNERS`` from the real manifest.

    Tests that call internal routing functions (``_resolve_partition``,
    ``_scan_e2e_test_dir``, etc.) depend on this global. Loading it from the
    real ``e2e_runners.yaml`` mirrors the production behavior of ``main()``.
    """
    select_tests._load_e2e_runners(_SCRIPT_DIR / "e2e_runners.yaml")
    yield
