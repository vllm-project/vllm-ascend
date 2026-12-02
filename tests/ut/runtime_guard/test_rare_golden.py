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

# mypy: ignore-errors
"""Golden alert-correctness baseline for rare_chars (review T7).

Any change that alters detection results (rules / rare.json, table build,
native scoring, stream-gap semantics, layout handling) must regenerate the
golden explicitly on a dev machine:

    python -m tests.ut.runtime_guard.gen_rare_chars_golden

and explain the diff in the PR description. The baseline file is not in the
tree yet: until it is generated and committed, this test skips with a loud
reason so CI stays green without silently losing the guard.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from .gen_rare_chars_golden import GOLDEN_PATH


def test_rare_alerts_match_golden():
    if not GOLDEN_PATH.is_file():
        pytest.skip(
            "golden baseline not generated yet; run "
            "`python -m tests.ut.runtime_guard.gen_rare_chars_golden` on a dev "
            "machine and commit the JSON — this guard activates once it exists"
        )
    from .gen_rare_chars_golden import run_corpus

    golden = json.loads(GOLDEN_PATH.read_text(encoding="utf-8"))
    current = run_corpus()
    assert current == golden, (
        "rare_chars detection output drifted from the golden baseline "
        f"({GOLDEN_PATH}); if the change is intentional, regenerate the golden "
        "and explain the diff in the PR description"
    )
