# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Read a NUL-separated merge group diff and emit CPU targets for select_tests.py."""

import json
import sys
import urllib.request
from pathlib import Path

from pr_ci_prepare import evaluate_path_filters, glob_match
from selection_mode import CPU_UT_ALIAS

COVERAGE_MAP = "https://vllm-ascend.obs.cn-north-4.myhuaweicloud.com/ci/precision-test/test_case_map.json"


def select_targets(paths: list[str]) -> list[str]:
    flags = evaluate_path_filters(paths)
    if flags["ut_relevant"] or (flags["src"] and flags["ci_pipeline_logic"]):
        return [CPU_UT_ALIAS]

    # A merge group has no single PR number. The coverage map records all
    # CPU tests as one batch, keyed by source paths relative to vllm_ascend.
    sources = {p.removeprefix("vllm_ascend/") for p in paths if glob_match(p, "vllm_ascend/**/*.py")}
    if sources:
        with urllib.request.urlopen(COVERAGE_MAP, timeout=60) as response:
            covered = json.load(response)[CPU_UT_ALIAS]["files"]
        if not isinstance(covered, dict) or not covered:
            raise ValueError("Invalid CPU coverage map")
        if sources.intersection(covered):
            return [CPU_UT_ALIAS]

    return [p for p in paths if glob_match(p, "tests/ut/**/test_*.py") and Path(p).is_file()]


if __name__ == "__main__":
    for target in select_targets(sys.stdin.buffer.read().decode().split("\0")[:-1]):
        print(target)
