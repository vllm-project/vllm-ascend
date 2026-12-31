# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import time
from datetime import datetime
from pathlib import Path

import pytest
import torch
import yaml

from vllm_ascend.ops.triton.triton_utils import init_device_properties_triton
from vllm_ascend.utils import enable_custom_op

init_device_properties_triton()
enable_custom_op()
DURATION_THRESHOLD = 120
SLOW_COUNT_LIMIT = 5

_REPO_ROOT = Path(__file__).resolve().parents[4]
_SINGLECARD_DIR = Path(__file__).with_name("singlecard_ops")


_MANIFEST = _REPO_ROOT / ".github/workflows/configs/e2e_runners.yaml"
_META = yaml.safe_load(_MANIFEST.read_text()) or {} if _MANIFEST.is_file() else {}
# The packed single-card operator partition spans several mirror dirs, so
# membership comes from the manifest block, not the path.
_A3_2_OPS = set((_META.get("e2e_runners", {}) or {}).get("a3-2-ops") or [])
# Manual-only files staged by upstream #28292 (singlecard_ops/, multicard_ops_a3/,
# and a few root ops files); the slow-case circuit breaker applies to them.
_UNSCHEDULED = {str(p).replace("\\", "/") for p in (_META.get("unscheduled", []) or [])}


def _repo_rel(node_path: Path) -> str | None:
    try:
        return node_path.resolve().relative_to(_REPO_ROOT).as_posix()
    except ValueError:
        return None


def _is_singlecard_ops(node_path: Path) -> bool:
    if node_path.is_relative_to(_SINGLECARD_DIR):
        return True
    rel = _repo_rel(node_path)
    return rel is not None and rel in _A3_2_OPS


def _is_manual_ops(node_path: Path) -> bool:
    if node_path.is_relative_to(_SINGLECARD_DIR):
        return True
    rel = _repo_rel(node_path)
    return rel is not None and rel in _UNSCHEDULED


_per_file_slow_cases = {}
_current_file = None


@pytest.fixture(autouse=True)
def restore_singlecard_default_device(request):
    # Applies to the upstream manual singlecard tree and to the routed a3-2-ops
    # partition; multi-card ops (e.g. ops/fused_moe) keep their default device.
    if not _is_singlecard_ops(request.node.path):
        yield
        return

    device = torch.get_default_device()
    try:
        yield
    finally:
        try:
            if torch.npu.is_initialized():
                torch.npu.synchronize()
        finally:
            # None also removes the default-device dispatch mode when restoring CPU.
            torch.set_default_device(None if device.type == "cpu" else device)


def pytest_runtest_setup(item):
    item.start_time = time.time()


def pytest_runtest_teardown(item, nextitem):
    global _current_file

    # The slow-case circuit breaker is scoped to the upstream manual operator
    # tree (unscheduled); routed PR-CI ops must not be auto-skipped by it.
    if not _is_manual_ops(Path(item.fspath)):
        return

    file_path = item.fspath
    if not hasattr(item, "start_time"):
        return

    duration = time.time() - item.start_time

    if file_path not in _per_file_slow_cases:
        _per_file_slow_cases[file_path] = 0

    if duration > DURATION_THRESHOLD:
        _per_file_slow_cases[file_path] += 1
        cnt = _per_file_slow_cases[file_path]
        print(f" Detected that the test case took too long, ({cnt}/{SLOW_COUNT_LIMIT}):{duration:.2f}s")

        if cnt >= SLOW_COUNT_LIMIT:
            print(f"\n The number of timeout test cases  {file_path}   ≥{SLOW_COUNT_LIMIT}\n")
            _current_file = file_path


def pytest_runtest_call(item):
    if _current_file == item.fspath:
        print(f"CASE SKIP:{item.nodeid}")
        pytest.skip("The use case takes too long.")


@pytest.hookimpl(tryfirst=True, hookwrapper=True)
def pytest_runtest_makereport(item, call):
    """Hook to add timestamp to test reports"""
    start_time = datetime.now().strftime("[%H:%M:%S]")

    outcome = yield

    report = outcome.get_result()

    if report.when == "call":
        print(f"{start_time}")
