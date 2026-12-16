#
# Copyright (c) 2026 vLLM Ascend contributors.
# Licensed under the Apache License, Version 2.0.
#
"""Exercise the packed operator runner with CPU-only pytest files."""

import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

RUNNER = Path(__file__).resolve().parents[1] / "run_selected_tests.sh"

pytestmark = pytest.mark.skipif(
    sys.platform != "linux" or shutil.which("bash") is None,
    reason="the selected-tests runner requires Bash and GNU tail",
)


@pytest.mark.parametrize(("num_cards", "mode"), [(2, "with-device"), (1, "without-device")])
@pytest.mark.parametrize(
    ("source", "expected_status", "expected_result"),
    [
        pytest.param("import pytest\npytest.skip('unsupported', allow_module_level=True)\n", 0, "SKIPPED", id="skip"),
        pytest.param("# No tests defined.\n", 5, "FAILED", id="empty"),
        pytest.param("def test_case():\n    assert False\n", 1, "FAILED", id="failure"),
    ],
)
def test_packed_ops_collection_outcome(tmp_path, num_cards, mode, source, expected_status, expected_result):
    runner = tmp_path / RUNNER.name
    # Normalize Windows checkout line endings when running the test under WSL.
    runner.write_text(RUNNER.read_text(encoding="utf-8"), encoding="utf-8")
    ops_dir = Path("tests/e2e/pull_request/two_card/ops")
    (tmp_path / ops_dir).mkdir(parents=True)
    target = ops_dir / "test_case.py"
    (tmp_path / target).write_text(source, encoding="utf-8")
    targets = [target.as_posix()]
    if num_cards == 2:
        passing_target = ops_dir / "test_passing.py"
        (tmp_path / passing_target).write_text("def test_passes():\n    pass\n", encoding="utf-8")
        targets.append(passing_target.as_posix())

    env = os.environ | {
        "CI": "false",
        "ENABLE_COVERAGE": "false",
        "PATH": f"{Path(sys.executable).parent}{os.pathsep}{os.environ['PATH']}",
        "PYTEST_ADDOPTS": "",
        "PYTEST_DISABLE_PLUGIN_AUTOLOAD": "1",
        "RUNNER_TEMP": str(tmp_path),
    }
    result = subprocess.run(
        ["bash", str(runner), "a3", str(num_cards), mode, *targets],
        cwd=tmp_path,
        env=env,
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )
    log = result.stdout + result.stderr
    label = "ops npu0 (1 targets)" if num_cards == 2 else "ops (1 targets)"
    assert f"{expected_result}: {label}" in log, log
    assert result.returncode == expected_status, log
    if num_cards == 2:
        assert "PASSED: ops npu1 (1 targets)" in log, log
