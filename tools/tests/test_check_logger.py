# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
import shutil
import subprocess
from pathlib import Path

import pytest


@pytest.mark.skipif(shutil.which("bash") is None, reason="The logger hook requires Bash")
def test_check_logger_in_checkout_with_spaces(tmp_path):
    root = tmp_path / "checkout with spaces"
    (root / "tools").mkdir(parents=True)
    shutil.copyfile(Path(__file__).parents[1] / "check_logger.sh", root / "tools/check_logger.sh")
    package = root / "vllm_ascend"
    package.mkdir()
    for name in ("first.py", "second.py"):
        (package / name).write_text("from vllm.logger import init_logger\nlogger = init_logger(__name__)\n")

    result = subprocess.run(["bash", "tools/check_logger.sh"], cwd=root, capture_output=True, encoding="utf-8")

    assert result.returncode == 1, result.stderr
    assert "Found 2 violation(s)" in result.stdout
    assert "first.py:2: logger = init_logger(__name__)" in result.stdout
    assert "second.py:2: logger = init_logger(__name__)" in result.stdout
