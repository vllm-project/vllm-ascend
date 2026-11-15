# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import subprocess
import sys
from pathlib import Path

import pytest

from tools import check_forbidden_imports


@pytest.mark.parametrize(
    "relative",
    [
        "tools/inspect_vq2a8_checkpoint.py",
        "tools/repack_vq2a8_dspark.py",
        "csrc/gmm/mixed_w2_w4_grouped_matmul_swiglu_quant_down_weight_nz/"
        "examples/arch35/mixed_w2_w4_test/run_precision.py",
    ],
)
def test_standalone_cli_needs_no_site_packages(relative, tmp_path):
    script = Path(__file__).resolve().parents[3] / relative
    result = subprocess.run(
        [sys.executable, "-I", "-S", str(script), "--help"],
        cwd=tmp_path,
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, result.stderr
    assert "usage:" in result.stdout


def test_stdlib_re_exemption_does_not_relax_other_import_rules(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    relative = "tools/inspect_vq2a8_checkpoint.py"
    path = tmp_path / relative
    path.parent.mkdir()
    path.write_text("import re\n", encoding="utf-8")
    assert check_forbidden_imports.check_file(relative) == 0

    for forbidden in ("pickle", "triton"):
        path.write_text(f"import re\nimport {forbidden}\n", encoding="utf-8")
        assert check_forbidden_imports.check_file(relative) == 1

    other = tmp_path / "tools/other.py"
    other.write_text("import re\n", encoding="utf-8")
    assert check_forbidden_imports.check_file("tools/other.py") == 1
