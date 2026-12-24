# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 vLLM Ascend contributors.
"""Exercise the release workflow's inline CodeQL detector."""

import json
import shutil
import subprocess
from pathlib import Path

import pytest
import yaml


@pytest.mark.parametrize(
    ("base_ref", "changed", "tag", "matrix"),
    [
        ("main", "ACTIONS", "codeql-main", [{"language": "actions"}]),
        ("releases/v0.35.0rc", "PYTHON", "codeql-releases-v0.35.0rc", [{"language": "python"}]),
        ("releases/v0.35.0rc", None, "lite-tools", [{"language": "none"}]),
    ],
)
def test_codeql_detection(tmp_path, monkeypatch, base_ref, changed, tag, matrix):
    workflow = Path(__file__).resolve().parents[2] / "pr_test.yaml"
    steps = yaml.safe_load(workflow.read_text(encoding="utf-8"))["jobs"]["codeql-detect"]["steps"]
    step = next(step for step in steps if step.get("id") == "select")
    output = tmp_path / "outputs"
    monkeypatch.setenv("GITHUB_OUTPUT", str(output))
    monkeypatch.setenv("GITHUB_BASE_REF", base_ref)
    for key, value in step["env"].items():
        if key.startswith("CHANGED_"):
            value = "true" if key == f"CHANGED_{changed}" else "false"
        monkeypatch.setenv(key, value)

    subprocess.run([shutil.which("bash") or "bash", "-e", "-c", step["run"]], check=True)
    outputs = dict(line.split("=", 1) for line in output.read_text(encoding="utf-8").splitlines())
    assert outputs["image"].endswith(f"/vllm-ascend-ci:{tag}")
    assert json.loads(outputs["matrix"]) == matrix
