"""Tests for resolve_nightly_tests.py matrix allowlist handling."""

from __future__ import annotations

import json

import pytest
import resolve_nightly_tests
from runner_labels import label_matrices

PR_MATRIX_FILE = "./pr/.github/workflows/configs/nightly_config.yaml"
BASE_MATRIX_FILE = ".github/workflows/configs/nightly_config.yaml"
OUTPUTS = {"nightly_matrix": "a2.accuracy.nightly"}


def _write(path, text):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")


def _actionlint_yaml(labels):
    return "self-hosted-runner:\n  labels:\n" + "".join(f"    - {label}\n" for label in labels)


def _setup_repo(tmp_path, monkeypatch, *, base_labels, pr_labels=None, pr_entries="", base_entries="[]"):
    _write(tmp_path / ".github" / "actionlint.yaml", _actionlint_yaml(base_labels))
    _write(
        tmp_path / ".github" / "workflows" / "configs" / "nightly_config.yaml",
        f"a2:\n  accuracy:\n    nightly: {base_entries}\n",
    )
    _write(
        tmp_path / "pr" / ".github" / "workflows" / "configs" / "nightly_config.yaml",
        "a2:\n  accuracy:\n    nightly:\n" + pr_entries,
    )
    _write(
        tmp_path / "pr" / ".github" / "actionlint.yaml",
        _actionlint_yaml(pr_labels if pr_labels is not None else base_labels),
    )
    monkeypatch.chdir(tmp_path)


def _run_matrix(monkeypatch, matrix_file, outputs, github_output, priority=5):
    monkeypatch.setenv("MATRIX_FILE", matrix_file)
    monkeypatch.setenv("MATRIX_OUTPUTS", json.dumps(outputs))
    monkeypatch.setenv("GITHUB_OUTPUT", str(github_output))
    resolve_nightly_tests.cmd_matrix(None)
    result = {}
    with github_output.open(encoding="utf-8") as lines:
        for line in label_matrices(lines, outputs, priority):
            key, value = line.split("=", 1)
            result[key] = json.loads(value)
    return result


def test_pr_entry_uses_base_actionlint_labels(tmp_path, monkeypatch):
    _setup_repo(
        tmp_path,
        monkeypatch,
        base_labels=["linux-aarch64-a3-800i-2"],
        pr_entries=("      - name: existing\n        os: linux-aarch64-a3-800i-2\n"),
    )
    out = _run_matrix(monkeypatch, PR_MATRIX_FILE, OUTPUTS, tmp_path / "github_output")
    assert [entry["name"] for entry in out["nightly_matrix"]] == ["existing"]


@pytest.mark.parametrize(
    "runner",
    [
        "linux-aarch64-a2b3-4",
        "linux-aarch64-a3-800i-16",
        "linux-a5-wlcb-8",
        "linux-aarch64-310p-1",
        "linux-aarch64-310p-2",
        "linux-aarch64-310p-4",
        "linux-aarch64-310p-8",
    ],
)
def test_runs_on_comes_from_the_validated_pool(tmp_path, monkeypatch, runner):
    _setup_repo(
        tmp_path,
        monkeypatch,
        base_labels=[runner],
        pr_entries=f"      - name: sample\n        os: {runner}\n        runs_on: [other, prior=10]\n",
    )
    out = _run_matrix(monkeypatch, PR_MATRIX_FILE, OUTPUTS, tmp_path / "github_output")
    assert out["nightly_matrix"] == [{"name": "sample", "os": runner, "runs_on": [runner, "prior=5"]}]


@pytest.mark.parametrize("priority", [1, 5, 10])
def test_multi_node_controllers_use_only_the_pool_label(tmp_path, monkeypatch, priority):
    _setup_repo(tmp_path, monkeypatch, base_labels=["linux-aarch64-a2b3-0", "linux-cpu-8"])
    _write(
        tmp_path / BASE_MATRIX_FILE,
        "a2:\n  multi_node:\n    test_config:\n      - name: cpu\n      - name: recipe\n        run-on-recipe: true\n",
    )
    out = _run_matrix(
        monkeypatch, BASE_MATRIX_FILE, {"multi": "a2.multi_node.test_config"}, tmp_path / "github_output", priority
    )
    assert [entry["runs_on"] for entry in out["multi"]] == [
        ["linux-cpu-8"],
        ["linux-aarch64-a2b3-0"],
    ]


def test_pr_matrix_ignores_pr_actionlint_copy(tmp_path, monkeypatch):
    _setup_repo(
        tmp_path,
        monkeypatch,
        base_labels=["linux-aarch64-a3-800i-2"],
        pr_entries=("      - name: existing\n        os: linux-aarch64-a3-800i-2\n"),
    )
    _write(tmp_path / "pr" / ".github" / "actionlint.yaml", "not: [valid\n")
    out = _run_matrix(monkeypatch, PR_MATRIX_FILE, OUTPUTS, tmp_path / "github_output")
    assert [entry["name"] for entry in out["nightly_matrix"]] == ["existing"]


def test_pr_only_label_declared_in_pr_actionlint_fails(tmp_path, monkeypatch):
    _setup_repo(
        tmp_path,
        monkeypatch,
        base_labels=["linux-aarch64-a3-800i-2"],
        pr_labels=["linux-aarch64-a3-800i-2", "linux-aarch64-a3-800i-8"],
        pr_entries=("      - name: pr-added\n        os: linux-aarch64-a3-800i-8\n"),
    )
    with pytest.raises(SystemExit, match="actionlint.yaml"):
        _run_matrix(monkeypatch, PR_MATRIX_FILE, OUTPUTS, tmp_path / "github_output")


def test_pr_entry_cannot_use_dispatch_box(tmp_path, monkeypatch):
    _setup_repo(
        tmp_path,
        monkeypatch,
        base_labels=["linux-aarch64-a2b3-0"],
        pr_entries=("      - name: dispatch\n        os: linux-aarch64-a2b3-0\n"),
    )
    with pytest.raises(SystemExit, match="PR-derived"):
        _run_matrix(monkeypatch, PR_MATRIX_FILE, OUTPUTS, tmp_path / "github_output")


@pytest.mark.parametrize("label", ["linux-cpu-4", "linux-amd64-cpu-16"])
def test_pr_entry_cannot_use_cpu_pool(tmp_path, monkeypatch, label):
    _setup_repo(
        tmp_path,
        monkeypatch,
        base_labels=[label],
        pr_entries=(f"      - name: cpu\n        os: {label}\n"),
    )
    with pytest.raises(SystemExit, match="PR-derived"):
        _run_matrix(monkeypatch, PR_MATRIX_FILE, OUTPUTS, tmp_path / "github_output")


def test_base_entry_may_use_dispatch_box(tmp_path, monkeypatch):
    _setup_repo(
        tmp_path,
        monkeypatch,
        base_labels=["linux-aarch64-a2b3-0"],
        base_entries=("\n      - name: dispatch\n        os: linux-aarch64-a2b3-0\n"),
    )
    out = _run_matrix(monkeypatch, BASE_MATRIX_FILE, OUTPUTS, tmp_path / "github_output")
    assert [entry["name"] for entry in out["nightly_matrix"]] == ["dispatch"]
    assert out["nightly_matrix"][0]["runs_on"] == ["linux-aarch64-a2b3-0"]


@pytest.mark.parametrize("label", ["linux-aarch64-a3-800i-8", "prior=5"])
def test_base_config_requires_a_runner_pool_label(tmp_path, monkeypatch, label):
    _setup_repo(
        tmp_path,
        monkeypatch,
        base_labels=["linux-aarch64-a3-800i-2", "prior=5"],
        base_entries=f"\n      - name: invalid\n        os: {label}\n",
    )
    with pytest.raises(SystemExit, match="actionlint.yaml"):
        _run_matrix(monkeypatch, BASE_MATRIX_FILE, OUTPUTS, tmp_path / "github_output")


@pytest.mark.parametrize(
    "actionlint_text",
    [
        "self-hosted-runner:\n  labels: []\n",
        "self-hosted-runner:\n  labels: [linux-aarch64-a3-800i-2, '']\n",
        "self-hosted-runner: {}\n",
    ],
)
def test_malformed_base_actionlint_allowlist_fails(tmp_path, monkeypatch, actionlint_text):
    _setup_repo(
        tmp_path,
        monkeypatch,
        base_labels=["linux-aarch64-a3-800i-2"],
        pr_entries="",
    )
    _write(tmp_path / ".github" / "actionlint.yaml", actionlint_text)
    with pytest.raises(SystemExit):
        _run_matrix(monkeypatch, PR_MATRIX_FILE, OUTPUTS, tmp_path / "github_output")
