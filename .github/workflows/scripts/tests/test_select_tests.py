#
# Copyright (c) 2026 vLLM Ascend contributors.
# Licensed under the Apache License, Version 2.0.
#
"""Tests for runner selection and output safety in select_tests.py."""

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest
import select_tests  # noqa: E402  (path set in conftest.py)


@pytest.fixture(autouse=True)
def _quiet_summary(monkeypatch):
    # The guard under test runs inside _write_output, before the human
    # summary; stub the summary so tests exercise only the guard + emit.
    monkeypatch.setattr(select_tests, "_print_summary", lambda *a, **k: None)


def test_a5_suite_uses_smallest_registered_runners(tmp_path, monkeypatch):
    output = tmp_path / "github_output"
    monkeypatch.setenv("GITHUB_OUTPUT", str(output))
    monkeypatch.setattr(sys, "argv", ["select_tests.py", "--curated", "a5"])
    monkeypatch.chdir(select_tests._CONFIG_PATH.parents[3])
    select_tests.main()

    written = dict(line.split("=", 1) for line in output.read_text().splitlines())
    routes = {
        path: (group["runner"], group["npu_type"], group["num_npus"])
        for group in json.loads(written["test_groups"])
        for path in group["tests"].split()
    }
    assert "tests/e2e/pull_request/compilation/test_qsa_v_scale_reload_a5.py" in routes
    pool = "tests/e2e/pull_request/distributed/kv_transfer/kv_pool/test_qwen38_27b_w8a8_mxfp8_pool.py"
    assert routes[pool] == ("linux-a5-1", "a5", 1)
    cards = {"a5-1": 1, "a5-2": 2, "a5-4": 4}
    for group in json.loads(written["test_groups"]):
        count = cards[group["partition_name"]]
        for path in group["tests"].split():
            assert routes[path] == (f"linux-a5-{count}", "a5", count), path


class TestAssertOutputSafe:
    def test_accepts_conventional_test_paths(self):
        select_tests._assert_output_safe(
            [{"tests": ["tests/e2e/pull_request/quantization/test_a.py::TestB::test_c"], "runner": "a2"}]
        )

    def test_rejects_double_quote(self):
        with pytest.raises(SystemExit):
            select_tests._assert_output_safe([{"tests": ['tests/e2e/x/test_a.py"; rm -rf /']}])

    def test_rejects_dollar_and_backtick(self):
        for path in ["tests/e2e/x/$(id).py", "tests/e2e/x/`id`.py"]:
            with pytest.raises(SystemExit):
                select_tests._assert_output_safe([{"tests": [path]}])

    def test_rejects_newline(self):
        # A newline inside the value would break the GITHUB_OUTPUT line
        # format in anything that bypasses the JSON encoding.
        with pytest.raises(SystemExit):
            select_tests._assert_output_safe([{"tests": ["tests/e2e/x/a.py\nEVIL=1"]}])

    def test_rejects_leading_dash(self):
        with pytest.raises(SystemExit):
            select_tests._assert_output_safe([{"tests": ["--some-option"]}])

    def test_walks_nested_structures(self):
        with pytest.raises(SystemExit):
            select_tests._assert_output_safe({"groups": [["ok", {"inner": ["a&b"]}]]})


class TestWriteOutput:
    def test_hostile_path_fails_the_job_without_writing(self, tmp_path, monkeypatch):
        out = tmp_path / "github_output.txt"
        monkeypatch.setenv("GITHUB_OUTPUT", str(out))
        with pytest.raises(SystemExit):
            select_tests._write_output([{"tests": ["tests/e2e/x/a'; b"], "runner": "a2"}], [])
        assert not out.exists()

    def test_benign_paths_are_written_as_json(self, tmp_path, monkeypatch):
        out = tmp_path / "github_output.txt"
        monkeypatch.setenv("GITHUB_OUTPUT", str(out))
        groups = [{"tests": ["tests/e2e/pull_request/x/test_a.py"], "runner": "a2"}]
        select_tests._write_output(groups, ["vllm_ascend.quant"], ut_groups=[{"partition_name": "cpu-ut"}])
        content = out.read_text(encoding="utf-8")
        written = dict(line.split("=", 1) for line in content.splitlines())
        assert json.loads(written["test_groups"]) == groups
        assert json.loads(written["ut_test_groups"])
        assert written["has_tests"] == "true"
        assert written["has_ut"] == "true"


def _selection_groups(args: list[str]) -> list[dict]:
    script = Path(__file__).resolve().parents[1] / "select_tests.py"
    repo = Path(__file__).resolve().parents[4]
    env = os.environ.copy()
    env.pop("GITHUB_OUTPUT", None)
    proc = subprocess.run(
        [sys.executable, str(script), *args],
        cwd=repo,
        env=env,
        check=True,
        capture_output=True,
        text=True,
    )
    written = dict(line.split("=", 1) for line in proc.stdout.splitlines() if "=" in line)
    return json.loads(written["test_groups"])


def test_selected_ops_file_also_runs_on_a5_single_card():
    groups = _selection_groups(["--explicit-e2e-tests", "tests/e2e/pull_request/two_card/ops/test_bgmv_expand.py"])
    by_partition = {group["partition_name"]: group for group in groups}
    assert "a3-2-ops" in by_partition
    assert "a5-1" in by_partition
    assert by_partition["a3-2-ops"]["runner"] == "linux-aarch64-a3-2"
    assert by_partition["a5-1"]["runner"] == "linux-a5-1"
    assert by_partition["a5-1"]["num_npus"] == 1
    assert by_partition["a5-1"]["npu_type"] == "a5"
    ops_target = "tests/e2e/pull_request/two_card/ops/test_bgmv_expand.py"
    assert ops_target in by_partition["a3-2-ops"]["tests"].split()
    assert ops_target in by_partition["a5-1"]["tests"].split()

    other = _selection_groups(
        ["--explicit-e2e-tests", "tests/e2e/pull_request/quantization/test_linear_quantization.py"]
    )
    assert all(group["partition_name"] != "a5-1" for group in other)

    overridden = _selection_groups(
        [
            "--explicit-e2e-tests",
            "tests/e2e/pull_request/two_card/ops/test_bgmv_expand.py",
            "--runner-label-override",
            "linux-a5-4",
        ]
    )
    assert sum(group["tests"].split().count(ops_target) for group in overridden) == 1
    assert len(overridden) == 1
    assert overridden[0]["runner"] == "linux-a5-4"


class TestManifestCompletenessGuard:
    @staticmethod
    def _write_manifest(root, entries):
        manifest = root / ".github" / "workflows" / "configs" / "e2e_runners.yaml"
        manifest.parent.mkdir(parents=True, exist_ok=True)
        lines = ["e2e_runners:", "  a2-1:"] + [f"    - {e}" for e in entries]
        manifest.write_text("\n".join(lines) + "\n", encoding="utf-8")
        return manifest

    @staticmethod
    def _write_test(root, rel):
        test_file = root / rel
        test_file.parent.mkdir(parents=True, exist_ok=True)
        test_file.write_text("def test_placeholder():\n    pass\n", encoding="utf-8")

    def test_base_manifest_skips_pr_tree_cwd(self, tmp_path, monkeypatch):
        # /e2e command lane: base script + base manifest, CWD is the PR tree
        # checked out as data. The base tree has no tests, so the guard must
        # not fail on the PR tree's unregistered files.
        base = tmp_path / "base"
        manifest = self._write_manifest(base, ["tests/e2e/pull_request/ops/test_a.py"])
        pr_tree = tmp_path / "pr-tree"
        self._write_test(pr_tree, "tests/e2e/pull_request/ops/test_new.py")
        monkeypatch.chdir(pr_tree)
        monkeypatch.setattr(select_tests, "_E2E_RUNNERS", {})
        select_tests._load_e2e_runners(manifest)
        select_tests._check_manifest_completeness(manifest)

    def test_unregistered_file_in_manifest_tree_fails(self, tmp_path, monkeypatch, capsys):
        manifest = self._write_manifest(tmp_path, ["tests/e2e/pull_request/ops/test_a.py"])
        self._write_test(tmp_path, "tests/e2e/pull_request/ops/test_a.py")
        self._write_test(tmp_path, "tests/e2e/pull_request/ops/test_b.py")
        monkeypatch.chdir(tmp_path)
        monkeypatch.setattr(select_tests, "_E2E_RUNNERS", {})
        select_tests._load_e2e_runners(manifest)
        with pytest.raises(SystemExit) as exc:
            select_tests._check_manifest_completeness(manifest)
        assert exc.value.code == 1
        assert "tests/e2e/pull_request/ops/test_b.py" in capsys.readouterr().err

    def test_fully_registered_tree_passes(self, tmp_path, monkeypatch):
        entries = [
            "tests/e2e/pull_request/ops/test_a.py",
            "tests/e2e/pull_request/ops/test_b.py",
        ]
        manifest = self._write_manifest(tmp_path, entries)
        for rel in entries:
            self._write_test(tmp_path, rel)
        monkeypatch.chdir(tmp_path)
        monkeypatch.setattr(select_tests, "_E2E_RUNNERS", {})
        select_tests._load_e2e_runners(manifest)
        select_tests._check_manifest_completeness(manifest)


class TestLoadE2eRunners:
    def test_expands_partition_blocks_into_path_lookup(self, tmp_path):
        manifest = tmp_path / "e2e_runners.yaml"
        manifest.write_text(
            "e2e_runners:\n"
            "  a2-1:\n"
            "    - tests/e2e/pull_request/ops/test_a.py\n"
            "  a3-4:\n"
            "    - tests/e2e/pull_request/ops/test_b.py\n"
            "    - tests/e2e/pull_request/ops/test_c.py\n",
            encoding="utf-8",
        )
        select_tests._load_e2e_runners(manifest)
        assert select_tests._E2E_RUNNERS == {
            "tests/e2e/pull_request/ops/test_a.py": "a2-1",
            "tests/e2e/pull_request/ops/test_b.py": "a3-4",
            "tests/e2e/pull_request/ops/test_c.py": "a3-4",
        }

    def test_rejects_file_listed_in_two_blocks(self, tmp_path):
        # A plain path->partition mapping silently overwrote duplicate YAML
        # keys; the grouped format must reject a file routed twice instead.
        manifest = tmp_path / "e2e_runners.yaml"
        manifest.write_text(
            "e2e_runners:\n"
            "  a2-1:\n"
            "    - tests/e2e/pull_request/ops/test_a.py\n"
            "  a3-4:\n"
            "    - tests/e2e/pull_request/ops/test_a.py\n",
            encoding="utf-8",
        )
        with pytest.raises(ValueError, match="more than one partition block"):
            select_tests._load_e2e_runners(manifest)
