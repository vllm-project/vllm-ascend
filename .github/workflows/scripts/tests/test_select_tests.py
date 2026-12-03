#
# Copyright (c) 2026 vLLM Ascend contributors.
# Licensed under the Apache License, Version 2.0.
#
"""Unit tests for the output-safety guard in select_tests.py."""

import json

import pytest
import select_tests  # noqa: E402  (path set in conftest.py)


@pytest.fixture(autouse=True)
def _quiet_summary(monkeypatch):
    # The guard under test runs inside _write_output, before the human
    # summary; stub the summary so tests exercise only the guard + emit.
    monkeypatch.setattr(select_tests, "_print_summary", lambda *a, **k: None)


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


class TestManifestCompletenessGuard:
    @staticmethod
    def _write_manifest(root, entries):
        manifest = root / ".github" / "workflows" / "configs" / "e2e_runners.yaml"
        manifest.parent.mkdir(parents=True, exist_ok=True)
        lines = ["e2e_runners:"] + [f"  {e}: a2-1" for e in entries]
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
