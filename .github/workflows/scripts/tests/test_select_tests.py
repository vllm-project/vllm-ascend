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
