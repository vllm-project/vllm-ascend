#
# Copyright (c) 2026 vLLM Ascend contributors.
# Licensed under the Apache License, Version 2.0.
#
"""Tests for runner selection and output safety in select_tests.py."""

import json
import os
import subprocess
import sys
from collections import defaultdict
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


def _selection_groups(args: list[str], cwd: Path | None = None) -> list[dict]:
    script = Path(__file__).resolve().parents[1] / "select_tests.py"
    repo = Path(__file__).resolve().parents[4]
    env = os.environ.copy()
    env.pop("GITHUB_OUTPUT", None)
    proc = subprocess.run(
        [sys.executable, str(script), *args],
        cwd=cwd or repo,
        env=env,
        check=True,
        capture_output=True,
        text=True,
    )
    written = dict(line.split("=", 1) for line in proc.stdout.splitlines() if "=" in line)
    return json.loads(written["test_groups"])


def test_selected_ops_file_also_runs_on_a5_single_card():
    groups = _selection_groups(["--explicit-e2e-tests", "tests/e2e/pull_request/lora/test_bgmv_expand.py"])
    by_partition = {group["partition_name"]: group for group in groups}
    assert "a3-2-ops" in by_partition
    assert "a5-1" in by_partition
    assert by_partition["a3-2-ops"]["runner"] == "linux-aarch64-a3-2"
    assert by_partition["a5-1"]["runner"] == "linux-a5-1"
    assert by_partition["a5-1"]["num_npus"] == 1
    assert by_partition["a5-1"]["npu_type"] == "a5"
    ops_target = "tests/e2e/pull_request/lora/test_bgmv_expand.py"
    assert ops_target in by_partition["a3-2-ops"]["tests"].split()
    assert ops_target in by_partition["a5-1"]["tests"].split()

    other = _selection_groups(
        ["--explicit-e2e-tests", "tests/e2e/pull_request/quantization/test_linear_quantization.py"]
    )
    assert all(group["partition_name"] != "a5-1" for group in other)

    overridden = _selection_groups(
        [
            "--explicit-e2e-tests",
            "tests/e2e/pull_request/lora/test_bgmv_expand.py",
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
        # Guard fallback: a manifest whose own tree has no tests (e.g. a base
        # checkout sparse in tests) must not fail on unregistered files found
        # in the process CWD, which may be a different tree checked out as data.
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


class TestLookupEstimatedTime:
    @pytest.mark.parametrize(
        ("test_name", "estimates", "expected"),
        [
            # Operator fallback follows partition membership, not the path.
            ("tests/e2e/pull_request/ops/triton/test_x.py", {}, 45.0),
            ("tests/e2e/pull_request/ops/triton/test_x.py::test_case", {}, 45.0),
            # An explicit estimate wins over the operator fallback.
            ("tests/e2e/pull_request/ops/triton/test_x.py", {"tests/e2e/pull_request/ops/triton/test_x.py": 90}, 90.0),
            # Multi-card tests sharing the ops/ tree keep the regular default.
            ("tests/e2e/pull_request/ops/fused_moe/test_y.py", {}, 600.0),
            ("tests/e2e/pull_request/models/test_z.py", {}, 600.0),
        ],
    )
    def test_operator_fallback_uses_partition_membership(self, test_name, estimates, expected, monkeypatch):
        monkeypatch.setattr(
            select_tests,
            "_E2E_RUNNERS",
            {
                "tests/e2e/pull_request/ops/triton/test_x.py": "a3-2-ops",
                "tests/e2e/pull_request/ops/fused_moe/test_y.py": "a3-2",
            },
        )
        assert select_tests._lookup_estimated_time(test_name, estimates) == expected


def test_pr_tree_manifest_routes_pr_added_file(tmp_path):
    # /ci e2e lane wiring: base script + base partitions, PR-tree manifest and
    # CWD. A PR-added file absent from the base manifest must be selectable
    # when the PR manifest is passed (as pr_e2e_command.yml does), and skipped
    # when it is not.
    new_rel = "tests/e2e/pull_request/ops/test_new.py"
    base_cfg = tmp_path / "base" / ".github" / "workflows" / "configs" / "test_config.yaml"
    base_cfg.parent.mkdir(parents=True, exist_ok=True)
    base_cfg.write_text("partition:\n  a2-1:\n    runner_label: linux-aarch64-a2-1\n    count: 1\n", encoding="utf-8")
    pr_tree = tmp_path / "pr-tree"
    pr_manifest = pr_tree / ".github" / "workflows" / "configs" / "e2e_runners.yaml"
    pr_manifest.parent.mkdir(parents=True, exist_ok=True)
    pr_manifest.write_text(f"e2e_runners:\n  a2-1:\n    - {new_rel}\n", encoding="utf-8")
    test_file = pr_tree / new_rel
    test_file.parent.mkdir(parents=True, exist_ok=True)
    test_file.write_text("def test_placeholder():\n    pass\n", encoding="utf-8")

    routed = _selection_groups(
        ["--explicit-e2e-tests", new_rel, "--config", str(base_cfg), "--e2e-runners", str(pr_manifest)],
        cwd=pr_tree,
    )
    assert [g["partition_name"] for g in routed] == ["a2-1"]
    assert new_rel in routed[0]["tests"].split()

    skipped = _selection_groups(["--explicit-e2e-tests", new_rel, "--config", str(base_cfg)], cwd=pr_tree)
    assert skipped == []


def test_ci_e2e_lane_passes_pr_manifest_and_base_partitions():
    # The lane must feed the PR manifest but keep partitions/also base-owned,
    # and fall back to the legacy invocation on bases without the manifest.
    wf = (Path(__file__).resolve().parents[2] / "pr_e2e_command.yml").read_text(encoding="utf-8")
    assert '--e2e-runners "$GITHUB_WORKSPACE/pr-tree/.github/workflows/configs/e2e_runners.yaml"' in wf
    assert '--config "$GITHUB_WORKSPACE/.github/workflows/configs/test_config.yaml"' in wf
    assert 'if [ -f "$GITHUB_WORKSPACE/.github/workflows/configs/e2e_runners.yaml" ]; then' in wf


def test_e2e_manifest_rejects_cpu_partition(monkeypatch):
    runners = select_tests._load_runners()
    meta = select_tests.yaml.safe_load(select_tests._CONFIG_PATH.read_text())
    partition_config = select_tests._load_partition_config(meta)
    monkeypatch.setattr(select_tests, "_E2E_RUNNERS", {"tests/e2e/pull_request/ops/test_a.py": "cpu-0"})
    with pytest.raises(ValueError, match="CPU"):
        select_tests._validate_runner_config(runners, partition_config)


class TestUnscheduled:
    def _tree(self, tmp_path, routed, unscheduled):
        manifest = tmp_path / ".github" / "workflows" / "configs" / "e2e_runners.yaml"
        manifest.parent.mkdir(parents=True, exist_ok=True)
        body = ("e2e_runners:\n  a2-1:\n" + "".join(f"    - {p}\n" for p in routed)) if routed else "e2e_runners: {}\n"
        body += "unscheduled:\n" + "".join(f"  - {p}\n" for p in unscheduled)
        manifest.write_text(body, encoding="utf-8")
        for rel in routed + unscheduled:
            f = tmp_path / rel
            f.parent.mkdir(parents=True, exist_ok=True)
            f.write_text("def test_placeholder():\n    pass\n", encoding="utf-8")
        return manifest

    def test_unscheduled_not_routed_and_silent_in_dir_scan(self, tmp_path, monkeypatch, capsys):
        routed = ["tests/e2e/pull_request/ops/test_a.py"]
        uns = ["tests/e2e/pull_request/ops/singlecard_ops/test_u.py"]
        manifest = self._tree(tmp_path, routed, uns)
        monkeypatch.chdir(tmp_path)
        monkeypatch.setattr(select_tests, "_E2E_RUNNERS", {})
        monkeypatch.setattr(select_tests, "_E2E_UNSCHEDULED", set())
        select_tests._load_e2e_runners(manifest)
        groups = defaultdict(list)
        select_tests._scan_e2e_test_dir("tests/e2e/pull_request/ops", groups)
        assert {k: [p.replace("\\", "/") for p in v] for k, v in groups.items()} == {"a2-1": routed}
        assert capsys.readouterr().err == ""

    def test_unscheduled_explicit_file_gives_accurate_notice(self, tmp_path, monkeypatch, capsys):
        uns = ["tests/e2e/pull_request/ops/singlecard_ops/test_u.py"]
        manifest = self._tree(tmp_path, [], uns)
        monkeypatch.chdir(tmp_path)
        monkeypatch.setattr(select_tests, "_E2E_RUNNERS", {})
        monkeypatch.setattr(select_tests, "_E2E_UNSCHEDULED", set())
        select_tests._load_e2e_runners(manifest)
        groups = defaultdict(list)
        select_tests._scan_e2e_test_dir(uns[0], groups)
        assert groups == {}
        assert "unscheduled (manual-only)" in capsys.readouterr().err

    def test_routed_and_unscheduled_overlap_rejected(self, tmp_path):
        both = "tests/e2e/pull_request/ops/test_a.py"
        manifest = self._tree(tmp_path, [both], [both])
        with pytest.raises(ValueError, match="both as routed and unscheduled"):
            select_tests._load_e2e_runners(manifest)

    def test_completeness_accepts_unscheduled(self, tmp_path, monkeypatch):
        routed = ["tests/e2e/pull_request/ops/test_a.py"]
        uns = ["tests/e2e/pull_request/ops/singlecard_ops/test_u.py"]
        manifest = self._tree(tmp_path, routed, uns)
        monkeypatch.chdir(tmp_path)
        monkeypatch.setattr(select_tests, "_E2E_RUNNERS", {})
        monkeypatch.setattr(select_tests, "_E2E_UNSCHEDULED", set())
        select_tests._load_e2e_runners(manifest)
        select_tests._check_manifest_completeness(manifest)
