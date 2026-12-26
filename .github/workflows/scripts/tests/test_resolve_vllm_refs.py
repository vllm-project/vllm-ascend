#
# Copyright (c) 2026 vLLM Ascend contributors.
# Licensed under the Apache License, Version 2.0.
#
"""Unit tests for .github/workflows/scripts/resolve_vllm_refs.py."""

import json

import pytest
import resolve_vllm_refs

RELEASE_TAG = "v0.33.0"
MAIN_COMMIT = "0f798ba85123456789abcdef0123456789abcd0"


@pytest.fixture
def repo(tmp_path):
    """A repo root with valid pinned ref files."""
    (tmp_path / ".github").mkdir()
    (tmp_path / ".github/vllm-release-tag.commit").write_text(f"{RELEASE_TAG}\n")
    (tmp_path / ".github/vllm-main-verified.commit").write_text(f"{MAIN_COMMIT}\n")
    return tmp_path


def resolve(repo, base_ref, has_main2main=False):
    return resolve_vllm_refs.resolve(
        base_ref=base_ref,
        has_main2main=has_main2main,
        repo_root=repo,
    )


def test_main_branch_tracks_verified_main_and_both_ut_versions(repo):
    outputs = resolve(repo, base_ref="main")
    assert outputs["target"] == "main"
    assert outputs["vllm_ref"] == MAIN_COMMIT
    assert outputs["lint_vllm_ref"] == MAIN_COMMIT
    assert json.loads(outputs["vllm_versions"]) == [MAIN_COMMIT]
    assert json.loads(outputs["cpu_ut_versions"]) == [MAIN_COMMIT, RELEASE_TAG]


def test_main2main_widens_npu_jobs_to_both_versions(repo):
    outputs = resolve(repo, base_ref="main", has_main2main=True)
    assert json.loads(outputs["vllm_versions"]) == [MAIN_COMMIT, RELEASE_TAG]
    # cpu-ut already covers both refs without the label.
    assert json.loads(outputs["cpu_ut_versions"]) == [MAIN_COMMIT, RELEASE_TAG]


def test_rc_release_tag_is_accepted(repo):
    # vLLM pre-release tags are PEP 440 style with no separator (v0.36.0rc0).
    (repo / ".github/vllm-release-tag.commit").write_text("v0.36.0rc0\n")
    outputs = resolve(repo, base_ref="main")
    assert outputs["target"] == "main"
    assert json.loads(outputs["cpu_ut_versions"]) == [MAIN_COMMIT, "v0.36.0rc0"]
    # Without the main2main label the NPU jobs keep the main commit only.
    assert json.loads(outputs["vllm_versions"]) == [MAIN_COMMIT]


def test_release_branch_tests_only_the_pinned_tag(repo):
    outputs = resolve(repo, base_ref="releases/v0.33.0")
    assert outputs["target"] == "release"
    assert outputs["vllm_ref"] == RELEASE_TAG
    assert json.loads(outputs["vllm_versions"]) == [RELEASE_TAG]
    assert json.loads(outputs["cpu_ut_versions"]) == [RELEASE_TAG]
    # mypy still needs the main tree for static import resolution.
    assert outputs["lint_vllm_ref"] == MAIN_COMMIT


def test_main2main_is_ignored_on_release_branches(repo, capsys):
    resolve(repo, base_ref="releases/v0.33.0", has_main2main=True)
    assert "ignored on releases/v0.33.0" in capsys.readouterr().out
    assert json.loads(resolve(repo, base_ref="releases/v0.33.0", has_main2main=True)["vllm_versions"]) == [RELEASE_TAG]


def test_all_six_output_keys_are_written(repo, tmp_path, monkeypatch):
    output = tmp_path / "github_output.txt"
    resolve_vllm_refs.main(
        argv=["--repo-root", str(repo), "--output", str(output)],
        env={"BASE_REF": "main", "HAS_MAIN2MAIN": "false"},
    )
    keys = dict(line.split("=", 1) for line in output.read_text().splitlines())
    assert sorted(keys) == [
        "cpu_ut_versions",
        "lint_vllm_ref",
        "target",
        "vllm_ref",
        "vllm_versions",
    ]


class TestInvalidPinnedRefs:
    """A malformed pin must fail the job with a file-annotated error."""

    def test_invalid_release_tag(self, repo, capsys):
        (repo / ".github/vllm-release-tag.commit").write_text("0.33.0\n")
        with pytest.raises(SystemExit) as excinfo:
            resolve(repo, base_ref="main")
        assert excinfo.value.code == 1
        assert "::error file=.github/vllm-release-tag.commit::invalid vLLM release tag: 0.33.0" in (
            capsys.readouterr().out
        )

    def test_invalid_main_commit(self, repo, capsys):
        (repo / ".github/vllm-main-verified.commit").write_text("ZZZNOTASHA\n")
        with pytest.raises(SystemExit) as excinfo:
            resolve(repo, base_ref="main")
        assert excinfo.value.code == 1
        assert "invalid vLLM main commit: ZZZNOTASHA" in capsys.readouterr().out

    def test_whitespace_is_stripped_like_tr_did(self, repo):
        (repo / ".github/vllm-release-tag.commit").write_text(f" {RELEASE_TAG} \n\n")
        outputs = resolve(repo, base_ref="releases/v0.33.0")
        assert outputs["vllm_ref"] == RELEASE_TAG
