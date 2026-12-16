#
# Copyright (c) 2026 vLLM Ascend contributors.
# Licensed under the Apache License, Version 2.0.
#
"""Unit tests for .github/workflows/scripts/selection_mode.py."""

import pytest
import selection_mode


def base_env(**overrides):
    """A labeled ready-precise run with a non-empty recommendation."""
    env = {
        "HAS_MAIN2MAIN": "false",
        "HAS_READY_PRECISE": "true",
        "HAS_READY_A5": "false",
        "HAS_NO_RUN_LABEL": "false",
        "CI_PIPELINE_LOGIC": "false",
        "SRC": "true",
        "RECOMMEND_RESULT": "success",
        "UT_RELEVANT": "false",
    }
    env.update(overrides)
    return env


def run_decide(env, coverage_paths=None):
    return selection_mode.decide(env, coverage_paths or [])


def test_main2main_selects_full_suite_without_paths():
    assert run_decide(base_env(HAS_MAIN2MAIN="true")) == ("all", None)


def test_pipeline_only_pr_selects_smoke():
    """A pipeline-only PR selects the curated pair, not the full suite."""
    env = base_env(CI_PIPELINE_LOGIC="true", HAS_READY_PRECISE="false", SRC="false")
    assert run_decide(env) == ("smoke", None)


def test_pipeline_only_pr_selects_smoke_regardless_of_labels():
    """ready-precise on a pipeline-only PR still runs the pair, not 'all'."""
    env = base_env(CI_PIPELINE_LOGIC="true", SRC="false")
    assert run_decide(env) == ("smoke", None)


def test_pipeline_and_source_pr_falls_through_to_recommendation():
    """requirements.txt sits in both filters: the source change needs real
    coverage, so the PR follows the normal label-driven path."""
    env = base_env(CI_PIPELINE_LOGIC="true", SRC="true")
    mode, paths = run_decide(env, ["tests/e2e/pull_request/test_x.py"])
    assert mode == "recommended"
    assert paths == ["tests/e2e/pull_request/test_x.py", "cpu-ut"]


def test_main2main_beats_pipeline_smoke():
    assert run_decide(base_env(HAS_MAIN2MAIN="true", CI_PIPELINE_LOGIC="true")) == (
        "all",
        None,
    )


def test_failed_recommendation_errors_instead_of_falling_back():
    """A failed coverage run must never silently widen to the full suite."""
    with pytest.raises(SystemExit) as excinfo:
        run_decide(base_env(RECOMMEND_RESULT="failure"))
    assert excinfo.value.code == 1


def test_ready_a5_alone_is_a_workflow_bug():
    """The label combination that select-tests' job if already excludes."""
    with pytest.raises(SystemExit) as excinfo:
        run_decide(
            base_env(
                HAS_READY_PRECISE="false",
                HAS_MAIN2MAIN="false",
                HAS_NO_RUN_LABEL="false",
            )
        )
    assert excinfo.value.code == 1


class TestUtRelevantAlias:
    """A ut_relevant diff appends the cpu-ut alias to the recommendation."""

    def test_alias_appended_after_existing_paths(self):
        mode, paths = run_decide(base_env(UT_RELEVANT="true"), ["tests/e2e/pull_request/test_x.py"])
        assert mode == "recommended"
        assert paths == ["tests/e2e/pull_request/test_x.py", "cpu-ut"]

    def test_alias_alone_when_recommendation_is_empty(self):
        mode, paths = run_decide(base_env(UT_RELEVANT="true"))
        assert (mode, paths) == ("recommended", ["cpu-ut"])

    def test_no_alias_without_ut_relevant(self):
        mode, paths = run_decide(base_env(UT_RELEVANT="false"), ["tests/e2e/pull_request/test_x.py"])
        assert (mode, paths) == ("recommended", ["tests/e2e/pull_request/test_x.py"])

    def test_empty_recommendation_without_ut_relevant_selects_none(self):
        env = base_env(UT_RELEVANT="false", coverage_paths=[])
        assert run_decide(env) == ("none", [])

    def test_unlabeled_fact_drives_the_recommendation_branch(self):
        """has_no_run_label is the single fact the unlabeled branch reads."""
        env = base_env(HAS_READY_PRECISE="false", HAS_NO_RUN_LABEL="true")
        mode, paths = run_decide(env, ["tests/e2e/pull_request/test_x.py"])
        assert mode == "recommended"
        assert paths == ["tests/e2e/pull_request/test_x.py"]


class TestPipelinePlusSrcForcedUt:
    """MrZ20 review: pipeline+src PRs (requirements.txt, pyproject.toml)
    used to fall through to mode=none and merge with zero tests run. The
    fall-through now forces the CPU UT fallback the same way ut_relevant
    does, so the dependency change can never merge untested."""

    def test_empty_recommendation_still_recommends_full_ut(self):
        env = base_env(CI_PIPELINE_LOGIC="true", SRC="true", coverage_paths=[])
        mode, paths = run_decide(env)
        assert mode == "recommended"
        assert paths == ["cpu-ut"]

    def test_keeps_recommendation_and_appends_ut(self):
        env = base_env(
            CI_PIPELINE_LOGIC="true",
            SRC="true",
            coverage_paths=["tests/e2e/pull_request/test_x.py"],
        )
        mode, paths = run_decide(env, ["tests/e2e/pull_request/test_x.py"])
        assert mode == "recommended"
        assert paths == ["tests/e2e/pull_request/test_x.py", "cpu-ut"]

    def test_ut_relevant_and_forced_ut_do_not_duplicate_the_alias(self):
        """A pipeline+src PR with ut_relevant must not get the alias twice."""
        env = base_env(CI_PIPELINE_LOGIC="true", SRC="true", UT_RELEVANT="true")
        mode, paths = run_decide(env)
        assert mode == "recommended"
        assert paths.count("cpu-ut") == 1


def test_write_outputs_writes_list_file_and_mode(tmp_path):
    """The selection list travels as a FILE, never as a GITHUB_OUTPUT value:
    output values are scanned against registered secrets, and the 891-path
    list tripped the runner's 'may contain secret' drop."""
    output = tmp_path / "github_output.txt"
    paths_out = tmp_path / "final_selected_paths.txt"
    selection_mode.write_outputs(str(output), "recommended", str(paths_out), ["tests/x.py", "cpu-ut"])
    assert output.read_text() == "mode=recommended\n"
    assert paths_out.read_text() == "tests/x.py\ncpu-ut\n"


def test_outputs_skip_list_file_for_full_suite(tmp_path):
    """mode=all never writes a selection list, like the bash heredoc did."""
    output = tmp_path / "github_output.txt"
    selection_mode.write_outputs(str(output), "all", str(tmp_path / "p.txt"), None)
    assert output.read_text() == "mode=all\n"


def test_read_paths_missing_file_means_none(tmp_path):
    """A missing recommendation file is an empty list, not an error."""
    assert selection_mode.read_paths(str(tmp_path / "absent.txt")) == []
