#
# Copyright (c) 2026 vLLM Ascend contributors.
# Licensed under the Apache License, Version 2.0.
#
"""Unit tests for .github/workflows/scripts/ci_gate.py.

The cases here are the ci-gate verdict contract: for each combination of job
results, selection outputs and label facts, the exit code, the reported
reasons and the failure file must stay as pinned below. A change that moves a
reason, renames it, or flips a verdict must update these cases explicitly.
"""

import json

import ci_gate


class _LabelResponse:
    """Minimal context-manager response for the labels API call."""

    def __init__(self, data):
        self._data = data

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False

    def read(self):
        return self._data


def base_env(**overrides):
    """A gate that passes: ready-precise run, E2E succeeded, no problems."""
    env = {
        "PRE_COMMIT_RESULT": "success",
        "CPU_UT_RESULT": "skipped",
        "CODEQL_RESULT": "success",
        "SELECT_TESTS_RESULT": "success",
        "RUN_SELECTED_TESTS_RESULT": "success",
        "RUN_SELECTED_TESTS_A5_RESULT": "skipped",
        "HAS_TESTS": "true",
        "HAS_UT": "false",
        "HAS_TESTS_A5": "false",
        "SRC_FILTER": "true",
        "NON_UT_SRC_FILTER": "true",
        "CI_PIPELINE_LOGIC_FILTER": "false",
        "UT_RELEVANT": "false",
        "SELECTION_SOURCE": "recommended",
        "MATCHED_MODULES": "",
        "COVERAGE_CONFIG_ERRORS": "",
        "CODEOWNERS_COVERAGE_OUTCOME": "success",
        "CODEOWNERS_APPROVALS_OUTCOME": "success",
        "BASE_CHECKOUT_OUTCOME": "skipped",
        "REVERT_VERIFIED_LABEL_EVENT": "",
        "HAS_MAIN2MAIN": "false",
        "HAS_READY_PRECISE": "true",
        "HAS_READY_A5": "false",
        "VLLM_TARGET": "main",
        "VLLM_REF": "0f798ba85",
    }
    env.update(overrides)
    return env


def run_gate(monkeypatch, tmp_path, env, confirm_waiver=None, nightly="false"):
    """Run the gate script and return (exit_code, reasons_file_text, stdout).

    The live nightly-label API read is mocked to `nightly` so the verdict
    cases below never touch the network; TestNightlyLabelLabelRead covers
    the real reader.
    """
    failure_file = tmp_path / "ci_gate_failure_reason.txt"
    if confirm_waiver is not None:
        monkeypatch.setattr(ci_gate, "confirm_waiver", lambda script: confirm_waiver)
    monkeypatch.setattr(ci_gate, "check_nightly_label", lambda e: nightly)
    code = ci_gate.main(
        argv=["--failure-file", str(failure_file), "--waiver-script", "unused"],
        env=env,
    )
    text = failure_file.read_text() if failure_file.exists() else ""
    return code, text


def reasons_in(text):
    return [line for line in text.splitlines() if line]


class TestVerdicts:
    """Exit code and reason file for each gate outcome."""

    def test_passing_labeled_run_writes_no_failure_file(self, monkeypatch, tmp_path, capsys):
        code, text = run_gate(monkeypatch, tmp_path, base_env())
        assert code == 0
        assert text == ""
        assert "=== CI Gate: PASSED ===" in capsys.readouterr().out

    def test_pre_commit_failure_reports_only_itself(self, monkeypatch, tmp_path):
        """A lint failure skips every downstream job; no cascade reasons."""
        env = base_env(
            PRE_COMMIT_RESULT="failure",
            CPU_UT_RESULT="skipped",
            SELECT_TESTS_RESULT="skipped",
            RUN_SELECTED_TESTS_RESULT="skipped",
            CODEOWNERS_COVERAGE_OUTCOME="skipped",
            CODEOWNERS_APPROVALS_OUTCOME="skipped",
        )
        code, text = run_gate(monkeypatch, tmp_path, env)
        assert code == 1
        assert len(reasons_in(text)) == 1
        assert "pre-commit failed (lint / markdownlint / mypy / gitleaks)." in text

    def test_unlabeled_pr_with_source_paths_requires_a_label(self, monkeypatch, tmp_path):
        """The cheap tier ran, but E2E did not: the gate must not go green."""
        env = base_env(
            HAS_READY_PRECISE="false",
            HAS_TESTS="false",
            NON_UT_SRC_FILTER="true",
            RUN_SELECTED_TESTS_RESULT="skipped",
        )
        code, text = run_gate(monkeypatch, tmp_path, env)
        assert code == 1
        assert "Recommended tests and CPU UT already ran; E2E did not." in reasons_in(text)[0]

    def test_ut_only_unlabeled_pr_passes_without_a_label(self, monkeypatch, tmp_path, capsys):
        """#25828: tests/ut-only PRs cannot affect NPU behavior, so the gate
        lets them merge on the unlabeled cheap tier (non_ut_src=false)."""
        env = base_env(
            HAS_READY_PRECISE="false",
            HAS_TESTS="false",
            NON_UT_SRC_FILTER="false",
            RUN_SELECTED_TESTS_RESULT="skipped",
        )
        code, text = run_gate(monkeypatch, tmp_path, env)
        assert code == 0
        assert "No run-enabling label" in capsys.readouterr().out

    def test_unlabeled_docs_only_pr_passes(self, monkeypatch, tmp_path, capsys):
        env = base_env(
            HAS_READY_PRECISE="false",
            HAS_TESTS="false",
            NON_UT_SRC_FILTER="false",
            RUN_SELECTED_TESTS_RESULT="skipped",
        )
        code, text = run_gate(monkeypatch, tmp_path, env)
        assert code == 0
        assert "No run-enabling label" in capsys.readouterr().out

    def test_select_tests_skipped_with_source_requires_label(self, monkeypatch, tmp_path):
        """ready-a5 alone: selection skipped while src changed -> blocked."""
        env = base_env(
            SELECT_TESTS_RESULT="skipped",
            HAS_READY_PRECISE="false",
            HAS_TESTS="false",
            NON_UT_SRC_FILTER="true",
            RUN_SELECTED_TESTS_RESULT="skipped",
        )
        code, text = run_gate(monkeypatch, tmp_path, env)
        assert code == 1
        assert "a maintainer adds the 'ready-precise' label" in reasons_in(text)[0]
        # The skip variant must not claim the recommendation already ran.
        assert "Recommended tests and CPU UT already ran" not in text

    def test_select_tests_skipped_for_docs_only_passes(self, monkeypatch, tmp_path, capsys):
        env = base_env(
            SELECT_TESTS_RESULT="skipped",
            HAS_READY_PRECISE="false",
            HAS_TESTS="false",
            NON_UT_SRC_FILTER="false",
            RUN_SELECTED_TESTS_RESULT="skipped",
        )
        code, text = run_gate(monkeypatch, tmp_path, env)
        assert code == 0
        assert "No non-UT source paths changed" in capsys.readouterr().out

    def test_select_tests_failure_lists_coverage_errors_first(self, monkeypatch, tmp_path):
        env = base_env(
            SELECT_TESTS_RESULT="failure",
            RUN_SELECTED_TESTS_RESULT="skipped",
            COVERAGE_CONFIG_ERRORS=(
                "estimated_times.yaml has no entry for tests/e2e/pull_request/test_x.py\n"
                "fix: add the file under estimated_times:\n"
            ),
        )
        code, text = run_gate(monkeypatch, tmp_path, env)
        assert code == 1
        listed = reasons_in(text)
        assert listed[0].startswith("estimated_times.yaml has no entry")
        assert listed[-1].startswith("select-tests failed.")
        assert len(listed) == 3

    def test_lint_image_unresolved_reports_its_own_reason(self, monkeypatch, tmp_path):
        """#21689: release 分支上 lint-image 解析失败时 pre-commit 被跳过，
        gate 报专属原因而不是通用的 pre-commit failed。"""
        env = base_env(PRE_COMMIT_RESULT="skipped")
        code, text = run_gate(monkeypatch, tmp_path, env)
        assert code == 1
        reason = reasons_in(text)[0]
        assert "The release lint image could not be resolved" in reason

    def test_invalid_selection_output_fails_instead_of_meaning_no_tests(self, monkeypatch, tmp_path):
        """A missing has_ut must surface as a gate problem, not a silent skip."""
        env = base_env(HAS_UT="")
        code, text = run_gate(monkeypatch, tmp_path, env)
        assert code == 1
        assert "Invalid or missing has_ut output: ''" in reasons_in(text)


class TestE2EAndUt:
    """cpu-ut and NPU E2E result judgement, including timeout-shaped results."""

    def test_cpu_ut_failure_with_ut_in_scope(self, monkeypatch, tmp_path):
        env = base_env(CPU_UT_RESULT="failure", HAS_UT="true")
        code, text = run_gate(monkeypatch, tmp_path, env)
        assert code == 1
        assert "cpu-ut failed." in reasons_in(text)[0]

    def test_cpu_ut_failure_without_ut_in_scope_still_reported(self, monkeypatch, tmp_path):
        """Defensive: a cpu-ut failure is never absorbed by has_ut=false."""
        env = base_env(CPU_UT_RESULT="failure", HAS_UT="false")
        code, text = run_gate(monkeypatch, tmp_path, env)
        assert code == 1
        assert "cpu-ut failed." in reasons_in(text)[0]

    def test_cpu_ut_skipped_without_ut_in_scope_passes(self, monkeypatch, tmp_path):
        env = base_env(CPU_UT_RESULT="skipped", HAS_UT="false")
        assert run_gate(monkeypatch, tmp_path, env)[0] == 0

    def test_e2e_failure_messages_name_the_suite(self, monkeypatch, tmp_path):
        """'cancelled' (timeout) blocks the gate and names the right suite."""
        for labels, needle in (
            ({"HAS_MAIN2MAIN": "true"}, "'main2main' dual-version E2E suite"),
            ({"HAS_MAIN2MAIN": "false"}, "'ready-precise' selected tests"),
        ):
            env = base_env(RUN_SELECTED_TESTS_RESULT="cancelled", **labels)
            code, text = run_gate(monkeypatch, tmp_path, env)
            assert code == 1
            assert f"The {needle} ended as 'cancelled'" in reasons_in(text)[0]

    def test_a5_failure_and_skipped_notice(self, monkeypatch, tmp_path, capsys):
        """A5 result is judged only when a5 tests were selected."""
        failing = base_env(HAS_TESTS_A5="true", RUN_SELECTED_TESTS_A5_RESULT="failure")
        assert run_gate(monkeypatch, tmp_path, failing)[0] == 1

        # ready-a5 not set but a5 output selected: notice, no reason.
        capsys.readouterr()
        unrequested = base_env(
            HAS_TESTS_A5="true",
            RUN_SELECTED_TESTS_A5_RESULT="skipped",
            HAS_READY_A5="false",
            HAS_MAIN2MAIN="true",
            RUN_SELECTED_TESTS_RESULT="success",
        )
        assert run_gate(monkeypatch, tmp_path, unrequested)[0] == 0
        assert "ready-a5 is not set" in capsys.readouterr().out


class TestCodeql:
    """The CodeQL security scan is advisory only and never blocks the gate."""

    def test_codeql_failure_does_not_fail_the_gate(self, monkeypatch, tmp_path, capsys):
        env = base_env(
            CODEQL_RESULT="failure",
            CPU_UT_RESULT="success",
            HAS_UT="true",
            RUN_SELECTED_TESTS_RESULT="success",
        )
        code, text = run_gate(monkeypatch, tmp_path, env)
        assert code == 0
        assert reasons_in(text) == []
        assert "CodeQL security scan ended as 'failure'" in capsys.readouterr().out

    def test_codeql_cancelled_does_not_fail_the_gate(self, monkeypatch, tmp_path, capsys):
        env = base_env(CODEQL_RESULT="cancelled")
        code, text = run_gate(monkeypatch, tmp_path, env)
        assert code == 0
        assert reasons_in(text) == []
        assert "CodeQL security scan ended as 'cancelled'" in capsys.readouterr().out

    def test_codeql_failure_does_not_hide_ut_or_e2e_failures(self, monkeypatch, tmp_path):
        env = base_env(
            CODEQL_RESULT="failure",
            CPU_UT_RESULT="failure",
            HAS_UT="true",
            RUN_SELECTED_TESTS_RESULT="failure",
        )
        code, text = run_gate(monkeypatch, tmp_path, env)
        assert code == 1
        reasons = reasons_in(text)
        assert len(reasons) == 2
        assert "cpu-ut failed." in reasons[0]
        assert "'ready-precise' selected tests ended as 'failure'" in reasons[1]

    def test_unset_codeql_result_leaves_ut_and_e2e_checks_untouched(self, monkeypatch, tmp_path):
        """Workflows predating the codeql job pass no CODEQL_RESULT (the gate
        script comes from the base-branch checkout); their cpu-ut and E2E
        failures must still be reported."""
        env = base_env(
            CPU_UT_RESULT="failure",
            HAS_UT="true",
            RUN_SELECTED_TESTS_RESULT="failure",
        )
        del env["CODEQL_RESULT"]
        code, text = run_gate(monkeypatch, tmp_path, env)
        assert code == 1
        reasons = reasons_in(text)
        assert len(reasons) == 2
        assert "cpu-ut failed." in reasons[0]
        assert "'ready-precise' selected tests ended as 'failure'" in reasons[1]


class TestCodeowners:
    """The owner gate fails the run no matter how CI was requested."""

    def test_missing_owner_approval_fails_the_gate(self, monkeypatch, tmp_path):
        env = base_env(CODEOWNERS_APPROVALS_OUTCOME="failure")
        code, text = run_gate(monkeypatch, tmp_path, env)
        assert code == 1
        assert "CODEOWNERS approval gate failed" in reasons_in(text)[0]

    def test_coverage_only_failure_is_not_reported_as_missing_approval(self, monkeypatch, tmp_path):
        # Coverage failed and the approvals step never ran (skipped): the
        # reason must name the coverage health check, not an approval
        # (issue #26903).
        env = base_env(
            CODEOWNERS_COVERAGE_OUTCOME="failure",
            CODEOWNERS_APPROVALS_OUTCOME="skipped",
        )
        code, text = run_gate(monkeypatch, tmp_path, env)
        assert code == 1
        reasons = reasons_in(text)
        assert len(reasons) == 1
        assert "CODEOWNERS coverage health check failed" in reasons[0]
        assert "approval" not in reasons[0]

    def test_both_codeowners_legs_failing_report_both_reasons(self, monkeypatch, tmp_path):
        env = base_env(
            CODEOWNERS_COVERAGE_OUTCOME="failure",
            CODEOWNERS_APPROVALS_OUTCOME="failure",
        )
        code, text = run_gate(monkeypatch, tmp_path, env)
        assert code == 1
        reasons = reasons_in(text)
        assert len(reasons) == 2
        assert "CODEOWNERS coverage health check failed" in reasons[0]
        assert "CODEOWNERS approval gate failed" in reasons[1]

    def test_skipped_codeowners_steps_are_not_failures(self, monkeypatch, tmp_path):
        """Lint-failed runs skip the CODEOWNERS steps; no cascade reason."""
        env = base_env(
            PRE_COMMIT_RESULT="failure",
            CODEOWNERS_COVERAGE_OUTCOME="skipped",
            CODEOWNERS_APPROVALS_OUTCOME="skipped",
        )
        code, text = run_gate(monkeypatch, tmp_path, env)
        assert code == 1
        assert "CODEOWNERS" not in text


class TestRevertWaiver:
    """A verified skip_ci waiver passes without any test job."""

    def test_verified_waiver_passes_and_writes_no_file(self, monkeypatch, tmp_path):
        env = base_env(
            PRE_COMMIT_RESULT="skipped",
            SELECT_TESTS_RESULT="skipped",
            RUN_SELECTED_TESTS_RESULT="skipped",
            REVERT_VERIFIED_LABEL_EVENT="labeled",
            BASE_CHECKOUT_OUTCOME="success",
        )
        code, text = run_gate(monkeypatch, tmp_path, env, confirm_waiver=True)
        assert code == 0
        assert text == ""

    def test_unverifiable_waiver_fails_with_one_reason(self, monkeypatch, tmp_path):
        env = base_env(
            PRE_COMMIT_RESULT="skipped",
            SELECT_TESTS_RESULT="skipped",
            RUN_SELECTED_TESTS_RESULT="skipped",
            REVERT_VERIFIED_LABEL_EVENT="labeled",
            BASE_CHECKOUT_OUTCOME="failure",
        )
        code, text = run_gate(monkeypatch, tmp_path, env, confirm_waiver=True)
        assert code == 1
        assert reasons_in(text) == ["Could not verify skip_ci on this revert PR. Start a fresh CI run."]


class TestAggregation:
    """One push surfaces every problem at once, in the file and the log."""

    def test_all_problems_aggregate_into_one_failure_file(self, monkeypatch, tmp_path, capsys):
        env = base_env(
            CPU_UT_RESULT="failure",
            HAS_UT="true",
            CODEOWNERS_APPROVALS_OUTCOME="failure",
            RUN_SELECTED_TESTS_RESULT="failure",
        )
        code, text = run_gate(monkeypatch, tmp_path, env)
        assert code == 1
        reasons = reasons_in(text)
        assert len(reasons) == 3
        assert "cpu-ut failed." in reasons[0]
        assert "CODEOWNERS approval gate failed" in reasons[1]
        assert "'ready-precise' selected tests ended as 'failure'" in reasons[2]
        errors = [line for line in capsys.readouterr().out.splitlines() if "::error::" in line]
        assert len(errors) == 3


class TestPipelineSmoke:
    """ci_pipeline-only PRs select the curated pair; the gate names it."""

    def test_unlabeled_smoke_run_still_requires_a_label(self, monkeypatch, tmp_path):
        """Smoke UT ran, E2E did not: blocked until ready-precise arrives."""
        env = base_env(
            HAS_READY_PRECISE="false",
            CI_PIPELINE_LOGIC_FILTER="true",
            SRC_FILTER="false",
            NON_UT_SRC_FILTER="false",
            SELECTION_SOURCE="smoke",
            HAS_TESTS="true",
            HAS_UT="true",
            CPU_UT_RESULT="success",
            RUN_SELECTED_TESTS_RESULT="skipped",
        )
        code, text = run_gate(monkeypatch, tmp_path, env)
        assert code == 1
        reason = reasons_in(text)[0]
        assert "CI pipeline smoke selection and CPU UT already ran" in reason
        assert "a maintainer adds the 'ready-precise' label" in reason

    def test_labeled_smoke_e2e_failure_names_the_smoke_suite(self, monkeypatch, tmp_path):
        env = base_env(
            SELECTION_SOURCE="smoke",
            HAS_UT="true",
            HAS_TESTS="true",
            CPU_UT_RESULT="success",
            RUN_SELECTED_TESTS_RESULT="failure",
        )
        code, text = run_gate(monkeypatch, tmp_path, env)
        assert code == 1
        assert "The CI pipeline smoke test ended as 'failure'" in reasons_in(text)[0]


class TestNightlyLabel:
    """A failed /nightly on the PR blocks merge - even under a waiver (#24663)."""

    def test_nightly_failure_label_fails_the_gate_unconditionally(self, monkeypatch, tmp_path):
        """It must surface even when lint already failed, and come first."""
        env = base_env(PRE_COMMIT_RESULT="failure")
        code, text = run_gate(monkeypatch, tmp_path, env, nightly="true")
        assert code == 1
        reasons = reasons_in(text)
        assert reasons[0].startswith("The 'nightly-failure' label is set")
        assert len(reasons) == 2  # nightly block + the lint failure

    def test_verified_waiver_does_not_bypass_a_nightly_failure(self, monkeypatch, tmp_path):
        env = base_env(
            PRE_COMMIT_RESULT="skipped",
            SELECT_TESTS_RESULT="skipped",
            RUN_SELECTED_TESTS_RESULT="skipped",
            REVERT_VERIFIED_LABEL_EVENT="labeled",
            BASE_CHECKOUT_OUTCOME="success",
        )
        code, text = run_gate(monkeypatch, tmp_path, env, confirm_waiver=True, nightly="true")
        assert code == 1
        assert reasons_in(text) == [ci_gate.NIGHTLY_FAILURE_REASON]

    def test_nightly_green_keeps_the_verified_waiver_green(self, monkeypatch, tmp_path):
        env = base_env(
            PRE_COMMIT_RESULT="skipped",
            SELECT_TESTS_RESULT="skipped",
            RUN_SELECTED_TESTS_RESULT="skipped",
            REVERT_VERIFIED_LABEL_EVENT="labeled",
            BASE_CHECKOUT_OUTCOME="success",
        )
        code, text = run_gate(monkeypatch, tmp_path, env, confirm_waiver=True)
        assert code == 0
        assert text == ""


class TestNightlyLabelRead:
    """The live labels API reader: verdict file, fail-open, bypass record."""

    def test_reads_labels_and_writes_verdict_and_bypass_files(self, monkeypatch, tmp_path):
        label_file = tmp_path / "nightly-failure-label.txt"
        bypass_file = tmp_path / "nightly-failure-label-bypass.txt"
        env = {
            "GITHUB_REPOSITORY": "org/repo",
            "PR_NUMBER": "7",
            "GH_TOKEN": "token",
            "NIGHTLY_LABEL_FILE": str(label_file),
            "NIGHTLY_LABEL_BYPASS_FILE": str(bypass_file),
        }

        def fake_urlopen(url, timeout=None):
            assert "issues/7/labels" in url.full_url
            return _LabelResponse(json.dumps([{"name": "ci-run"}, {"name": "nightly-failure"}]).encode())

        monkeypatch.setattr(ci_gate.urllib.request, "urlopen", fake_urlopen)
        assert ci_gate.check_nightly_label(env) == "true"
        assert label_file.read_text() == "true"
        assert bypass_file.read_text() == ""

    def test_persistent_api_error_fails_open_and_records_bypass(self, monkeypatch, tmp_path, capsys):
        label_file = tmp_path / "nightly-failure-label.txt"
        bypass_file = tmp_path / "nightly-failure-label-bypass.txt"
        env = {
            "GITHUB_REPOSITORY": "org/repo",
            "PR_NUMBER": "7",
            "GH_TOKEN": "token",
            "NIGHTLY_LABEL_FILE": str(label_file),
            "NIGHTLY_LABEL_BYPASS_FILE": str(bypass_file),
        }

        def throttled(url, timeout=None):
            raise ci_gate.urllib.error.HTTPError(url, 403, "throttled", {"Retry-After": "7"}, None)

        monkeypatch.setattr(ci_gate.urllib.request, "urlopen", throttled)
        monkeypatch.setattr(ci_gate.time, "sleep", lambda seconds: None)
        assert ci_gate.check_nightly_label(env) == "false"
        assert label_file.read_text() == "false"
        # The gate failed open: the bypass must be visible to the comment bot.
        assert bypass_file.read_text() == "true"
        assert "::warning::reading PR labels failed" in capsys.readouterr().out
