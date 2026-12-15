#!/usr/bin/env python3
#
# Copyright (c) 2026 vLLM Ascend contributors.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Produce the ci-gate verdict: aggregate every gate problem, then decide once.

This script is the decision core of the "Check all required jobs" step in
pr_test.yaml's gate job. The workflow step passes the job results, test
selection outputs, path-filter categories, in-job step outcomes and label
facts as environment variables; this script prints one ::error:: line per
gate problem, writes all reasons to ``--failure-file`` for the comment bot,
and exits non-zero when the gate fails.

The verdict semantics are pinned by ``tests/test_ci_gate.py``; changing a
branch here means updating that file in the same commit.

Environment variables (all optional; "" means unset):

Job results and selection outputs:
  PRE_COMMIT_RESULT (also reports the lint-image skip), CPU_UT_RESULT, CODEQL_RESULT,
  SELECT_TESTS_RESULT,
  RUN_SELECTED_TESTS_RESULT, RUN_SELECTED_TESTS_A5_RESULT,
  HAS_TESTS, HAS_UT, HAS_TESTS_A5            (raw select-tests outputs)
  SRC_FILTER, NON_UT_SRC_FILTER, CI_PIPELINE_LOGIC_FILTER, UT_RELEVANT,
  SELECTION_SOURCE, MATCHED_MODULES, COVERAGE_CONFIG_ERRORS
Gate step outcomes and waiver facts:
  CODEOWNERS_COVERAGE_OUTCOME, CODEOWNERS_APPROVALS_OUTCOME,
  BASE_CHECKOUT_OUTCOME, REVERT_VERIFIED_LABEL_EVENT
Live nightly-label check (the runner sets GITHUB_REPOSITORY itself):
  GITHUB_REPOSITORY, PR_NUMBER, GH_TOKEN,
  NIGHTLY_LABEL_FILE, NIGHTLY_LABEL_BYPASS_FILE
Label facts (defined once as pre-commit outputs in pr_test.yaml):
  HAS_MAIN2MAIN, HAS_READY_PRECISE, HAS_READY_A5
Summary-only facts:
  VLLM_TARGET, VLLM_REF
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
import urllib.error
import urllib.request
from collections.abc import Mapping
from pathlib import Path

RUN_SELECTED_TESTS_TIMEOUT_NOTE = "'cancelled' means a job timed out or was cancelled"

NIGHTLY_FAILURE_REASON = (
    "The 'nightly-failure' label is set: a /nightly run triggered on this PR failed"
    " (or was cancelled / timed out / failed to start). Fix the failure, then retry"
    " with '/nightly <test names>' or '/nightly all' ('/nightly all --a3-560t' for"
    " A3-560T; a bare '/nightly' never dispatches). If you pushed a new commit, also"
    " comment '/run' (or ask a maintainer to add a CI label): pushing alone does not"
    " start E2E, so no ci-gate check exists for the new head. The label is removed"
    " automatically, and this gate re-evaluated, once the latest non-presmoke nightly"
    " runs succeed; /nightly --presmoke runs neither set nor clear it."
)


def add_reason(reasons: list[str], reason: str) -> None:
    """Report one gate problem: to the log for the reviewer, to the list."""
    reasons.append(reason)
    print(f"::error::{reason}")


def check_nightly_label(env: Mapping[str, str]) -> str:
    """Read the PR's labels live and report whether nightly-failure is set.

    The nightly-failure label is applied/removed AFTER this job first ran
    (by the nightly-result bot), and this job is often re-run in place
    (refresh_ci_gate.py, /ignore-owner, the nightly-result bot) with the
    original event payload. The payload's label snapshot is therefore
    stale, so the live labels are queried instead. The read runs BEFORE
    the waiver exit - a verified revert waiver must not bypass a failed
    /nightly - and everything between it and the verdict is local string
    comparison, so the stale-red window stays the moments between this API
    call and the job's completion. That residual window is reconciled by
    the comment bot once the run finishes (it re-runs this job when the
    nightly block is the only failure left and the label is gone). Fails
    open on API errors: a transient outage must not block every PR, and
    the next gate run re-reads the label. The verdict travels through
    NIGHTLY_LABEL_FILE so python's stdout stays free for ::warning::
    annotations - a bypassed label check must at least be visible.
    """
    repo = env["GITHUB_REPOSITORY"]
    pr = env["PR_NUMBER"]
    out = env["NIGHTLY_LABEL_FILE"]

    request = urllib.request.Request(
        f"https://api.github.com/repos/{repo}/issues/{pr}/labels?per_page=100",
        headers={
            "Authorization": f"Bearer {env['GH_TOKEN']}",
            "Accept": "application/vnd.github+json",
        },
    )
    verdict = "false"
    bypassed = False
    for attempt in (1, 2):
        try:
            with urllib.request.urlopen(request, timeout=30) as response:
                names = {label["name"] for label in json.load(response)}
            verdict = "true" if "nightly-failure" in names else "false"
            break
        except urllib.error.HTTPError as error:
            # GitHub reports throttling as 403 or 429. A primary limit
            # carries x-ratelimit-remaining: 0 and most secondary limits
            # carry Retry-After, but neither header is guaranteed on a
            # secondary-limit 403, so every 403/429 is retried once: a
            # genuine scope or permission error is permanent and fails open
            # after that single extra attempt. 5xx are transient. Failing
            # open on a throttle would let a set label pass the gate.
            if (500 <= error.code < 600 or error.code in (403, 429)) and attempt == 1:
                delay = 2
                if error.code in (403, 429):
                    retry_after = (error.headers.get("Retry-After") or "").strip()
                    # Honor Retry-After when present; a headerless 403/429
                    # may be a secondary rate limit, which GitHub asks to
                    # retry only after at least a minute - a 2s poke would
                    # burn the one retry.
                    delay = min(int(retry_after), 60) if retry_after.isdigit() else 60
                time.sleep(delay)
                continue
            print(f"::warning::reading PR labels failed with HTTP {error.code}; assuming no nightly-failure label.")
            bypassed = True
            break
        except Exception as error:  # noqa: BLE001 - fail open, keep the gate running
            # Timeouts and connection resets are also transient.
            if attempt == 1:
                time.sleep(2)
                continue
            print(f"::warning::could not read PR labels ({error}); assuming no nightly-failure label.")
            bypassed = True
            break
    with open(out, "w") as handle:
        handle.write(verdict)
    # Record the bypass so the comment bot can warn on the PR: the gate
    # failed open, and only the run log would show it otherwise.
    bypass_file = env.get("NIGHTLY_LABEL_BYPASS_FILE", "")
    if bypass_file:
        with open(bypass_file, "w") as handle:
            handle.write("true" if bypassed else "")
    return verdict


def confirm_waiver(waiver_script: str) -> bool:
    """Re-verify the revert waiver under a manual rerun of the original event."""
    completed = subprocess.run([sys.executable, waiver_script, "--confirm"], check=False)
    return completed.returncode == 0


def handle_waiver(
    env: Mapping[str, str],
    reasons: list[str],
    waiver_script: str,
    failure_file: Path,
    has_nightly_failure: str,
) -> int | None:
    """Return the exit code for a waiver run, or None for a regular run.

    This branch is self-contained, like the bash it replaces: a verified
    waiver exits green immediately; an unverifiable one reports exactly one
    reason and exits - neither falls through to the regular verdict logic.
    A verified waiver does not erase a failed /nightly: the nightly check
    ran before this branch, so its reason is already in the list, and the
    branch fails with it instead of exiting green.
    """
    verified_label_event = env.get("REVERT_VERIFIED_LABEL_EVENT", "")
    if not verified_label_event:
        return None
    base_checkout_outcome = env.get("BASE_CHECKOUT_OUTCOME", "")
    if base_checkout_outcome == "success" and confirm_waiver(waiver_script):
        # The nightly-failure check ran before this exit: the label records
        # a failed /nightly run on this PR, which the waiver does not erase.
        if has_nightly_failure == "true":
            write_failure_file(str(failure_file), reasons)
            print(f"=== CI Gate: FAILED ({len(reasons)} problem(s)) ===")
            return 1
        print("::notice::Skipping repository CI for a revert PR with skip_ci.")
        return 0
    add_reason(reasons, "Could not verify skip_ci on this revert PR. Start a fresh CI run.")
    return 1


def print_summary(env: Mapping[str, str], has_nightly_failure: str) -> None:
    """Echo every input the verdict was built from, for the run log."""
    selection_result = env.get("SELECT_TESTS_RESULT", "")
    print("=== CI Gate Summary ===")
    print(f"pre-commit: {env.get('PRE_COMMIT_RESULT', '')}")
    print(f"cpu-ut: {env.get('CPU_UT_RESULT', '')}")
    print(f"codeql: {env.get('CODEQL_RESULT', '')}")
    print(f"has_ut: {env.get('HAS_UT', '')}")
    print(f"ut_relevant: {env.get('UT_RELEVANT', '')}")
    print(f"src filter: {env.get('SRC_FILTER', '')}")
    print(f"non_ut_src filter: {env.get('NON_UT_SRC_FILTER', '')}")
    print(f"ci_pipeline_logic filter: {env.get('CI_PIPELINE_LOGIC_FILTER', '')}")
    print(f"vllm target: {env.get('VLLM_TARGET', '')} (ref: {env.get('VLLM_REF', '')})")
    print(f"select-tests: {selection_result} (source: {env.get('SELECTION_SOURCE') or 'unknown'})")
    print(f"has_tests: {'true' if env.get('HAS_TESTS') == 'true' else 'false'}")
    print(f"has_tests_a5: {'true' if env.get('HAS_TESTS_A5') == 'true' else 'false'}")
    print(
        "labels: "
        f"main2main={env.get('HAS_MAIN2MAIN', '')} "
        f"ready-precise={env.get('HAS_READY_PRECISE', '')} "
        f"ready-a5={env.get('HAS_READY_A5', '')}"
    )
    print(f"nightly-failure label: {has_nightly_failure}")
    matched_modules = env.get("MATCHED_MODULES", "")
    if selection_result == "success" and matched_modules.strip():
        print(f"matched_modules: {matched_modules}")


def report_pre_commit(env: Mapping[str, str], reasons: list[str]) -> None:
    """pre-commit failing hides every downstream result: report it alone.

    A skipped pre-commit means the release lint image could not be resolved
    (pre-commit's job if requires the lint-image job to succeed on release
    branches); reaching this check with a skipped pre-commit is exactly that
    failure, so it gets its own reason instead of the generic one.
    """
    pre_commit_result = env.get("PRE_COMMIT_RESULT", "")
    if pre_commit_result == "skipped":
        add_reason(
            reasons,
            "The release lint image could not be resolved. See the lint-image job.",
        )
    elif pre_commit_result != "success":
        add_reason(
            reasons,
            "pre-commit failed (lint / markdownlint / mypy / gitleaks). Open the "
            "failed 'pre-commit' job above, fix the reported issues in your PR, and "
            "push again. No test label is needed for this failure.",
        )


def report_cpu_ut(env: Mapping[str, str], reasons: list[str]) -> None:
    """cpu-ut result is only meaningful when pre-commit succeeded.

    A skipped cpu-ut is success for the gate when the selection did not
    include UT; ut_relevant is already part of that selection. cpu-ut also
    waits for codeql and is skipped when the security scan fails; that
    intentional skip is not reported as a cpu-ut failure.
    """
    if env.get("PRE_COMMIT_RESULT") != "success":
        return
    # An unset CODEQL_RESULT means the workflow predates the codeql job
    # (this script runs from the base-branch checkout while the workflow
    # comes from the PR head); treat absence as neutral so cpu-ut failures
    # on such runs are still reported.
    codeql_result = env.get("CODEQL_RESULT", "")
    if codeql_result and codeql_result != "success":
        return
    cpu_ut_result = env.get("CPU_UT_RESULT", "")
    has_ut = env.get("HAS_UT", "")
    if (has_ut == "true" and cpu_ut_result != "success") or cpu_ut_result == "failure":
        add_reason(
            reasons,
            "cpu-ut failed. Open the failed 'cpu-ut' job above, fix the failing test(s) and push again.",
        )


def report_codeql(env: Mapping[str, str], reasons: list[str]) -> None:
    """Zero tolerance on CodeQL: report a failed or cancelled scan.

    A codeql leg fails when codeql_gate.py finds any alert that is new
    relative to the base ref. The job can also end as failure on an earlier
    step (paths-filter/init/analyze) or as cancelled on timeout/supersession,
    so the message reports the actual result instead of asserting new alerts.
    codeql runs in parallel with pre-commit, so its result is meaningful even
    when lint failed - report it here instead of hiding it behind a lint
    rerun. Docs-only PRs pass the job in seconds via the language detection
    matrix.
    """
    codeql_result = env.get("CODEQL_RESULT", "")
    if codeql_result in ("failure", "cancelled"):
        add_reason(
            reasons,
            f"CodeQL security scan ended as '{codeql_result}'. If the 'Fail on alerts introduced by this PR'"
            " step failed, this PR introduces new code scanning alert(s): open the failed"
            " 'codeql (<language>)' job above and fix the flagged code. A 'cancelled' result means a"
            " timeout or a superseded run, and a failure in an earlier step (paths-filter/init/analyze) is"
            " an infrastructure error. Alerts already open on the base branch are not counted.",
        )


def report_codeowners(env: Mapping[str, str], reasons: list[str]) -> None:
    """The CODEOWNERS gate runs unconditionally (including /run-triggered runs).

    ci-gate is the merge gate's last checkpoint, so a missing owner approval
    must surface here no matter how the run was requested - a green gate
    without owner sign-off would let the PR merge through the required
    check. Reported after pre-commit/cpu-ut so a lint or UT failure does not
    drown it in the same rerun cycle (PR #22133).
    """
    if env.get("PRE_COMMIT_RESULT") != "success":
        return
    coverage_outcome = env.get("CODEOWNERS_COVERAGE_OUTCOME", "")
    approvals_outcome = env.get("CODEOWNERS_APPROVALS_OUTCOME", "")
    if coverage_outcome != "success" or approvals_outcome != "success":
        add_reason(
            reasons,
            "CODEOWNERS approval gate failed: at least one changed file has no "
            "approval from its owner(s). Open the 'CODEOWNERS' steps above to see "
            "which files are missing approvals and who can approve.",
        )


def report_selection_skipped(env: Mapping[str, str], reasons: list[str]) -> None:
    """select-tests skips only for ready-a5-alone runs: decide what that means.

    Docs-only skips pass; source changes still need a run-enabling label.
    """
    non_ut_src = env.get("NON_UT_SRC_FILTER", "")
    ci_pipeline_logic = env.get("CI_PIPELINE_LOGIC_FILTER", "")
    if non_ut_src != "true" and ci_pipeline_logic != "true":
        print("::notice::No non-UT source paths changed; precision tests are not required for this PR.")
        return
    add_reason(
        reasons,
        f"This PR touches source code (non_ut_src={non_ut_src},"
        f" ci_pipeline_logic={ci_pipeline_logic}),"
        " so precision/full tests are required before merge. Fix: a maintainer adds"
        " the 'ready-precise' label; the workflow reruns automatically once the label"
        " is added.",
    )


def report_selection_failed(env: Mapping[str, str], reasons: list[str]) -> None:
    """Surface the coverage-config items first, then the generic pointer."""
    coverage_errors = env.get("COVERAGE_CONFIG_ERRORS", "")
    for coverage_error in coverage_errors.splitlines():
        if coverage_error:
            add_reason(reasons, coverage_error)
    add_reason(
        reasons,
        "select-tests failed. Open the failed 'select-tests' job above to see which"
        " step failed (checkout/rebase, coverage config validation, or test"
        " selection).",
    )


def validate_selection_outputs(env: Mapping[str, str], reasons: list[str]) -> None:
    """Only explicit true/false values are valid; missing must not mean no tests.

    Adds a reason per unusable output but does not gate the branches below:
    they compare against 'true' explicitly, so an unusable value fails the
    gate through the reported reason alone instead of silently meaning
    "no tests selected".
    """
    for key in ("HAS_TESTS", "HAS_UT", "HAS_TESTS_A5"):
        value = env.get(key, "")
        if value not in ("true", "false"):
            add_reason(reasons, f"Invalid or missing {key.lower()} output: '{value}'")


def report_unlabeled(env: Mapping[str, str], reasons: list[str]) -> None:
    """Unlabeled runs already executed the cheap tier (selection + CPU UT).

    E2E is skipped on purpose; source and CI-pipeline changes still cannot
    merge until a label actually runs E2E. Smoke runs selected the curated
    pipeline pair instead of the recommendation, so the message names that.
    """
    non_ut_src = env.get("NON_UT_SRC_FILTER", "")
    ci_pipeline_logic = env.get("CI_PIPELINE_LOGIC_FILTER", "")
    if non_ut_src == "true" or ci_pipeline_logic == "true":
        selected = "CI pipeline smoke selection" if env.get("SELECTION_SOURCE") == "smoke" else "Recommended tests"
        add_reason(
            reasons,
            f"This PR touches source code (non_ut_src={non_ut_src},"
            f" ci_pipeline_logic={ci_pipeline_logic}),"
            f" so precision/full tests are required before merge. {selected} and"
            " CPU UT already ran; E2E did not. Fix: a maintainer adds the"
            " 'ready-precise' label; the workflow reruns automatically once the label"
            " is added.",
        )
    else:
        print("::notice::No run-enabling label; recommended tests and CPU UT ran, E2E was not executed.")


def report_npu_e2e(env: Mapping[str, str], reasons: list[str]) -> None:
    """Judge the E2E suites a labeled run selected: main+release and A5.

    A job that exceeds timeout-minutes is reported by GitHub as 'cancelled',
    not 'failure' (the selected-tests job timeout defaults to 120 minutes in
    _selected_tests.yaml), so anything short of success blocks merge.
    """
    if env.get("HAS_TESTS") == "true":
        tests_result = env.get("RUN_SELECTED_TESTS_RESULT", "")
        print(f"run-selected-tests: {tests_result}")
        if tests_result != "success":
            # Name the suite the run actually selected so the comment bot's
            # failure reason matches what the reviewer sees in the matrix.
            if env.get("HAS_MAIN2MAIN") == "true":
                suite = "'main2main' dual-version E2E suite"
                per_version = " (one per vLLM version)"
            elif env.get("SELECTION_SOURCE") == "smoke":
                suite = "CI pipeline smoke test"
                per_version = ""
            else:
                suite = "'ready-precise' selected tests"
                per_version = ""
            add_reason(
                reasons,
                f"The {suite} ended as '{tests_result}', expected 'success'"
                f" ({RUN_SELECTED_TESTS_TIMEOUT_NOTE}). Open the failed job(s) inside"
                f" the run-selected-tests matrix above{per_version} and fix the"
                " failing test(s) or the code change that broke them.",
            )
    if env.get("HAS_TESTS_A5") == "true":
        a5_result = env.get("RUN_SELECTED_TESTS_A5_RESULT", "")
        print(f"run-selected-tests-a5: {a5_result}")
        if a5_result == "skipped" and env.get("HAS_READY_A5") != "true":
            print("::notice::run-selected-tests-a5 was skipped because ready-a5 is not set")
        elif a5_result != "success":
            add_reason(
                reasons,
                f"The A5 test suite ended as '{a5_result}', expected 'success'"
                f" ({RUN_SELECTED_TESTS_TIMEOUT_NOTE}). Open the"
                " run-selected-tests-a5 job above for details.",
            )


def collect_reasons(env: Mapping[str, str]) -> list[str]:
    """Aggregate every gate problem before deciding; the verdict comes later."""
    reasons: list[str] = []
    pre_commit_result = env.get("PRE_COMMIT_RESULT", "")
    selection_result = env.get("SELECT_TESTS_RESULT", "")

    report_pre_commit(env, reasons)
    report_cpu_ut(env, reasons)
    report_codeql(env, reasons)
    report_codeowners(env, reasons)

    if pre_commit_result == "success":
        if selection_result == "skipped":
            report_selection_skipped(env, reasons)
        elif selection_result != "success":
            report_selection_failed(env, reasons)
        else:
            validate_selection_outputs(env, reasons)
            # MrZ20 review: if a smoke target ends up in skip_tests, the
            # selection still succeeds but with no tests - the gate must not
            # pass, because the smoke pair IS the machinery check.
            if env.get("SELECTION_SOURCE") == "smoke" and (
                env.get("HAS_TESTS") != "true" or env.get("HAS_UT") != "true"
            ):
                add_reason(
                    reasons,
                    "The smoke selection produced no tests. If a curated_tests.smoke "
                    "entry was added to skip_tests, remove it - the smoke pair is what "
                    "proves the pipeline machinery works.",
                )
            has_main2main = env.get("HAS_MAIN2MAIN") == "true"
            has_ready_precise = env.get("HAS_READY_PRECISE") == "true"
            if not has_main2main and not has_ready_precise:
                report_unlabeled(env, reasons)
            else:
                # The E2E jobs are skipped on purpose when the codeql
                # security scan failed; do not report their skipped results
                # as failures (the codeql reason is already reported above).
                # An unset CODEQL_RESULT (workflow predates the codeql job)
                # leaves the E2E checks untouched.
                codeql_result = env.get("CODEQL_RESULT", "")
                if not codeql_result or codeql_result == "success":
                    report_npu_e2e(env, reasons)
    return reasons


def write_failure_file(path: str, reasons: list[str]) -> None:
    """One comment lists every problem; the comment bot posts (or updates) it."""
    Path(path).write_text("\n".join(reasons) + "\n", encoding="utf-8")


def main(argv: list[str] | None = None, env: Mapping[str, str] | None = None) -> int:
    """Exit 0 only when every gate check passed (or a waiver was re-verified)."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--failure-file",
        required=True,
        help="Where all gate reasons are written for the comment bot.",
    )
    parser.add_argument(
        "--waiver-script",
        default=str(Path(__file__).resolve().parent / "revert_waiver.py"),
        help="revert_waiver.py location; overridable for tests.",
    )
    args = parser.parse_args(argv)
    env = env if env is not None else os.environ

    failure_file = Path(args.failure_file)
    failure_file.unlink(missing_ok=True)
    reasons: list[str] = []

    # The nightly-failure check runs before the waiver exit so a verified
    # revert waiver cannot bypass it, and unconditionally ahead of the
    # regular checks: it must fail the gate even when lint or UT already
    # failed, so the reader sees the nightly block too.
    has_nightly_failure = check_nightly_label(env)
    if has_nightly_failure == "true":
        add_reason(reasons, NIGHTLY_FAILURE_REASON)

    waiver_exit = handle_waiver(env, reasons, args.waiver_script, failure_file, has_nightly_failure)
    if waiver_exit is not None:
        if reasons:
            write_failure_file(args.failure_file, reasons)
        return waiver_exit

    print_summary(env, has_nightly_failure)
    # extend, not reassign: the nightly reason added above must survive into
    # the failure file, like the bash REASONS array it replaces.
    reasons.extend(collect_reasons(env))

    if reasons:
        write_failure_file(args.failure_file, reasons)
        print(f"=== CI Gate: FAILED ({len(reasons)} problem(s)) ===")
        return 1

    print("=== CI Gate: PASSED ===")
    return 0


if __name__ == "__main__":
    sys.exit(main())
