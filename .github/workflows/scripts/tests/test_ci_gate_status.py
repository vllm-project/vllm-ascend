#
# Copyright (c) 2026 vLLM Ascend contributors.
# Licensed under the Apache License, Version 2.0.
#
"""Unit tests for .github/workflows/scripts/ci_gate_status.py.

The cases here are the commit-status ci-gate verdict contract: for each
combination of suite statuses, labels, waiver state and CODEOWNERS
verdict, the gate state, description and reasons must stay as pinned
below. A change that moves a reason, renames it, or flips a verdict must
update these cases explicitly.
"""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import ci_gate_status as cgs
import pytest
import yaml


def suite(state: str, reason: str = "") -> cgs.SuiteInput:
    return cgs.SuiteInput(state=state, reason=reason)


def green(suites: dict[str, cgs.SuiteInput], contexts: list[str]) -> dict[str, cgs.SuiteInput]:
    for context in contexts:
        suites[context] = suite("success")
    return suites


def source_facts(**overrides) -> dict:
    facts = {
        "status_context": "ci-e2e",
        "head_sha": "a" * 40,
        "src": "true",
        "non_ut_src": "true",
        "ci_pipeline_logic": "false",
        "has_tests": "true",
        "has_ut": "false",
        "selection_source": "recommended",
    }
    facts.update(overrides)
    return facts


@pytest.mark.parametrize(
    "mode, overrides, expected_state, expected_reason",
    [
        ("basic", {"DOCS_LINKCHECK_REQUIRED": "true", "DOCS_LINKCHECK_RESULT": "success"}, "success", ""),
        ("basic", {"DOC_TEST_REQUIRED": "true", "DOC_TEST_RESULT": "cancelled"}, "failure", "Doc Test"),
        ("basic", {"RECIPES_REQUIRED": "true", "RECIPES_RESULT": "skipped"}, "failure", "Recipes"),
        ("basic", {"BUILD_LINT_REQUIRED": "true"}, "failure", "Lint Image Build"),
        ("basic", {"BUILD_TOOLS_REQUIRED": ""}, "failure", "Missing or invalid path selection"),
        ("e2e", {"BUILD_TOOLS_REQUIRED": "true", "BUILD_TOOLS_RESULT": "failure"}, "failure", "Tools Image Build"),
        (
            "e2e",
            {"HAS_MAIN2MAIN": "true", "SELECT_RESULT": "skipped", "RECIPES_REQUIRED": "true"},
            "failure",
            "Recipes",
        ),
        ("e2e", {"BASIC_MISSING": "false", "RECIPES_REQUIRED": "true", "HAS_READY_PRECISE": "true"}, "success", ""),
    ],
)
def test_basic_path_checks(tmp_path, mode, overrides, expected_state, expected_reason):
    # Exercise the actual verdict step for both the initial run and /ci run.
    workflow = yaml.safe_load((Path(__file__).resolve().parents[2] / "pr_test.yaml").read_text())
    steps = workflow["jobs"]["publish-suite-status"]["steps"]
    verdict = next(step for step in steps if step.get("id") == "verdict")
    env = {
        "PATH": str(Path(sys.executable).parent),
        "GITHUB_OUTPUT": str(tmp_path / "output"),
        "MODE": mode,
        "BASIC_MISSING": "true",
        "PREPARE_RESULT": "success",
        "PRE_COMMIT_RESULT": "success",
        "SELECT_RESULT": "success",
        **{key: "false" for key in verdict["env"] if key.endswith("_REQUIRED")},
        **overrides,
    }
    subprocess.run(["/bin/bash", "-ec", verdict["run"]], env=env, check=True)
    result = dict(line.split("=", 1) for line in (tmp_path / "output").read_text().splitlines())
    if mode == "e2e":
        assert result["tier_ran"] == env["BASIC_MISSING"]
    prefix = "tier_" if result.get("tier_ran") == "true" else ""
    assert result[f"{prefix}state"] == expected_state
    reason = result[f"{prefix}reason"]
    assert expected_reason in reason if expected_reason else reason == ""


class TestRequiredSuites:
    """Which suite statuses each label/path combination demands."""

    def test_docs_only_pr_needs_only_ci_basic(self):
        facts = source_facts(non_ut_src="false", src="false", ci_pipeline_logic="false", has_tests="false")
        assert cgs.required_suites(set(), facts) == ["ci-basic"]

    def test_ut_only_pr_needs_only_ci_basic(self):
        # tests/ut/** changes are src but not non_ut_src: no E2E required.
        facts = source_facts(non_ut_src="false", has_ut="true", selection_source="recommended")
        assert cgs.required_suites(set(), facts) == ["ci-basic"]

    def test_source_pr_requires_precise_e2e(self):
        assert cgs.required_suites(set(), source_facts()) == ["ci-basic", "ci-e2e"]

    def test_pipeline_only_pr_requires_precise_e2e(self):
        facts = source_facts(non_ut_src="false", ci_pipeline_logic="true")
        assert cgs.required_suites(set(), facts) == ["ci-basic", "ci-e2e"]

    def test_ready_precise_label_does_not_change_the_required_set(self):
        assert cgs.required_suites({"ready-precise"}, source_facts()) == ["ci-basic", "ci-e2e"]

    def test_missing_facts_are_conservative_and_require_e2e(self):
        assert cgs.required_suites(set(), None) == ["ci-basic", "ci-e2e"]

    def test_ready_a5_widens_without_replacing_precise(self):
        # Matches the old gate: ready-a5 alone never satisfies a source PR.
        assert cgs.required_suites({"ready-a5"}, source_facts()) == ["ci-basic", "ci-e2e", "ci-e2e-a5"]
        facts = source_facts(non_ut_src="false", src="false")
        assert cgs.required_suites({"ready-a5"}, facts) == ["ci-basic", "ci-e2e-a5"]

    def test_main2main_supersedes_the_precise_suite(self):
        assert cgs.required_suites({"main2main"}, source_facts()) == ["ci-basic", "ci-e2e-main2main"]
        assert cgs.required_suites({"main2main", "ready-a5"}, None) == [
            "ci-basic",
            "ci-e2e-main2main",
            "ci-e2e-a5",
        ]


class TestVerdicts:
    """Exit state and reasons for each gate outcome."""

    def test_all_required_green_passes(self):
        gate = cgs.GateInput(labels={"ready-precise"}, suites=green({}, ["ci-basic", "ci-e2e"]))
        verdict = cgs.build_verdict(gate)
        assert verdict.state == "success"
        assert verdict.description == "all required CI suites and approvals passed"
        assert verdict.reasons == []

    def test_docs_only_pr_passes_on_ci_basic_alone(self):
        gate = cgs.GateInput(
            labels=set(), suites=green({}, ["ci-basic"]), context_facts=source_facts(non_ut_src="false", src="false")
        )
        assert cgs.build_verdict(gate).state == "success"

    def test_untested_commit_fails_with_run_hint(self):
        gate = cgs.GateInput(labels=set(), suites={}, context_facts=source_facts())
        verdict = cgs.build_verdict(gate)
        assert verdict.state == "failure"
        assert len(verdict.reasons) == 2
        assert "ci-basic has not run" in verdict.reasons[0]
        assert "ready-precise" in verdict.reasons[1] and "/ci run" in verdict.reasons[1]

    def test_missing_ci_basic_only_names_itself(self):
        gate = cgs.GateInput(labels=set(), suites=green({}, ["ci-e2e"]), context_facts=source_facts())
        verdict = cgs.build_verdict(gate)
        assert verdict.state == "failure"
        assert verdict.reasons == [cgs.suite_reason("ci-basic", cgs.SuiteInput())]

    def test_suite_failure_uses_the_packaged_reason(self):
        packaged = "The 'ready-precise' selected tests ended as 'failure'..."
        suites = green({}, ["ci-basic"])
        suites["ci-e2e"] = suite("failure", packaged)
        verdict = cgs.build_verdict(
            cgs.GateInput(labels={"ready-precise"}, suites=suites, context_facts=source_facts())
        )
        assert verdict.state == "failure"
        assert verdict.reasons == [packaged]

    def test_suite_error_is_not_success(self):
        suites = green({}, ["ci-basic", "ci-e2e"])
        suites["ci-e2e"] = suite("error")
        verdict = cgs.build_verdict(
            cgs.GateInput(labels={"ready-precise"}, suites=suites, context_facts=source_facts())
        )
        assert verdict.state == "failure"

    def test_pending_suite_yields_pending_gate(self):
        suites = green({}, ["ci-basic"])
        suites["ci-e2e"] = suite("pending")
        verdict = cgs.build_verdict(
            cgs.GateInput(labels={"ready-precise"}, suites=suites, context_facts=source_facts())
        )
        assert verdict.state == "pending"
        assert verdict.reasons == []
        assert verdict.description == "waiting for the required CI suites to finish"

    def test_a5_pending_holds_the_gate_open(self):
        suites = green({}, ["ci-basic", "ci-e2e"])
        suites["ci-e2e-a5"] = suite("pending")
        gate = cgs.GateInput(labels={"ready-precise", "ready-a5"}, suites=suites, context_facts=source_facts())
        assert cgs.build_verdict(gate).state == "pending"

    def test_incremental_a5_pass_keeps_the_gate_green(self):
        suites = green({}, ["ci-basic", "ci-e2e", "ci-e2e-a5"])
        gate = cgs.GateInput(labels={"ready-precise", "ready-a5"}, suites=suites, context_facts=source_facts())
        assert cgs.build_verdict(gate).state == "success"

    def test_nightly_failure_blocks_a_green_run(self):
        gate = cgs.GateInput(
            labels={"ready-precise"},
            suites=green({}, ["ci-basic", "ci-e2e"]),
            context_facts=source_facts(),
            nightly_failure=True,
        )
        verdict = cgs.build_verdict(gate)
        assert verdict.state == "failure"
        assert verdict.reasons[0] == cgs.NIGHTLY_FAILURE_REASON

    def test_main2main_green_passes_without_precise(self):
        gate = cgs.GateInput(
            labels={"main2main"}, suites=green({}, ["ci-basic", "ci-e2e-main2main"]), context_facts=source_facts()
        )
        assert cgs.build_verdict(gate).state == "success"


class TestWaiverVerdicts:
    """skip_ci handling: verified waiver passes, ineligible label fails."""

    def waiver_gate(self, **kwargs) -> cgs.GateInput:
        defaults = {
            "labels": {"skip_ci"},
            "suites": {},
            "waiver_verified": True,
        }
        defaults.update(kwargs)
        return cgs.GateInput(**defaults)

    def test_verified_waiver_passes_without_any_suite(self):
        verdict = cgs.build_verdict(self.waiver_gate())
        assert verdict.state == "success"
        assert verdict.description == "waived: verified revert CI waiver"

    def test_waiver_does_not_bypass_a_failed_nightly(self):
        verdict = cgs.build_verdict(self.waiver_gate(nightly_failure=True))
        assert verdict.state == "failure"
        assert verdict.reasons[0] == cgs.NIGHTLY_FAILURE_REASON

    def test_verified_waiver_skips_the_codeowners_gate(self):
        # Even when ci-basic is green, a verified waiver must not leak CODEOWNERS
        # reasons into the verdict or report.
        verdict = cgs.build_verdict(
            self.waiver_gate(
                suites=green({}, ["ci-basic"]),
                codeowners_ok=False,
                codeowners_reasons=["approval missing"],
            )
        )
        assert verdict.state == "success"
        assert verdict.reasons == []

    def test_ineligible_label_fails_even_when_suites_are_green(self):
        verdict = cgs.build_verdict(
            self.waiver_gate(
                suites=green({}, ["ci-basic", "ci-e2e"]),
                waiver_verified=False,
                waiver_ineligible_reason="the PR is not a revert.",
                context_facts=source_facts(),
            )
        )
        assert verdict.state == "failure"
        assert "does not grant a waiver" in verdict.reasons[0]
        assert "not a revert" in verdict.reasons[0]

    def test_ineligible_label_reports_missing_suites_too(self):
        verdict = cgs.build_verdict(
            self.waiver_gate(waiver_verified=False, waiver_ineligible_reason="the PR touches .github/.")
        )
        assert verdict.state == "failure"
        assert any("does not grant a waiver" in reason for reason in verdict.reasons)
        assert any("ci-basic has not run" in reason for reason in verdict.reasons)


class TestCodeownersVerdict:
    """Report owner problems once the lightweight tier is green."""

    def test_missing_approval_fails_a_green_run(self):
        gate = cgs.GateInput(
            labels={"ready-precise"},
            suites=green({}, ["ci-basic", "ci-e2e"]),
            context_facts=source_facts(),
            codeowners_ok=False,
            codeowners_reasons=["CODEOWNERS approval gate failed: ..."],
        )
        verdict = cgs.build_verdict(gate)
        assert verdict.state == "failure"
        assert verdict.reasons == ["CODEOWNERS approval gate failed: ..."]

    def test_lint_failure_stands_alone(self):
        # The CODEOWNERS reason is suppressed while ci-basic is red so the
        # lint problem is not drowned in the same rerun cycle (PR #22133).
        # Docs-only facts keep ci-e2e out of the required set.
        suites = {"ci-basic": suite("failure")}
        gate = cgs.GateInput(
            labels=set(),
            suites=suites,
            context_facts=source_facts(non_ut_src="false", src="false", ci_pipeline_logic="false", has_tests="false"),
            codeowners_ok=False,
            codeowners_reasons=["approval missing"],
        )
        verdict = cgs.build_verdict(gate)
        assert verdict.state == "failure"
        assert verdict.reasons == [cgs.suite_reason("ci-basic", suites["ci-basic"])]
        assert "approval missing" not in verdict.reasons[0]


class TestHelpers:
    def test_gate_owns_pr(self):
        assert cgs.gate_owns_pr({}, set()) is False
        assert cgs.gate_owns_pr({}, {"skip_ci"}) is True
        assert cgs.gate_owns_pr({"ci-basic": suite("failure")}, set()) is True
        assert cgs.gate_owns_pr({"ci-e2e-main2main": suite("pending")}, set()) is True

    def test_long_description_is_truncated_with_ellipsis(self):
        suites = green({}, ["ci-basic"])
        suites["ci-e2e"] = suite("failure", "x" * 200)
        gate = cgs.GateInput(labels={"ready-precise"}, suites=suites, context_facts=source_facts())
        verdict = cgs.build_verdict(gate)
        assert len(verdict.description) <= cgs.STATUS_DESCRIPTION_LIMIT
        assert verdict.description.endswith("...")


class TestVerifyWaiver:
    """The gate re-checks every /ci skip authorization live."""

    def _pull(self, title: str = "[Revert] flip it back", skip_ci: bool = True) -> dict:
        labels = [{"name": "skip_ci"}] if skip_ci else []
        return {"number": 7, "title": title, "labels": labels}

    def test_non_revert_title_is_refused(self, monkeypatch):
        ok, why = cgs.verify_waiver(self._pull(title="regular change"), "https://api.github.com/repos/o/r", "t")
        assert ok is False
        assert "not a revert" in why

    def test_missing_label_is_refused(self, monkeypatch):
        ok, why = cgs.verify_waiver(self._pull(skip_ci=False), "https://api.github.com/repos/o/r", "t")
        assert ok is False
        assert "not on the PR" in why

    def test_authorized_clean_revert_passes(self, monkeypatch):
        monkeypatch.setattr(cgs.revert_waiver, "active_label_event", lambda *a, **k: {"id": 1})
        monkeypatch.setattr(cgs.revert_waiver, "label_actor_has_write_access", lambda *a, **k: True)

        def no_protected_paths(url, token, pull):
            return pull, False

        monkeypatch.setattr(cgs.revert_waiver, "inspect_pr_paths", no_protected_paths)
        monkeypatch.setattr(cgs, "has_active_skip_command", lambda *a, **k: True)
        ok, why = cgs.verify_waiver(self._pull(), "https://api.github.com/repos/o/r", "t")
        assert (ok, why) == (True, "")

    def test_label_only_without_maintain_skip_command_is_refused(self, monkeypatch):
        monkeypatch.setattr(cgs.revert_waiver, "active_label_event", lambda *a, **k: {"id": 1})
        monkeypatch.setattr(cgs.revert_waiver, "label_actor_has_write_access", lambda *a, **k: True)
        monkeypatch.setattr(cgs.revert_waiver, "inspect_pr_paths", lambda url, tok, pull: (pull, False))
        monkeypatch.setattr(cgs, "has_active_skip_command", lambda *a, **k: False)
        ok, why = cgs.verify_waiver(self._pull(), "https://api.github.com/repos/o/r", "t")
        assert ok is False
        assert "/ci skip" in why

    def test_unauthorized_label_actor_is_refused(self, monkeypatch):
        monkeypatch.setattr(cgs.revert_waiver, "active_label_event", lambda *a, **k: {"id": 1})
        monkeypatch.setattr(cgs.revert_waiver, "label_actor_has_write_access", lambda *a, **k: False)
        ok, why = cgs.verify_waiver(self._pull(), "https://api.github.com/repos/o/r", "t")
        assert ok is False
        assert "write+" in why

    def test_protected_github_paths_are_refused(self, monkeypatch):
        monkeypatch.setattr(cgs.revert_waiver, "active_label_event", lambda *a, **k: {"id": 1})
        monkeypatch.setattr(cgs.revert_waiver, "label_actor_has_write_access", lambda *a, **k: True)
        monkeypatch.setattr(cgs.revert_waiver, "inspect_pr_paths", lambda *a, **k: ({}, True))
        ok, why = cgs.verify_waiver(self._pull(), "https://api.github.com/repos/o/r", "t")
        assert ok is False
        assert "protected paths" in why


class TestHasActiveSkipCommand:
    """Direct coverage of maintain+ /ci skip grant/revoke comment scanning."""

    @pytest.mark.parametrize(
        "comments,perms,expected",
        [
            (
                [{"user": {"login": "alice", "type": "User"}, "body": "/ci skip"}],
                {"alice": {"role_name": "maintain", "permission": "write"}},
                True,
            ),
            (
                [
                    {"user": {"login": "alice", "type": "User"}, "body": "/ci skip"},
                    {"user": {"login": "bob", "type": "User"}, "body": "/ci skip revoke"},
                ],
                {
                    "alice": {"role_name": "maintain", "permission": "write"},
                    "bob": {"role_name": "admin", "permission": "admin"},
                },
                False,
            ),
            (
                [{"user": {"login": "bob", "type": "User"}, "body": "/ci skip"}],
                {"bob": {"role_name": "write", "permission": "write"}},
                False,
            ),
            (
                [{"user": {"login": "alice", "type": "User"}, "body": "/ci   SKIP  reason"}],
                {"alice": {"role_name": "custom-admin", "permission": "admin"}},
                True,
            ),
            (
                [{"user": {"login": "bot[bot]", "type": "Bot"}, "body": "/ci skip"}],
                {"bot[bot]": {"role_name": "admin", "permission": "admin"}},
                False,
            ),
            (
                [
                    {"user": {"login": "alice", "type": "User"}, "body": "/ci skip"},
                    {"user": {"login": "outsider", "type": "User"}, "body": "/ci skip revoke"},
                ],
                {
                    "alice": {"role_name": "maintain", "permission": "write"},
                    "outsider": OSError("HTTP 404"),
                },
                True,
            ),
        ],
    )
    def test_skip_command_resolution(self, monkeypatch, comments, perms, expected):
        def fake_gh(url, token):
            if "/issues/7/comments" in url:
                return comments
            if "/collaborators/" in url:
                login = url.split("/collaborators/")[1].split("/permission")[0]
                res = perms[login]
                if isinstance(res, Exception):
                    raise res
                return res
            raise AssertionError(f"unexpected url: {url}")

        monkeypatch.setattr(cgs, "gh_request", fake_gh)
        assert cgs.has_active_skip_command("https://api.github.com/repos/o/r", "t", 7) is expected


class TestSuiteResultsAttachment:
    """Reasons map by the artifact's status_context; the newest run with a
    context artifact holds the authoritative path facts (one workflow
    file serves all four modes, runs arrive newest first)."""

    def _fake_reader(self, results: dict[int, dict], facts: dict[int, dict]):
        def fake_read(repo, run_id, name, token, *, exact=False):
            if not exact and name.startswith(cgs.RESULT_ARTIFACT_PREFIX):
                return results.get(run_id)
            return None

        return fake_read

    def test_reasons_map_by_status_context(self, monkeypatch):
        results = {
            11: {"status_context": "ci-basic", "reason": "lint red"},
            22: {"status_context": "ci-e2e", "reason": "e2e red"},
        }
        monkeypatch.setattr(cgs, "read_artifact_json", self._fake_reader(results, {}))
        suites = {"ci-basic": suite("failure"), "ci-e2e": suite("failure")}
        run_ids = [22, 11]  # newest first
        cgs.attach_suite_results("o/r", suites, run_ids, "t")
        assert suites["ci-basic"].reason == "lint red"
        assert suites["ci-e2e"].reason == "e2e red"

    def test_read_pr_path_facts_computes_live_and_fails_closed(self, monkeypatch):
        monkeypatch.setattr(cgs.pr_ci_prepare, "fetch_pr_changed_files", lambda r, n, t: ["docs/a.md"])
        facts = cgs.read_pr_path_facts("o/r", 1, "t")
        assert facts is not None
        assert facts["non_ut_src"] == "false"
        assert facts["ci_pipeline_logic"] == "false"

        def boom(*_args):
            raise RuntimeError("api down")

        monkeypatch.setattr(cgs.pr_ci_prepare, "fetch_pr_changed_files", boom)
        assert cgs.read_pr_path_facts("o/r", 1, "t") is None

    def test_missing_artifacts_leave_reasons_empty(self, monkeypatch):
        monkeypatch.setattr(cgs, "read_artifact_json", self._fake_reader({}, {}))
        suites = {"ci-e2e": suite("failure")}
        cgs.attach_suite_results("o/r", suites, [5], "t")
        assert suites["ci-e2e"].reason == ""

    def test_find_suite_runs_extracts_dispatched_run_ids_from_target_url(self, monkeypatch):
        # repository_dispatch runs do not appear under actions/runs?head_sha=<pr_sha>
        monkeypatch.setattr(cgs, "gh_request", lambda url, token: {"workflow_runs": []})
        suites = {
            "ci-basic": cgs.SuiteInput(state="success", target_url="https://github.com/o/r/actions/runs/100"),
            "ci-e2e": cgs.SuiteInput(state="failure", target_url="https://github.com/o/r/actions/runs/205"),
            "ci-e2e-a5": cgs.SuiteInput(state="success", target_url="https://github.com/o/r/actions/runs/310"),
        }
        assert cgs.find_suite_runs("o/r", "deadbeef", "tok", suites=suites) == [310, 205, 100]

    def test_combined_status_paginates_past_first_100_entries(self, monkeypatch):
        page1 = [{"context": f"other-{i}", "state": "success", "target_url": ""} for i in range(99)]
        page1.append({"context": "ci-gate", "state": "success", "target_url": ""})
        page2 = [
            {
                "context": "ci-basic",
                "state": "success",
                "target_url": "https://github.com/o/r/actions/runs/10",
            },
            {
                "context": "ci-e2e",
                "state": "success",
                "target_url": "https://github.com/o/r/actions/runs/20",
            },
        ]

        def fake_gh(url, token):
            assert "/commits/deadbeef/status?" in url
            if url.endswith("&page=1"):
                return {"state": "success", "statuses": page1}
            if url.endswith("&page=2"):
                return {"state": "success", "statuses": page2}
            raise AssertionError(f"unexpected page: {url}")

        monkeypatch.setattr(cgs, "gh_request", fake_gh)
        suites, has_gate = cgs.get_commit_statuses("o/r", "deadbeef", "tok")
        assert has_gate is True
        assert suites["ci-basic"].state == "success"
        assert suites["ci-e2e"].state == "success"

    def test_skip_revoke_retains_ownership_and_replaces_waived_gate_with_failure(self, monkeypatch):
        # Grant -> revoke with no suite statuses: skip_ci was removed before
        # evaluation, leaving only the previously waived ci-gate status.
        assert cgs.gate_owns_pr({}, set(), has_existing_gate=False) is False
        assert cgs.gate_owns_pr({}, set(), has_existing_gate=True) is True

        written: list[cgs.GateVerdict] = []
        monkeypatch.setattr(
            cgs,
            "current_pull",
            lambda r, t, n: {"number": n, "state": "open", "head": {"sha": "abc"}, "labels": [], "title": "[Revert] x"},
        )
        monkeypatch.setattr(cgs, "get_commit_statuses", lambda r, s, t: ({}, True))
        monkeypatch.setattr(cgs, "find_suite_runs", lambda r, s, t, suites=None: [])
        monkeypatch.setattr(cgs, "attach_suite_results", lambda r, su, ids, t: None)
        monkeypatch.setattr(
            cgs,
            "read_pr_path_facts",
            lambda r, n, t: {"non_ut_src": "true", "ci_pipeline_logic": "false"},
        )
        monkeypatch.setattr(cgs, "read_nightly_label", lambda r, n, t: (False, False))
        monkeypatch.setattr(cgs, "verify_waiver", lambda p, u, t: (False, "the skip_ci label is not on the PR."))
        monkeypatch.setattr(cgs, "run_codeowners_checks", lambda n: (True, []))
        monkeypatch.setattr(cgs, "write_status", lambda r, s, v, u, t, summary="": written.append(v))
        monkeypatch.setattr(cgs, "post_or_update_report", lambda r, n, b, t: None)

        rc = cgs.gather_and_evaluate("o/r", 42, "abc", "https://example/run/1", "tok")
        assert rc == 1
        assert len(written) == 1
        assert written[0].state == "failure"


class TestReport:
    def test_failure_report_contains_marker_table_and_reasons(self):
        suites = green({}, ["ci-basic"])
        suites["ci-e2e"] = suite("failure", "precision tests red")
        gate = cgs.GateInput(labels={"ready-precise"}, suites=suites, context_facts=source_facts())
        verdict = cgs.build_verdict(gate)
        report = cgs.render_report(verdict, gate, "https://example/runs/1")
        assert cgs.REPORT_MARKER in report
        assert "> [!CAUTION]" in report
        assert "`ci-basic` | success" in report
        assert "`ci-e2e` | failure" in report
        assert "precision tests red" in report
        assert "https://example/runs/1" in report

    def test_success_report_is_a_tip(self):
        gate = cgs.GateInput(
            labels=set(), suites=green({}, ["ci-basic"]), context_facts=source_facts(non_ut_src="false", src="false")
        )
        report = cgs.render_report(cgs.build_verdict(gate), gate, "u")
        assert "> [!TIP]" in report

    def test_pending_report_is_a_note(self):
        suites = {"ci-basic": suite("pending")}
        facts = source_facts(non_ut_src="false", src="false", ci_pipeline_logic="false", has_tests="false")
        gate = cgs.GateInput(labels=set(), suites=suites, context_facts=facts)
        report = cgs.render_report(cgs.build_verdict(gate), gate, "u")
        assert "> [!NOTE]" in report
        assert "`ci-basic` | pending" in report

    def test_failed_nightly_label_read_is_surfaced_in_report(self):
        gate = cgs.GateInput(
            labels=set(),
            suites=green({}, ["ci-basic"]),
            context_facts=source_facts(non_ut_src="false", src="false"),
            nightly_check_failed=True,
        )
        verdict = cgs.build_verdict(gate)
        assert verdict.state == "success"
        report = cgs.render_report(verdict, gate, "u")
        assert "read failed (gate failed open)" in report

    def test_waived_and_self_owned_files_are_rendered_in_report(self):
        gate = cgs.GateInput(
            labels=set(),
            suites=green({}, ["ci-basic"]),
            context_facts=source_facts(non_ut_src="false", src="false"),
            ignored_files=["vllm_ascend/a.py (@owner1)"],
            self_owned_files=["vllm_ascend/b.py (@author)"],
        )
        report = cgs.render_report(cgs.build_verdict(gate), gate, "u")
        assert "Waived owner approvals" in report
        assert "vllm_ascend/a.py (@owner1)" in report
        assert "Self-owned files" in report
        assert "vllm_ascend/b.py (@author)" in report

    def test_suite_status_links_to_workflow_run_when_target_url_present(self):
        suites = {"ci-basic": cgs.SuiteInput(state="failure", target_url="https://example/runs/50021629092")}
        gate = cgs.GateInput(
            labels=set(),
            suites=suites,
            context_facts=source_facts(non_ut_src="false", src="false"),
        )
        report = cgs.render_report(cgs.build_verdict(gate), gate, "https://example/runs/gate")
        assert "`ci-basic` | [failure](https://example/runs/50021629092)" in report


class TestCodeownerNoticeReaders:
    """Pin env wiring for SELF_OWNED_OUT, IGNORED_OUT, and APPROVAL_FAILURES_OUT."""

    def test_read_codeowner_notices_reads_env_paths_in_order(self, monkeypatch, tmp_path):
        self_owned_file = tmp_path / "self_owned.txt"
        ignored_file = tmp_path / "ignored.txt"
        self_owned_file.write_text("  vllm_ascend/solo.py (@alice) \n\n", encoding="utf-8")
        ignored_file.write_text("vllm_ascend/waived.py (@bob)\n  \nvllm_ascend/waived2.py (@carol)\n", encoding="utf-8")
        monkeypatch.setenv("SELF_OWNED_OUT", str(self_owned_file))
        monkeypatch.setenv("IGNORED_OUT", str(ignored_file))

        self_owned, ignored = cgs.read_codeowner_notices()
        assert self_owned == ["vllm_ascend/solo.py (@alice)"]
        assert ignored == ["vllm_ascend/waived.py (@bob)", "vllm_ascend/waived2.py (@carol)"]

    def test_read_codeowner_notices_handles_missing_files(self, monkeypatch, tmp_path):
        monkeypatch.setenv("SELF_OWNED_OUT", str(tmp_path / "missing_self.txt"))
        monkeypatch.setenv("IGNORED_OUT", str(tmp_path / "missing_ignored.txt"))
        assert cgs.read_codeowner_notices() == ([], [])

    def test_run_codeowners_checks_reads_approval_failures_out_env(self, monkeypatch, tmp_path):
        failures_file = tmp_path / "custom_failures.txt"
        failures_file.write_text("vllm_ascend/x.py (@owner1)\n\n", encoding="utf-8")
        monkeypatch.setenv("APPROVAL_FAILURES_OUT", str(failures_file))

        class _Done:
            returncode = 1

        monkeypatch.setattr(cgs.subprocess, "run", lambda *a, **k: _Done())
        ok, reasons = cgs.run_codeowners_checks(42)
        assert ok is False
        assert any("vllm_ascend/x.py (@owner1)" in r for r in reasons)


class TestWriteStatusCheckRun:
    """Pin GitHub Actions Check Run publishing and external_id isolation."""

    def _verdict(self, state: str = "success", desc: str = "all green") -> cgs.GateVerdict:
        return cgs.GateVerdict(state=state, description=desc, reasons=[], required=["ci-basic"], suite_states={})

    def test_creates_new_check_run_when_none_exists_and_ignores_legacy_job(self, monkeypatch):
        calls: list[tuple[str, str, dict | None]] = []

        def fake_gh(url, token, body=None, method="GET"):
            calls.append((method, url, body))
            if "/check-runs?" in url:
                return {
                    "check_runs": [
                        {
                            "id": 99,
                            "name": "ci-gate",
                            "app": {"slug": "github-actions"},
                            "external_id": "legacy-job-uuid",
                            "status": "completed",
                        }
                    ]
                }
            return {"id": 100}

        monkeypatch.setattr(cgs, "gh_request", fake_gh)
        cgs.write_status("o/r", "abc", self._verdict("success"), "https://example/run/1", "chk-tok", summary="ok")
        assert calls[-1][0] == "POST"
        assert calls[-1][1].endswith("/repos/o/r/check-runs")
        body = calls[-1][2]
        assert body is not None
        assert body["name"] == "ci-gate"
        assert body["head_sha"] == "abc"
        assert body["status"] == "completed"
        assert body["conclusion"] == "success"
        assert body["external_id"] == cgs.GATE_CHECK_EXTERNAL_ID

    def test_patches_all_in_progress_check_runs_to_completed(self, monkeypatch):
        calls: list[tuple[str, str, dict | None]] = []

        def fake_gh(url, token, body=None, method="GET"):
            calls.append((method, url, body))
            if "/check-runs?" in url:
                return {
                    "check_runs": [
                        {
                            "id": 501,
                            "name": "ci-gate",
                            "app": {"slug": "github-actions"},
                            "external_id": cgs.GATE_CHECK_EXTERNAL_ID,
                            "status": "in_progress",
                        },
                        {
                            "id": 502,
                            "name": "ci-gate",
                            "app": {"slug": "github-actions"},
                            "external_id": cgs.GATE_CHECK_EXTERNAL_ID,
                            "status": "queued",
                        },
                    ]
                }
            return {"id": 501}

        monkeypatch.setattr(cgs, "gh_request", fake_gh)
        cgs.write_status("o/r", "abc", self._verdict("failure", "bad"), "https://example/run/2", "chk-tok")
        patch_urls = [u for m, u, _ in calls if m == "PATCH"]
        assert patch_urls == [
            "https://api.github.com/repos/o/r/check-runs/502",
            "https://api.github.com/repos/o/r/check-runs/501",
        ]
        assert all(b["conclusion"] == "failure" for m, _, b in calls if m == "PATCH")

    def test_pending_verdict_creates_or_patches_in_progress_check_run(self, monkeypatch):
        methods: list[str] = []

        def fake_gh(url, token, body=None, method="GET"):
            methods.append(method)
            if "/check-runs?" in url:
                return {"check_runs": []}
            return {"id": 801}

        monkeypatch.setattr(cgs, "gh_request", fake_gh)
        cgs.write_status("o/r", "abc", self._verdict("pending", "running"), "https://example/run/4", "chk-tok")
        assert methods == ["GET", "POST"]

    def test_falls_back_to_post_when_patch_returns_422(self, monkeypatch):
        methods: list[str] = []

        def fake_gh(url, token, body=None, method="GET"):
            methods.append(method)
            if "/check-runs?" in url:
                return {
                    "check_runs": [
                        {
                            "id": 601,
                            "name": "ci-gate",
                            "app": {"slug": "github-actions"},
                            "external_id": cgs.GATE_CHECK_EXTERNAL_ID,
                            "status": "completed",
                        }
                    ]
                }
            if method == "PATCH":
                raise cgs.urllib.error.HTTPError(url, 422, "Unprocessable", {}, None)  # type: ignore[arg-type]
            return {"id": 602}

        monkeypatch.setattr(cgs, "gh_request", fake_gh)
        cgs.write_status("o/r", "abc", self._verdict("success"), "https://example/run/3", "chk-tok")
        assert methods == ["GET", "PATCH", "POST"]

    def test_skip_revoke_detects_existing_check_run_ownership(self, monkeypatch):
        written: list[tuple[cgs.GateVerdict, str]] = []
        monkeypatch.setattr(
            cgs,
            "current_pull",
            lambda r, t, n: {"number": n, "state": "open", "head": {"sha": "abc"}, "labels": [], "title": "[Revert] x"},
        )
        monkeypatch.setattr(cgs, "get_commit_statuses", lambda r, s, t: ({}, False))
        monkeypatch.setattr(cgs, "find_gate_check_runs", lambda r, s, t: [{"id": 701}])
        monkeypatch.setattr(cgs, "find_suite_runs", lambda r, s, t, suites=None: [])
        monkeypatch.setattr(cgs, "attach_suite_results", lambda r, su, ids, t: None)
        monkeypatch.setattr(
            cgs,
            "read_pr_path_facts",
            lambda r, n, t: {"non_ut_src": "true", "ci_pipeline_logic": "false"},
        )
        monkeypatch.setattr(cgs, "read_nightly_label", lambda r, n, t: (False, False))
        monkeypatch.setattr(cgs, "verify_waiver", lambda p, u, t: (False, "no skip_ci"))
        monkeypatch.setattr(cgs, "run_codeowners_checks", lambda n: (True, []))
        monkeypatch.setattr(cgs, "read_codeowner_notices", lambda: ([], []))
        monkeypatch.setattr(cgs, "write_status", lambda r, s, v, u, t, summary="": written.append((v, t)))
        report_tokens: list[str] = []
        monkeypatch.setattr(cgs, "post_or_update_report", lambda r, n, b, t: report_tokens.append(t))

        rc = cgs.gather_and_evaluate("o/r", 42, "abc", "https://example/run/1", "pat-tok", check_token="gh-tok")
        assert rc == 1
        assert len(written) == 1
        assert written[0][0].state == "failure"
        assert written[0][1] == "gh-tok"
        assert report_tokens == ["gh-tok"]

    def test_post_or_update_report_falls_back_to_post_on_patch_403(self, monkeypatch):
        methods: list[str] = []

        def fake_gh(url, token, body=None, method="GET"):
            methods.append(method)
            if method == "GET":
                return [{"id": 77, "body": f"{cgs.REPORT_MARKER}\nold"}]
            if method == "PATCH":
                raise cgs.urllib.error.HTTPError(url, 403, "Forbidden", {}, None)  # type: ignore[arg-type]
            return {"id": 78}

        monkeypatch.setattr(cgs, "gh_request", fake_gh)
        cgs.post_or_update_report("o/r", 42, "new body", "gh-tok")
        assert methods == ["GET", "PATCH", "POST"]

    def test_no_auth_redirect_handler_strips_authorization_on_cross_host_redirect(self):
        handler = cgs._NoAuthRedirectHandler()
        orig = cgs.urllib.request.Request(
            "https://api.github.com/repos/o/r/actions/artifacts/1/zip",
            headers={"Authorization": "Bearer secret-tok", "Accept": "application/vnd.github+json"},
        )
        redirected = handler.redirect_request(
            orig, None, 302, "Found", {}, "https://pipelines.actions.githubusercontent.com/blob?sig=abc"
        )
        assert redirected is not None
        assert redirected.get_header("Authorization") is None
        assert "Authorization" not in redirected.unredirected_hdrs
