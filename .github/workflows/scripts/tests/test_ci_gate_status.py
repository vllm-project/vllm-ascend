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

import json
from dataclasses import replace
from unittest.mock import Mock, call

import ci_gate_status as cgs
import pytest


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

    def test_main2main_supersedes_the_precise_suite(self):
        assert cgs.required_suites({"main2main"}, source_facts()) == ["ci-basic", "ci-e2e-main2main"]
        assert cgs.required_suites({"main2main"}, None) == ["ci-basic", "ci-e2e-main2main"]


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
        return replace(cgs.GateInput(labels={"skip_ci"}, suites={}, waiver_verified=True), **kwargs)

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


class TestTriageOutputs:
    @pytest.mark.parametrize(
        "labels,states,expected",
        [
            (set(), {"ci-basic": "success"}, ("basic", "passed")),
            ({"ready-precise"}, {"ci-basic": "success", "ci-e2e": "success"}, ("precise", "passed")),
            (
                {"ready-precise", "main2main"},
                {"ci-basic": "success", "ci-e2e": "failure", "ci-e2e-main2main": "success"},
                ("main2main", "passed"),
            ),
            ({"ready-precise", "fast-track"}, {"ci-basic": "success", "ci-e2e": "failure"}, ("precise", "failed")),
            ({"ready-precise", "fast-track"}, {"ci-basic": "error"}, ("precise", "failed")),
            ({"ready-precise", "fast-track"}, {"ci-basic": "success", "ci-e2e": "pending"}, None),
            ({"main2main"}, {"ci-basic": "success"}, None),
            (set(), {"ci-basic": "failure"}, None),
        ],
    )
    def test_label_scope_is_independent_of_merge_requirements(self, monkeypatch, tmp_path, labels, states, expected):
        output = tmp_path / "output"
        monkeypatch.setenv("GITHUB_OUTPUT", str(output))
        gate = cgs.GateInput(
            labels=labels,
            suites={ctx: suite(state) for ctx, state in states.items()},
            context_facts=source_facts(),
            codeowners_ok=False,
            codeowners_reasons=["approval missing"],
        )
        verdict = cgs.build_verdict(gate)
        assert verdict.state == "failure"
        cgs.write_triage_outputs(gate, verdict)
        if expected:
            scope, result = expected
            assert output.read_text() == f"test_scope={scope}\ntest_result={result}\n"
        else:
            assert not output.exists()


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

    def test_one_line_keeps_the_alert_banner_on_one_line(self):
        assert cgs.one_line("Files still missing owner approval:\n  - a.py: waiting\n  - b.py: waiting") == (
            "Files still missing owner approval: - a.py: waiting - b.py: waiting"
        )

    def test_long_one_line_cut_falls_on_a_word_boundary(self):
        reason = "word " * 40  # 200 characters of repeated words
        title = cgs.status_description(reason)
        assert len(title) <= cgs.STATUS_DESCRIPTION_LIMIT
        # A hard cut at 137 characters would end on the partial word "wo";
        # the word-boundary cut shows whole words only.
        assert title.endswith("word...")
        assert not title.rstrip(".").endswith("wo")

    def test_long_reason_is_whole_in_the_report_and_capped_in_the_check_title(self):
        suites = green({}, ["ci-basic"])
        suites["ci-e2e"] = suite("failure", "x" * 200)
        gate = cgs.GateInput(labels={"ready-precise"}, suites=suites, context_facts=source_facts())
        verdict = cgs.build_verdict(gate)
        # The banner counts the problems instead of quoting one; the Problems
        # list carries every reason whole, and only the Checks API title (a
        # surface without the report body) is cut at a word boundary.
        assert verdict.description == "x" * 200
        title = cgs.status_description(verdict.description)
        assert len(title) <= cgs.STATUS_DESCRIPTION_LIMIT
        assert title.endswith("...")
        report = cgs.render_report(verdict, gate, "u", "a" * 40, 0.0)
        banner = report.splitlines()[3]
        assert "1 problem listed below" in banner
        assert "x" * 200 in report  # whole, in the Problems list
        assert title not in report  # the cut never leaks into the comment

    def test_failure_banner_counts_the_problems(self):
        gate = cgs.GateInput(labels=set(), suites={}, context_facts=source_facts())
        report = cgs.render_report(cgs.build_verdict(gate), gate, "u")
        assert "2 problems listed below" in report.splitlines()[3]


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

    def test_label_only_without_skip_command_is_refused(self, monkeypatch):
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

    def test_protected_github_paths_are_allowed(self, monkeypatch):
        monkeypatch.setattr(cgs.revert_waiver, "active_label_event", lambda *a, **k: {"id": 1})
        monkeypatch.setattr(cgs.revert_waiver, "label_actor_has_write_access", lambda *a, **k: True)
        monkeypatch.setattr(cgs.revert_waiver, "inspect_pr_paths", lambda *a, **k: ({}, True))
        monkeypatch.setattr(cgs, "has_active_skip_command", lambda *a, **k: True)
        ok, why = cgs.verify_waiver(self._pull(), "https://api.github.com/repos/o/r", "t")
        assert (ok, why) == (True, "")


class TestHasActiveSkipCommand:
    """Direct coverage of write+ /ci skip grant/revoke comment scanning."""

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
                True,
            ),
            (
                [{"user": {"login": "carol", "type": "User"}, "body": "/ci skip"}],
                {"carol": {"role_name": "release-manager", "permission": "write"}},
                True,
            ),
            (
                [
                    {"user": {"login": "alice", "type": "User"}, "body": "/ci skip"},
                    {"user": {"login": "bob", "type": "User"}, "body": "/ci skip revoke"},
                ],
                {
                    "alice": {"role_name": "write", "permission": "write"},
                    "bob": {"role_name": "write", "permission": "write"},
                },
                False,
            ),
            (
                [{"user": {"login": "dan", "type": "User"}, "body": "/ci skip"}],
                {"dan": {"role_name": "triage", "permission": "read"}},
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
    file serves all three modes, runs arrive newest first)."""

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
        pr_run = {"event": "pull_request", "display_title": "Update PR #42"}
        runs = [
            {**pr_run, "id": 50, "path": ".github/workflows/pr_cancel_command.yml"},
            {**pr_run, "id": 100, "path": cgs.SUITE_PATH},
        ]
        monkeypatch.setattr(cgs, "gh_request", lambda url, token: {"workflow_runs": runs})
        suites = {
            "ci-basic": cgs.SuiteInput(state="success", target_url="https://github.com/o/r/actions/runs/205"),
            "ci-e2e": cgs.SuiteInput(state="failure", target_url="https://github.com/o/r/actions/runs/205"),
        }
        assert cgs.find_suite_runs("o/r", "deadbeef", "tok", suites=suites) == [205, 100]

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
        monkeypatch.setattr(cgs, "run_codeowners_checks", lambda n: (True, [], []))
        monkeypatch.setattr(cgs, "write_status", lambda r, s, v, u, t: written.append(v))
        monkeypatch.setattr(cgs, "post_or_update_report", lambda r, n, b, t: None)

        rc = cgs.gather_and_evaluate("o/r", 42, "abc", "https://example/run/1", "tok")
        assert rc == 1
        assert len(written) == 1
        assert written[0].state == "failure"


class TestVllmMainLine:
    pin = "a" * 40
    line = "- vLLM main: https://github.com/vllm-project/vllm/commit/" + pin
    old = "- vLLM main: https://github.com/vllm-project/vllm/commit/" + "b" * 40

    @pytest.mark.parametrize(
        ("body", "expected"),
        [
            ("", line),
            ("Author text", "Author text\n\n" + line),
            ("Body\r\n", f"Body\r\n\r\n{line}\r\n"),
            ("Body\n\n\n", f"Body\n\n\n{line}\n"),
            (old, line),
            (f"Intro\r\n{old}  \nEnd\r\n", f"Intro\r\n{line}  \nEnd\r\n"),
        ],
    )
    def test_add_or_replace_is_idempotent(self, body, expected):
        assert cgs.update_vllm_main_line(body, self.pin) == expected
        assert cgs.update_vllm_main_line(expected, self.pin) == expected

    def test_preserves_author_bullets_comments_and_examples(self):
        body = (
            "- vLLM version: 0.15.0\r\n- vLLM main: custom build\n"
            f"{self.old} (baseline)\n<!--\n{self.old}\n-->\r\n"
            f"````md\n```\n{self.old}\n````\n~~~\n{self.old}\n~~~\n"
            "same\nsame\n"
        )
        assert cgs.update_vllm_main_line(body + self.old, self.pin) == body + self.line

    @pytest.mark.parametrize("body", ["<!-- unfinished", "```md\nexample"])
    def test_does_not_append_inside_unfinished_markup(self, body):
        assert cgs.update_vllm_main_line(body, self.pin) == body

    @pytest.fixture
    def pull(self):
        return {
            "number": 42,
            "state": "open",
            "base": {"ref": "main"},
            "head": {"sha": "c" * 40, "repo": {"full_name": "fork/r"}},
            "body": "Old draft",
        }

    def test_uses_tested_head_and_preserves_edits_during_evaluation(self, monkeypatch, pull):
        fetch = Mock(return_value=self.pin)
        monkeypatch.setattr(cgs.pr_ci_prepare, "fetch_repo_file_text", fetch)
        api = Mock(side_effect=[{**pull, "body": f"New draft\r\n{self.old}"}, {}])
        monkeypatch.setattr(cgs, "gh_request", api)
        cgs.refresh_vllm_main_line("o/r", pull, "gh")
        fetch.assert_called_once_with("fork/r", ".github/vllm-main-verified.commit", pull["head"]["sha"], "gh")
        url = "https://api.github.com/repos/o/r/pulls/42"
        assert api.call_args_list == [
            call(url, "gh"),
            call(url, "gh", {"body": f"New draft\r\n{self.line}"}, method="PATCH"),
        ]

    def test_fork_fallback_keeps_the_same_head_sha(self, monkeypatch, pull):
        fetch = Mock(side_effect=[RuntimeError("fork 404"), self.pin])
        monkeypatch.setattr(cgs.pr_ci_prepare, "fetch_repo_file_text", fetch)
        api = Mock(return_value={**pull, "body": None})
        monkeypatch.setattr(cgs, "gh_request", api)
        cgs.refresh_vllm_main_line("o/r", pull, "gh")
        assert fetch.call_args_list == [
            call(repo, ".github/vllm-main-verified.commit", pull["head"]["sha"], "gh") for repo in ("fork/r", "o/r")
        ]
        api.assert_called_with("https://api.github.com/repos/o/r/pulls/42", "gh", {"body": self.line}, method="PATCH")

    @pytest.mark.parametrize(
        "change",
        [{"state": "closed"}, {"head": {"sha": "d" * 40}}, {"base": {"ref": "releases/v1"}}, {"body": line + "\r\n"}],
    )
    def test_no_patch_for_stale_or_unchanged_pr(self, monkeypatch, pull, change):
        monkeypatch.setattr(cgs.pr_ci_prepare, "fetch_repo_file_text", Mock(return_value=self.pin))
        api = Mock(return_value={**pull, **change})
        monkeypatch.setattr(cgs, "gh_request", api)
        cgs.refresh_vllm_main_line("o/r", pull, "gh")
        api.assert_called_once_with("https://api.github.com/repos/o/r/pulls/42", "gh")

    def test_rejects_untrusted_pin_text(self, monkeypatch, pull):
        monkeypatch.setattr(cgs.pr_ci_prepare, "fetch_repo_file_text", Mock(return_value="bad](https://example.org)"))
        api = Mock()
        monkeypatch.setattr(cgs, "gh_request", api)
        with pytest.raises(ValueError, match="invalid vLLM main commit"):
            cgs.refresh_vllm_main_line("o/r", pull, "gh")
        api.assert_not_called()

    @pytest.mark.parametrize(
        ("event", "context", "state", "published"),
        [
            ({"workflow_run": {"html_url": "basic"}}, "ci-basic", "success", True),
            ({"client_payload": {"target_url": "basic"}}, "ci-basic", "failure", True),
            ({"client_payload": {"target_url": "e2e"}}, "ci-e2e", "success", True),
            ({"client_payload": {"target_url": "dual"}}, "ci-e2e-main2main", "failure", True),
            ({"client_payload": {"target_url": "e2e"}}, "ci-e2e", "pending", False),
            ({"workflow_run": {"html_url": "review"}}, "ci-basic", "success", False),
            ({"client_payload": {"target_url": "nightly"}}, "ci-basic", "success", False),
            ({"client_payload": {}}, "ci-basic", "success", False),
        ],
    )
    def test_only_the_run_that_published_a_result_matches(
        self, monkeypatch, tmp_path, event, context, state, published
    ):
        path = tmp_path / "event.json"
        path.write_text(json.dumps(event))
        monkeypatch.setenv("GITHUB_EVENT_PATH", str(path))
        urls = {"ci-basic": "basic", "ci-e2e": "e2e", "ci-e2e-main2main": "dual"}
        suites = {"ci-basic": cgs.SuiteInput(state="success", target_url="basic")}
        suites[context] = cgs.SuiteInput(state=state, target_url=urls[context])
        assert cgs.published_suite_result(suites) is published

    @pytest.mark.parametrize(
        ("run", "state", "base", "waived", "refresh", "triage", "expected_rc"),
        [
            ("basic", "success", "main", False, True, "passed", 0),
            ("basic", "failure", "main", False, True, "failed", 1),
            ("basic", "pending", "main", False, True, None, 0),
            ("basic", "success", "main", True, False, None, 0),
            ("basic", "success", "releases/v1", False, False, "passed", 0),
            ("review", "success", "main", False, False, None, 0),
        ],
    )
    def test_post_ci_updates_share_publication_but_do_not_block_each_other_or_the_gate(
        self, monkeypatch, tmp_path, pull, run, state, base, waived, refresh, triage, expected_rc
    ):
        pull["base"]["ref"] = base
        pull["labels"] = [{"name": "ready-precise"}, {"name": "fast-track"}]
        output = tmp_path / "output"
        monkeypatch.setenv("GITHUB_OUTPUT", str(output))
        path = tmp_path / "event.json"
        path.write_text(json.dumps({"workflow_run": {"html_url": run}}))
        monkeypatch.setenv("GITHUB_EVENT_PATH", str(path))
        suites = {"ci-basic": cgs.SuiteInput(state="success", target_url="basic"), "ci-e2e": suite(state)}
        monkeypatch.setattr(cgs, "current_pull", Mock(return_value=pull))
        monkeypatch.setattr(cgs, "get_commit_statuses", Mock(return_value=(suites, True)))
        monkeypatch.setattr(cgs, "find_suite_runs", Mock(return_value=[]))
        monkeypatch.setattr(cgs, "read_pr_path_facts", Mock(return_value=source_facts()))
        monkeypatch.setattr(cgs, "read_nightly_label", Mock(return_value=(False, False)))
        monkeypatch.setattr(cgs, "verify_waiver", Mock(return_value=(waived, "")))
        monkeypatch.setattr(cgs, "run_codeowners_checks", Mock(return_value=(True, [], [])))
        monkeypatch.setattr(cgs, "read_codeowner_notices", Mock(return_value=([], [])))
        monkeypatch.setattr(cgs, "post_or_update_report", Mock(return_value=""))
        write = Mock()
        monkeypatch.setattr(cgs, "write_status", write)
        update = Mock(side_effect=OSError("GitHub unavailable"))
        monkeypatch.setattr(cgs, "refresh_vllm_main_line", update)

        rc = cgs.gather_and_evaluate("o/r", 42, pull["head"]["sha"], "https://example/run", "pat", check_token="gh")
        assert rc == expected_rc
        assert write.call_count == 1
        if triage:
            assert output.read_text() == f"test_scope=precise\ntest_result={triage}\n"
        else:
            assert not output.exists()
        if refresh:
            update.assert_called_once_with("o/r", pull, "gh")
        else:
            update.assert_not_called()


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

    def test_report_stamps_the_commit_and_the_evaluation_time(self):
        # The gate edits one comment in place, so the header must say which
        # commit the verdict describes and when it was computed (PR #26893).
        gate = cgs.GateInput(
            labels=set(), suites=green({}, ["ci-basic"]), context_facts=source_facts(non_ut_src="false", src="false")
        )
        sha = "ca42c3723d44d905e78dad82bcad2731f4c11d76"
        report = cgs.render_report(cgs.build_verdict(gate), gate, "u", sha, 0.0)
        assert "commit `ca42c3723d44` · evaluated 1970-01-01 08:00 UTC+8" in report

    def test_report_stamp_survives_a_missing_sha(self):
        gate = cgs.GateInput(
            labels=set(), suites=green({}, ["ci-basic"]), context_facts=source_facts(non_ut_src="false", src="false")
        )
        assert "evaluated 1970-01-01 08:00 UTC+8" in cgs.render_report(cgs.build_verdict(gate), gate, "u", "", 0.0)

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
        failures_file.write_text(
            "vllm_ascend/x.py: waiting for approval from one of: @owner1\n"
            "\n"
            "vllm_ascend/`weird`.py: waiting for approval from one of: @owner2\n",
            encoding="utf-8",
        )
        monkeypatch.setenv("APPROVAL_FAILURES_OUT", str(failures_file))

        class _Done:
            returncode = 1

        monkeypatch.setattr(cgs.subprocess, "run", lambda *a, **k: _Done())
        ok, reasons, failures = cgs.run_codeowners_checks(42)
        assert ok is False
        # The marker reasons stay in Problems; per-file lines move to the
        # dedicated failures list for the owner-approval table.
        assert len(reasons) == 2
        assert all("vllm_ascend/x.py" not in r for r in reasons)
        assert failures == [
            "vllm_ascend/x.py: waiting for approval from one of: @owner1",
            "vllm_ascend/'weird'.py: waiting for approval from one of: @owner2",
        ]

    def test_run_codeowners_checks_returns_no_failures_without_file(self, monkeypatch, tmp_path):
        monkeypatch.setenv("APPROVAL_FAILURES_OUT", str(tmp_path / "missing.txt"))

        class _Ok:
            returncode = 0

        monkeypatch.setattr(cgs.subprocess, "run", lambda *a, **k: _Ok())
        assert cgs.run_codeowners_checks(42) == (True, [], [])

    def test_codeowner_marker_reasons_are_self_contained(self, monkeypatch, tmp_path):
        monkeypatch.setenv("APPROVAL_FAILURES_OUT", str(tmp_path / "missing.txt"))

        class _Done:
            returncode = 1

        monkeypatch.setattr(cgs.subprocess, "run", lambda *a, **k: _Done())
        ok, reasons, failures = cgs.run_codeowners_checks(42)
        assert ok is False
        # Each marker is the whole reason: no old run-log suffix glued back on.
        assert reasons == [
            "CODEOWNERS coverage health check failed (stale rules or files without a"
            " CODEOWNERS owner): the file list is in the gate run log.",
            "CODEOWNERS approval gate failed.",
        ]


class TestApprovalStatusRender:
    """Pin the grouped owner-approval table (ported from the phase-3 comment)."""

    WAITING = ": waiting for approval from one of: "
    CHANGES = ": changes requested by "

    def test_groups_by_status_and_reviewer_set_with_counts(self):
        failures = [
            f"a.py{self.WAITING}@o1, @o2",
            f"b.py{self.WAITING}@o1, @o2",
            f"c.py{self.WAITING}@o3",
            f"d.py{self.CHANGES}@o4; address the feedback",
        ]
        lines = cgs.render_approval_status(failures)
        table = "\n".join(lines)
        assert "| Status | Reviewer(s) | Files |" in table
        # Change requests rank first, then waiting groups by descending count.
        changes_at = table.index("❌ Changes requested | @o4 | 1 file |")
        waiting_at = table.index("⏳ Waiting for approval | @o1, @o2 | 2 files |")
        waiting_o3_at = table.index("⏳ Waiting for approval | @o3 | 1 file |")
        assert changes_at < waiting_at < waiting_o3_at
        # The per-file detail always collapses under the table.
        assert "View all 4 files requiring owner review" in table
        assert "<details>" in lines

    def test_short_list_collapses_too(self):
        lines = cgs.render_approval_status([f"a.py{self.WAITING}@o1"])
        joined = "\n".join(lines)
        assert "<details>" in joined
        assert "View 1 file requiring owner review" in joined
        assert "- a.py: waiting for approval from one of: @o1" in joined

    def test_long_list_collapses_into_details(self):
        failures = [f"file{i}.py{self.WAITING}@o1" for i in range(6)]
        lines = cgs.render_approval_status(failures)
        joined = "\n".join(lines)
        assert "<details>" in joined
        assert "View all 6 files requiring owner review" in joined
        assert "- file5.py: waiting for approval from one of: @o1" in joined

    def test_unrecognized_line_lands_in_action_required_group(self):
        lines = cgs.render_approval_status(["mystery.py"])
        assert "| ⚠️ Action required | See file details | 1 file |" in lines

    def test_report_renders_table_and_drops_the_old_reason_blob(self):
        suites = green({}, ["ci-basic"])
        suites["ci-e2e"] = suite("failure", "precision tests red")
        gate = cgs.GateInput(
            labels={"ready-precise"},
            suites=suites,
            context_facts=source_facts(),
            codeowners_ok=False,
            codeowners_reasons=["CODEOWNERS approval gate failed: see the gate run log."],
            approval_failures=[f"a.py{self.WAITING}@o1"],
        )
        report = cgs.render_report(cgs.build_verdict(gate), gate, "u")
        assert "**Owner approval status**" in report
        assert "| ⏳ Waiting for approval | @o1 | 1 file |" in report
        # The pre-phase-4 nested-list blob must not come back.
        assert "Files still missing owner approval:" not in report

    def test_report_hides_the_approval_table_until_ci_basic_is_green(self):
        # Mirrors build_verdict's CODEOWNERS gating (PR #22133): with ci-basic
        # red or still running, the lightweight-tier problems must stand alone
        # and the owner-approval table must wait for the next rerun.
        for basic_state in ("failure", "pending"):
            suites = {"ci-basic": suite(basic_state), "ci-e2e": suite("success")}
            gate = cgs.GateInput(
                labels={"ready-precise"},
                suites=suites,
                context_facts=source_facts(),
                codeowners_ok=False,
                codeowners_reasons=["CODEOWNERS approval gate failed: see the gate run log."],
                approval_failures=[f"a.py{self.WAITING}@o1"],
            )
            report = cgs.render_report(cgs.build_verdict(gate), gate, "u")
            assert "**Owner approval status**" not in report
            assert "| ⏳ Waiting for approval | @o1 | 1 file |" not in report

    def test_waived_report_does_not_leak_the_approval_table(self):
        gate = cgs.GateInput(
            labels={"skip_ci"},
            suites=green({}, ["ci-basic"]),
            context_facts=source_facts(non_ut_src="false", src="false"),
            waiver_verified=True,
            approval_failures=[f"a.py{self.WAITING}@o1"],
        )
        verdict = cgs.build_verdict(gate)
        assert verdict.state == "success"
        report = cgs.render_report(verdict, gate, "u")
        assert "**Owner approval status**" not in report


class TestWriteStatusCommitStatus:
    """Pin the required ci-gate commit status published via the Statuses API."""

    def _verdict(self, state: str = "success", desc: str = "all green") -> cgs.GateVerdict:
        return cgs.GateVerdict(state=state, description=desc, reasons=[], required=["ci-basic"], suite_states={})

    @pytest.mark.parametrize(
        ("state", "expected"),
        [("success", "success"), ("failure", "failure"), ("pending", "pending")],
    )
    def test_posts_commit_status_and_looks_up_legacy_check_runs(self, monkeypatch, state, expected):
        calls: list[tuple[str, str, str, dict | None]] = []

        def fake_gh(url, token, body=None, method="GET"):
            calls.append((method, url, token, body))
            return {"id": 100}

        monkeypatch.setattr(cgs, "gh_request", fake_gh)
        cgs.write_status("o/r", "abc", self._verdict(state, "verdict text"), "https://example/run/1", "status-tok")
        assert calls[0] == (
            "POST",
            "https://api.github.com/repos/o/r/statuses/abc",
            "status-tok",
            {
                "state": expected,
                "context": "ci-gate",
                "description": "verdict text",
                "target_url": "https://example/run/1",
            },
        )
        # No legacy check runs on the commit: only the status lookup follows.
        assert [method for method, _, _, _ in calls] == ["POST", "GET"]
        assert calls[1][1].endswith(
            "/repos/o/r/commits/abc/check-runs?check_name=ci-gate&filter=all&per_page=100&page=1"
        )

    def test_find_gate_check_runs_paginates_with_filter_all(self, monkeypatch):
        urls: list[str] = []

        def make_run(run_id: int) -> dict:
            return {
                "id": run_id,
                "name": "ci-gate",
                "app": {"slug": "github-actions"},
                "external_id": cgs.GATE_CHECK_EXTERNAL_ID,
                "status": "queued",
            }

        pages = {1: [make_run(i) for i in range(1, 101)], 2: [make_run(101)]}

        def fake_gh(url, token, body=None, method="GET"):
            urls.append(url)
            return {"check_runs": pages.get(int(url.rsplit("page=", 1)[1]), [])}

        monkeypatch.setattr(cgs, "gh_request", fake_gh)
        runs = cgs.find_gate_check_runs("o/r", "abc", "tok")
        assert len(runs) == 101
        assert [cr["id"] for cr in runs[:2]] == [101, 100]
        assert urls == [
            "https://api.github.com/repos/o/r/commits/abc/check-runs?check_name=ci-gate&filter=all&per_page=100&page=1",
            "https://api.github.com/repos/o/r/commits/abc/check-runs?check_name=ci-gate&filter=all&per_page=100&page=2",
        ]

    def test_completes_legacy_non_terminal_check_runs_with_the_verdict(self, monkeypatch):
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
                        {
                            "id": 503,
                            "name": "ci-gate",
                            "app": {"slug": "github-actions"},
                            "external_id": cgs.GATE_CHECK_EXTERNAL_ID,
                            "status": "completed",
                        },
                    ]
                }
            return {"id": 501}

        monkeypatch.setattr(cgs, "gh_request", fake_gh)
        cgs.write_status("o/r", "abc", self._verdict("failure", "bad"), "https://example/run/2", "chk-tok")
        # Newest first (502 before 501); the completed run is left alone.
        assert [url for method, url, _ in calls if method == "PATCH"] == [
            "https://api.github.com/repos/o/r/check-runs/502",
            "https://api.github.com/repos/o/r/check-runs/501",
        ]
        assert all(
            body["status"] == "completed" and body["conclusion"] == "failure" and body["completed_at"].endswith("Z")
            for method, _, body in calls
            if method == "PATCH"
        )

    def test_success_verdict_reconciles_completed_failed_legacy_runs(self, monkeypatch):
        calls: list[tuple[str, str, dict | None]] = []

        def fake_gh(url, token, body=None, method="GET"):
            calls.append((method, url, body))
            if "/check-runs?" in url:
                return {
                    "check_runs": [
                        {
                            "id": 801,
                            "name": "ci-gate",
                            "app": {"slug": "github-actions"},
                            "external_id": cgs.GATE_CHECK_EXTERNAL_ID,
                            "status": "completed",
                            "conclusion": "failure",
                        },
                        {
                            "id": 802,
                            "name": "ci-gate",
                            "app": {"slug": "github-actions"},
                            "external_id": cgs.GATE_CHECK_EXTERNAL_ID,
                            "status": "completed",
                            "conclusion": "success",
                        },
                        {
                            "id": 803,
                            "name": "ci-gate",
                            "app": {"slug": "github-actions"},
                            "external_id": cgs.GATE_CHECK_EXTERNAL_ID,
                            "status": "in_progress",
                        },
                        {
                            "id": 804,
                            "name": "ci-gate",
                            "app": {"slug": "github-actions"},
                            "external_id": cgs.GATE_CHECK_EXTERNAL_ID,
                            "status": "queued",
                        },
                        {
                            "id": 805,
                            "name": "ci-gate",
                            "app": {"slug": "github-actions"},
                            "external_id": "legacy-job-uuid",
                            "status": "completed",
                            "conclusion": "failure",
                        },
                        {
                            "id": 806,
                            "name": "ci-gate",
                            "app": {"slug": "other-app"},
                            "external_id": cgs.GATE_CHECK_EXTERNAL_ID,
                            "status": "completed",
                            "conclusion": "failure",
                        },
                    ]
                }
            return {"id": 801}

        monkeypatch.setattr(cgs, "gh_request", fake_gh)
        cgs.write_status("o/r", "abc", self._verdict("success", "all green"), "https://example/run/9", "tok")
        assert not [url for method, url, _ in calls if method == "POST" and url.endswith("/check-runs")]
        assert [url for method, url, _ in calls if method == "PATCH"] == [
            "https://api.github.com/repos/o/r/check-runs/804",
            "https://api.github.com/repos/o/r/check-runs/803",
            "https://api.github.com/repos/o/r/check-runs/801",
        ]
        patch_bodies = [body for method, _, body in calls if method == "PATCH"]
        assert patch_bodies
        for body in patch_bodies:
            assert body is not None
            assert body["status"] == "completed"
            assert body["conclusion"] == "success"
            assert body["completed_at"].endswith("Z")
            assert body["details_url"] == "https://example/run/9"
            assert body["output"] == {"title": "all green", "summary": "all green"}

    def test_failure_verdict_leaves_completed_legacy_runs_unchanged(self, monkeypatch):
        calls: list[tuple[str, str, dict | None]] = []

        def fake_gh(url, token, body=None, method="GET"):
            calls.append((method, url, body))
            if "/check-runs?" in url:
                return {
                    "check_runs": [
                        {
                            "id": 811,
                            "name": "ci-gate",
                            "app": {"slug": "github-actions"},
                            "external_id": cgs.GATE_CHECK_EXTERNAL_ID,
                            "status": "completed",
                            "conclusion": "success",
                        },
                        {
                            "id": 812,
                            "name": "ci-gate",
                            "app": {"slug": "github-actions"},
                            "external_id": cgs.GATE_CHECK_EXTERNAL_ID,
                            "status": "completed",
                            "conclusion": "failure",
                        },
                        {
                            "id": 813,
                            "name": "ci-gate",
                            "app": {"slug": "github-actions"},
                            "external_id": cgs.GATE_CHECK_EXTERNAL_ID,
                            "status": "in_progress",
                        },
                        {
                            "id": 814,
                            "name": "ci-gate",
                            "app": {"slug": "github-actions"},
                            "external_id": cgs.GATE_CHECK_EXTERNAL_ID,
                            "status": "queued",
                        },
                    ]
                }
            return {"id": 813}

        monkeypatch.setattr(cgs, "gh_request", fake_gh)
        cgs.write_status("o/r", "abc", self._verdict("failure", "bad"), "https://example/run/10", "tok")
        assert [url for method, url, _ in calls if method == "PATCH"] == [
            "https://api.github.com/repos/o/r/check-runs/814",
            "https://api.github.com/repos/o/r/check-runs/813",
        ]
        assert all(
            body["status"] == "completed" and body["conclusion"] == "failure"
            for method, _, body in calls
            if method == "PATCH"
        )

    def test_pending_verdict_keeps_legacy_check_runs_queued(self, monkeypatch):
        calls: list[tuple[str, str, dict | None]] = []

        def fake_gh(url, token, body=None, method="GET"):
            calls.append((method, url, body))
            if "/check-runs?" in url:
                return {
                    "check_runs": [
                        {
                            "id": 601,
                            "name": "ci-gate",
                            "app": {"slug": "github-actions"},
                            "external_id": cgs.GATE_CHECK_EXTERNAL_ID,
                            "status": "in_progress",
                        },
                        {
                            "id": 602,
                            "name": "ci-gate",
                            "app": {"slug": "github-actions"},
                            "external_id": cgs.GATE_CHECK_EXTERNAL_ID,
                            "status": "completed",
                            "conclusion": "failure",
                        },
                        {
                            "id": 603,
                            "name": "ci-gate",
                            "app": {"slug": "github-actions"},
                            "external_id": cgs.GATE_CHECK_EXTERNAL_ID,
                            "status": "completed",
                            "conclusion": "success",
                        },
                    ]
                }
            return {"id": 601}

        monkeypatch.setattr(cgs, "gh_request", fake_gh)
        cgs.write_status("o/r", "abc", self._verdict("pending", "running"), "https://example/run/3", "chk-tok")
        assert [url for method, url, _ in calls if method == "PATCH"] == [
            "https://api.github.com/repos/o/r/check-runs/601"
        ]
        patches = [body for method, _, body in calls if method == "PATCH"]
        assert patches and all(body["status"] == "queued" for body in patches)

    def test_legacy_lookup_failure_is_warned_after_status_write(self, monkeypatch, capsys):
        calls: list[tuple[str, str]] = []

        def fake_gh(url, token, body=None, method="GET"):
            calls.append((method, url))
            if method == "GET":
                raise cgs.urllib.error.HTTPError(url, 403, "Forbidden", {}, None)
            return {"id": 1}

        monkeypatch.setattr(cgs, "gh_request", fake_gh)
        cgs.write_status("o/r", "abc", self._verdict("failure", "bad"), "https://example/run/7", "tok")
        assert calls == [
            ("POST", "https://api.github.com/repos/o/r/statuses/abc"),
            (
                "GET",
                "https://api.github.com/repos/o/r/commits/abc/check-runs"
                "?check_name=ci-gate&filter=all&per_page=100&page=1",
            ),
        ]
        assert "::warning::could not look up legacy ci-gate check runs" in capsys.readouterr().out

    def test_legacy_patch_failures_warn_and_continue(self, monkeypatch, capsys):
        patches: list[int] = []

        def make_run(run_id: int) -> dict:
            return {
                "id": run_id,
                "name": "ci-gate",
                "app": {"slug": "github-actions"},
                "external_id": cgs.GATE_CHECK_EXTERNAL_ID,
                "status": "in_progress",
            }

        def fake_gh(url, token, body=None, method="GET"):
            if "/check-runs?" in url:
                return {"check_runs": [make_run(701), make_run(702), make_run(703), make_run(704)]}
            if method == "PATCH":
                run_id = int(url.rsplit("/", 1)[1])
                patches.append(run_id)
                if run_id == 701:
                    raise cgs.urllib.error.HTTPError(url, 403, "Forbidden", {}, None)
                if run_id == 702:
                    raise cgs.urllib.error.HTTPError(url, 422, "Unprocessable", {}, None)
                if run_id == 703:
                    raise cgs.urllib.error.HTTPError(url, 404, "Not Found", {}, None)
                if run_id == 704:
                    raise OSError("network down")
            return {"id": 1}

        monkeypatch.setattr(cgs, "gh_request", fake_gh)
        cgs.write_status("o/r", "abc", self._verdict("failure", "bad"), "https://example/run/8", "tok")
        assert patches == [704, 703, 702, 701]
        out = capsys.readouterr().out
        assert "check run 704 (network down)" in out
        assert "check run 701 (HTTP 403)" in out
        assert "check run 702 (HTTP 422)" in out
        assert "check run 703" not in out

    def test_description_is_capped_to_the_status_limit(self, monkeypatch):
        calls: list[tuple[str, str, dict | None]] = []

        def fake_gh(url, token, body=None, method="GET"):
            calls.append((method, url, body))
            return {"id": 110}

        monkeypatch.setattr(cgs, "gh_request", fake_gh)
        long_reason = "x" * 200
        cgs.write_status("o/r", "abc", self._verdict("failure", long_reason), "https://example/run/5", "chk-tok")
        body = calls[0][2]
        assert body is not None
        assert body["description"] == cgs.status_description(long_reason)
        assert len(body["description"]) <= cgs.STATUS_DESCRIPTION_LIMIT

    def test_unknown_verdict_state_falls_back_to_failure(self, monkeypatch):
        bodies: list[dict | None] = []

        def fake_gh(url, token, body=None, method="GET"):
            bodies.append(body)
            return {"id": 111}

        monkeypatch.setattr(cgs, "gh_request", fake_gh)
        cgs.write_status("o/r", "abc", self._verdict("unexpected"), "https://example/run/6", "chk-tok")
        assert bodies[0] is not None
        assert bodies[0]["state"] == "failure"

    def test_skip_revoke_detects_existing_check_run_ownership(self, monkeypatch):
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
        monkeypatch.setattr(cgs, "run_codeowners_checks", lambda n: (True, [], []))
        monkeypatch.setattr(cgs, "read_codeowner_notices", lambda: ([], []))
        write_calls: list[cgs.GateVerdict] = []
        monkeypatch.setattr(cgs, "write_status", lambda r, s, v, u, t: write_calls.append(v))
        posted_tokens: list[str] = []

        def fake_post(repo, pr_number, body, token):
            posted_tokens.append(token)
            return "https://github.com/o/r/pull/42#issuecomment-77"

        monkeypatch.setattr(cgs, "post_or_update_report", fake_post)

        rc = cgs.gather_and_evaluate("o/r", 42, "abc", "https://example/run/1", "pat-tok", check_token="gh-tok")
        assert rc == 1
        assert len(write_calls) == 1
        assert posted_tokens == ["gh-tok"]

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
        url = cgs.post_or_update_report("o/r", 42, "new body", "gh-tok")
        assert methods == ["GET", "PATCH", "POST"]
        assert url.endswith("#issuecomment-78")

    def test_post_or_update_report_returns_the_updated_comment_permalink(self, monkeypatch):
        def fake_gh(url, token, body=None, method="GET"):
            if method == "GET":
                return [{"id": 77, "body": f"{cgs.REPORT_MARKER}\nold"}]
            return {"id": 77}

        monkeypatch.setattr(cgs, "gh_request", fake_gh)
        assert cgs.post_or_update_report("o/r", 42, "new body", "gh-tok") == (
            "https://github.com/o/r/pull/42#issuecomment-77"
        )

    def test_post_or_update_report_returns_the_created_comment_permalink(self, monkeypatch):
        def fake_gh(url, token, body=None, method="GET"):
            if method == "GET":
                return []
            return {"id": 78}

        monkeypatch.setattr(cgs, "gh_request", fake_gh)
        assert cgs.post_or_update_report("o/r", 42, "new body", "gh-tok") == (
            "https://github.com/o/r/pull/42#issuecomment-78"
        )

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
