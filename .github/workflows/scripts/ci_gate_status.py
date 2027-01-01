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

"""Unified ci-gate evaluator publishing the required ``ci-gate`` commit status.

The single writer of the required ``ci-gate`` commit status (via the GitHub
Statuses API with ``GITHUB_TOKEN`` / ``statuses: write``, so its source app
remains ``GitHub Actions`` and branch protection rules do not need to be
weakened to ``Any source``). Commit statuses are not attached to a GitHub
Actions check suite; a Check Run created with ``GITHUB_TOKEN`` can be added to
an arbitrary existing check suite on the commit, and required checks only
evaluate the latest check suite per workflow (GitHub docs: "Check runs created
with GITHUB_TOKEN stay 'Expected'"). Aggregates live state on the PR head SHA:

- the three suite statuses written by the PR CI workflow (one file, three
  modes): ``ci-basic`` (the basic tier), ``ci-e2e`` (precise),
  ``ci-e2e-main2main``;
- per-suite failure reasons from each run's ``ci-gate-result-*`` artifact
  (the artifact's ``status_context`` field maps it to its suite);
- PR path categories (``non_ut_src``, ``ci_pipeline_logic``) computed live
  from the GitHub Pull Request Files API via ``pr_ci_prepare`` (trusted
  default-branch logic — never read from PR-produced artifacts);
- the CODEOWNERS verdicts (codeowner_gate.py from the base-branch
  checkout the caller prepared);
- the revert CI waiver (revert_waiver.py building blocks, verified live -
  the /ci skip handler is UX only);
- the ``nightly-failure`` label (read live, fails open like the old gate).

Verdict rules, pinned by ``tests/test_ci_gate_status.py``: the nightly
label blocks everything including a verified waiver; a verified waiver
passes immediately (skipping CODEOWNERS, like the old gate); otherwise
every REQUIRED suite status must be ``success`` - ci-basic always,
ci-e2e for non-UT source or CI-pipeline paths,
ci-e2e-main2main under main2main (superseding precise); a
required pending status yields a pending gate; missing CODEOWNERS
approval fails the gate once ci-basic is green (PR #22133).

Ownership guard: the status is written only when at least one suite
status exists on the SHA, or the PR carries ``skip_ci`` (a /ci skip
evaluation must produce the gate a revert merges against). PRs on the
frozen release-branch flow are left alone. Status/artifact reads fail
CLOSED (a red gate re-evaluates on the next trigger); the nightly label
read fails open.

Runs from:
- ``bot_ci_gate_status.yaml`` (the single serialized writer of ``ci-gate``,
  triggered by basic-mode ``pull_request`` completions, review signals, and
  ``ci-gate-evaluate`` dispatches from ``pr_test.yaml``'s
  ``publish-suite-status`` job, ``pr_skip_ci_command.yml``,
  ``pr_ignore_owner_command.yml``, and the nightly-result bot).

Needs two tokens:
- ``CHECK_TOKEN`` (``GITHUB_TOKEN`` with ``statuses: write``, ``issues: write``
  and ``checks: write`` while the legacy ``ci-gate`` Check Runs drain) to write
  the required ``ci-gate`` commit status under the ``GitHub Actions`` App,
  post/update the gate report comment as ``github-actions[bot]``, and complete
  or reconcile any legacy ``ci-gate`` Check Runs;
- ``GH_TOKEN`` (``PAT_TOKEN``) to read and verify live PR state.

Environment: ``GITHUB_REPOSITORY``, ``GH_TOKEN``, ``CHECK_TOKEN``,
``GITHUB_SERVER_URL``, ``GITHUB_RUN_ID``, ``RUNNER_TEMP`` plus the env
vars codeowner_gate.py reads for its output files.
"""

from __future__ import annotations

import argparse
import io
import json
import os
import subprocess
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
import zipfile
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pr_ci_prepare
import revert_waiver
from ci_gate import NIGHTLY_FAILURE_REASON
from refresh_ci_gate import resolve_review_pull

API_ROOT = "https://api.github.com"
GATE_CONTEXT = "ci-gate"
# ONE workflow serves all modes (basic/e2e/main2main); which
# suite a run produced is told by the status it wrote, not by the file.
SUITE_PATH = ".github/workflows/pr_test.yaml"
SUITE_ORDER = ("ci-basic", "ci-e2e", "ci-e2e-main2main")
SUITE_CONTEXTS = frozenset(SUITE_ORDER)
RESULT_ARTIFACT_PREFIX = "ci-gate-result-"
RETRY_DELAY_SECONDS = 2
MAX_API_ATTEMPTS = 2
STATUS_DESCRIPTION_LIMIT = 140
REPORT_MARKER = "<!-- vllm-ascend-ci-gate-report -->"
VLLM_MAIN_PREFIX = "- vLLM main: https://github.com/vllm-project/vllm/commit/"
# Comment stamps are written for the humans reading the PR, in UTC+8 like the
# other bot surfaces (update_daily_issue.py).
REPORT_TIMEZONE = timezone(timedelta(hours=8))


@dataclass
class SuiteInput:
    """Everything the verdict needs about one suite status."""

    # "" means the status does not exist on the SHA; otherwise the commit
    # status states: "pending", "success", "failure" or "error".
    state: str = ""
    reason: str = ""  # packaged failure reason from the suite's own artifact
    target_url: str = ""  # workflow run URL from the commit status


@dataclass
class GateInput:
    """The verdict inputs, gathered from live API state by the caller."""

    labels: set[str]
    suites: dict[str, SuiteInput]
    # Path categories computed live from the PR Files API via pr_ci_prepare;
    # None when the API call fails (the verdict then fails closed and requires
    # ci-e2e).
    context_facts: dict | None = None
    nightly_failure: bool = False
    nightly_check_failed: bool = False
    waiver_verified: bool = False
    waiver_ineligible_reason: str = ""
    codeowners_ok: bool = True
    codeowners_reasons: list[str] = field(default_factory=list)
    approval_failures: list[str] = field(default_factory=list)
    self_owned_files: list[str] = field(default_factory=list)
    ignored_files: list[str] = field(default_factory=list)


@dataclass
class GateVerdict:
    """The gate decision plus everything the PR report renders."""

    state: str  # "success", "failure" or "pending"
    # The full first reason: the Problems list quotes every reason whole and
    # the commit status description (a surface without the report body) carries
    # status_description()'s one-line cut, never mid-word. The comment banner
    # shows the problem count instead of quoting.
    description: str
    reasons: list[str]
    required: list[str]
    suite_states: dict[str, str]


def required_suites(labels: set[str], context_facts: dict | None) -> list[str]:
    """Which suite statuses this PR must present before it can merge.

    Conservative on missing facts: without a context artifact the verdict
    cannot prove the PR avoids NPU paths, so ci-e2e is treated as
    required. main2main runs the full suite and supersedes the precise suite.
    """
    required = ["ci-basic"]
    facts = context_facts or {}
    needs_e2e = bool(facts) and (facts.get("non_ut_src") == "true" or facts.get("ci_pipeline_logic") == "true")
    if "main2main" in labels:
        required.append("ci-e2e-main2main")
    elif needs_e2e or not facts:
        required.append("ci-e2e")
    return required


def gate_owns_pr(
    suites: dict[str, SuiteInput],
    labels: set[str],
    *,
    has_existing_gate: bool = False,
) -> bool:
    """Whether the bot_ci_gate_status gate owns this PR's merge decision.

    Ownership holds when:
    - at least one PR CI suite status exists on the SHA, OR
    - the PR carries ``skip_ci`` (a /ci skip grant), OR
    - a ``ci-gate`` commit status (or legacy Check Run) already exists on the
      SHA (e.g. a previously granted revert waiver being revoked by
      ``/ci skip revoke`` after the ``skip_ci`` label is removed, with no
      suite statuses on the commit).
    """
    return any(context in suites for context in SUITE_ORDER) or "skip_ci" in labels or has_existing_gate


def suite_reason(context: str, suite: SuiteInput) -> str:
    """The failure reason for one required-but-not-green suite."""
    if suite.state == "pending":
        return f"{context} is still running on this commit."
    if suite.reason:
        # The suite's own packaged artifact reason is the most specific.
        return suite.reason
    if suite.state in ("failure", "error"):
        return (
            f"The {context} suite ended as '{suite.state}', expected 'success'"
            " ('failure' also covers a timed-out or cancelled suite). Open the"
            " suite's workflow run above for the failing job."
        )
    if context == "ci-basic":
        return (
            "ci-basic has not run on this commit yet: pushing a new commit does"
            " not start CI. Reopen the PR or comment `/ci run` to test it."
        )
    if context == "ci-e2e":
        return (
            "This PR touches source code, so precision tests are required before"
            " merge: a maintainer adds the 'ready-precise' label, then someone"
            " comments `/ci run`."
        )
    return "'main2main' is set but the full suite has not run on this commit yet. Comment `/ci run` to request it."


def build_verdict(gate: GateInput) -> GateVerdict:
    """Aggregate every gate problem, then decide once (ci_gate.py pattern)."""
    reasons: list[str] = []
    if gate.nightly_failure:
        reasons.append(NIGHTLY_FAILURE_REASON)
    # A failed nightly-label read does not block the gate: it fails open like
    # the old in-run check (ci_gate.py), and render_report surfaces it.

    if "skip_ci" in gate.labels and not gate.waiver_verified and gate.waiver_ineligible_reason:
        reasons.append(
            f"The skip_ci label does not grant a waiver: {gate.waiver_ineligible_reason} Regular CI applies."
        )

    required = required_suites(gate.labels, gate.context_facts)
    any_pending = False
    # A verified waiver skips the suites entirely (the old gate exited
    # green before judging them); an ineligible one must not hide the
    # missing-suite reasons behind the waiver line either.
    if not gate.waiver_verified or gate.nightly_failure:
        for context in required:
            suite = gate.suites.get(context) or SuiteInput()
            if suite.state == "pending":
                any_pending = True
            elif suite.state != "success":
                reasons.append(suite_reason(context, suite))

    # CODEOWNERS verdict: reported once the lightweight tier is green, so a
    # lint failure is not drowned in the same rerun cycle (PR #22133). A
    # verified waiver skips CODEOWNERS so no problem lines leak under a
    # waived-green TIP report.
    basic_green = (gate.suites.get("ci-basic") or SuiteInput()).state == "success"
    if not gate.waiver_verified and not gate.codeowners_ok and basic_green:
        reasons.extend(gate.codeowners_reasons)

    if gate.waiver_verified and not gate.nightly_failure:
        state = "success"
        description = "waived: verified revert CI waiver"
    elif reasons:
        state = "failure"
        description = reasons[0]
    elif any_pending:
        state = "pending"
        description = "waiting for the required CI suites to finish"
    else:
        state = "success"
        description = "all required CI suites and approvals passed"
    return GateVerdict(
        state=state,
        description=description,
        reasons=reasons,
        required=required,
        suite_states={context: (gate.suites.get(context) or SuiteInput()).state for context in SUITE_ORDER},
    )


# ============ GitHub API helpers ============


def gh_request(url: str, token: str, body: dict | None = None, method: str | None = None):
    """One API request returning parsed JSON; raises on HTTP errors."""
    data = json.dumps(body).encode() if body is not None else None
    headers = {"Authorization": f"Bearer {token}", "Accept": "application/vnd.github+json"}
    if data is not None:
        headers["Content-Type"] = "application/json"
    request = urllib.request.Request(url, data=data, headers=headers, method=method)
    with urllib.request.urlopen(request, timeout=30) as response:
        raw = response.read().decode()
        return json.loads(raw) if raw else None


def with_retry(fetch, *, fail_open: bool, what: str):
    """One retry on transient errors; fail open or closed per contract."""
    for attempt in range(1, MAX_API_ATTEMPTS + 1):
        try:
            return fetch()
        except urllib.error.HTTPError as error:
            transient = 500 <= error.code < 600 or error.code in (403, 429)
            if attempt < MAX_API_ATTEMPTS and transient:
                time.sleep(RETRY_DELAY_SECONDS)
                continue
            if fail_open:
                print(f"::warning::reading {what} failed with HTTP {error.code}; continuing without it.")
                return None
            raise
        except Exception as error:  # noqa: BLE001 - one retry, then the read policy applies
            if attempt < MAX_API_ATTEMPTS:
                time.sleep(RETRY_DELAY_SECONDS)
                continue
            if fail_open:
                print(f"::warning::could not read {what} ({error}); continuing without it.")
                return None
            raise


def get_commit_statuses(repo: str, sha: str, token: str) -> tuple[dict[str, SuiteInput], bool]:
    """Return (suite_statuses, has_existing_gate) via the Combined Status API.

    Uses ``GET /commits/{sha}/status`` (paginated), which returns the single
    latest status per unique context rather than every historical record, so
    repeated ``ci-gate`` re-evaluations can never push ``ci-basic`` past page 1.
    """
    suites: dict[str, SuiteInput] = {}
    has_existing_gate = False
    page = 1
    while True:
        data = with_retry(
            lambda p=page: gh_request(
                f"{API_ROOT}/repos/{repo}/commits/{sha}/status?per_page=100&page={p}",
                token,
            ),
            fail_open=False,
            what=f"combined commit status for {sha}",
        )
        entries = (data or {}).get("statuses", []) if isinstance(data, dict) else (data or [])
        for status in entries:
            context = status.get("context", "")
            if context == GATE_CONTEXT:
                has_existing_gate = True
            elif context in SUITE_CONTEXTS and context not in suites:
                suites[context] = SuiteInput(
                    state=status.get("state", ""),
                    target_url=status.get("target_url") or "",
                )
        if len(entries) < 100:
            break
        page += 1
    return suites, has_existing_gate


def get_suite_statuses(repo: str, sha: str, token: str) -> dict[str, SuiteInput]:
    """Return the latest commit status per suite context."""
    suites, _ = get_commit_statuses(repo, sha, token)
    return suites


def extract_run_id(target_url: str) -> int | None:
    """Extract a GitHub Actions workflow run ID from a commit status target_url."""
    marker = "/actions/runs/"
    if marker not in target_url:
        return None
    tail = target_url.rsplit(marker, 1)[-1].split("/", 1)[0].split("?", 1)[0]
    return int(tail) if tail.isdigit() else None


def find_suite_runs(
    repo: str,
    sha: str,
    token: str,
    suites: dict[str, SuiteInput] | None = None,
) -> list[int]:
    """The PR CI workflow runs for this SHA, newest (highest ID) first.

    Dispatched runs (basic / e2e / main2main) carry the default branch's head_sha
    in GitHub Actions, NOT the PR's head_sha, so ``actions/runs?head_sha=``
    never returns them. Their exact run IDs live in each suite status's
    ``target_url``. We combine those with ``pull_request`` runs matching
    ``head_sha`` and sort descending so the newest context facts win.
    """
    seen: set[int] = set()
    for suite in (suites or {}).values():
        run_id = extract_run_id(suite.target_url)
        if run_id is not None:
            seen.add(run_id)

    runs = with_retry(
        lambda: gh_request(f"{API_ROOT}/repos/{repo}/actions/runs?head_sha={sha}&per_page=100", token),
        fail_open=False,
        what="workflow runs",
    )
    for run in (runs or {}).get("workflow_runs", []):
        if run.get("path") == SUITE_PATH and run.get("event") in ("pull_request", "repository_dispatch"):
            seen.add(int(run["id"]))
    return sorted(seen, reverse=True)


class _NoAuthRedirectHandler(urllib.request.HTTPRedirectHandler):
    """Strip Authorization on cross-host redirects (e.g. GitHub -> Azure Blob)."""

    def redirect_request(self, req, fp, code, msg, headers, newurl):
        new_req = super().redirect_request(req, fp, code, msg, headers, newurl)
        if new_req is not None:
            old_host = urllib.parse.urlparse(req.full_url).netloc
            new_host = urllib.parse.urlparse(newurl).netloc
            if old_host != new_host:
                new_req.remove_header("Authorization")
                new_req.unredirected_hdrs.pop("Authorization", None)
        return new_req


def download_artifact_zip(repo: str, artifact_id: int, token: str) -> bytes:
    opener = urllib.request.build_opener(_NoAuthRedirectHandler)
    request = urllib.request.Request(
        f"{API_ROOT}/repos/{repo}/actions/artifacts/{artifact_id}/zip",
        headers={
            "Authorization": f"Bearer {token}",
            "Accept": "application/vnd.github+json",
        },
    )
    with opener.open(request, timeout=120) as response:
        return response.read()


def read_artifact_json(repo: str, run_id: int, name: str, token: str, *, exact: bool = False) -> dict | None:
    """The newest matching artifact JSON on this run, or None."""
    try:
        data = with_retry(
            lambda: gh_request(f"{API_ROOT}/repos/{repo}/actions/runs/{run_id}/artifacts?per_page=100", token),
            fail_open=False,
            what=f"artifacts of run {run_id}",
        )
    except Exception as error:  # noqa: BLE001 - a red suite's verdict must stay computable
        print(f"::warning::could not list artifacts of run {run_id} ({error}).")
        return None
    for artifact in reversed(data.get("artifacts", [])):
        artifact_name = artifact.get("name", "")
        matched = artifact_name == name if exact else artifact_name.startswith(name)
        if not matched or artifact.get("expired"):
            continue
        try:
            archive = zipfile.ZipFile(io.BytesIO(download_artifact_zip(repo, artifact["id"], token)))
            member = next(n for n in archive.namelist() if n.endswith(".json"))
            return json.loads(archive.read(member))
        except Exception as error:  # noqa: BLE001 - keep the verdict computable
            print(f"::warning::could not read artifact {artifact_name} of run {run_id} ({error}).")
            return None
    return None


def read_pr_path_facts(repo: str, pr_number: int, token: str) -> dict[str, str] | None:
    """Compute trusted path-filter facts live from the PR Files API.

    Fails closed (returns None -> required_suites conservatively requires
    ci-e2e) if the PR file list cannot be read.
    """
    try:
        changed_files = pr_ci_prepare.fetch_pr_changed_files(repo, pr_number, token)
        filters = pr_ci_prepare.evaluate_path_filters(changed_files)
        return {key: str(val).lower() for key, val in filters.items()}
    except Exception as error:  # noqa: BLE001 - fail closed on API error
        print(f"::warning::could not compute PR path facts ({error}); requiring ci-e2e conservatively.")
        return None


def attach_suite_results(
    repo: str,
    suites: dict[str, SuiteInput],
    run_ids: list[int],
    token: str,
) -> None:
    """Fill each suite's packaged failure reason from its ci-gate-result-* artifact."""
    for run_id in run_ids:
        result = read_artifact_json(repo, run_id, RESULT_ARTIFACT_PREFIX, token)
        context = (result or {}).get("status_context")
        if result and context in suites and not suites[context].reason:
            suites[context].reason = (result.get("reason") or "").strip()


def resolve_pull(repo: str, token: str, sha: str, head_branch: str) -> dict | None:
    """The unique open PR for this head SHA (fork PRs included)."""
    try:
        return resolve_review_pull(repo, token, sha, head_branch)
    except (OSError, ValueError) as error:
        print(f"::error::Could not resolve the pull request for {sha}: {error}")
        return None


def current_pull(repo: str, token: str, pr_number: int) -> dict | None:
    try:
        return gh_request(f"{API_ROOT}/repos/{repo}/pulls/{pr_number}", token)
    except Exception as error:  # noqa: BLE001 - caller applies the fail-closed policy
        print(f"::error::Could not read PR {pr_number} ({error}).")
        return None


def has_active_skip_command(repo_url: str, token: str, pr_number: int) -> bool:
    """Return True if the newest write+ /ci skip command on the PR is a grant."""
    comments: list[dict] = []
    page = 1
    while True:
        batch = gh_request(f"{repo_url}/issues/{pr_number}/comments?per_page=100&page={page}", token) or []
        comments.extend(batch)
        if len(batch) < 100:
            break
        page += 1

    perm_cache: dict[str, bool] = {}

    def is_maintainer(login: str) -> bool:
        if login in perm_cache:
            return perm_cache[login]
        try:
            data = gh_request(f"{repo_url}/collaborators/{login}/permission", token) or {}
        except (OSError, ValueError):
            data = {}
        # Maintainer means write access or above (see governance.md). The
        # legacy `permission` field also catches custom repository roles
        # that grant push (their role_name is the custom role's name).
        role = data.get("role_name") or ""
        legacy = data.get("permission") or ""
        allowed = role in ("write", "maintain", "admin") or legacy in ("write", "admin")
        perm_cache[login] = allowed
        return allowed

    for comment in reversed(comments):
        user = comment.get("user") or {}
        if user.get("type") != "User":
            continue
        first_line = next((line.strip() for line in (comment.get("body") or "").splitlines() if line.strip()), "")
        tokens = first_line.lower().split()
        if len(tokens) < 2 or tokens[0] != "/ci" or tokens[1] != "skip":
            continue
        if " ".join(tokens[2:]) == "revoke":
            if is_maintainer(user.get("login") or ""):
                return False
        elif is_maintainer(user.get("login") or ""):
            return True
    return False


def verify_waiver(pull: dict, repo_url: str, token: str) -> tuple[bool, str]:
    """Re-verify the revert CI waiver against live API state.

    Requires ALL of: revert title, skip_ci label applied by a write+ user,
    AND an active `/ci skip` command
    from a write+ user (not superseded by `/ci skip revoke`).
    """
    title = (pull.get("title") or "").casefold()
    if "[revert]" not in title and not title.startswith('revert "'):
        return False, "the PR is not a revert."
    if revert_waiver.skip_ci_label(pull) is None:
        return False, "the skip_ci label is not on the PR."
    try:
        event = revert_waiver.active_label_event(repo_url, token, pull["number"])
        if not event or not revert_waiver.label_actor_has_write_access(repo_url, token, event):
            return False, "the skip_ci label was not applied by a write+ user."
        if not has_active_skip_command(repo_url, token, pull["number"]):
            return False, "an active `/ci skip` approval comment from a write+ user is required."
    except (OSError, ValueError, KeyError, TypeError) as error:
        return False, f"the waiver could not be verified ({error})."
    return True, ""


def read_nightly_label(repo: str, pr_number: int, token: str) -> tuple[bool, bool]:
    """Whether nightly-failure is set; second value reports a failed read."""
    try:
        labels = with_retry(
            lambda: gh_request(f"{API_ROOT}/repos/{repo}/issues/{pr_number}/labels?per_page=100", token),
            fail_open=False,
            what="PR labels",
        )
    except Exception:
        return False, True
    return any(label.get("name") == "nightly-failure" for label in labels or []), False


def run_codeowners_checks(pr_number: int) -> tuple[bool, list[str], list[str]]:
    """Run codeowner_gate.py's two checks; return (ok, reasons, per-file failures).

    Executes the trusted default-branch ``codeowner_gate.py`` sitting alongside
    this script, against the base-branch ``.github/CODEOWNERS`` and git index
    prepared in the working directory. Output files land in RUNNER_TEMP. The
    per-file approval failures are returned separately so render_report can
    group them into the owner-approval table.
    """
    reasons: list[str] = []
    approval_failures: list[str] = []
    ok = True
    codeowner_script = str(Path(__file__).resolve().parent / "codeowner_gate.py")
    for subcommand, marker in (
        (
            "check-coverage",
            "CODEOWNERS coverage health check failed (stale rules or files without a"
            " CODEOWNERS owner): the file list is in the gate run log.",
        ),
        # The per-file approval detail is rendered by the owner-approval table
        # in the report, so this reason stays a bare fact.
        ("check-approvals", "CODEOWNERS approval gate failed."),
    ):
        completed = subprocess.run(
            [sys.executable, codeowner_script, subcommand, "--pr", str(pr_number)],
            check=False,
        )
        if completed.returncode != 0:
            ok = False
            reasons.append(marker)
    temp_dir = Path(os.environ.get("RUNNER_TEMP", "."))
    failures = Path(os.environ.get("APPROVAL_FAILURES_OUT") or (temp_dir / "approval_failures.txt"))
    if failures.exists():
        # A backtick inside a path would break the inline-code spans below.
        approval_failures = [
            line.strip().replace("`", "'") for line in failures.read_text(encoding="utf-8").splitlines() if line.strip()
        ]
    return ok, reasons, approval_failures


def read_codeowner_notices() -> tuple[list[str], list[str]]:
    """Read self-owned and waived file lists written by codeowner_gate.py."""
    temp_dir = Path(os.environ.get("RUNNER_TEMP", "."))

    def read_lines(env_var: str, default_name: str) -> list[str]:
        path = Path(os.environ.get(env_var) or (temp_dir / default_name))
        if not path.exists():
            return []
        return [line.strip() for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]

    return (
        read_lines("SELF_OWNED_OUT", "self_owned_files.txt"),
        read_lines("IGNORED_OUT", "ignored_files.txt"),
    )


GATE_CHECK_EXTERNAL_ID = "vllm-ascend-ci-gate"


def find_gate_check_runs(repo: str, sha: str, token: str) -> list[dict]:
    """Return legacy Checks-API ci-gate check runs on ``sha`` (newest first).

    Used to keep ownership of PRs evaluated before the switch to commit
    statuses (for example `/ci skip revoke` when the commit has no suite
    statuses) and to drain their non-terminal runs or reconcile their
    completed failures in ``write_status``.
    New evaluations never create check runs.
    """
    runs: list[dict] = []
    page = 1
    while True:
        data = (
            gh_request(
                f"{API_ROOT}/repos/{repo}/commits/{sha}/check-runs"
                f"?check_name={GATE_CONTEXT}&filter=all&per_page=100&page={page}",
                token,
            )
            or {}
        )
        batch = data.get("check_runs") or []
        runs.extend(
            cr
            for cr in batch
            if cr.get("name") == GATE_CONTEXT
            and (cr.get("app") or {}).get("slug") == "github-actions"
            and cr.get("external_id") == GATE_CHECK_EXTERNAL_ID
        )
        if len(batch) < 100:
            break
        page += 1
    runs.sort(key=lambda cr: int(cr.get("id") or 0), reverse=True)
    return runs


def write_status(
    repo: str,
    sha: str,
    verdict: GateVerdict,
    target_url: str,
    token: str,
) -> None:
    """Write ``ci-gate`` as a commit status via the Statuses API.

    A Check Run created with ``GITHUB_TOKEN`` can be attached to an older
    GitHub Actions check suite on the commit; once that suite's workflow runs
    again, required checks no longer evaluate the check run and the merge box
    stays at ``Expected``. Commit statuses are not part of a check suite, so
    posting the status with the same token always satisfies the required
    ``ci-gate`` context (GitHub docs: "Check runs created with GITHUB_TOKEN
    stay 'Expected'").

    Then drains the legacy Checks-API ``ci-gate`` check runs the pre-switch
    flow left queued or in progress: a non-terminal check run with the
    required context keeps the merge box pending next to the commit status,
    and the old flow (the only creator of those runs) is gone. When the latest
    verdict is ``success``, also reconcile completed legacy failures, because
    GitHub requires both a check run and a commit status of the same name to
    pass for a required check.
    """
    state = verdict.state if verdict.state in ("pending", "success", "failure") else "failure"
    payload = {
        "state": state,
        "context": GATE_CONTEXT,
        "description": status_description(verdict.description),
        "target_url": target_url,
    }
    gh_request(
        f"{API_ROOT}/repos/{repo}/statuses/{sha}",
        token,
        payload,
        method="POST",
    )
    # TODO: Remove this legacy Check Run drain and reconciliation (and drop
    # `checks: write` back to `read` in bot_ci_gate_status.yaml) once the
    # pre-switch `ci-gate` Check Runs no longer need completing or reconciling;
    # the removed flow was their only creator.
    try:
        legacy = [
            cr
            for cr in find_gate_check_runs(repo, sha, token)
            if cr.get("status") in ("queued", "in_progress")
            # A completed legacy failure keeps blocking the required check
            # next to a now-green commit status; reconcile it on success.
            or (state == "success" and cr.get("status") == "completed" and cr.get("conclusion") != "success")
        ]
    except Exception as error:  # noqa: BLE001 - the commit status is already written
        print(
            "::warning::could not look up legacy ci-gate check runs "
            f"({error}); the ci-gate status still records the verdict."
        )
        return
    if not legacy:
        return
    output = {
        "title": status_description(verdict.description),
        "summary": verdict.description[:65000],
    }
    if state == "pending":
        # The gate is still running; keep the legacy runs non-terminal,
        # exactly like the old flow's pending path.
        run_payload: dict = {"status": "queued", "details_url": target_url, "output": output}
    else:
        conclusion = "success" if state == "success" else "failure"
        run_payload = {
            "status": "completed",
            "conclusion": conclusion,
            "completed_at": datetime.now(timezone(timedelta(0))).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "details_url": target_url,
            "output": output,
        }
    for cr in legacy:
        try:
            gh_request(
                f"{API_ROOT}/repos/{repo}/check-runs/{cr['id']}",
                token,
                run_payload,
                method="PATCH",
            )
        except urllib.error.HTTPError as exc:
            if exc.code == 404:
                continue
            print(
                f"::warning::could not update legacy ci-gate check run {cr['id']} "
                f"(HTTP {exc.code}); it may not reflect the latest verdict."
            )
        except Exception as error:  # noqa: BLE001 - draining is best-effort after the status write
            print(
                f"::warning::could not update legacy ci-gate check run {cr['id']} "
                f"({error}); it may not reflect the latest verdict."
            )


def render_approval_status(failures: list[str]) -> list[str]:
    """The grouped owner-approval table plus the collapsed per-file list.

    Ported from the pre-phase-4 bot_ci_gate_comment.yaml builder: files are
    grouped by (status, reviewer set) so pending change requests and missing
    approvals stay visible at a glance, and the per-file detail always
    collapses so the table stays the at-a-glance surface.
    """
    changes_sep = ": changes requested by "
    waiting_sep = ": waiting for approval from one of: "
    groups: dict[tuple[int, str, str], int] = {}
    for line in failures:
        if changes_sep in line:
            reviewers = line.split(changes_sep, 1)[1].split(";", 1)[0].strip()
            key = (0, "❌ Changes requested", reviewers)
        elif waiting_sep in line:
            reviewers = line.split(waiting_sep, 1)[1].strip()
            key = (1, "⏳ Waiting for approval", reviewers)
        else:
            key = (2, "⚠️ Action required", "See file details")
        groups[key] = groups.get(key, 0) + 1
    out = [
        "**Owner approval status** (every changed file needs owner approval and no unresolved change requests):",
        "",
        "| Status | Reviewer(s) | Files |",
        "| --- | --- | --- |",
    ]
    for (_, status, reviewers), count in sorted(groups.items(), key=lambda kv: (kv[0][0], -kv[1], kv[0][2])):
        out.append(f"| {status} | {reviewers} | {count} file{'s' if count != 1 else ''} |")
    count = len(failures)
    summary = f"View {'all ' if count != 1 else ''}{count} file{'s' if count != 1 else ''} requiring owner review"
    out.extend(
        [
            "",
            "<details>",
            f"<summary>{summary}</summary>",
            "",
            *[f"- {line}" for line in failures],
            "",
            "</details>",
            "",
        ]
    )
    return out


def one_line(text: str) -> str:
    """Collapse a possibly multi-line reason into one Markdown line."""
    return " ".join(text.split())


def status_description(description: str) -> str:
    """One line cut to the safe title length, ending on a word boundary."""
    description = one_line(description)
    if len(description) <= STATUS_DESCRIPTION_LIMIT:
        return description
    cut = description[: STATUS_DESCRIPTION_LIMIT - 3].rstrip()
    space = cut.rfind(" ")
    if space > 0:
        cut = cut[:space]
    return cut + "..."


def evaluation_stamp(sha: str, now: float | None = None) -> str:
    """Which commit the verdict is about, and when it was computed.

    The gate edits one comment in place, so without this line a reader
    cannot tell a fresh verdict from a stale one (PR #26893).
    """
    moment = datetime.now(REPORT_TIMEZONE) if now is None else datetime.fromtimestamp(now, REPORT_TIMEZONE)
    evaluated = moment.strftime("%Y-%m-%d %H:%M UTC+8")
    return f"commit `{sha[:12]}` · evaluated {evaluated}" if sha else f"evaluated {evaluated}"


def render_report(
    verdict: GateVerdict,
    gate: GateInput,
    target_url: str,
    sha: str = "",
    now: float | None = None,
) -> str:
    """The PR comment the gate keeps updated in place."""
    icon = {"success": "TIP", "failure": "CAUTION", "pending": "NOTE"}[verdict.state]
    if verdict.state == "failure":
        # The Problems list below is the single place that states the reasons:
        # quoting the first one here too repeated it verbatim in every
        # single-problem report and led multi-problem ones with a wall of text.
        count = len(verdict.reasons)
        headline = f"{count} problem{'s' if count != 1 else ''} listed below"
    else:
        headline = verdict.description
    lines = [
        REPORT_MARKER,
        "***",
        f"> [!{icon}]",
        f"> **🤖 vLLM Ascend Bot** · ci-gate: **{verdict.state}** - {headline}",
        ">",
        f"> {evaluation_stamp(sha, now)}",
        ">",
    ]
    rows = ["| Suite | Status |", "| --- | --- |"]
    for context in verdict.required:
        state = verdict.suite_states.get(context) or "not run"
        suite_url = (gate.suites.get(context) or SuiteInput()).target_url
        cell = f"[{state}]({suite_url})" if suite_url else state
        rows.append(f"| `{context}` | {cell} |")
    if gate.waiver_verified:
        rows.append("| revert waiver | verified |")
    if gate.nightly_failure:
        rows.append("| nightly-failure label | set |")
    if gate.nightly_check_failed:
        rows.append("| nightly-failure label | read failed (gate failed open) |")
    lines.extend(rows)
    lines.append(">")
    if verdict.reasons:
        lines.append("**Problems:**")
        lines.append("")
        for reason in verdict.reasons:
            lines.append(f"- {reason}")
        lines.append("")
    # Same gating contract as build_verdict's CODEOWNERS verdict: the
    # approval table renders only once ci-basic is green, so a lightweight
    # failure or pending run is not drowned in the same report (PR #22133).
    # And a verified waiver skips the CODEOWNERS gate, so no approval table
    # leaks under a waived-green report either.
    basic_green = (gate.suites.get("ci-basic") or SuiteInput()).state == "success"
    if gate.approval_failures and not gate.waiver_verified and basic_green:
        lines.extend(render_approval_status(gate.approval_failures))
    if gate.ignored_files:
        lines.append("**Waived owner approvals (warning):**")
        lines.append("")
        for entry in gate.ignored_files:
            lines.append(f"- `{entry}`")
        lines.append("")
    if gate.self_owned_files:
        lines.append("**Self-owned files (sole owner is PR author):**")
        lines.append("")
        for entry in gate.self_owned_files:
            lines.append(f"- `{entry}`")
        lines.append("")
    lines.append(
        f"Details: [gate run]({target_url}). Re-evaluated on every CI-suite"
        " completion, review, `/ci run`, `/ci skip` and `/ci ignore-owner`."
    )
    return "\n".join(lines)


def post_or_update_report(repo: str, pr_number: int, body: str, token: str) -> str:
    """Update the bot's previous report comment, or create it once.

    Returns the permalink to the report comment — stable across evaluations
    because the comment is edited in place — or "" when it could not be
    resolved (the caller proceeds without the link).
    """
    server = os.environ.get("GITHUB_SERVER_URL", "https://github.com")
    comments = gh_request(f"{API_ROOT}/repos/{repo}/issues/{pr_number}/comments?per_page=100", token)
    for comment in comments or []:
        if REPORT_MARKER in (comment.get("body") or ""):
            try:
                gh_request(
                    f"{API_ROOT}/repos/{repo}/issues/comments/{comment['id']}",
                    token,
                    {"body": body},
                    method="PATCH",
                )
                return f"{server}/{repo}/pull/{pr_number}#issuecomment-{comment['id']}"
            except urllib.error.HTTPError as exc:
                if exc.code not in (403, 404):
                    raise
    created = gh_request(f"{API_ROOT}/repos/{repo}/issues/{pr_number}/comments", token, {"body": body}, method="POST")
    comment_id = (created or {}).get("id")
    return f"{server}/{repo}/pull/{pr_number}#issuecomment-{comment_id}" if comment_id else ""


def update_vllm_main_line(body: str, commit: str) -> str:
    """Replace only the bot's commit link, preserving the author's text and line endings."""
    line = VLLM_MAIN_PREFIX + commit
    if not body:
        return line

    lines = body.splitlines(keepends=True)
    fence = ""
    in_comment = False
    for index, raw in enumerate(lines):
        text = raw.strip()
        # A PR can quote the bot's exact output in a code block or a template comment.
        if fence:
            if text.startswith(fence) and not text.strip(fence[0]):
                fence = ""
            continue
        if not in_comment and text.startswith(("```", "~~~")):
            fence = text[: len(text) - len(text.lstrip(text[0]))]
            continue
        if in_comment or "<!--" in text:
            in_comment = "-->" not in text or text.rfind("<!--") > text.rfind("-->")
            continue
        if raw.startswith(VLLM_MAIN_PREFIX):
            old_commit = text.removeprefix(VLLM_MAIN_PREFIX)
            if pr_ci_prepare.is_valid_commit_sha(old_commit):
                lines[index] = raw.replace(old_commit, commit, 1)
                return "".join(lines)

    # Appending inside an unfinished example or comment would hide the link.
    if fence or in_comment:
        return body
    newline = "\r\n" if "\r\n" in body else "\n"
    if not body.endswith("\n"):
        return body + newline * 2 + line
    separator = newline if lines[-1].strip() else ""
    return body + separator + line + newline


def published_suite_result(suites: dict[str, SuiteInput]) -> bool:
    """Match the triggering PR CI run, so reviews cannot reuse an earlier result."""
    event = json.loads(Path(os.environ["GITHUB_EVENT_PATH"]).read_text(encoding="utf-8"))
    # Basic reports via workflow_run. Dispatched suites send their own run URL.
    run_url = event.get("workflow_run", {}).get("html_url") or event.get("client_payload", {}).get("target_url")
    return bool(run_url) and any(
        suite.target_url == run_url and suite.state in ("success", "failure") for suite in suites.values()
    )


def refresh_vllm_main_line(repo: str, pull: dict, token: str) -> None:
    """Use the pin from the same head SHA as PR CI, even when the fork is inaccessible."""
    head = pull["head"]
    head_repo = (head["repo"] or {}).get("full_name") or repo
    path = ".github/vllm-main-verified.commit"
    try:
        commit = pr_ci_prepare.fetch_repo_file_text(head_repo, path, head["sha"], token)
    except RuntimeError:
        if head_repo == repo:
            raise
        commit = pr_ci_prepare.fetch_repo_file_text(repo, path, head["sha"], token)
    if not pr_ci_prepare.is_valid_commit_sha(commit):
        raise ValueError("invalid vLLM main commit")

    # Gate evaluation can take minutes. Re-read immediately before editing so a
    # new push or an author's edits during the checks don't get overwritten.
    url = f"{API_ROOT}/repos/{repo}/pulls/{pull['number']}"
    latest = gh_request(url, token)
    if latest["state"] != "open" or latest["head"]["sha"] != head["sha"] or latest["base"]["ref"] != "main":
        return
    body = latest["body"] or ""
    updated = update_vllm_main_line(body, commit)
    if updated != body:
        gh_request(url, token, {"body": updated}, method="PATCH")


def write_triage_outputs(gate: GateInput, verdict: GateVerdict) -> None:
    """Pass only results for the current test scope to the optional label step."""
    # Review priority uses the suites requested so far. The merge gate can
    # still require an additional suite for source changes or an owner approval.
    scope = pr_ci_prepare.test_scope(
        has_ready_precise="ready-precise" in gate.labels,
        has_main2main="main2main" in gate.labels,
    )
    result = pr_ci_prepare.scoped_test_result(scope, verdict.suite_states)
    if not result or (result == "failed" and "fast-track" not in gate.labels):
        return
    try:
        with open(os.environ["GITHUB_OUTPUT"], "a", encoding="utf-8") as output:
            output.write(f"test_scope={scope}\ntest_result={result}\n")
    except OSError as error:
        print(f"::warning::could not export the test result for PR triage ({error}).")


def gather_and_evaluate(
    repo: str,
    pr_number: int,
    sha: str,
    target_url: str,
    token: str,
    check_token: str = "",
) -> int:
    """Collect live state, compute the verdict, write the status and report."""
    pull = current_pull(repo, token, pr_number)
    if pull is None or pull.get("state") != "open" or pull.get("head", {}).get("sha") != sha:
        print("::notice::The PR is closed or its head moved on; skipping gate evaluation.")
        return 0

    effective_check_token = check_token or token
    suites, has_existing_gate = get_commit_statuses(repo, sha, token)
    if not has_existing_gate:
        has_existing_gate = bool(find_gate_check_runs(repo, sha, effective_check_token))
    labels = {label.get("name", "") for label in pull.get("labels", [])}
    # Ownership guard: leave PRs the new flow does not own untouched,
    # including release-branch PRs on the old check-run flow.
    if not gate_owns_pr(suites, labels, has_existing_gate=has_existing_gate):
        print(
            "::notice::No PR CI suite status exists on this commit and there is no"
            " skip_ci waiver to evaluate; the gate evaluator does not own this"
            " PR yet. Comment /ci run to start it. Nothing written."
        )
        return 0

    run_ids = find_suite_runs(repo, sha, effective_check_token, suites=suites)
    attach_suite_results(repo, suites, run_ids, effective_check_token)
    facts = read_pr_path_facts(repo, pr_number, token)
    nightly_failure, nightly_check_failed = read_nightly_label(repo, pr_number, token)
    waiver_ok, waiver_why = verify_waiver(pull, f"{API_ROOT}/repos/{repo}", token)
    codeowners_ok, codeowners_reasons, approval_failures = run_codeowners_checks(pr_number)
    self_owned_files, ignored_files = read_codeowner_notices()

    gate = GateInput(
        labels=labels,
        suites=suites,
        context_facts=facts,
        nightly_failure=nightly_failure,
        nightly_check_failed=nightly_check_failed,
        waiver_verified=waiver_ok,
        waiver_ineligible_reason=waiver_why,
        codeowners_ok=codeowners_ok,
        codeowners_reasons=codeowners_reasons,
        approval_failures=approval_failures,
        self_owned_files=self_owned_files,
        ignored_files=ignored_files,
    )
    verdict = build_verdict(gate)
    report = render_report(verdict, gate, target_url, sha)
    # The comment carries the full report; a comment failure must not cost the
    # status write (the verdict's authoritative surface), so it degrades to a
    # warning here.
    try:
        post_or_update_report(repo, pr_number, report, effective_check_token)
    except Exception as error:  # noqa: BLE001 - the status must not depend on comment delivery
        print(
            "::warning::could not post the gate report comment "
            f"({error}); the ci-gate status still records the verdict."
        )
    write_status(repo, sha, verdict, target_url, effective_check_token)
    try:
        if suites and not waiver_ok and published_suite_result(suites):
            write_triage_outputs(gate, verdict)
            if pull["base"]["ref"] == "main":
                refresh_vllm_main_line(repo, pull, effective_check_token)
    except Exception as error:  # noqa: BLE001 - PR maintenance must not change the verdict
        print(f"::warning::could not complete PR #{pr_number} maintenance after CI ({error}).")
    print(f"ci-gate {verdict.state}: {verdict.description}")
    for reason in verdict.reasons:
        print(f"::error::{reason}")
    return 0 if verdict.state != "failure" else 1


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pr", type=int, help="The PR number, when the caller already resolved it.")
    parser.add_argument("--head-sha", required=True, help="The PR head SHA to evaluate.")
    parser.add_argument("--head-branch", default="", help="PR head branch; resolves the PR when --pr is absent.")
    parser.add_argument("--target-url", default="", help="URL the commit status points at.")
    args = parser.parse_args(argv)
    repo = os.environ["GITHUB_REPOSITORY"]
    token = os.environ["GH_TOKEN"]
    check_token = os.environ.get("CHECK_TOKEN") or token
    target_url = args.target_url or (
        f"{os.environ.get('GITHUB_SERVER_URL', 'https://github.com')}/{repo}"
        f"/actions/runs/{os.environ.get('GITHUB_RUN_ID', '')}"
    )
    try:
        pr_number = args.pr
        if pr_number is None:
            pull = resolve_pull(repo, token, args.head_sha, args.head_branch)
            if pull is None:
                print("::notice::No unique open PR matches this commit; nothing to evaluate.")
                return 0
            pr_number = pull["number"]
        return gather_and_evaluate(repo, pr_number, args.head_sha, target_url, token, check_token=check_token)
    except Exception as error:  # noqa: BLE001 - exit 2 distinguishes crash from failure verdict (exit 1)
        print(f"::error::ci-gate evaluation failed: {type(error).__name__}: {error}")
        return 2


if __name__ == "__main__":
    sys.exit(main())
