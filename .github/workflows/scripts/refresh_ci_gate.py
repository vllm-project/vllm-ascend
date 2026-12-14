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
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, EITHER EXPRESS OR IMPLIED.
# See the License for the specific language governing permissions and
# limitations under the License.
"""Re-run the original pull_request run's gate jobs after a state-changing review.

Run by the ``CI Gate Refresh`` bot workflow (``.github/workflows/bot_ci_gate_refresh.yaml``,
a ``workflow_run`` trigger with a writable base-repo token). The review-event
relay (``.github/workflows/pr_refresh_ci_gate.yaml``) only ships the review
payload as an artifact: ``GITHUB_TOKEN`` is read-only for every run tied to a
fork PR regardless of the triggering event (#22134), so the rerun API calls
must happen here, in the ``workflow_run`` context.

Input boundaries: the payload is read from a file and schema-validated
(``load_review_payload``); it never enters this job's environment. The head
SHA and PR number that drive the rerun come from the ``workflow_run`` event
context. The validated review metadata only filters whether a re-run is
worth firing; the verdict itself is always re-derived from live API state
below. Instead of producing a second, review-event verdict, this re-runs
the gate jobs inside the original ``pull_request`` run
so the required ``E2E / ci-gate (pull_request)`` check itself updates in
place. The job is always fast: it never waits for an in-flight CI run,
because the CODEOWNERS gate lives inside the ``ci-gate`` job, which runs
last in the E2E workflow - reviews submitted while the tests run are
already visible when the gate judges, so only reviews that arrive after the
run finished need a re-run:

- APPROVED review on a completed run whose failures are gate-only (every
  code and test job green or skipped, ``ci-gate`` red because an approval
  was missing at the time): re-run the failed jobs. The gate re-judges with
  the current reviews, so the check turns green without any new check name -
  including for docs-only PRs, whose ``select-tests`` skip is legitimate;
- CHANGES_REQUESTED or dismissed review on a green run: re-run the
  ``ci-gate`` job (via the re-run-job API, falling back to a full run
  re-run) so the gate re-arms and the veto lands on the required check
  instead of being masked by stale green;
- a review on a run that is still in flight: no-op - the in-workflow gate
  runs last and will judge with the reviews already submitted;
- anything else (code or test failures, already-green runs, reviews from
  people outside the changed files' CODEOWNERS pool, COMMENTED and bot
  reviews) cannot change the gate verdict and is a no-op: the original run's
  own failure comment already explains what to do.

This job's own failures and notices are written to
``$RUNNER_TEMP/ci_gate_failure_reason.txt``; the ``Package gate result``
step ships them to the PR through the failure-comment bot, mirroring the
ci-gate job's artifact contract. Two kinds exist:

- ``rerun-error`` (rerun API error): the job fails (exit 1) - something is
  actually broken and a red run is the honest signal;
- ``no-ci`` (no pull_request run exists for the reviewed commit, i.e. the
  author pushed without ``/run``): expected flow, not a malfunction, so the
  job exits 0 (``::notice::``, green run) and only the PR comment carries
  the fix. A red run here was noise: maintainers read it as "CI is broken"
  when nothing is (PR #21892 is the motivating example). The job signals a
  comment is wanted via the ``needs_comment``/``gate_verdict`` step outputs.

Environment inputs: ``GITHUB_REPOSITORY``, ``HEAD_SHA``, ``HEAD_BRANCH``,
``GH_TOKEN``, ``PAYLOAD_FILE``, ``RUNNER_TEMP`` and (set by the runner)
``GITHUB_OUTPUT``.
"""

import base64
import json
import os
import sys
import urllib.error
import urllib.request

import codeowner_gate as owners_gate

API_ROOT = "https://api.github.com"
WORKFLOW_PATH = ".github/workflows/pr_test.yaml"
IGNORED_RUN_PREFIX = "E2E (ignored label): "
IN_FLIGHT_STATUSES = ("queued", "requested", "waiting", "in_progress")
PAYLOAD_PATH = "payload/payload.json"
# Cap the payload size before parsing.
MAX_PAYLOAD_BYTES = 65536
_REVIEW_STATES = frozenset({"approved", "changes_requested", "commented", "dismissed"})
_REVIEW_ACTIONS = frozenset({"submitted", "dismissed"})
_LOGIN_CHARS = frozenset("abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789-")


def _sha_ok(sha: str) -> bool:
    """A full 40-hex commit SHA, as GitHub generates it for the event."""
    return len(sha) == 40 and all(c in "0123456789abcdef" for c in sha)


def _login_ok(login: str) -> bool:
    """Whether ``login`` is shaped like a GitHub login (ASCII, <=39 chars)."""
    return 1 <= len(login) <= 39 and all(c in _LOGIN_CHARS for c in login)


def _get_json(url: str, token: str) -> dict:
    request = urllib.request.Request(
        url,
        headers={
            "Authorization": f"Bearer {token}",
            "Accept": "application/vnd.github+json",
        },
    )
    with urllib.request.urlopen(request) as response:
        return json.load(response)


def _post(url: str, token: str) -> None:
    """POST an empty-body rerun request; raise on HTTP errors."""
    request = urllib.request.Request(
        url,
        data=b"",
        method="POST",
        headers={"Authorization": f"Bearer {token}", "Accept": "application/vnd.github+json"},
    )
    with urllib.request.urlopen(request) as response:
        response.read()


def is_gate_job(name: str) -> bool:
    """Whether a failed ``name`` job counts as a real code-CI failure."""
    return (
        name in ("pre-commit", "select-tests")
        or name.startswith("run-selected-tests (vllm@")
        or name.startswith("run-selected-tests-a5 (vllm@")
        or (name.startswith("cpu-ut (vllm@") and " / cpu-ut card" in name)
    )


def latest_pull_request_run(repo: str, token: str, sha: str) -> dict | None:
    """The newest CI-eligible E2E ``pull_request`` run on ``sha``, if any."""
    data = _get_json(f"{API_ROOT}/repos/{repo}/actions/runs?head_sha={sha}&per_page=100", token)
    runs = [
        r
        for r in data.get("workflow_runs", [])
        if r.get("path") == WORKFLOW_PATH
        and r.get("event") == "pull_request"
        and not r.get("display_title", "").startswith(IGNORED_RUN_PREFIX)
    ]
    runs.sort(key=lambda r: r.get("created_at") or "", reverse=True)
    return runs[0] if runs else None


def owner_gate_blocked(jobs: list[dict]) -> bool:
    """Whether a completed run failed on the gate alone: ``ci-gate`` itself
    red while every code and test job is green or skipped, so a re-run can
    only reproduce the same failures or - once the approval arrived - turn
    the gate green. The CODEOWNERS check lives inside ``ci-gate``, so its
    failure surfaces as a ``ci-gate`` failure with no code job red.

    A gate failure caused by a missing test label (not by reviews) also
    matches; re-running the cheap gate job on an owner review is an
    acceptable cost of not having to guess the failure reason from the API.
    """
    gate = next((j for j in jobs if j.get("name") == "ci-gate"), None)
    if gate is None or gate.get("conclusion") != "failure":
        return False
    for j in jobs:
        name = j.get("name", "")
        conclusion = j.get("conclusion")
        if name == "ci-gate":
            continue
        if is_gate_job(name) and conclusion not in (None, "skipped", "success"):
            return False
    return True


def rerun_failed_jobs(repo: str, token: str, run_id: int) -> None:
    _post(f"{API_ROOT}/repos/{repo}/actions/runs/{run_id}/rerun-failed-jobs", token)


def rerun_job(repo: str, token: str, job_id: int) -> None:
    _post(f"{API_ROOT}/repos/{repo}/actions/jobs/{job_id}/rerun", token)


def rerun_run(repo: str, token: str, run_id: int) -> None:
    _post(f"{API_ROOT}/repos/{repo}/actions/runs/{run_id}/rerun", token)


def pr_number_from_head_branch(head_branch: str | None) -> int | None:
    """The PR number when ``head_branch`` is a pull ref like refs/pull/7/merge.

    For a pull_request_review-triggered relay run, GitHub executes the run on
    the PR merge branch, so the ``workflow_run`` event carries the PR number
    inside a GitHub-generated string - the trusted way to learn which PR was
    reviewed.
    """
    if not head_branch:
        return None
    prefix = "refs/pull/"
    for suffix in ("/merge", "/head"):
        if head_branch.startswith(prefix) and head_branch.endswith(suffix):
            number = head_branch[len(prefix) : -len(suffix)]
            if number.isdigit():
                return int(number)
    return None


def resolve_pr_number(repo: str, token: str, sha: str, head_branch: str | None) -> int | None:
    """Which PR the triggering relay run belongs to, from trusted sources."""
    number = pr_number_from_head_branch(head_branch)
    if number is not None:
        return number
    # Not a pull ref: ask the API which PR carries this commit. Only
    # reachable if GitHub changes the head_branch shape; kept as a safety
    # net. An unusable answer (network error, empty list) fails closed.
    try:
        data = _get_json(f"{API_ROOT}/repos/{repo}/commits/{sha}/pulls?per_page=1", token)
    except (urllib.error.URLError, OSError, ValueError):
        return None
    if isinstance(data, list):
        for item in data:
            if isinstance(item.get("number"), int):
                return item["number"]
    return None


def load_review_payload(path: str, trusted_sha: str, trusted_pr: int) -> dict | None:
    """Parse and validate the relay's payload file.

    Every consumed field is schema-checked and the identifying fields are
    cross-checked against the ``workflow_run`` event context. On any
    problem, print a notice and return None: a review that cannot be
    classified must not fire a re-run, and there is nothing actionable to
    comment.
    """
    try:
        if os.path.getsize(path) > MAX_PAYLOAD_BYTES:
            print("::notice::Review payload exceeds the size cap; ignoring the review.")
            return None
        with open(path, encoding="utf-8") as f:
            payload = json.load(f)
    except (OSError, ValueError) as error:
        print(f"::notice::Review payload unreadable ({type(error).__name__}); ignoring the review.")
        return None
    if not isinstance(payload, dict):
        print("::notice::Review payload is not a JSON object; ignoring the review.")
        return None
    state = payload.get("review_state")
    action = payload.get("review_action")
    reviewer = payload.get("reviewer")
    if (
        not isinstance(state, str)
        or not isinstance(action, str)
        or not isinstance(reviewer, str)
        or state.lower() not in _REVIEW_STATES
        or action.lower() not in _REVIEW_ACTIONS
        or not _login_ok(reviewer)
    ):
        print("::notice::Review payload failed validation; ignoring the review.")
        return None
    # Identifying fields are advisory cross-checks: a payload naming another
    # commit or PR does not describe this run, so ignore the whole review.
    if payload.get("head_sha") not in (None, trusted_sha):
        print("::notice::Review payload names a different commit than the triggering run; ignoring the review.")
        return None
    shipped_pr = payload.get("pr_number")
    if shipped_pr is not None and (
        isinstance(shipped_pr, bool) or not isinstance(shipped_pr, int) or shipped_pr != trusted_pr
    ):
        print("::notice::Review payload names a different PR than the triggering run; ignoring the review.")
        return None
    # Event payloads carry lowercase states ("approved"), while the REST API
    # used below compares uppercase ("APPROVED"). Normalize here.
    return {"state": state.upper(), "action": action.upper(), "reviewer": reviewer}


def reviewer_in_owner_pool(pr_number: int, pr_author: str, reviewer: str, base_ref: str) -> bool:
    """Whether ``reviewer`` sits in this PR's approver/veto pool.

    The gate only counts reviews from the CODEOWNERS owners of the changed
    files (and never the PR author's own review), so a review from anyone
    else cannot change the verdict and must not fire a re-run. This
    deliberately reuses codeowner_gate's own parsing and matching so the
    filter and the gate can never drift apart.
    """
    if reviewer == pr_author:
        return False
    data = owners_gate.gh_api("repos/{owner}/{repo}/contents/.github/CODEOWNERS", ref=base_ref)
    rules = owners_gate.parse_codeowners(base64.b64decode(data["content"]).decode())
    pool: set[str] = set()
    for path in owners_gate.get_pr_files(pr_number):
        file_owners, skipped = owners_gate.resolve_owners(rules, path)
        if not skipped:
            pool.update(o.lstrip("@") for o in file_owners)
    return reviewer in pool


def failure_message(verdict: str, detail: str, sha: str) -> str:
    """The actionable PR-comment text when this job itself fails."""
    if verdict == "no-ci":
        return (
            f"A review was submitted for commit {sha}, but there is no E2E run for "
            "this commit to re-run the gate on: pushing a new commit does not start "
            "CI. A commit is tested when the PR is opened or reopened, when a test "
            "label is added, or when someone comments `/run` - none of those has "
            "happened for this commit yet. Fix: comment `/run` on this PR to start "
            "E2E. When it finishes, the gate judges with the reviews already "
            "submitted, so no re-review is needed."
        )
    return (
        f"A review was submitted, but re-running the pull_request CI for this commit ({sha}) "
        f"failed ({detail}). Re-run it manually from the Actions page; no re-review is needed."
    )


def main() -> int:
    repo = os.environ["GITHUB_REPOSITORY"]
    sha = os.environ.get("HEAD_SHA", "")
    token = os.environ["GH_TOKEN"]
    failure_file = os.path.join(os.environ["RUNNER_TEMP"], "ci_gate_failure_reason.txt")

    def emit_step_outputs(text: str) -> None:
        # The workflow's Package/Upload steps read these step outputs to ship
        # the reason file even when this script exits 0 (see
        # bot_ci_gate_refresh.yaml).
        output_path = os.environ.get("GITHUB_OUTPUT")
        if not output_path:
            return
        with open(output_path, "a", encoding="utf-8") as f:
            f.write(text)

    def emit_base_outputs() -> None:
        # Identifying facts for the Package gate result step.
        emit_step_outputs(f"pr_number={pr_number}\nhead_sha={sha}\n")

    # The head SHA and PR number come from the event context; malformed
    # trusted input is infra breakage, so fail closed with a red run.
    if not _sha_ok(sha):
        print("::error::HEAD_SHA from the triggering workflow run is missing or malformed.")
        return 1
    pr_number = resolve_pr_number(repo, token, sha, os.environ.get("HEAD_BRANCH", ""))
    if pr_number is None:
        print("::error::Could not resolve the pull request number of the triggering workflow run.")
        return 1
    emit_base_outputs()

    payload = load_review_payload(os.environ.get("PAYLOAD_FILE") or PAYLOAD_PATH, sha, pr_number)
    if payload is None:
        print("Ignoring the review payload: nothing to re-run.")
        return 0
    action = payload["action"]
    state = payload["state"]
    reviewer = payload["reviewer"]

    def fail(verdict: str, detail: str = "") -> int:
        message = failure_message(verdict, detail, sha)
        with open(failure_file, "w", encoding="utf-8") as f:
            f.write(message + "\n")
        print(f"::error::{message}")
        emit_step_outputs(f"needs_comment=true\ngate_verdict={verdict}\n")
        return 1

    def notify(verdict: str) -> int:
        """A PR comment is wanted, but the run itself stays green.

        Used for expected-flow outcomes a review cannot fix by re-running
        (no CI run for the reviewed commit yet): a red run here reads as
        "the CI is broken" when it is not - the fix lives in the comment.
        """
        message = failure_message(verdict, "", sha)
        with open(failure_file, "w", encoding="utf-8") as f:
            f.write(message + "\n")
        print(f"::notice::{message}")
        emit_step_outputs(f"needs_comment=true\ngate_verdict={verdict}\n")
        return 0

    # COMMENTED reviews never change the approval state (the job's if already
    # filters bot reviews), so there is nothing to re-evaluate.
    if action == "SUBMITTED" and state not in ("APPROVED", "CHANGES_REQUESTED"):
        print("Review is comment-only; the gate verdict cannot change. Nothing to re-run.")
        return 0
    veto = action == "DISMISSED" or state == "CHANGES_REQUESTED"

    # Only reviews from the changed files' CODEOWNERS pool (minus the author)
    # can move the gate; re-running for anyone else is pure churn on busy,
    # widely-commented PRs. Fail open when ownership cannot be determined: a
    # harmless no-op re-run is better than a suppressed rescue. The author
    # and base branch come from the API, never from the payload.
    pull: dict = {}
    try:
        pull = owners_gate.gh_api("repos/{owner}/{repo}/pulls/{pr}", pr=pr_number)
        pr_author = (pull.get("user") or {}).get("login") or ""
        base_ref = (pull.get("base") or {}).get("ref") or ""
        relevant = reviewer_in_owner_pool(pr_number, pr_author, reviewer, base_ref)
    except Exception as error:
        print(
            f"::notice::Could not determine CODEOWNERS ownership "
            f"({type(error).__name__}); assuming the reviewer can change the verdict."
        )
        relevant = True
    if not relevant:
        print(
            f"{reviewer} is not a CODEOWNERS owner of the changed files; "
            "their review cannot change the gate verdict. Nothing to re-run."
        )
        return 0

    try:
        run = latest_pull_request_run(repo, token, sha)
        if run is None:
            return notify("no-ci")

        def try_rerun(rerun) -> bool:
            # Another retrigger may already have started the re-run: a conflict
            # means the same work is in flight, which is fine.
            try:
                rerun()
                return True
            except urllib.error.HTTPError as error:
                if error.code == 409:
                    print("A re-run is already in flight; nothing else to do.")
                    return True
                raise

        # A push that landed while CI ran re-runs everything on a new head
        # anyway; re-running the stale head would only churn runners.
        # (``pull`` was fetched above for the author/base-ref facts; if that
        # fetch failed, the empty dict simply skips this comparison.)
        current_head = (pull.get("head") or {}).get("sha")
        if current_head and current_head != run.get("head_sha"):
            print(
                "A new commit was pushed while waiting for CI; the fresh pull_request run covers it. Nothing to re-run."
            )
            return 0

        # Never wait for an in-flight run: the CODEOWNERS gate lives inside
        # the ci-gate job, which runs last in the workflow, so reviews
        # submitted before the run finishes are judged when it finishes.
        if run.get("status") in IN_FLIGHT_STATUSES:
            print(
                "The pull_request run is still in flight; its gate runs last "
                "and will judge with this review. Nothing to re-run."
            )
            return 0

        if run.get("conclusion") == "success" and not veto:
            print("The pull_request run is already green; nothing to re-run.")
            return 0

        jobs = _get_json(run["jobs_url"] + "?per_page=100", token).get("jobs", [])

        if veto:
            gate_job = next((j for j in jobs if j.get("name") == "ci-gate"), None)
            if run.get("conclusion") == "success":
                # Re-run just the ci-gate job (which contains the CODEOWNERS
                # gate) so the veto lands on the required check without
                # churning UT/E2E runners.
                try:
                    if gate_job is None:
                        try_rerun(lambda: rerun_run(repo, token, run["id"]))
                    else:
                        try_rerun(lambda: rerun_job(repo, token, gate_job["id"]))
                except urllib.error.HTTPError:
                    # Some job states cannot be re-run individually; a full
                    # run re-run always can.
                    try_rerun(lambda: rerun_run(repo, token, run["id"]))
            elif owner_gate_blocked(jobs):
                try_rerun(lambda: rerun_failed_jobs(repo, token, run["id"]))
        elif run.get("conclusion") == "success":
            print("The pull_request run is already green; nothing to re-run.")
        elif owner_gate_blocked(jobs):
            # The run failed on the gate alone: the approval arrived after it
            # finished, so re-running the failed jobs turns the required
            # check green in place.
            try_rerun(lambda: rerun_failed_jobs(repo, token, run["id"]))
            print(f"Re-running the gate jobs of run {run['id']} with the current reviews.")
        else:
            print("The pull_request run failed for code reasons a review cannot fix; leaving it untouched.")
        return 0
    except urllib.error.HTTPError as error:
        return fail("rerun-error", f"HTTP {error.code}")
    except Exception as error:  # noqa: BLE001 - keep the PR comment contract
        return fail("rerun-error", type(error).__name__)


if __name__ == "__main__":
    sys.exit(main())
