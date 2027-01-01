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
"""Maintain the ``nightly-failure`` merge-gating label from nightly results.

Run by the ``Nightly Result Label`` bot (``bot_nightly_result_label.yaml``, a
``workflow_run`` trigger on the five PR-dispatchable nightly workflows, which
always executes in the base-repository context with a writable token). A
PR-triggered ``/nightly`` run is a pre-merge validation: once one has been
requested on a PR, a non-presmoke run that did not pass blocks merging until a
later one passes.

The label is read live by the ``ci-gate`` job in ``pr_test.yaml`` (the event
payload's label snapshot is stale after an in-place job re-run), so this
script owns the label lifecycle and re-runs that gate job to project the
label onto the required check:

- aggregate the newest non-presmoke run per watched workflow for the PR;
- block when any newest run concluded ``failure``, ``cancelled``,
  ``timed_out`` or ``startup_failure``;
- clear only when every workflow that ran for this PR has a newest ``success``
  and nothing is still in flight;
- keep the current state in every other case (no run yet, a non-success
  conclusion such as ``skipped``, or an in-flight run).

Every decisive verdict (``block`` or ``clear``) re-runs the gate job, not only
label changes: writing the label and re-running the job are separate API
calls, so a nudge lost to a transient API error, a cancelled bot run or a
concurrent re-run would otherwise leave a green gate under a blocking label
(or a red gate without one) with no later event willing to fix it - the label
matching the verdict says nothing about the check. Only the ``ci-gate`` job is
ever re-run: re-running failed jobs or the whole run would put the NPU suites
back on the queue. The ``ci-gate`` failure comment on the PR is produced by
the existing gate comment bot from the job's own failure reason; this script
never posts comments itself. A closed or merged PR is skipped entirely: there
is no merge gate left to protect.

Two cancellation cases need special care. A run superseded by a *newer run of
the same workflow and PR* is never the newest and therefore ignored: this is
the normal ``/nightly`` retry path, and presmoke runs also use a distinct
concurrency group so they cannot cancel a normal run. A run cancelled by the
scheduled drain (``drain_pr_runs=true``) *is* the newest PR run and would
otherwise block every PR that happened to be running at drain time; such a
cancellation carries no verdict, so it keeps the previous state instead of
blocking. The drain is identified from the ``Cancel PR nightly runs`` step of
the scheduled run's ``setup-vars`` job, never from the run's start time: that
step runs after ``parse-trigger`` (an NPU job that can queue for a long time),
so a PR run dispatched after the scheduled run started is drained just the
same. Daily subsets dispatch without ``drain_pr_runs`` and a manual dispatch
leaves the step skipped, so neither ever exempts a cancellation.

Environment inputs: ``GITHUB_REPOSITORY``, ``GH_TOKEN``, ``DISPLAY_TITLE``
(the triggering run's display title, which carries the PR number and the
``[presmoke]`` marker).

"""

import json
import os
import re
import sys
import time
import urllib.error
import urllib.parse
import urllib.request

API_ROOT = "https://api.github.com"

LABEL = "nightly-failure"
LABEL_COLOR = "d73a4a"
LABEL_DESCRIPTION = "A PR-triggered /nightly run failed, was cancelled, timed out, or failed to start."

FAILURE_CONCLUSIONS = frozenset({"failure", "cancelled", "timed_out", "startup_failure"})
IN_FLIGHT_STATUSES = frozenset({"queued", "requested", "waiting", "in_progress", "pending"})

# Workflow file -> display name, used to key and log the aggregate. Run
# identity itself comes from the display title, not from this table.
WORKFLOWS = (
    ("schedule_nightly_test_a2.yaml", "Nightly-A2"),
    ("schedule_nightly_test_a3.yaml", "Nightly-A3"),
    ("schedule_nightly_test_a3_560t.yaml", "Nightly-A3-560T"),
    ("schedule_nightly_test_a5.yaml", "Nightly-A5"),
    ("schedule_nightly_test_310p.yaml", "Nightly-310P"),
)

PR_TITLE_RE = re.compile(r"^Nightly-[A-Za-z0-9-]+ \(PR\) (\d+)(?: \[presmoke\])?$")
PRESMOKE_MARKER = "[presmoke]"
IGNORED_E2E_PREFIX = "E2E (ignored label): "
E2E_WORKFLOW_PATH = ".github/workflows/pr_test.yaml"
GATE_JOB_NAME = "ci-gate"
# The setup-vars step that force-cancels in-flight PR runs when the external
# scheduler dispatches a scheduled run (request_id empty, drain_pr_runs=true).
# A manual dispatch and a Daily subset dispatch leave this step skipped.
DRAIN_STEP_NAME = "Cancel PR nightly runs before scheduled test"

# Each API page holds 100 items. The nightly run list is paginated back only
# as far as the PR's creation (a run older than the PR cannot carry its
# number in the title). Both job-list consumers find their target on the
# first page (the E2E run's ci-gate job, and the scheduled run's drain step,
# which lives in its second job); the cap only guards a pathological run.
MAX_RUN_PAGES = 10
MAX_JOB_PAGES = 5
# The rerun POST is the one call whose failure leaves the required check
# stale, so it gets a few short retries. Nothing here ever waits for a CI
# result; the delay only smooths transient API errors.
NUDGE_ATTEMPTS = 3
NUDGE_RETRY_DELAY_SECONDS = 2


def github(path: str, token: str, method: str = "GET", payload=None):
    """Call the GitHub REST API; return ``(status, data, headers)``.

    HTTP error statuses are returned instead of raised so callers can treat
    expected ones (404 label, 409 in-flight re-run) as results.
    """
    if payload is not None:
        data = json.dumps(payload).encode("utf-8")
    elif method != "GET":
        data = b""
    else:
        data = None
    request = urllib.request.Request(
        f"{API_ROOT}{path}",
        method=method,
        data=data,
        headers={
            "Authorization": f"Bearer {token}",
            "Accept": "application/vnd.github+json",
            "Content-Type": "application/json",
            "X-GitHub-Api-Version": "2022-11-28",
        },
    )
    try:
        with urllib.request.urlopen(request, timeout=30) as response:
            body = response.read()
            return response.status, (json.loads(body) if body else None), response.headers
    except urllib.error.HTTPError as error:
        body = error.read()
        try:
            parsed = json.loads(body) if body else None
        except json.JSONDecodeError:
            parsed = None
        return error.code, parsed, error.headers


def parse_pr_number(title: str) -> int | None:
    """The PR number in a ``Nightly-* (PR) <n>`` display title, else None."""
    match = PR_TITLE_RE.match(title or "")
    return int(match.group(1)) if match else None


def select_pr_runs(runs: list, pr_number: int) -> list:
    """Runs for ``pr_number``, excluding presmoke (gating-exempt) runs."""
    selected = []
    for run in runs:
        title = run.get("display_title") or ""
        if PRESMOKE_MARKER in title:
            continue
        if parse_pr_number(title) != pr_number:
            continue
        selected.append(run)
    return selected


def latest_per_workflow(runs_by_workflow: dict) -> dict:
    """The newest run per workflow; a workflow without a run is omitted."""
    latest = {}
    for name, runs in runs_by_workflow.items():
        if not runs:
            continue
        newest = max(runs, key=lambda run: (run.get("created_at") or "", run.get("id") or 0))
        latest[name] = {**newest, "workflow": name}
    return latest


def drain_step_window(repo: str, token: str, run_id: int) -> tuple[str | None, tuple[str, str] | None]:
    """The execution window of the drain step of nightly run ``run_id``.

    Returns ``(error, window)``. ``window`` is ``(started_at,
    completed_at)`` of the ``Cancel PR nightly runs`` step - ``completed_at``
    is empty while the step is still running - or ``None`` when the run has
    no such step that executed: a manual dispatch and a Daily subset leave
    it skipped, so they never drain. ``error`` is set when the listing
    itself failed, so a transient API error is never mistaken for "this run
    did not drain" (which would turn a drain cancellation into a merge
    block).
    """
    page = 1
    while page <= MAX_JOB_PAGES:
        status, data, _ = github(
            f"/repos/{repo}/actions/runs/{run_id}/jobs?per_page=100&page={page}",
            token,
        )
        if status != 200:
            return f"listing jobs of run {run_id} (page {page}) returned HTTP {status}", None
        jobs = data.get("jobs", [])
        if not jobs:
            break
        for job in jobs:
            for step in job.get("steps") or []:
                if step.get("name") != DRAIN_STEP_NAME:
                    continue
                if not step.get("started_at"):
                    # Present but never executed: this dispatch did not opt
                    # into the drain, so it cancelled nothing.
                    return None, None
                return None, (step["started_at"], step.get("completed_at") or "")
        if len(jobs) < 100:
            break
        page += 1
    return None, None


def drain_cancelled(repo: str, token: str, runs: list, cancelled_run: dict) -> bool:
    """Whether the scheduled drain cancelled this cancelled PR run.

    The drain is not "a non-PR run was alive while this run was": the drain
    runs inside the scheduled run's ``setup-vars`` job, after
    ``parse-trigger`` (an NPU job that can queue for a long time), so a PR
    run dispatched after the scheduled run started is cancelled just the
    same, while a manual cancellation during the hours the scheduled run
    tests must not be exempted. The exemption is therefore keyed to the
    drain step itself: the cancelled run must have been alive while a step
    that actually executed was running - created before the step finished,
    finished after the step began. PR runs and Daily subsets never drain,
    so they are excluded without an API call.
    """
    created = cancelled_run.get("created_at") or ""
    finished = cancelled_run.get("updated_at") or ""
    if not created or not finished:
        return False
    for other in runs:
        if other.get("id") == cancelled_run.get("id"):
            continue
        title = other.get("display_title") or ""
        if "(PR)" in title or "(Daily)" in title:
            continue
        if (other.get("created_at") or "") > finished:
            # Created after this run was cancelled: its drain, if any,
            # happened too late to have cancelled it.
            continue
        error, window = drain_step_window(repo, token, other["id"])
        if error:
            raise RuntimeError(error)
        if window is None:
            continue
        began, ended = window
        if created <= (ended or finished) and began <= finished:
            return True
    return False


def decide(latest: dict) -> str:
    """Aggregate verdict: ``block``, ``clear`` or ``keep``."""
    if not latest:
        return "keep"
    if any(run.get("conclusion") in FAILURE_CONCLUSIONS and not run.get("drain_cancelled") for run in latest.values()):
        return "block"
    if any(run.get("drain_cancelled") or run.get("status") in IN_FLIGHT_STATUSES for run in latest.values()):
        return "keep"
    if all(run.get("conclusion") == "success" for run in latest.values()):
        return "clear"
    return "keep"


def ensure_label(repo: str, token: str) -> None:
    status, _, _ = github(f"/repos/{repo}/labels/{urllib.parse.quote(LABEL)}", token)
    if status == 200:
        return
    if status != 404:
        raise RuntimeError(f"reading label {LABEL!r} returned HTTP {status}")
    status, _, _ = github(
        f"/repos/{repo}/labels",
        token,
        method="POST",
        payload={"name": LABEL, "color": LABEL_COLOR, "description": LABEL_DESCRIPTION},
    )
    if status not in (201, 422):
        raise RuntimeError(f"creating label {LABEL!r} returned HTTP {status}")


def add_label(repo: str, token: str, pr_number: int) -> None:
    ensure_label(repo, token)
    status, _, _ = github(f"/repos/{repo}/issues/{pr_number}/labels", token, method="POST", payload={"labels": [LABEL]})
    if status not in (200, 201):
        raise RuntimeError(f"adding label {LABEL!r} returned HTTP {status}")
    print(f"added {LABEL!r} to PR {pr_number}")


def remove_label(repo: str, token: str, pr_number: int) -> None:
    status, _, _ = github(
        f"/repos/{repo}/issues/{pr_number}/labels/{urllib.parse.quote(LABEL)}", token, method="DELETE"
    )
    if status not in (200, 204, 404):
        raise RuntimeError(f"removing label {LABEL!r} returned HTTP {status}")
    print(f"removed {LABEL!r} from PR {pr_number}")


def workflow_runs(repo: str, token: str, workflow_file: str, created_before: str) -> list:
    """Runs of one nightly workflow, newest first, paginating backwards.

    ``created_before`` is the PR's ``created_at``: a run older than the PR
    cannot carry its number in the title, so pagination can stop once a page's
    oldest run predates it. Without pagination, other PRs' ``/nightly`` runs
    plus the daily scheduled runs can push this PR's runs past the first page
    and silently drop a failure from the aggregate.
    """
    workflow_id = urllib.parse.quote(workflow_file)
    runs = []
    page = 1
    while page <= MAX_RUN_PAGES:
        status, data, _ = github(
            f"/repos/{repo}/actions/workflows/{workflow_id}/runs?per_page=100&page={page}",
            token,
        )
        if status != 200:
            raise RuntimeError(f"listing {workflow_file} runs (page {page}) returned HTTP {status}")
        batch = data.get("workflow_runs", [])
        if not batch:
            break
        runs.extend(batch)
        if len(batch) < 100:
            break
        if created_before and (batch[-1].get("created_at") or "") < created_before:
            break
        page += 1
    return runs


def mentions_pr(run: dict, pr_number: int) -> bool:
    """Whether the run's ``pull_requests`` array names this PR.

    The array is unreliable and often empty for fork PR runs, so callers
    treat ``False`` as "unknown", never as proof the run is another PR's.
    """
    return any(item.get("number") == pr_number for item in run.get("pull_requests") or [])


def find_gate_job(repo: str, token: str, run_id: int) -> tuple[str | None, dict | None]:
    """The ``ci-gate`` job of E2E run ``run_id``, paginating the job list.

    Returns ``(error, job)``. ``error`` is set when the listing itself failed,
    so a transient API error is never mistaken for "this run has no gate job"
    (which would silently end the nudge instead of retrying it). ``(None,
    None)`` means the run genuinely has no such job.
    """
    page = 1
    while page <= MAX_JOB_PAGES:
        status, data, _ = github(
            f"/repos/{repo}/actions/runs/{run_id}/jobs?per_page=100&page={page}",
            token,
        )
        if status != 200:
            return f"listing jobs of E2E run {run_id} (page {page}) returned HTTP {status}", None
        jobs = data.get("jobs", [])
        if not jobs:
            break
        gate_job = next((job for job in jobs if job.get("name") == GATE_JOB_NAME), None)
        if gate_job is not None:
            return None, gate_job
        if len(jobs) < 100:
            break
        page += 1
    return None, None


def nudge_gate(repo: str, token: str, pull: dict) -> str | None:
    """Re-evaluate the gate for the PR head after the label changed.

    Returns an error string when the nudge could not be issued, else ``None``.

    Two gate generations are nudged:

    - the commit-status gate (ci_gate_status.py, RFC #26486): a
      ``ci-gate-evaluate`` dispatch makes the CI Gate Status bot re-derive
      the verdict from live state, which it also does on every suite
      completion, so the dispatch only shortens the window;
    - the old check-run gate (release branches on the frozen pr_test.yaml
      flow): the newest E2E run's ``ci-gate`` job is re-run, because it
      may have read the label just before it changed.

    When several PRs share the head SHA, the run belonging to this PR is
    preferred (fork PR runs carry an unreliable, often empty
    ``pull_requests`` array, so a plain head-SHA match remains the fallback).
    An E2E run still in flight projects the label through its own
    not-yet-finished gate job; a gate job that already finished is re-run,
    because it may have read the label just before it changed. A gate job
    still running when the label changed is beyond this nudge (GitHub
    refuses to re-run an unfinished job); the comment bot reconciles that
    residual window once the run finishes. Only that single job is ever
    re-run: re-running failed jobs or the whole run would put the NPU
    suites back on the queue, which the docs promise never happens.
    """
    head_sha = (pull.get("head") or {}).get("sha")
    if not head_sha:
        return "PR has no head SHA"
    pr_number = pull.get("number")

    base_ref = (pull.get("base") or {}).get("ref", "")
    # Route to the gate generation owned by the PR's base branch so frozen
    # release branches (e.g. releases/v0.34.0) do not spawn unused status-gate
    # runs and new-flow branches do not rerun check-run jobs.
    if base_ref:
        flow_status, _, _ = github(
            f"/repos/{repo}/contents/.github/workflows/bot_ci_gate_status.yaml?ref={base_ref}",
            token,
        )
        if flow_status == 200:
            dispatch_status, _, _ = github(
                f"/repos/{repo}/dispatches",
                token,
                method="POST",
                payload={
                    "event_type": "ci-gate-evaluate",
                    "client_payload": {
                        "pr_number": pr_number,
                        "head_sha": head_sha,
                        "base_ref": base_ref,
                    },
                },
            )
            if dispatch_status == 204:
                print("dispatched ci-gate-evaluate for the commit-status gate.")
                return None
            return f"dispatching ci-gate-evaluate returned HTTP {dispatch_status}"
        if flow_status != 404:
            return f"checking gate generation on {base_ref} returned HTTP {flow_status}"

    status, runs_data, _ = github(f"/repos/{repo}/actions/runs?head_sha={head_sha}&per_page=100", token)
    if status != 200:
        return f"could not list CI runs: HTTP {status}"
    candidates = [
        run
        for run in runs_data.get("workflow_runs", [])
        if run.get("path") == E2E_WORKFLOW_PATH
        and run.get("event") == "pull_request"
        and not (run.get("display_title") or "").startswith(IGNORED_E2E_PREFIX)
    ]
    if not candidates:
        print("no E2E pull_request run for the current head; nothing to nudge.")
        return None
    # The head SHA is shared by every PR whose branch points at this commit
    # (stacked PRs, one branch retargeted at several bases), so prefer the
    # run that belongs to this PR when the API says which one does.
    ours = [run for run in candidates if mentions_pr(run, pr_number)]
    run = max(ours or candidates, key=lambda item: (item.get("created_at") or "", item.get("id") or 0))

    error, gate_job = find_gate_job(repo, token, run["id"])
    if error:
        return error

    if run.get("status") in IN_FLIGHT_STATUSES:
        if gate_job is None or gate_job.get("status") in IN_FLIGHT_STATUSES:
            # A queued gate reads the live label when it starts. One already
            # running may have read the label just before it changed, and
            # GitHub refuses to re-run an unfinished job; that residual
            # window is repaired by the comment bot once the run finishes
            # (it re-runs this job when the nightly block is the only
            # failure left and the label is gone).
            print("the E2E run is still in flight; its ci-gate job runs last and will read the live label.")
            return None
        # The run is wrapping up, but its gate job already produced a
        # verdict - possibly right before the label changed above. Fall
        # through and re-run the finished job so that verdict cannot stay
        # stale; GitHub refusing a re-run of a job in an unfinished run is
        # an ordinary error the caller retries.
        print("the E2E run is finishing but its ci-gate job already ran; re-running it so it re-reads the label.")

    if gate_job is None:
        print(f"E2E run {run['id']} has no ci-gate job to re-run; the required check is left unchanged.")
        return None

    status, _, _ = github(f"/repos/{repo}/actions/jobs/{gate_job['id']}/rerun", token, method="POST")
    if status in (201, 202):
        print(f"re-ran the ci-gate job of E2E run {run['id']} (HTTP {status}).")
        return None
    if status == 409:
        print(f"the ci-gate job of E2E run {run['id']} is already being re-run (HTTP 409).")
        return None
    if status == 403:
        # The platforms of one /nightly can complete together, and every
        # decisive verdict re-runs this same job, so a concurrent re-run can
        # answer 403. Confirm the job really is running again before treating
        # that as an error; never fall back to re-running failed jobs or the
        # whole run.
        job_status, job, _ = github(f"/repos/{repo}/actions/jobs/{gate_job['id']}", token)
        if job_status == 200 and job.get("status") in IN_FLIGHT_STATUSES:
            print(f"the ci-gate job of E2E run {run['id']} is already re-running (HTTP 403).")
            return None
    return f"re-running the ci-gate job of E2E run {run['id']} returned HTTP {status}"


def main() -> int:
    repo = os.environ["GITHUB_REPOSITORY"]
    token = os.environ["GH_TOKEN"]
    title = os.environ.get("DISPLAY_TITLE", "")

    if PRESMOKE_MARKER in title:
        print("presmoke run; it neither sets nor clears the label.")
        return 0
    pr_number = parse_pr_number(title)
    if pr_number is None:
        print(f"not a PR-triggered nightly run ({title!r}); nothing to do.")
        return 0

    # The PR record anchors both the pagination bound for the nightly run
    # lists and the head SHA the gate job must be re-run on. Failing here
    # means nothing has been written yet, so the next completion retries
    # cleanly instead of leaving a half-applied verdict.
    status, pull, _ = github(f"/repos/{repo}/pulls/{pr_number}", token)
    if status != 200:
        raise RuntimeError(f"reading PR {pr_number} returned HTTP {status}")
    if pull.get("state") == "closed":
        # Closed and merged PRs alike: there is no merge gate left to
        # protect, so completions neither set nor clear the label.
        print(f"PR {pr_number} is closed or merged; nothing to gate. Leaving the label as it is.")
        return 0
    created_before = pull.get("created_at") or ""

    runs_by_workflow = {}
    all_runs_by_workflow = {}
    for workflow_file, name in WORKFLOWS:
        all_runs = workflow_runs(repo, token, workflow_file, created_before)
        all_runs_by_workflow[name] = all_runs
        runs_by_workflow[name] = select_pr_runs(all_runs, pr_number)

    latest = latest_per_workflow(runs_by_workflow)
    for name, run in latest.items():
        if run.get("conclusion") == "cancelled" and drain_cancelled(repo, token, all_runs_by_workflow[name], run):
            run["drain_cancelled"] = True

    summary = {name: (run.get("conclusion"), run.get("status")) for name, run in latest.items()}
    print(f"PR {pr_number}: newest runs per workflow: {summary}")
    action = decide(latest)
    print(f"aggregate verdict: {action}")
    if action == "keep":
        return 0

    status, labels, _ = github(f"/repos/{repo}/issues/{pr_number}/labels?per_page=100", token)
    if status != 200:
        raise RuntimeError(f"reading PR labels returned HTTP {status}")
    has_label = any(label.get("name") == LABEL for label in labels or [])

    if action == "block":
        if not has_label:
            add_label(repo, token, pr_number)
    elif has_label:
        remove_label(repo, token, pr_number)

    # Project every decisive verdict onto the required check, not only label
    # changes: the label write above and this check update are separate API
    # calls, and a nudge lost here (transient error, cancelled bot run,
    # concurrent re-run answered 403) leaves a green gate under a blocking
    # label - or a red gate without one - with no later event willing to fix
    # it, because "the label already matches" is not evidence that the check
    # does. The rerun POST itself is retried, never escalated.
    error = None
    for attempt in range(1, NUDGE_ATTEMPTS + 1):
        error = nudge_gate(repo, token, pull)
        if error is None:
            break
        print(f"nudge attempt {attempt}/{NUDGE_ATTEMPTS} failed: {error}")
        if attempt < NUDGE_ATTEMPTS:
            time.sleep(NUDGE_RETRY_DELAY_SECONDS)

    if error:
        print(f"::error::{error}")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
