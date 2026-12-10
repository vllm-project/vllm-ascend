#
# Copyright (c) 2026 vLLM Ascend contributors.
# Licensed under the Apache License, Version 2.0.
#
"""Unit tests for .github/workflows/scripts/refresh_ci_gate.py."""

import base64
import json
import subprocess
import urllib.error
from pathlib import Path

import pytest
import refresh_ci_gate as rerun  # noqa: E402  (path set in conftest.py)
import regex as re
import yaml

import refresh_ci_gate as rerun  # noqa: E402  (path set in conftest.py)

# Any label outside pr_test.yaml's run-enabling allowlist
# (ci-run, ready-precise, main2main, ready-a5, skip_ci) yields an
# "E2E (ignored label): <name>" run. The name itself is irrelevant to the
# prefix filter under test, so use a neutral one here.
IGNORED_LABEL_RUN_TITLE = "E2E (ignored label): some-unrelated-label"


class _Response:
    """Minimal context-manager response for the urllib call sites."""

    def __init__(self, data):
        self._data = data
        self.headers = {}

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False

    def read(self):
        return self._data


class _FakeGitHub:
    """In-memory GitHub API for the rerun call sites.

    ``post_status`` maps a rerun endpoint kind ("failed-jobs", "job-rerun",
    "run-rerun") to an HTTP status; the default 201 succeeds. POSTs are
    recorded in ``self.posts`` as (kind, url). ``files``/``codeowners``/
    ``head_sha`` back the ownership-filter endpoints; ``contents_status``
    simulates CODEOWNERS fetch failures.
    """

    def __init__(
        self,
        runs=(),
        jobs_by_run=None,
        post_status=None,
        files=None,
        codeowners="/vllm_ascend/quantization @alice\n",
        head_sha="abc123",
        contents_status=None,
    ):
        self.runs = list(runs)
        self.jobs_by_run = jobs_by_run or {}
        self.post_status = post_status or {}
        self.files = files if files is not None else ["vllm_ascend/quantization/moe.py"]
        self.codeowners = codeowners
        self.head_sha = head_sha
        self.contents_status = contents_status
        self.posts = []

    def _respond(self, obj):
        return _Response(json.dumps(obj).encode())

    def _kind(self, url):
        if "rerun-failed-jobs" in url:
            return "failed-jobs"
        if "/actions/jobs/" in url and url.rstrip("/").endswith("/rerun"):
            return "job-rerun"
        return "run-rerun"

    def install(self, monkeypatch):
        fake = self

        def urlopen(req, **_kw):
            url = req if isinstance(req, str) else req.full_url
            if not isinstance(req, str) and req.get_method() == "POST":
                kind = fake._kind(url)
                fake.posts.append((kind, url))
                status = fake.post_status.get(kind, 201)
                if status != 201:
                    raise urllib.error.HTTPError(url, status, "error", None, None)
                return _Response(b"")
            if "/actions/runs?head_sha=" in url:
                return fake._respond({"workflow_runs": fake.runs})
            for run_id, jobs in fake.jobs_by_run.items():
                if f"/actions/runs/{run_id}/jobs" in url:
                    return fake._respond({"jobs": jobs})
            if "/contents/.github/CODEOWNERS" in url:
                if fake.contents_status:
                    raise urllib.error.HTTPError(url, fake.contents_status, "error", None, None)
                payload = base64.b64encode(fake.codeowners.encode()).decode()
                return fake._respond({"content": payload})
            if "/pulls/1/files" in url:
                return fake._respond([{"filename": path} for path in fake.files])
            if "/pulls/1" in url:
                return fake._respond({"head": {"sha": fake.head_sha}})
            return fake._respond({})

        monkeypatch.setattr(urllib.request, "urlopen", urlopen)


@pytest.fixture
def rerun_env(monkeypatch, tmp_path):
    # REVIEW_STATE/REVIEW_ACTION use the real event payload casing (lowercase)
    # on purpose: main() must normalize before comparing against the
    # uppercase REST API states.
    for key, value in [
        ("GITHUB_REPOSITORY", "o/r"),
        ("HEAD_SHA", "abc123"),
        ("GH_TOKEN", "t0ken"),
        ("REVIEW_STATE", "approved"),
        ("REVIEW_ACTION", "submitted"),
        ("REVIEWER", "alice"),
        ("PR_NUMBER", "1"),
        ("PR_AUTHOR", "yangqi"),
        ("BASE_REF", "main"),
    ]:
        monkeypatch.setenv(key, value)
    monkeypatch.setenv("RUNNER_TEMP", str(tmp_path))
    return tmp_path


def job(name, conclusion):
    return {"name": name, "conclusion": conclusion, "id": 9000}


def green_jobs():
    return [
        job("pre-commit", "success"),
        job("select-tests", "skipped"),
        job("cpu-ut (vllm@x) / cpu-ut card-1", "success"),
        job("run-selected-tests (vllm@x) / a2-1 card-part", "skipped"),
    ]


def owner_blocked_jobs():
    # The pull_request run failed while the owner approval was still missing.
    # The CODEOWNERS gate lives inside ci-gate, so the gate-only failure
    # surfaces as a single ci-gate failure. This is the rescue case.
    return green_jobs() + [job("ci-gate", "failure")]


def run(conclusion="failure", run_id=100, status="completed"):
    return {
        "id": run_id,
        "name": "[CI] Fix a regression",
        "path": ".github/workflows/pr_test.yaml",
        "event": "pull_request",
        "status": status,
        "conclusion": conclusion,
        "created_at": "2026-11-17T00:00:00Z",
        "head_sha": "abc123",
        "jobs_url": f"https://api.github.com/repos/o/r/actions/runs/{run_id}/jobs",
    }


def workflow_jq(filename, step_id, variable):
    # The workflow files live next to scripts/, one level above this test dir.
    workflow = yaml.safe_load((Path(__file__).resolve().parents[2] / filename).read_text())
    script = next(
        step["run"] for job in workflow["jobs"].values() for step in job.get("steps", []) if step.get("id") == step_id
    )

    def assignment(name):
        match = re.search(
            rf"^\s*{name}=\$\((?:printf|echo)\b.*?\|\s*jq(?:\s+-\w+)*\s+'(.*?)'\)",
            script,
            re.MULTILINE | re.DOTALL,
        )
        assert match is not None, name
        return match.group(1)

    program = assignment(variable)
    if filename == "pr_run_command.yml":
        program = f"({assignment('RUNS')}) | ({program})"
    return program


@pytest.mark.parametrize(
    "filename,step_id,variable,status,expected",
    [
        ("pr_run_command.yml", "inflight", "ACTIVE", "in_progress", "1"),
        ("pr_run_command.yml", "inflight", "AWAITING", "action_required", "1"),
        ("pr_run_command.yml", "inflight", "LAST_CONCLUSION", "completed", "failure"),
        ("pr_rerun_command.yml", "rerun", "CANDIDATE_RUNS", "completed", "200|E2E|completed|failure|pull_request"),
        (
            "pr_ignore_owner_command.yml",
            "rerun",
            "RUN",
            "completed",
            '{"id":200,"status":"completed","conclusion":"failure"}',
        ),
    ],
)
def test_command_selectors_identify_runs_by_path(filename, step_id, variable, status, expected):
    old = run(conclusion="success")
    old["name"] = "[CI] Previous title"
    current = run(run_id=200, status=status)
    current.update(name="[CI] Current title", created_at="2026-11-18T00:00:00Z", updated_at="2026-11-18T00:00:00Z")
    ignored = run(conclusion="skipped", run_id=300)
    ignored.update(
        name=IGNORED_LABEL_RUN_TITLE,
        display_title=IGNORED_LABEL_RUN_TITLE,
        created_at="2026-11-19T00:00:00Z",
        updated_at="2026-11-19T00:00:00Z",
    )
    result = subprocess.run(
        ["jq", "-r", workflow_jq(filename, step_id, variable)],
        input=json.dumps({"workflow_runs": [old, current, ignored]}),
        capture_output=True,
        text=True,
        check=True,
    )
    if variable == "RUN":
        assert json.loads(result.stdout) == json.loads(expected)
    else:
        assert result.stdout.strip() == expected


def assert_refused(rerun_env, exit_code, substring):
    assert exit_code == 1
    reason = (rerun_env / "ci_gate_failure_reason.txt").read_text(encoding="utf-8")
    assert substring in reason


class TestApprovedReview:
    def test_newer_ignored_label_run_does_not_hide_failed_gate(self, rerun_env, monkeypatch):
        ignored = run(conclusion="success", run_id=101)
        ignored.update(display_title=IGNORED_LABEL_RUN_TITLE, created_at="2026-11-18T00:00:00Z")
        fake = _FakeGitHub(runs=[run(), ignored], jobs_by_run={100: owner_blocked_jobs()})
        fake.install(monkeypatch)
        assert rerun.main() == 0
        assert fake.posts == [("failed-jobs", "https://api.github.com/repos/o/r/actions/runs/100/rerun-failed-jobs")]

    def test_only_ignored_label_run_does_not_count_as_ci(self, rerun_env, monkeypatch):
        ignored = run(conclusion="success")
        ignored["display_title"] = IGNORED_LABEL_RUN_TITLE
        fake = _FakeGitHub(runs=[ignored])
        fake.install(monkeypatch)
        assert rerun.main() == 0
        assert fake.posts == []
        assert "no E2E run for" in (rerun_env / "ci_gate_failure_reason.txt").read_text(encoding="utf-8")

    def test_mixed_case_review_state_is_normalized(self, rerun_env, monkeypatch):
        # Real payloads are lowercase ("approved"); the script must normalize
        # before comparing against the uppercase REST API states.
        monkeypatch.setenv("REVIEW_STATE", "Approved")
        fake = _FakeGitHub(runs=[run()], jobs_by_run={100: owner_blocked_jobs()})
        fake.install(monkeypatch)
        assert rerun.main() == 0
        assert [kind for kind, _ in fake.posts] == ["failed-jobs"]

    def test_failed_owner_gate_is_rerun(self, rerun_env, monkeypatch):
        # The #22106 rescue: only the owner gate and its ci-gate dependent
        # failed, so re-running them turns the required check green in place.
        fake = _FakeGitHub(runs=[run()], jobs_by_run={100: owner_blocked_jobs()})
        fake.install(monkeypatch)
        assert rerun.main() == 0
        assert [kind for kind, _ in fake.posts] == ["failed-jobs"]

    def test_green_run_is_untouched(self, rerun_env, monkeypatch):
        jobs = green_jobs() + [job("ci-gate", "success")]
        fake = _FakeGitHub(runs=[run(conclusion="success")], jobs_by_run={100: jobs})
        fake.install(monkeypatch)
        assert rerun.main() == 0
        assert fake.posts == []

    def test_in_flight_run_is_noop(self, rerun_env, monkeypatch):
        # No waiting: the CODEOWNERS gate lives inside ci-gate, which runs
        # last in the workflow, so a review submitted mid-CI is judged when
        # the run finishes. The refresh job must stay fast.
        fake = _FakeGitHub(runs=[run(status="in_progress")], jobs_by_run={100: owner_blocked_jobs()})
        fake.install(monkeypatch)
        assert rerun.main() == 0
        assert fake.posts == []

    def test_code_failure_is_not_rerun(self, rerun_env, monkeypatch):
        jobs = green_jobs()[:0] + [
            job("pre-commit", "failure"),
            job("select-tests", "skipped"),
            job("ci-gate", "failure"),
        ]
        fake = _FakeGitHub(runs=[run()], jobs_by_run={100: jobs})
        fake.install(monkeypatch)
        assert rerun.main() == 0
        assert fake.posts == []

    def test_npu_test_failure_is_not_rerun(self, rerun_env, monkeypatch):
        # Re-running expensive NPU jobs for the same verdict is churn.
        jobs = green_jobs()[:3] + [
            job("run-selected-tests (vllm@x) / a2-1 card-part", "failure"),
            job("ci-gate", "failure"),
        ]
        fake = _FakeGitHub(runs=[run()], jobs_by_run={100: jobs})
        fake.install(monkeypatch)
        assert rerun.main() == 0
        assert fake.posts == []

    def test_rerun_conflict_is_tolerated(self, rerun_env, monkeypatch):
        fake = _FakeGitHub(runs=[run()], jobs_by_run={100: owner_blocked_jobs()}, post_status={"failed-jobs": 409})
        fake.install(monkeypatch)
        assert rerun.main() == 0

    def test_rerun_api_error_fails(self, rerun_env, monkeypatch):
        fake = _FakeGitHub(runs=[run()], jobs_by_run={100: owner_blocked_jobs()}, post_status={"failed-jobs": 500})
        fake.install(monkeypatch)
        assert_refused(rerun_env, rerun.main(), "Re-run it manually")

    def test_no_run_is_a_notice_not_a_failure(self, rerun_env, monkeypatch, capsys):
        # Review on a commit pushed without /run: expected flow, not a
        # malfunction. The run must stay green (exit 0, ::notice::) with the
        # fix carried only by the reason file the workflow ships to the PR
        # comment bot - a red run here reads as "the CI is broken" (the
        # motivating noise case).
        fake = _FakeGitHub(runs=[])
        fake.install(monkeypatch)
        assert rerun.main() == 0
        reason = (rerun_env / "ci_gate_failure_reason.txt").read_text(encoding="utf-8")
        assert "no E2E run for" in reason
        assert "/run" in reason
        assert "::notice::" in capsys.readouterr().out
        assert "::error::" not in capsys.readouterr().out

    def test_no_run_emits_step_outputs_for_the_comment_bot(self, rerun_env, monkeypatch):
        # The workflow's Package/Upload steps gate on these outputs to ship
        # the reason file even though the script exits 0.
        outputs = rerun_env / "github_output.txt"
        monkeypatch.setenv("GITHUB_OUTPUT", str(outputs))
        fake = _FakeGitHub(runs=[])
        fake.install(monkeypatch)
        assert rerun.main() == 0
        content = outputs.read_text(encoding="utf-8")
        assert "needs_comment=true" in content
        assert "gate_verdict=no-ci" in content


class TestVetoReview:
    def test_changes_requested_on_green_run_reruns_owner_job(self, rerun_env, monkeypatch):
        # A veto after everything went green must re-arm the gate: re-run the
        # owner job (plus its ci-gate dependent) without touching UT/E2E.
        monkeypatch.setenv("REVIEW_STATE", "CHANGES_REQUESTED")
        jobs = green_jobs() + [job("ci-gate", "success")]
        fake = _FakeGitHub(runs=[run(conclusion="success")], jobs_by_run={100: jobs})
        fake.install(monkeypatch)
        assert rerun.main() == 0
        assert [kind for kind, _ in fake.posts] == ["job-rerun"]

    def test_job_rerun_failure_falls_back_to_full_rerun(self, rerun_env, monkeypatch):
        monkeypatch.setenv("REVIEW_STATE", "CHANGES_REQUESTED")
        jobs = green_jobs() + [job("ci-gate", "success")]
        fake = _FakeGitHub(runs=[run(conclusion="success")], jobs_by_run={100: jobs}, post_status={"job-rerun": 422})
        fake.install(monkeypatch)
        assert rerun.main() == 0
        assert [kind for kind, _ in fake.posts] == ["job-rerun", "run-rerun"]

    def test_dismissed_review_reruns_owner_job(self, rerun_env, monkeypatch):
        monkeypatch.setenv("REVIEW_ACTION", "dismissed")
        monkeypatch.setenv("REVIEW_STATE", "APPROVED")
        jobs = green_jobs() + [job("ci-gate", "success")]
        fake = _FakeGitHub(runs=[run(conclusion="success")], jobs_by_run={100: jobs})
        fake.install(monkeypatch)
        assert rerun.main() == 0
        assert [kind for kind, _ in fake.posts] == ["job-rerun"]

    def test_changes_requested_on_failed_run_reruns_failed_jobs(self, rerun_env, monkeypatch):
        monkeypatch.setenv("REVIEW_STATE", "CHANGES_REQUESTED")
        fake = _FakeGitHub(runs=[run()], jobs_by_run={100: owner_blocked_jobs()})
        fake.install(monkeypatch)
        assert rerun.main() == 0
        assert [kind for kind, _ in fake.posts] == ["failed-jobs"]


class TestOwnershipFilter:
    def test_non_owner_review_is_noop(self, rerun_env, monkeypatch):
        # Reviews from people outside the changed files' owner pool can never
        # move the gate; widely-commented PRs must not churn the rerun.
        monkeypatch.setenv("REVIEWER", "randomguy")
        fake = _FakeGitHub(runs=[run()], jobs_by_run={100: owner_blocked_jobs()})
        fake.install(monkeypatch)
        assert rerun.main() == 0
        assert fake.posts == []

    def test_author_review_is_noop_even_when_author_is_owner(self, rerun_env, monkeypatch):
        # The gate never counts the PR author's own review, so theirs must
        # not fire a re-run even when they own the files.
        monkeypatch.setenv("PR_AUTHOR", "yangqi")
        monkeypatch.setenv("REVIEWER", "yangqi")
        fake = _FakeGitHub(
            runs=[run()],
            jobs_by_run={100: owner_blocked_jobs()},
            codeowners="/vllm_ascend/quantization @alice @yangqi\n",
        )
        fake.install(monkeypatch)
        assert rerun.main() == 0
        assert fake.posts == []

    def test_codeowners_fetch_failure_fails_open(self, rerun_env, monkeypatch):
        # A re-run is harmless; a wrongly suppressed rescue is not. If
        # ownership cannot be determined, proceed.
        fake = _FakeGitHub(runs=[run()], jobs_by_run={100: owner_blocked_jobs()}, contents_status=500)
        fake.install(monkeypatch)
        assert rerun.main() == 0
        assert [kind for kind, _ in fake.posts] == ["failed-jobs"]

    def test_push_while_waiting_skips_rerun(self, rerun_env, monkeypatch):
        # A push that lands while waiting re-runs everything on the new head;
        # re-running the stale head would only churn runners.
        fake = _FakeGitHub(runs=[run()], jobs_by_run={100: owner_blocked_jobs()}, head_sha="newsha")
        fake.install(monkeypatch)
        assert rerun.main() == 0
        assert fake.posts == []


class TestNoopsAndErrors:
    def test_commented_review_is_noop(self, rerun_env, monkeypatch):
        monkeypatch.setenv("REVIEW_STATE", "COMMENTED")
        fake = _FakeGitHub(runs=[run()], jobs_by_run={100: owner_blocked_jobs()})
        fake.install(monkeypatch)
        assert rerun.main() == 0
        assert fake.posts == []

    # The old test_no_ci_run_fails is gone: a review on a commit with no CI
    # run is now a green notice (see TestApprovedReview), not a red failure.


class TestHelpers:
    @pytest.mark.parametrize("name", ["E2E", "E2E: Fix a regression", "[CI] Fix a regression"])
    def test_latest_run_uses_workflow_path_instead_of_run_name(self, monkeypatch, name):
        eligible = run()
        eligible["name"] = name
        other = run(run_id=101)
        other.update(name="E2E", path=".github/workflows/other.yaml", created_at="2026-11-18T00:00:00Z")
        _FakeGitHub(runs=[eligible, other]).install(monkeypatch)
        assert rerun.latest_pull_request_run("o/r", "t0ken", "abc123") == eligible

    @pytest.mark.parametrize("status", ["queued", "in_progress", "completed", "action_required"])
    def test_latest_pull_request_run_ignores_unrelated_labels(self, monkeypatch, status):
        eligible = run()
        ignored = run(run_id=101, status=status)
        ignored.update(display_title=IGNORED_LABEL_RUN_TITLE, created_at="2026-11-18T00:00:00Z")
        _FakeGitHub(runs=[eligible, ignored]).install(monkeypatch)
        assert rerun.latest_pull_request_run("o/r", "t0ken", "abc123") == eligible

    @pytest.mark.parametrize(
        "name,expected",
        [
            ("pre-commit", True),
            ("select-tests", True),
            ("cpu-ut (vllm@x) / cpu-ut card-1", True),
            ("cpu-ut (vllm@x) / upload-coverage-to-obs", False),
            ("run-selected-tests (vllm@x) / a2-1 card-part", True),
            ("run-selected-tests-upstream (vllm@x) / e2e-upstream_pr", False),
            ("ci-gate", False),
        ],
    )
    def test_is_gate_job(self, name, expected):
        assert rerun.is_gate_job(name) is expected

    def test_owner_gate_blocked_requires_gate_failure(self):
        # A green run is not blocked, no matter what else happened.
        jobs = green_jobs() + [job("ci-gate", "success")]
        assert rerun.owner_gate_blocked(jobs) is False

    def test_owner_gate_blocked_on_gate_only_failure(self):
        # The CODEOWNERS gate lives inside ci-gate: its red check with every
        # code/test job green is exactly the rescue case.
        jobs = green_jobs() + [job("ci-gate", "failure")]
        assert rerun.owner_gate_blocked(jobs) is True

    def test_owner_gate_blocked_rejects_code_failure(self):
        jobs = green_jobs() + [job("pre-commit", "failure"), job("ci-gate", "failure")]
        assert rerun.owner_gate_blocked(jobs) is False

    def test_owner_gate_blocked_requires_ci_gate_job(self):
        # A run without a ci-gate job (e.g. an older workflow shape) must
        # never be re-run blindly.
        assert rerun.owner_gate_blocked(green_jobs()) is False
