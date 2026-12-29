#
# Copyright (c) 2026 vLLM Ascend contributors.
# Licensed under the Apache License, Version 2.0.
#
"""Check the PR CI entry point and exercise the inline status publisher."""

import json
import os
from pathlib import Path
from unittest.mock import patch

import pytest
import yaml


@pytest.fixture(scope="module")
def pr_ci():
    workflow = Path(__file__).resolve().parents[2] / "pr_test.yaml"
    # Preserve the Actions trigger key "on" as a string.
    return yaml.load(workflow.read_text(encoding="utf-8"), Loader=yaml.BaseLoader)


def test_synchronize_only_enters_workflow_concurrency(pr_ci):
    assert pr_ci["on"] == {
        "pull_request": {"types": ["opened", "reopened", "synchronize"], "branches": ["main", "releases/v*"]},
        "repository_dispatch": {"types": ["pr-ci-run"]},
    }
    assert pr_ci["concurrency"] == {
        "group": "pr-ci-${{ github.event.pull_request.number || github.event.client_payload.pull_request.number }}",
        "cancel-in-progress": "${{ github.event.action == 'synchronize' }}",
    }
    # A new independent job would bypass the cancellation-only guard.
    jobs = pr_ci["jobs"]
    assert [name for name, job in jobs.items() if not job.get("needs")] == ["prepare"]
    assert jobs["prepare"]["if"] == "github.event.action != 'synchronize'"


@pytest.fixture(scope="module")
def publish_steps(pr_ci):
    steps = pr_ci["jobs"]["publish-suite-status"]["steps"]
    return {
        step["id"]: step["run"].split("<<'PY'\n")[1].rsplit("\nPY", 1)[0]
        for step in steps
        if step.get("id") in ("verdict", "publish")
    }


@pytest.mark.parametrize(
    ("mode", "basic_missing", "results", "expected"),
    [
        ("basic", True, {}, [("ci-basic", "success")]),
        ("main2main", True, {}, [("ci-basic", "success"), ("ci-e2e-main2main", "success")]),
        (
            "main2main",
            True,
            {"E2E_RESULT": "failure"},
            [("ci-basic", "success"), ("ci-e2e-main2main", "failure")],
        ),
        (
            "main2main",
            True,
            {"PRE_COMMIT_RESULT": "failure", "SELECT_RESULT": "skipped", "E2E_RESULT": "skipped"},
            [("ci-basic", "failure"), ("ci-e2e-main2main", "failure")],
        ),
        (
            "main2main",
            False,
            {"UNIT_TEST_RESULT": "failure", "E2E_RESULT": "skipped"},
            [("ci-e2e-main2main", "failure")],
        ),
        ("main2main", False, {"HAS_TESTS": "false", "E2E_RESULT": "skipped"}, [("ci-e2e-main2main", "failure")]),
        ("e2e", True, {"UPSTREAM_RESULT": "failure"}, [("ci-basic", "success"), ("ci-e2e", "failure")]),
        ("e2e", False, {"UNIT_TEST_RESULT": "skipped"}, [("ci-e2e", "success")]),
    ],
)
def test_dispatch_publishes_each_missing_suite_once(publish_steps, tmp_path, mode, basic_missing, results, expected):
    output = tmp_path / "outputs"
    verdict_env = {
        "GITHUB_OUTPUT": str(output),
        "MODE": mode,
        "BASIC_MISSING": str(basic_missing).lower(),
        "PREPARE_RESULT": "success",
        "PRE_COMMIT_RESULT": "success" if basic_missing else "skipped",
        "SELECT_RESULT": "success",
        "HAS_UT": "true",
        "UNIT_TEST_RESULT": "success",
        "HAS_TESTS": "true",
        "E2E_RESULT": "success" if mode != "basic" else "skipped",
        "UPSTREAM_RESULT": "success" if mode == "e2e" else "skipped",
        **results,
    }
    with patch.dict(os.environ, verdict_env, clear=True):
        exec(publish_steps["verdict"], {})
    verdict = dict(line.split("=", 1) for line in output.read_text(encoding="utf-8").splitlines())
    publish_env = {
        "GITHUB_REPOSITORY": "o/r",
        "GITHUB_API_URL": "https://api.github.com",
        "GITHUB_SERVER_URL": "https://github.com",
        "GITHUB_RUN_ID": "123",
        "GH_TOKEN": "test-token",
        "SHA": "abc",
        "BASIC_STATE": verdict.get("basic_state", ""),
        "BASIC_DESCRIPTION": verdict.get("basic_description", ""),
        "STATUS_CONTEXT": verdict["status_context"],
        "STATE": verdict["state"],
        "DESCRIPTION": verdict["description"],
    }
    with patch.dict(os.environ, publish_env, clear=True), patch("urllib.request.urlopen") as post:
        exec(publish_steps["publish"], {})
    requests = [call.args[0] for call in post.call_args_list]
    assert all(request.full_url == "https://api.github.com/repos/o/r/statuses/abc" for request in requests)
    statuses = [json.loads(request.data) for request in requests]
    assert [(status["context"], status["state"]) for status in statuses] == expected
    assert all(status["target_url"] == "https://github.com/o/r/actions/runs/123" for status in statuses)
