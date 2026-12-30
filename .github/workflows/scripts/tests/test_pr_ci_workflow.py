#
# Copyright (c) 2026 vLLM Ascend contributors.
# Licensed under the Apache License, Version 2.0.
#
"""Check the PR CI entry point and exercise the inline status publisher."""

import json
import os
import subprocess
from pathlib import Path
from unittest.mock import patch

import pytest
import yaml


def load_workflow(filename):
    workflow = Path(__file__).resolve().parents[2] / filename
    # Preserve the Actions trigger key "on" as a string.
    return yaml.load(workflow.read_text(encoding="utf-8"), Loader=yaml.BaseLoader)


@pytest.fixture(scope="module")
def pr_ci():
    return load_workflow("pr_test.yaml")


def test_e2e_priority_comes_from_the_command_not_the_pr_matrix(pr_ci):
    e2e = load_workflow("pr_e2e_command.yml")
    for caller in (
        pr_ci["jobs"]["end-to-end-test"],
        pr_ci["jobs"]["end-to-end-test-upstream"],
        e2e["jobs"]["trigger-selected-tests"],
    ):
        assert caller["with"]["priority"] == "${{ github.event.client_payload.slash_command.priority || 5 }}"
    for filename, job in (
        ("_selected_tests.yaml", "selected-tests"),
        ("_selected_tests_upstream.yaml", "e2e-upstream_pr"),
    ):
        template = load_workflow(filename)
        assert template["on"]["workflow_call"]["inputs"]["priority"]["default"] == "5"
        # PR CI runs the selector from the PR checkout. It must not supply a
        # complete label array that could override the authorized priority.
        labels = template["jobs"][job]["runs-on"]
        expression = " ".join(labels) if isinstance(labels, list) else labels
        assert "inputs.priority" in expression
        assert "matrix.group.runs_on" not in expression


def test_only_push_can_preempt_pr_ci_before_authorization(pr_ci):
    cancel = load_workflow("pr_cancel_command.yml")
    branches = ["main", "releases/v*"]
    assert pr_ci["on"] == {
        "pull_request": {"types": ["opened", "reopened"], "branches": branches},
        "repository_dispatch": {"types": ["pr-ci-run"]},
    }
    assert cancel["on"] == {
        "pull_request": {"types": ["synchronize"], "branches": branches},
        "repository_dispatch": {"types": ["cancel-command"]},
    }
    assert pr_ci["concurrency"] == {
        "group": "pr-ci-${{ github.event.pull_request.number || github.event.client_payload.pull_request.number }}",
        "cancel-in-progress": "false",
    }
    # Workflow concurrency runs before the manual command's permission check.
    assert " ".join(cancel["concurrency"]["group"].split()) == (
        "${{ github.event_name == 'pull_request' && format('pr-ci-{0}', github.event.pull_request.number) "
        "|| format('pr-cancel-{0}', github.run_id) }}"
    )
    assert cancel["concurrency"]["cancel-in-progress"] == "${{ github.event_name == 'pull_request' }}"
    assert cancel["permissions"] == {}
    assert set(cancel["jobs"]) == {"cancel"}
    assert cancel["jobs"]["cancel"]["if"] == "github.event_name == 'repository_dispatch'"


@pytest.mark.parametrize("filename", ["bot_ci_gate_status.yaml", "post_fork_coverage_comment.yaml"])
def test_suite_consumers_subscribe_to_tests_only(pr_ci, filename):
    workflows = load_workflow(filename)["on"]["workflow_run"]["workflows"]
    assert pr_ci["name"] in workflows
    assert load_workflow("pr_cancel_command.yml")["name"] not in workflows


def test_auto_merge_only_after_publishing_main2main_success(pr_ci):
    steps = pr_ci["jobs"]["publish-suite-status"]["steps"]
    publish = next(i for i, step in enumerate(steps) if step.get("id") == "publish")
    enable = next(i for i, step in enumerate(steps) if "main2main_automerge.py" in step.get("run", ""))
    gate = next(i for i, step in enumerate(steps) if "ci-gate-evaluate" in step.get("run", ""))
    assert publish < enable < gate
    step = steps[enable]
    assert " ".join(step["if"].split()) == (
        "${{ !cancelled() && github.event_name == 'repository_dispatch' && "
        "needs.prepare.outputs.mode == 'main2main' && needs.prepare.outputs.base_ref == 'main' && "
        "steps.verdict.outputs.state == 'success' && steps.publish.outcome == 'success' }}"
    )
    assert step["env"]["HEAD_SHA"] == "${{ needs.prepare.outputs.head_sha }}"
    assert step["env"]["GH_TOKEN"] == "${{ secrets.GITHUB_TOKEN }}"
    assert step["env"]["PAT_TOKEN"] == "${{ secrets.PAT_TOKEN }}"
    assert step["continue-on-error"] == "true"
    # No token means no download or GitHub request, even on a successful suite.
    result = subprocess.run(
        ["bash", "-ec", step["run"]], env={"PAT_TOKEN": ""}, capture_output=True, text=True, check=True
    )
    assert "PAT_TOKEN is unset" in result.stdout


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
