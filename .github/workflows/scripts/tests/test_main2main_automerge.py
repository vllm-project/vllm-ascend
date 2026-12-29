# Copyright (c) 2026 vLLM Ascend contributors.
# Licensed under the Apache License, Version 2.0.

"""Exercise the main2main auto-merge entry point with an in-memory GraphQL endpoint."""

import json
import runpy
from io import BytesIO
from unittest.mock import Mock

import main2main_automerge as automerge
import pytest


@pytest.fixture
def pr():
    return {
        "id": "PR_42",
        "state": "OPEN",
        "isDraft": False,
        "baseRefName": "main",
        "headRefOid": "abc",
        "labels": {"nodes": [{"name": "main2main"}]},
        "autoMergeRequest": None,
        "mergeStateStatus": "BLOCKED",
    }


@pytest.fixture
def run(monkeypatch, capsys):
    monkeypatch.setenv("GITHUB_REPOSITORY", "owner/repo")
    monkeypatch.setenv("GITHUB_GRAPHQL_URL", "https://api.github.com/graphql")
    monkeypatch.setenv("AUTO_MERGE_TOKEN", "merge-token")
    monkeypatch.setenv("PR_NUMBER", "42")
    monkeypatch.setenv("HEAD_SHA", "abc")

    def invoke(*responses):
        post = Mock(side_effect=[BytesIO(json.dumps(payload).encode()) for payload in responses])
        monkeypatch.setattr("urllib.request.urlopen", post)
        runpy.run_path(automerge.__file__, run_name="__main__")
        requests = [call.args[0] for call in post.call_args_list]
        assert all(request.get_header("Authorization") == "Bearer merge-token" for request in requests)
        return [json.loads(request.data) for request in requests], capsys.readouterr().out

    return invoke


def live_pr(pr):
    return {"data": {"repository": {"pullRequest": pr}}}


def test_main2main_label_authorizes_squash_for_the_tested_head(run, pr):
    updated = {"autoMergeRequest": {"mergeMethod": "SQUASH"}}
    requests, log = run(live_pr(pr), {"data": {"enablePullRequestAutoMerge": {"pullRequest": updated}}})
    query, mutation = requests
    assert query["variables"] == {"owner": "owner", "repo": "repo", "number": 42}
    assert "enablePullRequestAutoMerge" in mutation["query"]
    assert "mergeMethod: SQUASH" in mutation["query"]
    assert "expectedHeadOid: $expectedHeadOid" in mutation["query"]
    assert mutation["variables"] == {"pullRequestId": "PR_42", "expectedHeadOid": "abc"}
    assert "Enabled SQUASH" in log


@pytest.mark.parametrize(
    "change",
    [
        {"state": "CLOSED"},
        {"state": "MERGED"},
        {"isDraft": True},
        {"baseRefName": "releases/v1"},
        {"headRefOid": "new-commit"},
        {"labels": {"nodes": [{"name": "ready-precise"}]}},
        {"autoMergeRequest": {"mergeMethod": "SQUASH"}},
        {"mergeStateStatus": "CLEAN"},
    ],
)
def test_live_pr_can_prevent_the_mutation(run, pr, change):
    requests, log = run(live_pr({**pr, **change}))
    assert len(requests) == 1
    assert "Skipping auto-merge" in log


def test_graphql_read_error_with_partial_data_prevents_write(run, pr):
    requests, log = run({**live_pr(pr), "errors": [{"message": "Forbidden"}]})
    assert len(requests) == 1
    assert "::warning::" in log and "Forbidden" in log


def test_push_after_query_is_a_warning_without_retry(run, pr):
    requests, log = run(live_pr(pr), {"errors": [{"message": "Head branch was modified"}]})
    assert len(requests) == 2
    assert "::warning::" in log and "Head branch was modified" in log
    assert "Enabled" not in log


def test_missing_auto_merge_confirmation_does_not_report_success(run, pr):
    updated = {"autoMergeRequest": None}
    _, log = run(live_pr(pr), {"data": {"enablePullRequestAutoMerge": {"pullRequest": updated}}})
    assert "::warning::" in log
    assert "Enabled" not in log
