# Copyright (c) 2026 vLLM Ascend contributors.
# Licensed under the Apache License, Version 2.0.

"""Exercise the main2main auto-merge entry point with an in-memory GraphQL endpoint."""

import json
import runpy
import urllib.error
from http.client import IncompleteRead
from io import BytesIO
from unittest.mock import Mock

import main2main_automerge as automerge
import pytest


def response(payload, retry_after=None):
    body = BytesIO(json.dumps(payload).encode())
    body.headers = {"Retry-After": str(retry_after)} if retry_after else {}
    return body


def http_error(code, retry_after=None):
    body = response({}, retry_after)
    return urllib.error.HTTPError("https://api.github.com/graphql", code, "GitHub error", body.headers, body)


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
def delays(monkeypatch):
    waits = []
    monkeypatch.setattr("time.sleep", waits.append)
    return waits


@pytest.fixture
def run(monkeypatch, capsys, delays):
    monkeypatch.setenv("GITHUB_REPOSITORY", "owner/repo")
    monkeypatch.setenv("GITHUB_GRAPHQL_URL", "https://api.github.com/graphql")
    monkeypatch.setenv("GH_TOKEN", "download-token")
    monkeypatch.setenv("PAT_TOKEN", "merge-token")
    monkeypatch.setenv("PR_NUMBER", "42")
    monkeypatch.setenv("HEAD_SHA", "abc")

    def invoke(*responses):
        post = Mock(side_effect=[response(payload) if isinstance(payload, dict) else payload for payload in responses])
        monkeypatch.setattr("urllib.request.urlopen", post)
        runpy.run_path(automerge.__file__, run_name="__main__")
        requests = [call.args[0] for call in post.call_args_list]
        assert all(request.get_header("Authorization") == "Bearer merge-token" for request in requests)
        return [json.loads(request.data) for request in requests], capsys.readouterr().out

    return invoke


def live_pr(pr):
    return {"data": {"repository": {"pullRequest": pr}}}


def mutation_result(enabled=True):
    updated = {"autoMergeRequest": {"mergeMethod": "SQUASH"} if enabled else None}
    return {"data": {"enablePullRequestAutoMerge": {"pullRequest": updated}}}


@pytest.mark.parametrize("write_failure", [None, TimeoutError(), http_error(503), mutation_result(enabled=False)])
def test_main2main_label_authorizes_squash_for_the_tested_head(run, pr, write_failure):
    previous = [live_pr(pr), write_failure] if write_failure else []
    requests, log = run(*previous, live_pr(pr), mutation_result())
    query, mutation = requests[:2]
    assert requests == [query, mutation] * (2 if write_failure else 1)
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
@pytest.mark.parametrize("after_timeout", [False, True])
def test_live_pr_can_prevent_the_mutation(run, pr, change, after_timeout):
    previous = [live_pr(pr), TimeoutError()] if after_timeout else []
    requests, log = run(*previous, live_pr({**pr, **change}))
    assert len(requests) == len(previous) + 1
    assert requests[-1]["query"] == automerge.PR_QUERY
    assert "Skipping auto-merge" in log


def test_graphql_read_error_with_partial_data_prevents_write(run, pr):
    requests, log = run({**live_pr(pr), "errors": [{"type": "FORBIDDEN", "message": "Forbidden"}]})
    assert len(requests) == 1
    assert "::warning::" in log and "Forbidden" in log


def test_push_after_query_is_a_warning_without_retry(run, pr):
    requests, log = run(live_pr(pr), {"errors": [{"type": "UNPROCESSABLE", "message": "Head branch was modified"}]})
    assert len(requests) == 2
    assert "::warning::" in log and "Head branch was modified" in log
    assert "Enabled" not in log


@pytest.mark.parametrize("error", [http_error(code) for code in (400, 401, 403, 404, 422)] + [http_error(429, 61)])
def test_permanent_or_long_delay_stops_without_sleep(run, delays, error):
    requests, log = run(error)
    assert len(requests) == 1 and not delays
    assert "::warning::" in log


@pytest.mark.parametrize(
    ("failure", "delay"),
    [
        (IncompleteRead(b"partial"), 1),
        (BytesIO(b"invalid json"), 1),
        (http_error(502), 1),
        ({"errors": [{"message": "Something went wrong"}]}, 1),
        (http_error(403, 7), 7),
        (http_error(429, 7), 7),
        (response({"errors": [{"type": "RATE_LIMITED", "message": "Slow down"}]}, 7), 7),
    ],
)
def test_retry_read_before_enabling(run, pr, delays, failure, delay):
    requests, log = run(failure, live_pr(pr), mutation_result())
    assert [r["query"] for r in requests] == [automerge.PR_QUERY, automerge.PR_QUERY, automerge.ENABLE_MUTATION]
    assert delays == [delay]
    assert "Enabled SQUASH" in log


def test_read_and_write_failures_share_a_retry_limit(run, pr, delays):
    requests, log = run(TimeoutError(), live_pr(pr), ConnectionResetError(), http_error(502))
    assert len(requests) == 4
    assert delays == [1, 2]
    assert log.count("::warning::") == 1 and "Enabled" not in log
