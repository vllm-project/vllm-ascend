# Copyright (c) 2026 vLLM Ascend contributors.
# Licensed under the Apache License, Version 2.0.
"""Regression tests for the merge conflict workflow."""

import json
import urllib.error
from io import BytesIO
from unittest.mock import Mock

import merge_conflict_label as bot
import pytest


def snapshot(number, mergeable, labeled=False):
    return {
        "number": number,
        "id": f"PR_{number}",
        "state": "OPEN",
        "mergeable": mergeable,
        "labels": {"nodes": [{"name": bot.LABEL}] if labeled else []},
    }


def page(prs, cursor=None):
    return {
        "data": {
            "repository": {
                "label": {"id": "conflict-label"},
                "pullRequests": {
                    "nodes": prs,
                    "pageInfo": {"hasNextPage": cursor is not None, "endCursor": cursor},
                },
            }
        }
    }


def retry_page(prs):
    return {"data": {"repository": {"label": {"id": "conflict-label"}}, "nodes": prs}}


def success(prs):
    return {"data": {f"pr{pr['number']}": {"clientMutationId": None} for pr in prs}}


@pytest.fixture
def delays(monkeypatch):
    waits = []
    monkeypatch.setattr(bot.time, "sleep", waits.append)
    return waits


@pytest.fixture
def api(monkeypatch, delays):
    monkeypatch.setenv("GITHUB_REPOSITORY", "o/r")
    monkeypatch.setenv("GITHUB_EVENT_NAME", "push")
    monkeypatch.setenv("GITHUB_REF_NAME", "releases/v1")
    client = Mock()
    monkeypatch.setattr(bot.GitHub, "request", client)
    return client


@pytest.fixture
def pr_event(monkeypatch, tmp_path):
    event = tmp_path / "event.json"
    event.write_text('{"number": 42}')
    monkeypatch.setenv("GITHUB_EVENT_PATH", str(event))
    monkeypatch.setenv("GITHUB_EVENT_NAME", "pull_request_target")


def test_single_pr_logs_only_the_label_decision(monkeypatch, pr_event, capsys):
    monkeypatch.setenv("GITHUB_REPOSITORY", "o/r")
    monkeypatch.setenv("GH_TOKEN", "test-secret")
    pr = {
        "state": "open",
        "mergeable": False,
        "labels": [{"name": bot.LABEL}, {"name": "unrelated"}],
        "body": "中文\n::warning::example",
    }
    monkeypatch.setattr(bot.urllib.request, "urlopen", lambda *a, **kw: BytesIO(json.dumps(pr).encode()))
    bot.main()
    assert capsys.readouterr().out.strip() == "PR #42: CONFLICTING, merge-conflicts present, unchanged"


@pytest.mark.parametrize(
    "mergeable,labeled,expected",
    [
        (False, False, [("POST", "labels", {"labels": [bot.LABEL]}), ("POST", "comments", {"body": bot.COMMENT})]),
        (False, True, []),
        (True, True, [("DELETE", "labels/merge-conflicts")]),
        (True, False, []),
    ],
)
def test_pr_update_only_checks_itself(api, pr_event, mergeable, labeled, expected):
    api.return_value = {
        "state": "open",
        "mergeable": mergeable,
        "labels": [{"name": "ci-run"}] + ([{"name": bot.LABEL}] if labeled else []),
    }
    bot.main()
    assert api.call_args_list[0].args == ("GET", "repos/o/r/pulls/42")
    assert [c.args for c in api.call_args_list[1:]] == [
        (method, f"repos/o/r/issues/42/{path}", *body) for method, path, *body in expected
    ]


def test_unknown_pr_rechecks_rest_node_id_without_writing(api, pr_event, delays, capsys):
    api.side_effect = [
        {"state": "open", "mergeable": None, "id": 123, "node_id": "PR_42", "labels": []},
        retry_page([snapshot(42, "MERGEABLE")]),
    ]
    bot.main()
    assert "PR #42: UNKNOWN" in capsys.readouterr().out
    assert delays == [10]
    initial, recheck = api.call_args_list
    assert initial.args == ("GET", "repos/o/r/pulls/42")
    assert recheck.args[:2] == ("POST", "graphql")
    assert recheck.args[2]["variables"]["ids"] == ["PR_42"]


def test_unknown_does_not_block_later_pages_or_clear_existing_label(api, capsys):
    unresolved = snapshot(1, "UNKNOWN", labeled=True)
    stale = snapshot(3, "MERGEABLE", labeled=True)
    api.side_effect = [
        page([unresolved, snapshot(2, "MERGEABLE")], "next"),
        page([stale]),
        success([stale]),
        *[retry_page([unresolved]) for _ in bot.RETRY_DELAYS],
    ]
    bot.main()
    calls = [c.args for c in api.call_args_list]
    assert [(c[2]["variables"]["base"], c[2]["variables"]["after"]) for c in calls[:2]] == [
        ("releases/v1", None),
        ("releases/v1", "next"),
    ]
    assert "pr3: removeLabelsFromLabelable" in calls[2][2]["query"]
    assert [c[2]["variables"]["ids"] for c in calls[3:]] == [["PR_1"]] * len(bot.RETRY_DELAYS)
    log = capsys.readouterr().out
    assert log.splitlines()[:2] == ["Page 1: 2 PRs, 0 to update, 1 UNKNOWN", "Page 2: 1 PRs, 1 to update, 0 UNKNOWN"]
    assert "::warning::Mergeability still unknown for PRs [1]" in log


def test_retry_writes_resolved_conflict_directly_and_skips_closed_pr(api):
    conflict = snapshot(3, "CONFLICTING")
    api.side_effect = [
        page([snapshot(1, "CONFLICTING", True), snapshot(2, "UNKNOWN"), snapshot(3, "UNKNOWN")]),
        retry_page([{**snapshot(2, "CONFLICTING"), "state": "CLOSED"}, conflict]),
        success([conflict]),
        {},
    ]
    bot.main()
    calls = [c.args for c in api.call_args_list]
    assert calls[1][2]["variables"]["ids"] == ["PR_2", "PR_3"]
    assert calls[2][2]["variables"] == {"label": "conflict-label", "pr3": "PR_3"}
    assert calls[3] == ("POST", "repos/o/r/issues/3/comments", {"body": bot.COMMENT})


def test_read_failures_preserve_pending_prs_without_restarting_network_retries(api, delays, capsys):
    pending = [snapshot(i, "UNKNOWN") for i in range(1, 102)]
    stale = snapshot(101, "MERGEABLE", True)
    api.side_effect = [
        page(pending[:100], "second"),
        page(pending[100:], "third"),
        {"errors": [{"message": "Page unavailable"}]},
        *[TimeoutError() for _ in range(4)],
        retry_page([stale]),
        success([stale]),
    ]
    bot.main()
    assert delays == [10, 1, 2, 4]
    log = capsys.readouterr().out
    assert "GraphQL query failed" in log and "Could not recheck" in log
    assert "pr101: removeLabelsFromLabelable" in api.call_args.args[2]["query"]


def test_write_in_batches_of_twenty_without_requerying(api):
    prs = [snapshot(i, "MERGEABLE", True) for i in range(1, 22)]
    api.side_effect = [page(prs), success(prs[:20]), success(prs[20:])]
    bot.main()
    _, first, last = [c.args[2] for c in api.call_args_list]
    for write, group in [(first, prs[:20]), (last, prs[20:])]:
        assert write["query"].count("removeLabelsFromLabelable") == len(group)
        assert write["variables"] == {"label": "conflict-label", **{f"pr{p['number']}": p["id"] for p in group}}


@pytest.mark.parametrize("failure", [ConnectionResetError(), {"data": None, "errors": [{"message": "Unavailable"}]}])
def test_failed_batch_does_not_block_next_batch_or_page(api, capsys, failure, delays):
    prs = [snapshot(i, "MERGEABLE", True) for i in range(1, 23)]
    api.side_effect = [page(prs[:21], "next"), failure, success(prs[20:21]), page(prs[21:]), success(prs[21:])]
    bot.main()
    assert not delays
    assert sum("pr1" in c.args[2]["variables"] for c in api.call_args_list) == 1
    log = capsys.readouterr().out
    assert "::error::" in log
    assert "pr21: removeLabelsFromLabelable" in api.call_args_list[2].args[2]["query"]
    assert "pr22: removeLabelsFromLabelable" in api.call_args.args[2]["query"]


def test_failed_reminder_does_not_skip_other_results_in_batch(api, capsys, delays):
    prs = [snapshot(1, "CONFLICTING"), snapshot(2, "CONFLICTING"), snapshot(3, "MERGEABLE", True)]
    api.side_effect = [page(prs), success(prs), urllib.error.HTTPError("", 503, "Unavailable", {}, None), {}]
    bot.main()
    assert not delays
    assert [c.args[1] for c in api.call_args_list[2:]] == ["repos/o/r/issues/1/comments", "repos/o/r/issues/2/comments"]
    log = capsys.readouterr().out
    assert "::error::Failed to post conflict reminder on #1" in log


def test_partial_mutation_failure_only_notifies_successful_additions(api, capsys):
    prs = [snapshot(1, "CONFLICTING"), snapshot(2, "MERGEABLE", True), snapshot(3, "CONFLICTING")]
    result = success(prs)
    result["data"]["pr1"] = None
    result["errors"] = [{"path": ["pr1"], "message": "Forbidden"}]
    api.side_effect = [page(prs), result, {}]
    bot.main()
    mutation = api.call_args_list[1].args[2]["query"]
    assert "pr1: addLabelsToLabelable" in mutation
    assert "pr2: removeLabelsFromLabelable" in mutation
    assert "pr3: addLabelsToLabelable" in mutation
    assert api.call_args_list[2].args == ("POST", "repos/o/r/issues/3/comments", {"body": bot.COMMENT})
    log = capsys.readouterr().out
    assert "Failed to update merge-conflicts on #1" in log
    assert "PR #1: added" not in log
    assert "PR #2: removed merge-conflicts" in log
    assert "PR #3: added merge-conflicts" in log and "PR #3: posted conflict reminder" in log


@pytest.mark.parametrize(
    "method,code,failed", [("POST", 503, 1), ("POST", 404, 1), ("DELETE", 403, 1), ("DELETE", 404, 0)]
)
def test_single_write_is_attempted_once(api, pr_event, capsys, delays, method, code, failed):
    removing = method == "DELETE"
    pr = {"state": "open", "mergeable": removing, "labels": [{"name": bot.LABEL}] if removing else []}
    api.side_effect = [pr, urllib.error.HTTPError("", code, "Failed", {}, None)]
    bot.main()
    assert not delays
    assert [c.args[0] for c in api.call_args_list] == ["GET", method]
    log = capsys.readouterr().out
    assert log.count("::error::Failed to update merge-conflicts on #42") == failed


@pytest.mark.parametrize(
    "first_error", [urllib.error.URLError(ConnectionResetError()), json.JSONDecodeError("EOF", "{", 1)]
)
def test_read_retries_back_off(api, delays, first_error):
    api.side_effect = [
        first_error,
        TimeoutError(),
        urllib.error.HTTPError("", 503, "Unavailable", {}, None),
        page([snapshot(1, "MERGEABLE")]),
    ]
    bot.main()
    assert delays == [1, 2, 4]
    assert api.call_args_list == [api.call_args_list[0]] * 4


@pytest.mark.parametrize(
    "status,headers,expected_delays",
    [
        (403, {"Retry-After": "15"}, [15]),
        (429, {"Retry-After": "15"}, [15]),
        (429, {"X-RateLimit-Remaining": "0", "Retry-After": "15"}, []),
        (429, {}, [60]),
    ],
)
def test_pr_read_respects_rate_limit_and_stops_on_forbidden(
    api, pr_event, delays, capsys, status, headers, expected_delays
):
    api.side_effect = [
        urllib.error.HTTPError("", status, "Rate limited", headers, None),
        urllib.error.HTTPError("", 403, "Forbidden", {}, None),
    ]
    bot.main()
    assert delays == expected_delays
    assert api.call_count == 1 + len(expected_delays)
    log = capsys.readouterr().out
    assert "::error::" in log and ("Forbidden" if expected_delays else "Rate limited") in log
