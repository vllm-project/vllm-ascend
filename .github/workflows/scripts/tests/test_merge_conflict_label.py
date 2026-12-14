# Copyright (c) 2026 vLLM Ascend contributors.
# Licensed under the Apache License, Version 2.0.
"""Regression tests for the merge conflict workflow."""

import urllib.error
from collections import Counter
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
def api(monkeypatch):
    monkeypatch.setenv("GITHUB_REPOSITORY", "o/r")
    monkeypatch.setenv("GITHUB_EVENT_NAME", "push")
    monkeypatch.setenv("GITHUB_REF_NAME", "releases/v1")
    monkeypatch.setattr(bot.time, "sleep", lambda _: None)
    client = Mock()
    monkeypatch.setattr(bot, "github", client)
    return client


@pytest.mark.parametrize(
    "mergeable,labeled,expected",
    [
        (False, False, [("POST", "labels", {"labels": [bot.LABEL]}), ("POST", "comments", {"body": bot.COMMENT})]),
        (False, True, []),
        (True, True, [("DELETE", "labels/merge-conflicts")]),
        (True, False, []),
    ],
)
def test_pr_update_only_checks_itself(api, monkeypatch, tmp_path, capsys, mergeable, labeled, expected):
    event = tmp_path / "event.json"
    event.write_text('{"number": 42, "action": "synchronize"}')
    monkeypatch.setenv("GITHUB_EVENT_PATH", str(event))
    monkeypatch.setenv("GITHUB_EVENT_NAME", "pull_request_target")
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
    log = capsys.readouterr().out
    assert "pull_request_target.synchronize: checking o/r PR #42" in log
    if not expected:
        assert "No change needed" in log
        assert "scanned=1, added=0, removed=0, unknown=0" in log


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
    assert "Page 1: 2 PRs, mergeable=1, conflicting=0, unknown=1" in log
    assert "Page 2:" in log and "::warning::" in log
    assert "scanned=3, added=0, removed=1, unknown=1" in log


def test_retry_writes_resolved_conflict_directly_and_skips_closed_pr(api, capsys):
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
    assert "scanned=3, added=1, removed=0, unknown=0" in capsys.readouterr().out


def test_write_in_batches_of_twenty_without_requerying(api, capsys):
    prs = [snapshot(i, "MERGEABLE", True) for i in range(1, 22)]
    api.side_effect = [page(prs), success(prs[:20]), success(prs[20:])]
    bot.main()
    _, first, last = [c.args[2] for c in api.call_args_list]
    for write, group in [(first, prs[:20]), (last, prs[20:])]:
        assert write["query"].count("removeLabelsFromLabelable") == len(group)
        assert write["variables"] == {"label": "conflict-label", **{f"pr{p['number']}": p["id"] for p in group}}
    assert "scanned=21, added=0, removed=21, unknown=0" in capsys.readouterr().out


@pytest.mark.parametrize("failure", [ConnectionResetError(), {"data": None, "errors": [{"message": "Unavailable"}]}])
def test_failed_batch_does_not_block_next_batch_or_page(api, capsys, failure):
    prs = [snapshot(i, "MERGEABLE", True) for i in range(1, 23)]
    api.side_effect = [page(prs[:21], "next"), failure, success(prs[20:21]), page(prs[21:]), success(prs[21:])]
    with pytest.raises(SystemExit) as exc:
        bot.main()
    assert exc.value.code == 1
    log = capsys.readouterr().out
    assert "::error::" in log
    assert "Removed merge-conflicts from #21" in log and "Removed merge-conflicts from #22" in log
    assert "scanned=22, added=0, removed=2, unknown=0, labels_failed=20" in log


def test_failed_reminder_does_not_skip_other_results_in_batch(api, capsys):
    prs = [snapshot(1, "CONFLICTING"), snapshot(2, "CONFLICTING"), snapshot(3, "MERGEABLE", True)]
    api.side_effect = [page(prs), success(prs), urllib.error.HTTPError("", 503, "Unavailable", {}, None), {}]
    with pytest.raises(SystemExit) as exc:
        bot.main()
    assert exc.value.code == 1
    assert [c.args[1] for c in api.call_args_list[2:]] == ["repos/o/r/issues/1/comments", "repos/o/r/issues/2/comments"]
    log = capsys.readouterr().out
    assert "::error::Failed to post conflict reminder on #1" in log
    assert "added=2, removed=1, unknown=0, labels_failed=0, comments_failed=1" in log


def test_partial_mutation_failure_only_notifies_successful_additions(api, capsys):
    prs = [snapshot(1, "CONFLICTING"), snapshot(2, "MERGEABLE", True), snapshot(3, "CONFLICTING")]
    result = success(prs)
    result["data"]["pr1"] = None
    result["errors"] = [{"path": ["pr1"], "message": "Forbidden"}]
    api.side_effect = [page(prs), result, {}]
    with pytest.raises(SystemExit):
        bot.main()
    mutation = api.call_args_list[1].args[2]["query"]
    assert "pr1: addLabelsToLabelable" in mutation
    assert "pr2: removeLabelsFromLabelable" in mutation
    assert "pr3: addLabelsToLabelable" in mutation
    assert api.call_args_list[2].args == ("POST", "repos/o/r/issues/3/comments", {"body": bot.COMMENT})
    log = capsys.readouterr().out
    assert "Failed to update merge-conflicts on #1" in log
    assert "scanned=3, added=1, removed=1, unknown=0, labels_failed=1" in log


def test_concurrent_remove_does_not_hide_other_api_failures(api):
    pr = {"state": "open", "mergeable": True, "labels": [{"name": bot.LABEL}]}
    api.side_effect = [pr, urllib.error.HTTPError("", 404, "Already removed", {}, None)]
    changes = Counter()
    bot.reconcile("o/r", 1, changes)
    assert not changes
    api.side_effect = [pr, urllib.error.HTTPError("", 403, "Forbidden", {}, None)]
    with pytest.raises(urllib.error.HTTPError, match="Forbidden"):
        bot.reconcile("o/r", 1, changes)


def test_read_retries_back_off(api, monkeypatch):
    delays = []
    monkeypatch.setattr(bot.time, "sleep", delays.append)
    api.side_effect = [
        urllib.error.URLError(ConnectionResetError()),
        TimeoutError(),
        urllib.error.HTTPError("", 503, "Unavailable", {}, None),
        page([snapshot(1, "MERGEABLE")]),
    ]
    bot.main()
    assert delays == [1, 2, 4]
    assert api.call_args_list == [api.call_args_list[0]] * 4


def test_pr_read_respects_rate_limit_and_stops_on_forbidden(api, monkeypatch):
    delays = []
    monkeypatch.setattr(bot.time, "sleep", delays.append)
    api.side_effect = [
        urllib.error.HTTPError("", 429, "Too Many Requests", {"Retry-After": "15"}, None),
        urllib.error.HTTPError("", 403, "Forbidden", {}, None),
    ]
    with pytest.raises(urllib.error.HTTPError, match="Forbidden"):
        bot.reconcile("o/r", 1, Counter())
    assert delays == [15]
