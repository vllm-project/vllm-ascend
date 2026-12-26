# Copyright (c) 2026 vLLM Ascend contributors.
# Licensed under the Apache License, Version 2.0.
"""Test PR labeling workflows without contacting GitHub."""

import json
import shutil
import subprocess
import sys
import urllib.error
from io import BytesIO
from pathlib import Path
from unittest.mock import Mock, call

import pr_labeler as labeler
import pytest
import yaml

LABEL_RULES = Path(labeler.__file__).parents[2] / "labeler.yml"
AUTHOR = {"id": 10, "login": "contributor", "type": "User"}
REVIEWER = {"id": 11, "login": "reviewer", "type": "User"}
BOT = {"id": 12, "login": "github-actions[bot]", "type": "Bot"}
GEMINI = {"id": 13, "login": "gemini-code-assist[bot]", "type": "Bot"}


# =========================================================================================
# Shared helpers and CLI
# =========================================================================================


def pull(*labels, number=42, **fields):
    return {
        "number": number,
        "node_id": f"PR_{number}",
        "base": {"ref": "releases/v1"},
        "head": {"sha": "abc"},
        "state": "open",
        "author_association": "CONTRIBUTOR",
        "user": AUTHOR,
        "labels": [{"name": name, "node_id": f"{name}-id"} for name in labels],
        "draft": False,
        "mergeable": True,
        **fields,
    }


@pytest.fixture
def delays(monkeypatch):
    waits = []
    monkeypatch.setattr(labeler.time, "sleep", waits.append)
    return waits


@pytest.fixture
def api(monkeypatch, delays):
    monkeypatch.setattr(labeler.GitHub, "request", Mock())
    return labeler.GitHub("owner/repo", "token")


@pytest.fixture
def run_command(monkeypatch, tmp_path):
    monkeypatch.setenv("GITHUB_REPOSITORY", "owner/repo")
    monkeypatch.setenv("GH_TOKEN", "token")

    def run(*args, pr=None, action="opened"):
        if pr is not None:
            event = tmp_path / "event.json"
            event.write_text(json.dumps({"action": action, "pull_request": pr}))
            monkeypatch.setenv("GITHUB_EVENT_PATH", str(event))
            monkeypatch.setenv("GITHUB_EVENT_NAME", "pull_request_target")
        monkeypatch.setattr("sys.argv", ["pr_labeler.py", *args])
        labeler.main()

    return run


def rest_writes(api):
    return [c.args for c in api.request.call_args_list if c.args[0] != "GET" and c.args[1] != "graphql"]


def test_labeler_runs_as_standalone_script(tmp_path):
    script = shutil.copy(labeler.__file__, tmp_path)
    result = subprocess.run(
        [sys.executable, "-I", "-S", script, "--help"],
        capture_output=True,
        text=True,
        check=True,
    )
    assert "label-first-timer" in result.stdout
    assert "sync" in result.stdout


# =========================================================================================
# PR Create (label-first-timer)
# =========================================================================================


@pytest.mark.parametrize(
    "association,user,merged,expected",
    [
        ("NONE", AUTHOR, 0, True),
        ("NONE", AUTHOR, 1, False),
        ("FIRST_TIME_CONTRIBUTOR", AUTHOR, 1, False),
        ("CONTRIBUTOR", AUTHOR, 0, True),
        ("NONE", BOT, None, False),
        ("NONE", {**AUTHOR, "login": "builder[bot]"}, None, False),
        ("NONE", {**AUTHOR, "login": "somebot-code"}, 0, True),
    ],
)
def test_label_first_timer_uses_merged_pr_count_even_on_a_draft(api, run_command, association, user, merged, expected):
    pr = pull(author_association=association, user=user, draft=True)
    api.request.side_effect = [{"total_count": merged}, [], pull(head={"sha": "later"}), {}, None]
    run_command("label-first-timer", pr=pr)
    if merged is None:
        api.request.assert_not_called()
    assert rest_writes(api) == (
        [("POST", "issues/42/labels", {"labels": [labeler.FIRST_TIME_LABEL]})] if expected else []
    )


def test_first_use_handles_concurrent_label_creation(monkeypatch):
    api = labeler.GitHub("owner/repo", "token")
    pr = pull(author_association="FIRST_TIMER")
    responses = [
        BytesIO(b'{"total_count": 0}'),
        BytesIO(b"[]"),
        BytesIO(json.dumps(pr).encode()),
        urllib.error.HTTPError("url", 404, "Not Found", {}, None),
        urllib.error.HTTPError("url", 422, "Exists", {}, BytesIO(b'{"errors":[{"code":"already_exists"}]}')),
        BytesIO(),
    ]
    http = Mock(side_effect=responses)
    monkeypatch.setattr(labeler.urllib.request, "urlopen", http)
    labeler.label_first_timer(api, pr)
    create, apply = [c.args[0] for c in http.call_args_list if c.args[0].method == "POST"]
    assert create.full_url.endswith("/repos/owner/repo/labels")
    assert json.loads(create.data)["name"] == labeler.FIRST_TIME_LABEL
    assert apply.full_url.endswith("/issues/42/labels")
    assert json.loads(apply.data) == {"labels": [labeler.FIRST_TIME_LABEL]}


# =========================================================================================
# PR Labeler (sync)
# =========================================================================================


@pytest.fixture
def run_sync(monkeypatch, run_command):
    def sync(pr=None, action="synchronize"):
        if pr is None:
            monkeypatch.setenv("GITHUB_EVENT_NAME", "push")
            monkeypatch.setenv("GITHUB_REF_NAME", "releases/v1")
        else:
            # Conflict tests isolate their API calls. Path tests use run_command directly.
            monkeypatch.setattr(labeler, "path_label_targets", lambda api, pr: {})
        run_command("sync", pr=pr, action=action)

    return sync


def snapshot(number, mergeable, labeled=False, fast=False):
    labels = [{"name": labeler.CONFLICT_LABEL}] if labeled else []
    if fast:
        labels.append({"name": labeler.FAST_TRACK_LABEL})
    return {
        "number": number,
        "id": f"PR_{number}",
        "state": "OPEN",
        "mergeable": mergeable,
        "labels": {"nodes": labels},
    }


def pr_page(prs, cursor=None):
    return {
        "data": {
            "repository": {
                "label": {"id": "merge-conflicts-id"},
                "pullRequests": {
                    "nodes": prs,
                    "pageInfo": {"hasNextPage": cursor is not None, "endCursor": cursor},
                },
            }
        }
    }


def pr_nodes(prs):
    return {"data": {"repository": {"label": {"id": "merge-conflicts-id"}}, "nodes": prs}}


def mutation_success(prs):
    return {
        "data": {
            f"{'add' if pr['mergeable'] == 'CONFLICTING' else 'remove'}{pr['number']}": {"clientMutationId": None}
            for pr in prs
        }
    }


def path_page(*paths, cursor=None, total=None, head="abc"):
    return {
        "data": {
            "repository": {
                "rules": {"text": LABEL_RULES.read_text()},
                "pullRequest": {
                    "headRefOid": head,
                    "baseRefName": "releases/v1",
                    "changedFiles": len(paths) if total is None else total,
                    "files": {
                        "nodes": [{"path": path} for path in paths],
                        "pageInfo": {"hasNextPage": cursor is not None, "endCursor": cursor},
                    },
                },
            }
        }
    }


def test_standalone_path_rules_match_repository_yaml(tmp_path):
    # Only the test process has PyYAML. The runner downloads pr_labeler.py alone.
    script = shutil.copy(labeler.__file__, tmp_path)
    content = LABEL_RULES.read_text()
    code = """
import json, runpy, sys
rules = runpy.run_path(sys.argv[1])["path_rules"](sys.stdin.read())
print(json.dumps(rules))
"""
    result = subprocess.run(
        [sys.executable, "-I", "-S", "-c", code, script], input=content, capture_output=True, text=True, check=True
    )
    assert json.loads(result.stdout) == {
        name: rule[0]["changed-files"][0]["any-glob-to-any-file"] for name, rule in yaml.safe_load(content).items()
    }


@pytest.mark.parametrize(
    "path,expected",
    [
        ("README.md", {"documentation"}),
        ("docs/source/guide.rst", {"documentation"}),
        ("recipes", set()),
        ("recipes/demo/README.md", {"recipe", "documentation"}),
        (".github/workflows/test.yaml", {"ci/build"}),
        (".github/workflows/configs/test.yaml", set()),
        ("tests/unit/test_ops.py", {"module:tests"}),
        ("tools/check.py", {"module:tools"}),
        ("vllm_ascend/config.py", {"module:core"}),
        ("vllm_ascend/ops/triton/test.py", {"module:ops"}),
        ("vllm_ascend/quantization/test.py", {"module:quantization"}),
    ],
)
def test_repository_path_rules(api, path, expected):
    api.request.return_value = path_page(path)
    targets = labeler.path_label_targets(api, pull())
    assert {name for name, wanted in targets.items() if wanted} == expected


def test_sync_combines_path_changes_conflict_and_push_in_one_write(api, run_command):
    pr = snapshot(42, "CONFLICTING", fast=True)
    live = pull("documentation", "module:tests", "fast-track", "ready-precise", mergeable=False)
    second = path_page("README.md", total=2)
    del second["data"]["repository"]["rules"]
    api.request.side_effect = [
        pr_nodes([pr]),
        [],
        live,
        path_page("vllm_ascend/ops/foo.py", cursor="next", total=2),
        second,
        pull("module:ops", "module:tests")["labels"],
        {"data": {"add42": {}, "remove42": {}}},
        {},
    ]
    run_command("sync", pr=live, action="synchronize")
    calls = [c.args for c in api.request.call_args_list]
    assert calls[3][2]["variables"]["config"] == "refs/heads/releases/v1:.github/labeler.yml"
    assert calls[4][2]["variables"]["after"] == "next"
    assert calls[4][2]["variables"]["firstPage"] is False
    assert calls[6][2]["variables"] == {
        "add42": {"labelableId": "PR_42", "labelIds": ["merge-conflicts-id", "module:ops-id"]},
        "remove42": {"labelableId": "PR_42", "labelIds": ["fast-track-id", "module:tests-id"]},
    }
    assert calls[7:] == [("POST", "issues/42/comments", {"body": labeler.CONFLICT_REMINDER})]


def test_paths_sync_once_before_unknown_retry(api, run_command):
    api.request.side_effect = [
        pr_nodes([snapshot(42, "UNKNOWN")]),
        path_page("recipes/model.yaml"),
        pull("recipe")["labels"],
        {"data": {"add42": {}}},
        pr_nodes([snapshot(42, "MERGEABLE")]),
    ]
    run_command("sync", pr=pull(), action="reopened")
    calls = [c.args for c in api.request.call_args_list]
    assert calls[3][2]["variables"] == {"add42": {"labelableId": "PR_42", "labelIds": ["recipe-id"]}}
    assert [c[2]["query"] for c in calls[4:]] == [labeler.PRS_BY_ID]


def test_base_rules_only_manage_configured_labels(api, run_command):
    pr = snapshot(42, "MERGEABLE")
    pr["labels"]["nodes"] = [{"name": "recipe"}, {"name": "docs"}]
    page = path_page("src/main.py")
    page["data"]["repository"]["rules"]["text"] = """docs:
  - changed-files:
      - any-glob-to-any-file:
          - '**/*.md'
"""
    api.request.side_effect = [pr_nodes([pr]), page, pull("recipe", "docs")["labels"], {"data": {"remove42": {}}}]
    run_command("sync", pr=pull())
    assert api.request.call_args.args[2]["variables"] == {"remove42": {"labelableId": "PR_42", "labelIds": ["docs-id"]}}


def test_missing_label_ids_do_not_block_other_updates(api, run_command, capsys):
    snapshot_data = pr_nodes([snapshot(42, "CONFLICTING")])
    snapshot_data["data"]["repository"]["label"] = None
    api.request.side_effect = [
        snapshot_data,
        path_page("recipes/model/README.md"),
        pull("documentation")["labels"],
        {"data": {"add42": {}}},
    ]
    run_command("sync", pr=pull())
    assert api.request.call_args.args[2]["variables"] == {
        "add42": {"labelableId": "PR_42", "labelIds": ["documentation-id"]}
    }
    log = capsys.readouterr().out
    assert "Missing label merge-conflicts" in log and "Missing repository labels: ['recipe']" in log


@pytest.mark.parametrize("failure", ["absent", "invalid", "unsupported", "incomplete", "new_head", "query_error"])
def test_path_read_failure_still_syncs_conflict_and_fast_track(api, run_command, failure, capsys):
    pr = snapshot(42, "MERGEABLE", labeled=True, fast=True)
    pr["labels"]["nodes"].append({"name": "documentation"})
    live = pull("documentation", "merge-conflicts", "fast-track")
    page = path_page("src/foo.py")
    repo = page["data"]["repository"]
    if failure == "absent":
        repo["rules"] = None
    elif failure == "invalid":
        repo["rules"]["text"] = "documentation: ["
    elif failure == "unsupported":
        # Even valid earlier rules must not be applied if a later condition is unsupported.
        repo["rules"]["text"] += "    base-branch: main\n"
    elif failure == "incomplete":
        repo["pullRequest"]["changedFiles"] = 2
    elif failure == "new_head":
        repo["pullRequest"]["headRefOid"] = "new"
    else:
        page = {"errors": [{"message": "Could not load files"}]}
    api.request.side_effect = [pr_nodes([pr]), [], live, page, mutation_success([pr])]
    run_command("sync", pr=live, action="synchronize")
    assert api.request.call_args.args[2]["variables"] == {
        "remove42": {"labelableId": "PR_42", "labelIds": ["fast-track-id", "merge-conflicts-id"]}
    }
    assert "Could not sync path labels" in capsys.readouterr().out


def test_single_pr_logs_only_the_label_decision(monkeypatch, run_sync, capsys):
    pr = snapshot(42, "CONFLICTING", labeled=True)
    pr["labels"]["nodes"].append({"name": "中文\n::warning::example"})
    monkeypatch.setattr(
        labeler.urllib.request, "urlopen", lambda *a, **kw: BytesIO(json.dumps(pr_nodes([pr])).encode())
    )
    run_sync(pull("fast-track"))
    assert capsys.readouterr().out.strip() == "PR #42: checked 1, 0 to update, 0 UNKNOWN"


@pytest.mark.parametrize(
    "mergeable,labeled,action",
    [
        ("CONFLICTING", False, "add"),
        ("CONFLICTING", True, None),
        ("MERGEABLE", True, "remove"),
        ("MERGEABLE", False, None),
    ],
)
def test_pr_update_only_checks_itself(api, run_sync, mergeable, labeled, action):
    pr = snapshot(42, mergeable, labeled)
    api.request.side_effect = [pr_nodes([pr]), mutation_success([pr]), {}]
    run_sync(pull("fast-track"))
    calls = [c.args for c in api.request.call_args_list]
    assert calls[0][2]["variables"]["ids"] == ["PR_42"]
    if action is None:
        assert len(calls) == 1
        return
    assert calls[1][2]["variables"] == {f"{action}42": {"labelableId": "PR_42", "labelIds": ["merge-conflicts-id"]}}
    assert calls[2:] == (
        [("POST", "issues/42/comments", {"body": labeler.CONFLICT_REMINDER})] if action == "add" else []
    )


def test_unknown_pr_rechecks_only_its_node_id(api, run_sync, delays):
    api.request.side_effect = [pr_nodes([snapshot(42, status)]) for status in ("UNKNOWN", "MERGEABLE")]
    run_sync(pull("fast-track"))
    assert delays == [10]
    assert [c.args[2]["variables"]["ids"] for c in api.request.call_args_list] == [["PR_42"], ["PR_42"]]


def test_unknown_does_not_block_later_pages_or_clear_existing_label(api, run_sync, capsys):
    unresolved = snapshot(1, "UNKNOWN", labeled=True)
    stale = snapshot(3, "MERGEABLE", labeled=True)
    api.request.side_effect = [
        pr_page([unresolved, snapshot(2, "MERGEABLE")], "next"),
        pr_page([stale]),
        mutation_success([stale]),
        *[pr_nodes([unresolved]) for _ in labeler.MERGEABILITY_RETRY_DELAYS],
    ]
    run_sync()
    calls = [c.args for c in api.request.call_args_list]
    assert [(c[2]["variables"]["base"], c[2]["variables"]["after"]) for c in calls[:2]] == [
        ("releases/v1", None),
        ("releases/v1", "next"),
    ]
    assert "remove3: removeLabelsFromLabelable" in calls[2][2]["query"]
    assert [c[2]["variables"]["ids"] for c in calls[3:]] == [["PR_1"]] * len(labeler.MERGEABILITY_RETRY_DELAYS)
    log = capsys.readouterr().out
    assert "Page 1: checked 2, 0 to update, 1 UNKNOWN" in log
    assert "Page 2: checked 1, 1 to update, 0 UNKNOWN" in log
    assert "::warning::Mergeability still unknown for PRs [1]" in log


def test_retry_batches_fast_track_removal_with_new_conflict_and_skips_closed_pr(api, run_sync):
    conflict = snapshot(3, "CONFLICTING", fast=True)
    existing = snapshot(1, "CONFLICTING", labeled=True, fast=True)
    closed = {**snapshot(2, "CONFLICTING", fast=True), "state": "CLOSED"}
    api.request.side_effect = [
        pr_page([existing, snapshot(2, "UNKNOWN"), snapshot(3, "UNKNOWN"), snapshot(4, "CONFLICTING", labeled=True)]),
        [],
        pull("fast-track", "merge-conflicts", number=1, mergeable=False),
        {"data": {"remove1": {}}},
        pr_nodes([closed, conflict]),
        [],
        pull("fast-track", number=3, mergeable=False),
        {"data": {"remove3": {}, "add3": {}}},
        {},
    ]
    run_sync()
    calls = [c.args for c in api.request.call_args_list]
    assert calls[3][2]["variables"] == {"remove1": {"labelableId": "PR_1", "labelIds": ["fast-track-id"]}}
    assert calls[4][2]["variables"]["ids"] == ["PR_2", "PR_3"]
    assert calls[7][2]["variables"] == {
        "add3": {"labelableId": "PR_3", "labelIds": ["merge-conflicts-id"]},
        "remove3": {"labelableId": "PR_3", "labelIds": ["fast-track-id"]},
    }
    assert calls[8] == ("POST", "issues/3/comments", {"body": labeler.CONFLICT_REMINDER})


@pytest.mark.parametrize(
    "status,live,expected",
    [
        ("UNKNOWN", pull("fast-track", mergeable=None), ["fast-track-id"]),
        ("MERGEABLE", pull("fast-track"), ["fast-track-id"]),
        ("MERGEABLE", pull("fast-track", "merge-conflicts"), ["fast-track-id", "merge-conflicts-id"]),
        ("MERGEABLE", pull("fast-track", head={"sha": "newer"}), []),
        ("MERGEABLE", pull("fast-track", state="closed"), []),
        ("MERGEABLE", pull(), []),
    ],
)
def test_push_clears_only_the_matching_head_before_retries(api, run_sync, status, live, expected):
    pr = snapshot(42, status, labeled=labeler.CONFLICT_LABEL in labeler.label_names(live), fast=True)
    api.request.side_effect = [
        pr_nodes([pr]),
        [],
        live,
        {"data": {"remove42": {}}},
        pr_nodes([snapshot(42, "MERGEABLE")]),
    ]
    run_sync(pull("fast-track"))
    calls = [c.args for c in api.request.call_args_list]
    if not expected:
        assert len(calls) == 3
        return
    assert calls[3][2]["variables"] == {"remove42": {"labelableId": "PR_42", "labelIds": expected}}
    if status == "UNKNOWN":
        assert calls[4][2]["variables"]["ids"] == ["PR_42"]


def test_push_still_clears_fast_track_when_conflict_query_fails(api, run_sync, delays):
    api.request.side_effect = [
        {"errors": [{"message": "Query failed"}]},
        TimeoutError(),
        [],
        pull("fast-track", mergeable=None),
        None,
    ]
    run_sync(pull("fast-track"))
    assert delays == [1]
    assert api.request.call_args.args == ("DELETE", "issues/42/labels/fast-track")


def test_push_preserves_fast_track_granted_after_the_event(api, run_sync):
    api.request.side_effect = [pr_nodes([snapshot(42, "MERGEABLE", fast=True)])]
    run_sync(pull())
    assert [c.args[2]["query"] for c in api.request.call_args_list] == [labeler.PRS_BY_ID]


def test_scan_rechecks_conflicts_and_respects_manual_labels(api, run_sync):
    manual = {"event": "labeled", "label": {"name": "fast-track"}, "actor": REVIEWER}
    api.request.side_effect = [
        pr_page([snapshot(n, "CONFLICTING", fast=True) for n in (1, 2, 3)]),
        [],
        pull("fast-track", number=1),
        [manual],
        urllib.error.HTTPError("", 403, "Forbidden", {}, None),
        {"data": {"add2": {}, "add3": {}}},
        {},
        {},
    ]
    run_sync()
    mutations = [
        c.args[2] for c in api.request.call_args_list if c.args[1] == "graphql" and "mutation" in c.args[2]["query"]
    ]
    assert len(mutations) == 1
    assert mutations[0]["variables"] == {
        f"add{n}": {"labelableId": f"PR_{n}", "labelIds": ["merge-conflicts-id"]} for n in (2, 3)
    }


@pytest.mark.parametrize("failed", ["add42", "remove42"])
def test_push_and_conflict_share_one_write_and_only_confirmed_additions_notify(api, run_sync, failed):
    result = {"data": {"add42": {}, "remove42": {}, failed: None}, "errors": [{"path": [failed]}]}
    api.request.side_effect = [
        pr_nodes([snapshot(42, "CONFLICTING", fast=True)]),
        [],
        pull("fast-track", mergeable=False),
        result,
        {},
    ]
    run_sync(pull("fast-track"))
    calls = [c.args for c in api.request.call_args_list]
    assert calls[3][2]["variables"] == {
        "add42": {"labelableId": "PR_42", "labelIds": ["merge-conflicts-id"]},
        "remove42": {"labelableId": "PR_42", "labelIds": ["fast-track-id"]},
    }
    assert [c[1] for c in calls[4:]] == ([] if failed == "add42" else ["issues/42/comments"])


def test_read_failures_preserve_pending_prs_without_restarting_network_retries(api, run_sync, delays, capsys):
    pending = [snapshot(i, "UNKNOWN") for i in range(1, 102)]
    stale = snapshot(101, "MERGEABLE", True)
    api.request.side_effect = [
        pr_page(pending[:100], "second"),
        pr_page(pending[100:], "third"),
        {"errors": [{"message": "Page unavailable"}]},
        *[TimeoutError() for _ in range(4)],
        pr_nodes([stale]),
        mutation_success([stale]),
    ]
    run_sync()
    assert delays == [10, 1, 2, 4]
    log = capsys.readouterr().out
    assert "GraphQL query failed" in log and "Could not recheck" in log
    assert "remove101: removeLabelsFromLabelable" in api.request.call_args.args[2]["query"]


def test_write_in_batches_of_ten_without_requerying(api, run_sync):
    prs = [snapshot(i, "MERGEABLE", True) for i in range(1, 12)]
    api.request.side_effect = [pr_page(prs), mutation_success(prs[:10]), mutation_success(prs[10:])]
    run_sync()
    _, first, last = [c.args[2] for c in api.request.call_args_list]
    for write, group in [(first, prs[:10]), (last, prs[10:])]:
        assert write["query"].count("removeLabelsFromLabelable") == len(group)
        assert write["variables"] == {
            f"remove{p['number']}": {"labelableId": p["id"], "labelIds": ["merge-conflicts-id"]} for p in group
        }


@pytest.mark.parametrize("failure", [ConnectionResetError(), {"data": None, "errors": [{"message": "Unavailable"}]}])
def test_failed_batch_does_not_block_next_batch_or_page(api, run_sync, capsys, failure, delays):
    prs = [snapshot(i, "MERGEABLE", True) for i in range(1, 13)]
    api.request.side_effect = [
        pr_page(prs[:11], "next"),
        failure,
        mutation_success(prs[10:11]),
        pr_page(prs[11:]),
        mutation_success(prs[11:]),
    ]
    run_sync()
    assert not delays
    assert sum("remove1" in c.args[2]["variables"] for c in api.request.call_args_list) == 1
    log = capsys.readouterr().out
    assert "::error::" in log
    assert "remove11: removeLabelsFromLabelable" in api.request.call_args_list[2].args[2]["query"]
    assert "remove12: removeLabelsFromLabelable" in api.request.call_args.args[2]["query"]


def test_failed_reminder_does_not_skip_other_results_in_batch(api, run_sync, capsys, delays):
    prs = [snapshot(1, "CONFLICTING"), snapshot(2, "CONFLICTING"), snapshot(3, "MERGEABLE", True)]
    api.request.side_effect = [
        pr_page(prs),
        mutation_success(prs),
        urllib.error.HTTPError("", 503, "Unavailable", {}, None),
        {},
    ]
    run_sync()
    assert not delays
    assert [c.args[1] for c in api.request.call_args_list[2:]] == ["issues/1/comments", "issues/2/comments"]
    log = capsys.readouterr().out
    assert "::error::Failed to post conflict reminder on #1" in log


def test_partial_mutation_failure_only_notifies_successful_additions(api, run_sync, capsys):
    prs = [snapshot(1, "CONFLICTING"), snapshot(2, "MERGEABLE", True), snapshot(3, "CONFLICTING")]
    result = mutation_success(prs)
    result["data"]["add1"] = None
    result["errors"] = [{"path": ["add1"], "message": "Forbidden"}]
    api.request.side_effect = [pr_page(prs), result, {}]
    run_sync()
    mutation = api.request.call_args_list[1].args[2]["query"]
    assert "add1: addLabelsToLabelable" in mutation
    assert "remove2: removeLabelsFromLabelable" in mutation
    assert "add3: addLabelsToLabelable" in mutation
    assert api.request.call_args_list[2].args == ("POST", "issues/3/comments", {"body": labeler.CONFLICT_REMINDER})
    log = capsys.readouterr().out
    assert "Failed to update merge-conflicts on #1" in log
    assert "PR #1: added" not in log
    assert "PR #2: removed merge-conflicts" in log
    assert "PR #3: added merge-conflicts" in log and "PR #3: posted conflict reminder" in log


def test_single_write_is_attempted_once(api, run_sync, capsys, delays):
    api.request.side_effect = [
        pr_nodes([snapshot(42, "CONFLICTING")]),
        urllib.error.HTTPError("", 503, "Failed", {}, None),
    ]
    run_sync(pull("fast-track"))
    assert not delays
    assert api.request.call_count == 2
    assert "Could not confirm label updates for PRs [42]" in capsys.readouterr().out


# =========================================================================================
# CI Gate Status (update-fast-track)
# =========================================================================================


def review_page(reviews, cursor=None):
    return {
        "data": {
            "repository": {
                "head": {"committedDate": "2026-12-20T11:00:00Z"},
                "pullRequest": {
                    "reviews": {
                        "nodes": [
                            {"author": reviewer, "submittedAt": f"2026-12-20T{time}:00Z" if time else None}
                            for reviewer, time in reviews
                        ],
                        "pageInfo": {"hasNextPage": cursor is not None, "endCursor": cursor},
                    }
                },
            }
        }
    }


@pytest.mark.parametrize(
    "pr",
    [
        pull(draft=True),
        pull("merge-conflicts"),
        pull(mergeable=False),
        pull(labeler.FIRST_TIME_LABEL),
        pull(user=BOT),
        pull(labeler.FAST_TRACK_LABEL),
        pull(head={"sha": "later"}),
        pull("ready-precise"),
        pull(state="closed"),
    ],
)
def test_ineligible_or_obsolete_pass_skips_author_lookups(api, pr, monkeypatch):
    monkeypatch.setattr(labeler, "FAST_TRACK_ALLOWLIST", frozenset({pr["user"]["login"].casefold()}))
    api.request.side_effect = [pr]
    labeler.update_fast_track(api, 42, "abc", "passed", "basic")
    assert not rest_writes(api)


@pytest.mark.parametrize(
    "allowlisted,merged,expected",
    [(True, 1, True), (False, 5, True), (True, 0, False), (False, 0, False)],
)
def test_fast_track_requires_a_prior_merge_even_without_a_label(api, allowlisted, merged, expected, monkeypatch):
    if allowlisted:
        monkeypatch.setattr(labeler, "FAST_TRACK_ALLOWLIST", frozenset({"contributor"}))
    api.request.side_effect = [pull(author_association="NONE"), {"total_count": merged}, [], pull(), {}, None]
    labeler.update_fast_track(api, 42, "abc", "passed", "basic")
    assert rest_writes(api) == (
        [("POST", "issues/42/labels", {"labels": [labeler.FAST_TRACK_LABEL]})] if expected else []
    )


@pytest.mark.parametrize(
    "reviews,expected",
    [
        ([], False),
        ([(REVIEWER, "10:00")], True),
        ([(REVIEWER, "11:00")], False),
        ([(REVIEWER, "12:00"), (REVIEWER, "10:00")], False),
        ([(AUTHOR, "10:00"), (BOT, "10:00"), (GEMINI, "10:00")], False),
        ([(REVIEWER, None), (None, "10:00")], False),
        ([(REVIEWER, "10:00"), (AUTHOR, "12:00"), (GEMINI, "12:00")], True),
    ],
)
def test_four_merges_need_a_commit_after_the_latest_human_review(api, reviews, expected, monkeypatch):
    # A reviewer's own fast-track eligibility does not affect their reviews.
    monkeypatch.setattr(labeler, "FAST_TRACK_DENYLIST", frozenset({"reviewer"}))
    api.request.side_effect = [pull(), {"total_count": 4}, review_page(reviews), [], pull(), {}, None]
    labeler.update_fast_track(api, 42, "abc", "passed", "basic")
    assert rest_writes(api) == (
        [("POST", "issues/42/labels", {"labels": [labeler.FAST_TRACK_LABEL]})] if expected else []
    )
    query = api.request.call_args_list[2].args
    assert query[:2] == ("POST", "graphql")
    assert query[2]["variables"] == {"owner": "owner", "repo": "repo", "number": 42, "sha": "abc", "after": None}


@pytest.mark.parametrize("reviewer,expected", [(REVIEWER, False), (BOT, True)])
def test_only_human_reviews_on_later_pages_can_block_fast_track(api, reviewer, expected):
    api.request.side_effect = [
        review_page([(REVIEWER, "10:00")], cursor="next"),
        review_page([(reviewer, "12:00")]),
    ]
    assert labeler.has_review_followup(api, pull()) is expected
    assert api.request.call_args.args[2]["variables"]["after"] == "next"


@pytest.mark.parametrize("action", ["labeled", "unlabeled"])
def test_any_manual_change_on_a_later_page_overrides_even_newer_bot_events(api, action):
    manual = {"event": action, "label": {"name": labeler.FAST_TRACK_LABEL}, "actor": REVIEWER}
    api.request.side_effect = [
        [{"event": "assigned"}] * 100,
        [manual, {**manual, "actor": BOT}],
    ]
    labeler.update_fast_track(api, 42, "abc", "failed", "basic")
    assert not rest_writes(api)
    assert "page=2" in api.request.call_args.args[1]


def test_manual_removal_survives_a_new_green_head(api):
    removal = {"event": "unlabeled", "label": {"name": labeler.FAST_TRACK_LABEL}, "actor": REVIEWER}
    api.request.side_effect = [pull(), {"total_count": 8}, [removal]]
    labeler.update_fast_track(api, 42, "abc", "passed", "basic")
    assert not rest_writes(api)


@pytest.mark.parametrize("actor", [BOT, GEMINI])
def test_failed_tests_only_remove_automated_fast_track(api, actor):
    pr = pull(labeler.FAST_TRACK_LABEL, labeler.FIRST_TIME_LABEL)
    events = [
        {"event": "labeled", "actor": REVIEWER, "label": {"name": labeler.FIRST_TIME_LABEL}},
        {"event": "labeled", "actor": actor, "label": {"name": labeler.FAST_TRACK_LABEL}},
    ]
    api.request.side_effect = [events, pr, None]
    labeler.update_fast_track(api, 42, "abc", "failed", "basic")
    assert rest_writes(api) == [("DELETE", "issues/42/labels/fast-track")]


@pytest.mark.parametrize("allowlisted", [False, True])
def test_denylist_blocks_fast_track_before_history_lookups(api, monkeypatch, allowlisted):
    monkeypatch.setattr(labeler, "FAST_TRACK_DENYLIST", frozenset({"contributor"}))
    if allowlisted:
        monkeypatch.setattr(labeler, "FAST_TRACK_ALLOWLIST", frozenset({"contributor"}))
    api.request.side_effect = [pull(user={**AUTHOR, "login": "Contributor"})]
    labeler.update_fast_track(api, 42, "abc", "passed", "basic")
    assert not rest_writes(api)


def test_fast_track_denylist_does_not_change_contributor_or_manual_label_handling(api, monkeypatch):
    monkeypatch.setattr(labeler, "FAST_TRACK_DENYLIST", frozenset({"contributor"}))
    pr = pull(author_association="FIRST_TIME_CONTRIBUTOR")
    api.request.side_effect = [{"total_count": 0}, [], pr, {}, None]
    labeler.label_first_timer(api, pr)
    assert rest_writes(api) == [("POST", "issues/42/labels", {"labels": [labeler.FIRST_TIME_LABEL]})]
    event = {"event": "unlabeled", "actor": AUTHOR, "label": {"name": labeler.FAST_TRACK_LABEL}}
    assert labeler.has_manual_override([event], labeler.FAST_TRACK_LABEL)


@pytest.mark.parametrize(
    "live,remove",
    [
        (pull(labeler.FAST_TRACK_LABEL, "ready-precise"), True),
        (pull(labeler.FAST_TRACK_LABEL), False),
        (pull(labeler.FAST_TRACK_LABEL, "ready-precise", head={"sha": "new"}), False),
    ],
)
def test_failure_on_same_head_after_scope_widened(api, live, remove):
    api.request.side_effect = [[], live, None]
    labeler.update_fast_track(api, 42, "abc", "failed", "precise")
    assert rest_writes(api) == ([("DELETE", "issues/42/labels/fast-track")] if remove else [])


def test_changed_head_during_search_does_not_receive_old_result(api):
    api.request.side_effect = [pull(), {"total_count": 5}, [], pull(head={"sha": "new"})]
    labeler.update_fast_track(api, 42, "abc", "passed", "basic")
    assert not rest_writes(api)


def test_gate_can_observe_a_conflict_before_the_conflict_label(api):
    pr = pull(labeler.FAST_TRACK_LABEL, mergeable=False)
    api.request.side_effect = [pr, [], pr, None]
    labeler.update_fast_track(api, 42, "abc", "passed", "basic")
    assert rest_writes(api) == [("DELETE", "issues/42/labels/fast-track")]


def test_update_fast_track_command_labels_allowlisted_author_after_tests_pass(api, run_command, monkeypatch):
    monkeypatch.setattr(labeler, "FAST_TRACK_ALLOWLIST", frozenset({"contributor"}))
    api.request.side_effect = [pull(), {"total_count": 1}, [], pull(), {}, None]
    args = ["--pr", "42", "--head-sha", "abc", "--result", "passed", "--scope", "basic"]
    run_command("update-fast-track", *args)
    assert api.request.call_args == call("POST", "issues/42/labels", {"labels": [labeler.FAST_TRACK_LABEL]})


# =========================================================================================
# GitHub API retries
# =========================================================================================


@pytest.mark.parametrize(
    "first_error", [urllib.error.URLError(ConnectionResetError()), json.JSONDecodeError("EOF", "{", 1)]
)
def test_read_retries_back_off(api, run_sync, delays, first_error):
    api.request.side_effect = [
        first_error,
        TimeoutError(),
        urllib.error.HTTPError("", 503, "Unavailable", {}, None),
        pr_page([snapshot(1, "MERGEABLE")]),
    ]
    run_sync()
    assert delays == [1, 2, 4]
    assert api.request.call_args_list == [api.request.call_args_list[0]] * 4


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
    api, run_sync, delays, capsys, status, headers, expected_delays
):
    api.request.side_effect = [
        urllib.error.HTTPError("", status, "Rate limited", headers, None),
        urllib.error.HTTPError("", 403, "Forbidden", {}, None),
    ]
    run_sync(pull("fast-track"), action="opened")
    assert delays == expected_delays
    assert api.request.call_count == 1 + len(expected_delays)
    log = capsys.readouterr().out
    assert "::error::" in log and ("Forbidden" if expected_delays else "Rate limited") in log


@pytest.mark.parametrize(
    "status,headers,delay",
    [
        (429, {"Retry-After": "7"}, 7),
        (403, {"Retry-After": "65"}, 65),
        (403, {"X-RateLimit-Remaining": "0", "X-RateLimit-Reset": "1010"}, 11),
        (429, {}, 60),
        (429, {"Retry-After": "66"}, None),
        (403, {}, None),
        (500, {}, None),
    ],
)
def test_search_retries_only_short_rate_limits(api, delays, monkeypatch, status, headers, delay):
    monkeypatch.setattr(labeler.time, "time", lambda: 1000)
    error = urllib.error.HTTPError("url", status, "Search failed", headers, None)
    api.request.side_effect = [error, {"total_count": 6}]
    if delay is None:
        with pytest.raises(urllib.error.HTTPError) as exc:
            api.merged_count("contributor")
        assert exc.value is error
        assert not delays
        return

    assert api.merged_count("contributor") == 6
    assert delays == [delay]
    assert "repo%3Aowner%2Frepo+is%3Apr+is%3Amerged+author%3Acontributor" in api.request.call_args.args[1]
