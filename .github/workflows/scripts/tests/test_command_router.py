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
#

from __future__ import annotations

import urllib.error
from typing import Any
from unittest import mock

import command_router as cr
import pytest


def _make_event(
    body: str,
    *,
    is_pr: bool = True,
    user_type: str = "User",
    issue_number: int = 42,
    comment_id: int = 1001,
) -> dict[str, Any]:
    issue: dict[str, Any] = {"number": issue_number}
    if is_pr:
        issue["pull_request"] = {"url": f"https://api.github.com/repos/vllm-project/vllm-ascend/pulls/{issue_number}"}
    return {
        "comment": {
            "id": comment_id,
            "body": body,
            "user": {"login": "alice", "type": user_type},
        },
        "issue": issue,
        "repository": {"full_name": "vllm-project/vllm-ascend"},
    }


def _make_pr(labels: list[str], number: int = 42) -> dict[str, Any]:
    return {
        "number": number,
        "state": "open",
        "merged": False,
        "title": "[Feature] Demo PR",
        "body": "PR description",
        "user": {"login": "alice"},
        "head": {"sha": "abc1234", "ref": "feat/demo"},
        "base": {"ref": "main", "sha": "def5678"},
        "labels": [{"name": name} for name in labels],
    }


@pytest.mark.parametrize(
    ("body", "expected_event", "expected_args", "expected_legacy"),
    [
        ("/ci run", "run-command", "", False),
        ("  \n/ci rerun\n", "rerun-command", "", False),
        ("/ci cancel", "cancel-command", "", False),
        (
            "/ci e2e tests/e2e/pull_request/foo.py",
            "e2e-command",
            "tests/e2e/pull_request/foo.py",
            False,
        ),
        ("/ci nightly --module ops", "nightly-command", "--module ops", False),
        ("/ci weekly --soc a3", "weekly-command", "--soc a3", False),
        ("/ci presmoke --os ubuntu", "presmoke-command", "--os ubuntu", False),
        ("/ci download", "download-command", "", False),
        (
            "/ci ignore-owner vllm_ascend/ops/",
            "ignore-owner-command",
            "vllm_ascend/ops/",
            False,
        ),
        ("/ci ignore-owner clear", "ignore-owner-clear-command", "", False),
        ("/ci skip", "skip-ci-command", "", False),
        ("/ci skip revoke", "skip-ci-revoke-command", "", False),
        ("/image build a2", "image-build-command", "a2", False),
        ("/image nightly", "image-nightly-command", "", False),
        ("/review", "review-command", "", False),
        ("/review check error handling", "review-command", "check error handling", False),
        ("/review run focus on memory", "review-command", "focus on memory", False),
        ("/review restart", "review-command", "", False),
        ("/review waive F001 intentional", "review-command", "F001 intentional", False),
        ("/review clean", "review-command", "", False),
        ("/review stop", "review-command", "", False),
        (
            "/pr cherry-pick releases/v0.18.0",
            "cherry-pick-command",
            "releases/v0.18.0",
            False,
        ),
        ("/pr revert", "revert-command", "", False),
        ("/pr main2main --rebase", "main2main-command", "--rebase", False),
        ("/issue wait-feedback", "wait-feedback-command", "", False),
        # Temporary legacy flat aliases
        ("/run", "run-command", "", True),
        ("/rerun", "rerun-command", "", True),
        (
            "/e2e tests/e2e/pull_request/bar.py",
            "e2e-command",
            "tests/e2e/pull_request/bar.py",
            True,
        ),
        ("/ignore-owner-clear", "ignore-owner-clear-command", "", True),
        ("/cherry-pick releases/v0.18.0", "cherry-pick-command", "releases/v0.18.0", True),
        ("/wait-feedback", "wait-feedback-command", "", True),
        ("/ai-review focus on memory", "review-command", "focus on memory", True),
        ("/ai-review-restart", "review-command", "", True),
        ("/ai-review-waive F001 reason", "review-command", "F001 reason", True),
        ("/ai-review-clean", "review-command", "", True),
    ],
)
def test_parse_valid_commands(
    body: str,
    expected_event: str,
    expected_args: str,
    expected_legacy: bool,
) -> None:
    parsed = cr.parse_command(body)
    assert isinstance(parsed, cr.RouteMatch)
    assert parsed.spec.event_type == expected_event
    assert parsed.args == expected_args
    assert parsed.legacy_alias is expected_legacy


@pytest.mark.parametrize(
    "body",
    [
        "looks good to me",
        "/usr/bin/python3 foo.py",
        "/unknown-top-level foo",
        "",
    ],
)
def test_parse_ignores_non_commands(body: str) -> None:
    assert cr.parse_command(body) is None


@pytest.mark.parametrize("body", ["/ci", "/ci unknown", "/image", "/image push", "/pr", "/issue foo"])
def test_parse_domain_syntax_errors(body: str) -> None:
    parsed = cr.parse_command(body)
    assert isinstance(parsed, cr.RouteError)
    assert "Supported commands:" in parsed.message


@pytest.mark.parametrize(
    ("body", "args", "priority"),
    [
        ("/ci run --priority 10", "", 10),
        ("/ci e2e --priority=7 dir/a.py dir/b.py", "dir/a.py dir/b.py", 7),
        ("/ci nightly gemma4 --priority 8 --presmoke", "gemma4 --presmoke", 8),
        ("/ci weekly all --priority=1", "all", 1),
        ("/run --priority=6", "", 6),
        ("/weekly --priority 3 all", "all", 3),
        ("/nightly model--priority=2", "model--priority=2", 5),
        ("/review --priority 9", "--priority 9", 5),
    ],
)
def test_parse_runner_priority(body: str, args: str, priority: int) -> None:
    match = cr.parse_command(body)
    assert isinstance(match, cr.RouteMatch)
    assert (match.args, match.priority) == (args, priority)


@pytest.mark.parametrize(
    "option",
    ["--priority", "--priority=", "--priority -1", "--priority=11", "--priority 1.5", "--priority 6 --priority=7"],
)
def test_invalid_priority_rejected_before_dispatch(option: str) -> None:
    event = _make_event(f"/ci nightly all {option}")
    with mock.patch.object(cr, "github_request", return_value={}) as request:
        cr.handle_event(event, "o/r", "t", "rt")
    assert not any(call.args[1].endswith("/dispatches") for call in request.call_args_list)
    assert any(call.args[0] == "PATCH" and "Invalid command" in call.args[3]["body"] for call in request.call_args_list)


@pytest.mark.parametrize(
    ("body", "labels", "should_dispatch"),
    [
        ("/image build a2", [], False),
        ("/image build a2", ["nightly-image-build"], False),
        ("/image build a2", ["image-build"], True),
        ("/image nightly", [], False),
        ("/image nightly", ["image-build"], True),
        ("/ci e2e tests/e2e/pull_request/a.py", [], False),
        ("/ci e2e tests/e2e/pull_request/a.py", ["ready-precise"], True),
        ("/ci e2e tests/e2e/pull_request/a.py", ["ready-a5"], False),
        ("/ci e2e tests/e2e/pull_request/a.py", ["main2main"], True),
        ("/e2e tests/e2e/pull_request/a.py", [], False),
        ("/review", [], False),
        ("/review", ["ai-review"], True),
        ("/review restart", [], False),
        ("/review waive F001 ok", [], False),
        ("/review clean", [], False),
        ("/review stop", [], False),
        ("/review stop", ["ai-review"], True),
        ("/ai-review", [], False),
        ("/ai-review-clean", [], False),
        # /ci skip grants the waiver and needs the label; /ci skip revoke
        # must stay usable after the label is removed.
        ("/ci skip", [], False),
        ("/ci skip", ["skip_ci"], True),
        ("/ci skip revoke", [], True),
        ("/ci skip revoke", ["skip_ci"], True),
    ],
)
def test_handle_event_enforces_label_prerequisites(
    body: str,
    labels: list[str],
    should_dispatch: bool,
) -> None:
    event = _make_event(body, is_pr=True)
    calls: list[tuple[str, str, dict[str, Any] | None]] = []

    def fake_request(
        method: str,
        url: str,
        token: str,
        payload: dict[str, Any] | None = None,
    ) -> dict[str, Any] | None:
        calls.append((method, url, payload))
        if method == "GET" and "/pulls/42" in url:
            return _make_pr(labels)
        if method == "GET" and "/issues/comments/1001" in url:
            return {"body": body}
        return None

    with mock.patch.object(cr, "github_request", side_effect=fake_request):
        rc = cr.handle_event(event, "vllm-project/vllm-ascend", "tok", "rtok")

    assert rc == 0
    dispatches = [c for c in calls if c[1].endswith("/dispatches")]
    if should_dispatch:
        assert len(dispatches) == 1
        client_payload = dispatches[0][2]["client_payload"]
        assert client_payload["pull_request"]["head"]["sha"] == "abc1234"
        assert client_payload["github"]["payload"]["comment"]["id"] == 1001
    else:
        assert len(dispatches) == 0
        patches = [c for c in calls if c[0] == "PATCH" and c[1].endswith("/issues/comments/1001")]
        assert len(patches) == 1
        updated = patches[0][2]["body"]
        assert updated.startswith(body)
        assert "> [!WARNING]" in updated
        assert "requires" in updated


def test_handle_event_rejects_wrong_issue_type() -> None:
    calls: list[tuple[str, str, dict[str, Any] | None]] = []

    def fake_request(
        method: str,
        url: str,
        token: str,
        payload: dict[str, Any] | None = None,
    ) -> dict[str, Any] | None:
        calls.append((method, url, payload))
        if method == "GET" and "/issues/comments/" in url:
            return {"body": "/cmd"}
        return None

    with mock.patch.object(cr, "github_request", side_effect=fake_request):
        cr.handle_event(_make_event("/ci run", is_pr=False), "o/r", "t", "rt")
        cr.handle_event(_make_event("/issue wait-feedback", is_pr=True), "o/r", "t", "rt")

    assert not any(c[1].endswith("/dispatches") for c in calls)
    comments = [c[2]["body"] for c in calls if c[0] == "PATCH" and "/issues/comments/" in c[1]]
    assert len(comments) == 2
    assert "> [!CAUTION]" in comments[0] and "only be used on pull requests" in comments[0]
    assert "> [!CAUTION]" in comments[1] and "only be used on issues" in comments[1]


def test_handle_event_ignores_bot_comments() -> None:
    with mock.patch.object(cr, "github_request") as mock_req:
        rc = cr.handle_event(_make_event("/ci run", user_type="Bot"), "o/r", "t", "rt")
    assert rc == 0
    mock_req.assert_not_called()


def test_handle_event_posts_deprecation_notice_for_legacy_alias() -> None:
    calls: list[tuple[str, str, dict[str, Any] | None]] = []

    def fake_request(
        method: str,
        url: str,
        token: str,
        payload: dict[str, Any] | None = None,
    ) -> dict[str, Any] | None:
        calls.append((method, url, payload))
        if method == "GET" and "/pulls/42" in url:
            return _make_pr(["ready-precise"])
        if method == "GET" and "/issues/comments/1001" in url:
            return {"body": "/rerun"}
        return None

    with mock.patch.object(cr, "github_request", side_effect=fake_request):
        cr.handle_event(_make_event("/rerun", is_pr=True), "o/r", "t", "rt")

    dispatches = [c for c in calls if c[1].endswith("/dispatches")]
    assert len(dispatches) == 1
    assert dispatches[0][2]["event_type"] == "rerun-command"
    patches = [c[2]["body"] for c in calls if c[0] == "PATCH" and c[1].endswith("/issues/comments/1001")]
    assert any(
        body.startswith("/rerun") and "> [!WARNING]" in body and "deprecated" in body and "/ci rerun" in body
        for body in patches
    )


@pytest.mark.parametrize(
    ("base_ref", "has_status_gate", "expected_event"),
    [
        ("main", True, "pr-ci-run"),
        ("main", False, "run-command"),
        ("releases/v0.34.0", True, "pr-ci-run"),
        ("releases/v0.34.0", False, "run-command"),
    ],
)
def test_handle_event_routes_ci_run_by_base_branch_gate(
    base_ref: str,
    has_status_gate: bool,
    expected_event: str,
) -> None:
    dispatched: list[tuple[str, str]] = []

    def fake_request(
        method: str,
        url: str,
        token: str,
        payload: dict[str, Any] | None = None,
    ) -> dict[str, Any] | None:
        if method == "GET" and "/pulls/42" in url:
            pr = _make_pr(["main2main"])
            pr["base"]["ref"] = base_ref
            return pr
        if method == "GET" and "bot_ci_gate_status.yaml" in url:
            if has_status_gate:
                return {"name": "bot_ci_gate_status.yaml"}
            raise urllib.error.HTTPError(url, 404, "Not Found", {}, None)  # type: ignore[arg-type]
        if method == "POST" and url.endswith("/dispatches"):
            assert payload is not None
            pull = payload["client_payload"]["pull_request"]
            assert pull["labels"] == [{"name": "main2main"}]
            assert payload["client_payload"]["slash_command"]["priority"] == 5
            dispatched.append((payload["event_type"], pull["head"]["sha"]))
        # The author can use the default priority without a role lookup.
        assert not url.endswith("/permission")
        # Only the PR workflow's concurrency group handles cancellation on push.
        assert "/actions/" not in url
        return None

    with mock.patch.object(cr, "github_request", side_effect=fake_request):
        cr.handle_event(_make_event("/ci run", is_pr=True), "o/r", "t", "rt")
    assert dispatched == [(expected_event, "abc1234")]


def test_handle_event_blocks_unauthorized_ci_run_before_dispatch() -> None:
    calls: list[tuple[str, str]] = []

    def fake_request(
        method: str,
        url: str,
        token: str,
        payload: dict[str, Any] | None = None,
    ) -> dict[str, Any] | None:
        calls.append((method, url))
        if method == "GET" and "/pulls/42" in url:
            pr = _make_pr([])
            pr["user"] = {"login": "someone-else"}
            return pr
        if method == "GET" and "bot_ci_gate_status.yaml" in url:
            return {"name": "bot_ci_gate_status.yaml"}
        if method == "GET" and "/collaborators/alice/permission" in url:
            return {"role_name": "read", "permission": "read"}
        if method == "GET" and "/issues/comments/1001" in url:
            return {"body": "/ci run"}
        return None

    with mock.patch.object(cr, "github_request", side_effect=fake_request):
        rc = cr.handle_event(_make_event("/ci run", is_pr=True), "o/r", "t", "rt")
    assert rc == 0
    assert not any(url.endswith("/dispatches") for _, url in calls)


def test_uses_commit_status_gate_reraises_non_404_http_error() -> None:
    def boom(method: str, url: str, token: str, payload: dict[str, Any] | None = None) -> None:
        raise urllib.error.HTTPError(url, 500, "Server Error", {}, None)  # type: ignore[arg-type]

    with mock.patch.object(cr, "github_request", side_effect=boom), pytest.raises(urllib.error.HTTPError):
        cr.uses_commit_status_gate("o/r", "main", "tok")


@pytest.mark.parametrize(
    "actor,pr_author,perm_result,expected",
    [
        ("alice", "alice", None, True),
        ("", "alice", None, False),
        ("bob", "alice", {"role_name": "triage", "permission": "read"}, True),
        ("bob", "alice", {"role_name": "write", "permission": "write"}, True),
        ("bob", "alice", {"role_name": "maintain", "permission": "write"}, True),
        ("bob", "alice", {"role_name": "admin", "permission": "admin"}, True),
        ("bob", "alice", {"role_name": "custom-writer", "permission": "write"}, True),
        ("bob", "alice", {"role_name": "read", "permission": "read"}, False),
        ("bob", "alice", urllib.error.URLError("down"), False),
    ],
)
def test_ci_run_authorization(
    actor: str,
    pr_author: str,
    perm_result: dict[str, Any] | Exception | None,
    expected: bool,
) -> None:
    def fake_request(
        method: str,
        url: str,
        token: str,
        payload: dict[str, Any] | None = None,
    ) -> dict[str, Any] | None:
        if isinstance(perm_result, Exception):
            raise perm_result
        return perm_result

    pr = _make_pr([])
    pr["user"]["login"] = pr_author
    match = cr.parse_command("/ci run")
    assert isinstance(match, cr.RouteMatch)
    with (
        mock.patch.object(cr, "github_request", side_effect=fake_request),
        mock.patch.object(cr, "uses_commit_status_gate", return_value=True),
    ):
        if expected:
            assert cr._authorize_dispatch("o/r", actor, pr, match, "tok") == "pr-ci-run"
        else:
            with pytest.raises(ValueError, match="Only the PR author|Could not verify"):
                cr._authorize_dispatch("o/r", actor, pr, match, "tok")


@pytest.mark.parametrize(
    ("body", "author", "role", "event_type", "args"),
    [
        ("/ci run --priority 8", "bob", "write", "pr-ci-run", ""),
        ("/ci run --priority=8", "alice", "maintain", "pr-ci-run", ""),
        ("/ci e2e tests/example.py --priority=8", "alice", "write", "e2e-command", "tests/example.py"),
        ("/ci weekly all --priority 8", "alice", "admin", "weekly-command", "all"),
        ("/nightly gemma4 --priority 8 --presmoke", "alice", "write", "nightly-command", "gemma4 --presmoke"),
        ("/ci run --priority 8", "alice", "read", None, ""),
        ("/ci nightly all --priority 8", "bob", "triage", None, ""),
    ],
)
def test_dispatch_checks_original_commenter_priority(
    body: str, author: str, role: str, event_type: str | None, args: str
) -> None:
    pr = _make_pr(["ready-precise"])
    pr["user"]["login"] = author

    def fake_request(method: str, url: str, token: str, payload: dict[str, Any] | None = None) -> dict[str, Any] | None:
        if url.endswith("/pulls/42"):
            return pr
        if url.endswith("/permission"):
            return {"role_name": role}
        return None

    with mock.patch.object(cr, "github_request", side_effect=fake_request) as request:
        cr.handle_event(_make_event(body), "o/r", "tok", "rt")
    calls = [call.args for call in request.call_args_list]
    assert [call[1] for call in calls if call[1].endswith("/permission")] == [
        "https://api.github.com/repos/o/r/collaborators/alice/permission"
    ]
    dispatches = [call[3] for call in calls if call[1].endswith("/dispatches")]
    if event_type is None:
        assert not dispatches
        assert any(call[0] == "PATCH" and "exceeds your maximum" in call[3]["body"] for call in calls)
    else:
        (dispatch,) = dispatches
        assert dispatch["event_type"] == event_type
        command = dispatch["client_payload"]["slash_command"]
        assert command["priority"] == 8
        assert command["args"]["all"] == args


def test_legacy_ci_run_rejects_priority_override() -> None:
    with (
        mock.patch.object(cr, "uses_commit_status_gate", return_value=False),
        mock.patch.object(cr, "github_request", return_value=_make_pr([])) as request,
    ):
        cr.handle_event(_make_event("/ci run --priority 1"), "o/r", "tok", "rt")
    calls = [call.args for call in request.call_args_list]
    assert not any(call[1].endswith("/dispatches") for call in calls)
    assert any(call[0] == "PATCH" and "legacy" in call[3]["body"] for call in calls)
