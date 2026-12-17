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
# This file is a part of the vllm-ascend project.
#

"""Unified two-level slash command router for vLLM Ascend.

Parses issue/PR comments in `/<domain> <action> [args...]` format (plus
temporary legacy flat aliases during migration), validates issue type and
required PR capability labels, and dispatches `repository_dispatch` events
whose `client_payload` stays compatible with existing downstream handlers.
"""

from __future__ import annotations

import json
import os
import sys
import urllib.error
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Any

API_VERSION = "2022-11-28"
READY_LABELS = ("ready-precise", "ready-a5", "main2main")


@dataclass(frozen=True)
class RouteSpec:
    """Static definition of a routable slash command."""

    domain: str
    action: str
    event_type: str
    issue_type: str  # "pull-request" or "issue"
    required_any_label: tuple[str, ...] = ()

    @property
    def canonical(self) -> str:
        return f"/{self.domain} {self.action}"


@dataclass(frozen=True)
class RouteMatch:
    """Resolved command ready to validate and dispatch."""

    spec: RouteSpec
    args: str
    raw_command: str
    legacy_alias: bool = False


@dataclass(frozen=True)
class RouteError:
    """User-facing syntax error for a recognized command domain."""

    message: str


DOMAIN_ROUTES: dict[str, dict[str, RouteSpec]] = {
    "ci": {
        "run": RouteSpec("ci", "run", "run-command", "pull-request"),
        "rerun": RouteSpec("ci", "rerun", "rerun-command", "pull-request"),
        "cancel": RouteSpec("ci", "cancel", "cancel-command", "pull-request"),
        "e2e": RouteSpec(
            "ci",
            "e2e",
            "e2e-command",
            "pull-request",
            required_any_label=READY_LABELS,
        ),
        "nightly": RouteSpec("ci", "nightly", "nightly-command", "pull-request"),
        "weekly": RouteSpec("ci", "weekly", "weekly-command", "pull-request"),
        "presmoke": RouteSpec("ci", "presmoke", "presmoke-command", "pull-request"),
        "download": RouteSpec("ci", "download", "download-command", "pull-request"),
        "ignore-owner": RouteSpec("ci", "ignore-owner", "ignore-owner-command", "pull-request"),
        # /ci skip grants the revert CI waiver and requires the skip_ci
        # label; /ci skip revoke (parsed separately below) must work with or
        # without the label, so it gets its own spec without a prerequisite.
        "skip": RouteSpec("ci", "skip", "skip-ci-command", "pull-request", required_any_label=("skip_ci",)),
    },
    "image": {
        "build": RouteSpec(
            "image",
            "build",
            "image-build-command",
            "pull-request",
            required_any_label=("image-build",),
        ),
        "nightly": RouteSpec(
            "image",
            "nightly",
            "image-nightly-command",
            "pull-request",
            required_any_label=("image-build",),
        ),
    },
    "review": {
        "run": RouteSpec("review", "run", "review-command", "pull-request", required_any_label=("ai-review",)),
        "restart": RouteSpec("review", "restart", "review-command", "pull-request", required_any_label=("ai-review",)),
        "waive": RouteSpec("review", "waive", "review-command", "pull-request", required_any_label=("ai-review",)),
        "clean": RouteSpec("review", "clean", "review-command", "pull-request", required_any_label=("ai-review",)),
        "stop": RouteSpec("review", "stop", "review-command", "pull-request", required_any_label=("ai-review",)),
    },
    "pr": {
        "cherry-pick": RouteSpec("pr", "cherry-pick", "cherry-pick-command", "pull-request"),
        "revert": RouteSpec("pr", "revert", "revert-command", "pull-request"),
        "main2main": RouteSpec("pr", "main2main", "main2main-command", "pull-request"),
    },
    "issue": {
        "wait-feedback": RouteSpec("issue", "wait-feedback", "wait-feedback-command", "issue"),
    },
}

IGNORE_OWNER_CLEAR_SPEC = RouteSpec("ci", "ignore-owner clear", "ignore-owner-clear-command", "pull-request")
SKIP_REVOKE_SPEC = RouteSpec("ci", "skip revoke", "skip-ci-revoke-command", "pull-request")

# Temporary compatibility aliases for flat commands while contributors migrate.
LEGACY_ALIASES: dict[str, RouteSpec] = {
    "run": DOMAIN_ROUTES["ci"]["run"],
    "rerun": DOMAIN_ROUTES["ci"]["rerun"],
    "cancel": DOMAIN_ROUTES["ci"]["cancel"],
    "e2e": DOMAIN_ROUTES["ci"]["e2e"],
    "nightly": DOMAIN_ROUTES["ci"]["nightly"],
    "weekly": DOMAIN_ROUTES["ci"]["weekly"],
    "presmoke": DOMAIN_ROUTES["ci"]["presmoke"],
    "download": DOMAIN_ROUTES["ci"]["download"],
    "ignore-owner": DOMAIN_ROUTES["ci"]["ignore-owner"],
    "ignore-owner-clear": IGNORE_OWNER_CLEAR_SPEC,
    "cherry-pick": DOMAIN_ROUTES["pr"]["cherry-pick"],
    "revert": DOMAIN_ROUTES["pr"]["revert"],
    "main2main": DOMAIN_ROUTES["pr"]["main2main"],
    "wait-feedback": DOMAIN_ROUTES["issue"]["wait-feedback"],
    "ai-review": DOMAIN_ROUTES["review"]["run"],
    "ai-review-restart": DOMAIN_ROUTES["review"]["restart"],
    "ai-review-waive": DOMAIN_ROUTES["review"]["waive"],
    "ai-review-clean": DOMAIN_ROUTES["review"]["clean"],
}


def first_non_empty_line(body: str) -> str:
    """Return the first non-empty stripped line of a comment body."""
    for line in body.splitlines():
        stripped = line.strip()
        if stripped:
            return stripped
    return ""


def parse_command(body: str) -> RouteMatch | RouteError | None:
    """Parse a comment body into a RouteMatch, RouteError, or None (ignored)."""
    line = first_non_empty_line(body)
    if not line.startswith("/"):
        return None

    parts = line.split(maxsplit=1)
    head = parts[0][1:].lower()
    tail = parts[1].strip() if len(parts) > 1 else ""

    if head in DOMAIN_ROUTES:
        domain_map = DOMAIN_ROUTES[head]
        valid = ", ".join(f"`/{head} {k}`" for k in domain_map)
        if not tail:
            if head == "review":
                return RouteMatch(
                    spec=domain_map["run"],
                    args="",
                    raw_command="/review",
                    legacy_alias=False,
                )
            return RouteError(f"Missing subcommand for `/{head}`. Supported commands: {valid}.")
        sub_parts = tail.split(maxsplit=1)
        action = sub_parts[0].lower()
        args = sub_parts[1].strip() if len(sub_parts) > 1 else ""
        if action not in domain_map:
            if head == "review":
                return RouteMatch(
                    spec=domain_map["run"],
                    args=tail,
                    raw_command="/review",
                    legacy_alias=False,
                )
            return RouteError(f"Unknown subcommand `/{head} {action}`. Supported commands: {valid}.")
        spec = domain_map[action]
        if head == "ci" and action == "ignore-owner" and args.lower() == "clear":
            return RouteMatch(
                spec=IGNORE_OWNER_CLEAR_SPEC,
                args="",
                raw_command="/ci ignore-owner clear",
                legacy_alias=False,
            )
        if head == "ci" and action == "skip" and args.lower() == "revoke":
            return RouteMatch(
                spec=SKIP_REVOKE_SPEC,
                args="",
                raw_command="/ci skip revoke",
                legacy_alias=False,
            )
        return RouteMatch(
            spec=spec,
            args=args,
            raw_command=f"/{head} {action}",
            legacy_alias=False,
        )

    if head in LEGACY_ALIASES:
        return RouteMatch(
            spec=LEGACY_ALIASES[head],
            args=tail,
            raw_command=f"/{head}",
            legacy_alias=True,
        )

    return None


def check_required_labels(spec: RouteSpec, labels: set[str]) -> str | None:
    """Return an error message if none of the required labels is present."""
    if not spec.required_any_label:
        return None
    if any(label in labels for label in spec.required_any_label):
        return None
    if len(spec.required_any_label) == 1:
        req = f"`{spec.required_any_label[0]}`"
        return (
            f"`{spec.canonical}` requires the {req} label on this PR. "
            "Ask a maintainer to add it first, then re-comment."
        )
    req_list = " / ".join(f"`{label}`" for label in spec.required_any_label)
    return (
        f"`{spec.canonical}` requires one of the following labels on this PR: "
        f"{req_list}. Ask a maintainer to add it first, then re-comment."
    )


def build_client_payload(
    event: dict[str, Any],
    match: RouteMatch,
    pr_data: dict[str, Any] | None,
) -> dict[str, Any]:
    """Build a compact repository_dispatch client_payload compatible with handlers."""
    comment = event.get("comment", {})
    issue = event.get("issue", {})
    repo = event.get("repository", {})

    issue_payload: dict[str, Any] = {"number": issue.get("number")}
    if issue.get("pull_request"):
        issue_payload["pull_request"] = {
            "url": issue["pull_request"].get("url", ""),
        }

    payload: dict[str, Any] = {
        "github": {
            "payload": {
                "comment": {
                    "id": comment.get("id"),
                    "body": (comment.get("body") or "")[:8000],
                    "html_url": comment.get("html_url", ""),
                    "user": {"login": comment.get("user", {}).get("login", "")},
                },
                "issue": issue_payload,
                "repository": {"full_name": repo.get("full_name", "")},
            }
        },
        "slash_command": {
            "domain": match.spec.domain,
            "action": match.spec.action,
            "command": match.spec.canonical,
            "legacy_alias": match.legacy_alias,
            "args": {"all": match.args},
        },
    }

    if pr_data is not None:
        payload["pull_request"] = {
            "number": pr_data.get("number"),
            "state": pr_data.get("state"),
            "merged": pr_data.get("merged", False),
            "title": pr_data.get("title", ""),
            "body": (pr_data.get("body") or "")[:8000],
            "user": {"login": pr_data.get("user", {}).get("login", "")},
            "head": {
                "sha": pr_data.get("head", {}).get("sha", ""),
                "ref": pr_data.get("head", {}).get("ref", ""),
            },
            "base": {
                "ref": pr_data.get("base", {}).get("ref", ""),
                "sha": pr_data.get("base", {}).get("sha", ""),
            },
            "labels": [{"name": lbl.get("name", "")} for lbl in pr_data.get("labels", [])],
        }

    return payload


def github_request(
    method: str,
    url: str,
    token: str,
    body: dict[str, Any] | None = None,
) -> dict[str, Any] | None:
    """Execute a GitHub REST API request and return parsed JSON if present."""
    data = json.dumps(body).encode("utf-8") if body is not None else None
    headers = {
        "Accept": "application/vnd.github+json",
        "Authorization": f"Bearer {token}",
        "X-GitHub-Api-Version": API_VERSION,
    }
    if data is not None:
        headers["Content-Type"] = "application/json"
    req = urllib.request.Request(url, data=data, headers=headers, method=method)
    with urllib.request.urlopen(req, timeout=30) as resp:
        raw = resp.read().decode("utf-8").strip()
        return json.loads(raw) if raw else None


def add_reaction(repo: str, comment_id: int, reaction: str, token: str) -> None:
    """Add an emoji reaction to a comment; ignore non-fatal errors."""
    url = f"https://api.github.com/repos/{repo}/issues/comments/{comment_id}/reactions"
    try:
        github_request("POST", url, token, {"content": reaction})
    except urllib.error.URLError as exc:
        print(f"::warning::Failed to add reaction '{reaction}': {exc}", file=sys.stderr)


def format_bot_alert(level: str, title: str, detail: str) -> str:
    """Format a GitHub Alert card appended below the user's comment."""
    quoted_detail = "\n".join(f"> {line}" if line else ">" for line in detail.splitlines())
    return f"***\n> [!{level}]\n> **🤖 vLLM Ascend Bot** · {title}\n{quoted_detail}"


def append_comment(repo: str, comment_id: int, body: str, token: str) -> None:
    """Append a bot reply onto the triggering comment, matching create-or-update-comment."""
    url = f"https://api.github.com/repos/{repo}/issues/comments/{comment_id}"
    existing = github_request("GET", url, token) or {}
    current_body = (existing.get("body") or "").rstrip()
    updated_body = f"{current_body}\n\n{body}" if current_body else body
    github_request("PATCH", url, token, {"body": updated_body})


ALLOWED_RUN_ROLES = frozenset({"triage", "write", "maintain", "admin"})


def is_ci_run_authorized(repo: str, actor: str, pr_author: str, token: str) -> bool:
    """Return True if actor is the PR author or has triage+ repo permission."""
    if actor and actor == pr_author:
        return True
    if not actor:
        return False
    url = f"https://api.github.com/repos/{repo}/collaborators/{actor}/permission"
    try:
        data = github_request("GET", url, token) or {}
    except urllib.error.URLError:
        return False
    role = data.get("role_name") or ""
    legacy = data.get("permission") or ""
    return role in ALLOWED_RUN_ROLES or legacy in ("write", "admin")


def extract_run_id(url: str) -> int | None:
    """Extract the numeric Actions run ID from a GitHub run URL."""
    marker = "/actions/runs/"
    if not url or marker not in url:
        return None
    tail = url.split(marker, 1)[1].split("/", 1)[0].split("?", 1)[0]
    return int(tail) if tail.isdigit() else None


def cancel_stale_pr_ci_runs(
    repo: str,
    pr_number: int,
    head_sha: str,
    token: str,
) -> list[int]:
    """Cancel in-flight PR CI runs for ``pr_number`` that belong to older commits.

    Leaves runs testing the current ``head_sha`` untouched so a duplicate
    ``/ci run`` on the same commit never kills an active run (handled by
    ``prepare``'s busy guard), while a ``/ci run`` after a new push cancels
    stale-commit runs instead of queuing behind them.
    """
    if not head_sha:
        return []
    current_run_ids: set[int] = set()
    try:
        st = github_request("GET", f"https://api.github.com/repos/{repo}/commits/{head_sha}/status?per_page=100", token)
        for item in (st or {}).get("statuses") or []:
            rid = extract_run_id(item.get("target_url") or "")
            if rid is not None:
                current_run_ids.add(rid)
    except urllib.error.URLError as exc:
        print(f"::warning::Failed to read commit statuses for {head_sha[:12]}: {exc}", file=sys.stderr)
        return []

    try:
        data = github_request(
            "GET",
            f"https://api.github.com/repos/{repo}/actions/workflows/pr_test.yaml/runs?per_page=100",
            token,
        )
    except urllib.error.URLError as exc:
        print(f"::warning::Failed to list PR CI runs for stale-run cleanup: {exc}", file=sys.stderr)
        return []

    suffix = f"· PR #{pr_number}"
    cancelled: list[int] = []
    for run in (data or {}).get("workflow_runs") or []:
        if run.get("status") not in ("queued", "in_progress", "waiting", "requested", "pending"):
            continue
        if not (run.get("display_title") or "").endswith(suffix):
            continue
        if run.get("event") == "pull_request":
            if run.get("head_sha") == head_sha:
                continue
        else:
            if int(run.get("id") or 0) in current_run_ids:
                continue
        rid = int(run["id"])
        try:
            github_request("POST", f"https://api.github.com/repos/{repo}/actions/runs/{rid}/cancel", token)
            cancelled.append(rid)
            print(f"Cancelled stale PR CI run {rid} for PR #{pr_number} (new head {head_sha[:12]}).")
        except urllib.error.URLError as exc:
            print(f"::warning::Failed to cancel stale PR CI run {rid}: {exc}", file=sys.stderr)
    return cancelled


def uses_commit_status_gate(repo: str, base_ref: str, token: str) -> bool:
    """Return True if base_ref carries the RFC #26486 commit-status gate workflow."""
    if not base_ref:
        return False
    url = f"https://api.github.com/repos/{repo}/contents/.github/workflows/bot_ci_gate_status.yaml?ref={base_ref}"
    try:
        github_request("GET", url, token)
        return True
    except urllib.error.HTTPError as exc:
        if exc.code == 404:
            return False
        raise


def handle_event(
    event: dict[str, Any],
    repo: str,
    token: str,
    reaction_token: str,
) -> int:
    """Process an issue_comment event end to end."""
    comment = event.get("comment") or {}
    issue = event.get("issue") or {}
    if comment.get("user", {}).get("type") != "User":
        print("Ignoring non-user comment.")
        return 0

    comment_id = comment.get("id")
    issue_number = issue.get("number")
    body = comment.get("body") or ""
    parsed = parse_command(body)
    if parsed is None:
        print("Comment does not match any registered command.")
        return 0

    if isinstance(parsed, RouteError):
        add_reaction(repo, comment_id, "confused", reaction_token)
        append_comment(
            repo,
            comment_id,
            format_bot_alert("CAUTION", "Invalid command", parsed.message),
            token,
        )
        return 0

    is_pr = issue.get("pull_request") is not None
    if parsed.spec.issue_type == "pull-request" and not is_pr:
        add_reaction(repo, comment_id, "confused", reaction_token)
        append_comment(
            repo,
            comment_id,
            format_bot_alert(
                "CAUTION",
                f"`{parsed.spec.canonical}` not allowed here",
                f"`{parsed.spec.canonical}` can only be used on pull requests.",
            ),
            token,
        )
        return 0
    if parsed.spec.issue_type == "issue" and is_pr:
        add_reaction(repo, comment_id, "confused", reaction_token)
        append_comment(
            repo,
            comment_id,
            format_bot_alert(
                "CAUTION",
                f"`{parsed.spec.canonical}` not allowed here",
                f"`{parsed.spec.canonical}` can only be used on issues.",
            ),
            token,
        )
        return 0

    pr_data: dict[str, Any] | None = None
    if is_pr:
        pr_url = f"https://api.github.com/repos/{repo}/pulls/{issue_number}"
        pr_data = github_request("GET", pr_url, token)
        assert pr_data is not None
        pr_labels = {lbl.get("name", "") for lbl in pr_data.get("labels", [])}
        label_err = check_required_labels(parsed.spec, pr_labels)
        if label_err:
            add_reaction(repo, comment_id, "confused", reaction_token)
            append_comment(
                repo,
                comment_id,
                format_bot_alert("WARNING", f"`{parsed.spec.canonical}` blocked", label_err),
                token,
            )
            return 0

    if parsed.legacy_alias:
        append_comment(
            repo,
            comment_id,
            format_bot_alert(
                "WARNING",
                f"`{parsed.raw_command}` is deprecated",
                (
                    f"Replaced by `{parsed.spec.canonical}`. "
                    f"Forwarding your request for now — please use `{parsed.spec.canonical}` going forward."
                ),
            ),
            token,
        )

    event_type = parsed.spec.event_type
    if event_type == "run-command" and pr_data is not None:
        base_ref = (pr_data.get("base") or {}).get("ref", "")
        if uses_commit_status_gate(repo, base_ref, token):
            actor = (comment.get("user") or {}).get("login", "")
            pr_author = (pr_data.get("user") or {}).get("login", "")
            if not is_ci_run_authorized(repo, actor, pr_author, token):
                add_reaction(repo, comment_id, "confused", reaction_token)
                append_comment(
                    repo,
                    comment_id,
                    format_bot_alert(
                        "CAUTION",
                        "`/ci run` permission denied",
                        "Only the PR author or users with triage+ permission can trigger `/ci run`.",
                    ),
                    token,
                )
                return 0
            head_sha = (pr_data.get("head") or {}).get("sha", "")
            cancel_stale_pr_ci_runs(repo, issue_number, head_sha, reaction_token)
            event_type = "pr-ci-run"

    client_payload = build_client_payload(event, parsed, pr_data)
    dispatch_url = f"https://api.github.com/repos/{repo}/dispatches"
    github_request(
        "POST",
        dispatch_url,
        token,
        {"event_type": event_type, "client_payload": client_payload},
    )
    add_reaction(repo, comment_id, "+1", reaction_token)
    print(f"Dispatched '{event_type}' for {parsed.spec.canonical} (legacy_alias={parsed.legacy_alias}).")
    return 0


def main() -> int:
    event_path = os.environ["GITHUB_EVENT_PATH"]
    repo = os.environ["GITHUB_REPOSITORY"]
    token = os.environ["GH_TOKEN"]
    reaction_token = os.environ.get("REACTION_TOKEN") or token
    event = json.loads(Path(event_path).read_text(encoding="utf-8"))
    return handle_event(event, repo, token, reaction_token)


if __name__ == "__main__":
    raise SystemExit(main())
