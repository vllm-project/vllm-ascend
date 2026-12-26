# Copyright (c) 2026 vLLM Ascend contributors.
# Licensed under the Apache License, Version 2.0.
"""Manage PR review labels and merge conflicts from trusted GitHub workflows."""

from __future__ import annotations

import argparse
import json
import os
import time
import urllib.error
import urllib.parse
import urllib.request
from http.client import IncompleteRead
from itertools import count
from pathlib import Path

# =========================================================================================
# Label definitions and fast-track settings
# =========================================================================================

FIRST_TIME_LABEL = "first-time-contributor"
FAST_TRACK_LABEL = "fast-track"
CONFLICT_LABEL = "merge-conflicts"
LABEL_DEFINITIONS = {
    FIRST_TIME_LABEL: ("BFD4F2", "First-time contributor to this repository. Extra guidance welcome."),
    FAST_TRACK_LABEL: ("0E8A16", "Tests passed for a trusted author or review follow-up. Prioritize for review."),
}

MIN_MERGED_PRS = 5
# Lowercase PR author logins. The denylist takes precedence.
FAST_TRACK_ALLOWLIST: frozenset[str] = frozenset()
FAST_TRACK_DENYLIST: frozenset[str] = frozenset()


# =========================================================================================
# GitHub API client
# =========================================================================================

PAGE_SIZE = 100
REQUEST_ERRORS = (urllib.error.URLError, TimeoutError, ConnectionError, IncompleteRead, json.JSONDecodeError)


class QueryError(Exception):
    """The GraphQL response cannot be used to decide label changes."""


READ_ERRORS = REQUEST_ERRORS + (QueryError,)


class GitHub:
    def __init__(self, repo, token):
        self.repo = repo
        self.token = token

    def request(self, method, path, body=None):
        # GraphQL and search are global endpoints.
        endpoint = path if path == "graphql" or path.startswith("search/") else f"repos/{self.repo}/{path}"
        request = urllib.request.Request(
            f"https://api.github.com/{endpoint}",
            method=method,
            data=json.dumps(body).encode() if body is not None else None,
            headers={
                "Authorization": f"Bearer {self.token}",
                "Content-Type": "application/json",
                "Accept": "application/vnd.github+json",
            },
        )
        with urllib.request.urlopen(request, timeout=30) as response:
            if method == "GET" or path == "graphql":
                return json.load(response)

    def read(self, *args):
        """Retry transient read failures independently of GitHub's UNKNOWN mergeability."""
        for attempt, delay in enumerate((1, 2, 4), start=1):
            try:
                return self.request(*args)
            except urllib.error.HTTPError as error:
                retry_after = error.headers.get("Retry-After")
                if error.headers.get("X-RateLimit-Remaining") == "0":
                    raise
                if error.code == 429 or (error.code == 403 and retry_after):
                    delay = int(retry_after) if retry_after else 60 * delay
                elif error.code not in (408, 500, 502, 503, 504):
                    raise
                reason = f"HTTP {error.code}"
            except REQUEST_ERRORS as error:
                reason = type(error).__name__
            print(f"GitHub read failed ({reason}). Retry {attempt}/3 in {delay}s")
            time.sleep(delay)
        return self.request(*args)

    def query(self, query, **variables):
        owner, name = self.repo.split("/")
        variables.update(owner=owner, repo=name)
        result = self.read("POST", "graphql", {"query": query, "variables": variables})
        if result.get("errors"):
            raise QueryError("GraphQL query failed")
        return result["data"]

    def query_conflicts(self, query, **variables):
        data = self.query(query, label=CONFLICT_LABEL, **variables)
        label = data["repository"]["label"]
        if label is None:
            raise QueryError(f"Missing label {CONFLICT_LABEL}")
        return data, label["id"]

    def pages(self, path):
        for page in count(1):
            items = self.read("GET", f"{path}?per_page={PAGE_SIZE}&page={page}")
            yield from items
            if len(items) < PAGE_SIZE:
                break

    def merged_count(self, login):
        query = urllib.parse.urlencode({"q": f"repo:{self.repo} is:pr is:merged author:{login}", "per_page": 1})
        path = f"search/issues?{query}"
        try:
            return self.request("GET", path)["total_count"]
        except urllib.error.HTTPError as error:
            # One bounded retry for the shared search quota during a rebase burst.
            retry_after = error.headers.get("Retry-After")
            exhausted = error.headers.get("X-RateLimit-Remaining") == "0"
            if error.code != 429 and not (error.code == 403 and (retry_after or exhausted)):
                raise
            delay = int(retry_after or 60)
            if not retry_after and exhausted and "X-RateLimit-Reset" in error.headers:
                delay = max(1, int(error.headers["X-RateLimit-Reset"]) - int(time.time()) + 1)
            if delay > 65:
                raise
            print(f"Search rate limited, retrying in {delay}s")
            time.sleep(delay)
            return self.request("GET", path)["total_count"]

    def ensure_label(self, label):
        try:
            self.request("GET", f"labels/{label}")
            return
        except urllib.error.HTTPError as error:
            if error.code != 404:
                raise
        color, description = LABEL_DEFINITIONS[label]
        try:
            self.request("POST", "labels", {"name": label, "color": color, "description": description})
        except urllib.error.HTTPError as error:
            # Another PR may have provisioned this label concurrently.
            if error.code != 422 or not any(e["code"] == "already_exists" for e in json.load(error)["errors"]):
                raise


# =========================================================================================
# Shared PR and label helpers
# =========================================================================================


def read_event():
    return json.loads(Path(os.environ["GITHUB_EVENT_PATH"]).read_text())


def is_bot(user):
    return user["type"] == "Bot" or user["login"].casefold().endswith("[bot]")


def is_first_timer(pr):
    return pr["author_association"] in {"FIRST_TIMER", "FIRST_TIME_CONTRIBUTOR"}


def label_names(pr):
    return {label["name"] for label in pr["labels"]}


def has_manual_override(events, label):
    """Any manual change hands this label on this PR to humans permanently."""
    return any(
        event["event"] in ("labeled", "unlabeled")
        and event["label"]["name"] == label
        and (not event["actor"] or not is_bot(event["actor"]))
        for event in events
    )


def read_managed_pr(api, number, label):
    """Fetch the live PR after checking the label's full history, which may span several pages."""
    if has_manual_override(api.pages(f"issues/{number}/events"), label):
        print(f"PR #{number}: {label} is managed by a human")
        return None
    return api.read("GET", f"pulls/{number}")


def change_label(api, number, label, add, reason, can_apply):
    pr = read_managed_pr(api, number, label)
    if pr is None:
        return
    if pr["state"] != "open" or (label in label_names(pr)) == add or not can_apply(pr):
        print(f"PR #{number}: {label} already correct or event superseded")
        return
    if add:
        api.ensure_label(label)
        api.request("POST", f"issues/{number}/labels", {"labels": [label]})
    else:
        api.request("DELETE", f"issues/{number}/labels/{label}")
    print(f"PR #{number}: {'added' if add else 'removed'} {label} ({reason})")


# =========================================================================================
# PR Create (label-first-timer)
# =========================================================================================


def label_first_timer(api, pr):
    if is_first_timer(pr) and not is_bot(pr["user"]):
        # This is an opening-time fact even if the author has since pushed.
        change_label(api, pr["number"], FIRST_TIME_LABEL, True, "first contribution", lambda live: True)


# =========================================================================================
# PR Labeler (sync)
# =========================================================================================

CONFLICT_REMINDER = "This pull request has conflicts, please resolve those before we can evaluate the pull request."
LABEL_BATCH_SIZE = 10
MERGEABILITY_RETRY_DELAYS = (10, 10, 10)

PR_FIELDS = """
fragment ConflictStatus on PullRequest {
  id
  number
  state
  mergeable
  labels(first: 100) { nodes { name } }
}
"""
OPEN_PRS = (
    """
query($owner: String!, $repo: String!, $label: String!, $base: String, $after: String, $first: Int!) {
  repository(owner: $owner, name: $repo) {
    label(name: $label) { id }
    pullRequests(states: OPEN, baseRefName: $base, first: $first, after: $after) {
      nodes { ...ConflictStatus }
      pageInfo { hasNextPage endCursor }
    }
  }
}
"""
    + PR_FIELDS
)
PRS_BY_ID = (
    """
query($owner: String!, $repo: String!, $label: String!, $ids: [ID!]!) {
  repository(owner: $owner, name: $repo) { label(name: $label) { id } }
  nodes(ids: $ids) { ...ConflictStatus }
}
"""
    + PR_FIELDS
)


def sync_labels(api):
    event_name = os.environ["GITHUB_EVENT_NAME"]
    if event_name == "pull_request_target":
        event = read_event()
        pr = event["pull_request"]
        # A push only invalidates a label that was present when the commit arrived.
        pushed_sha = None
        if event["action"] == "synchronize" and FAST_TRACK_LABEL in label_names(pr):
            pushed_sha = pr["head"]["sha"]
        try:
            data, conflict_id = api.query_conflicts(PRS_BY_ID, ids=[pr["node_id"]])
        except READ_ERRORS as error:
            print(f"::error::Could not read PR #{pr['number']}: {error!r}")
            # A failed conflict query does not invalidate the push event.
            if pushed_sha:
                change_label(
                    api,
                    pr["number"],
                    FAST_TRACK_LABEL,
                    False,
                    "new head",
                    lambda live: live["head"]["sha"] == pushed_sha,
                )
            return
        pending = process_page(api, data["nodes"], conflict_id, f"PR #{pr['number']}", pushed_sha)
    else:
        base = os.environ["GITHUB_REF_NAME"] if event_name == "push" else None
        pending = scan_open_prs(api, base)
    retry_unknown(api, pending)


def scan_open_prs(api, base):
    """Apply each page before fetching the next. Keep pending PRs if pagination fails."""
    pending = {}
    cursor = None
    for page_number in count(1):
        try:
            data, label_id = api.query_conflicts(OPEN_PRS, base=base, after=cursor, first=PAGE_SIZE)
        except READ_ERRORS as error:
            print(f"::error::Could not read the next page of PRs: {error!r}")
            break
        page = data["repository"]["pullRequests"]
        pending.update(process_page(api, page["nodes"], label_id, f"Page {page_number}"))
        if not page["pageInfo"]["hasNextPage"]:
            break
        cursor = page["pageInfo"]["endCursor"]
    return pending


def retry_unknown(api, pending):
    """Only a fresh UNKNOWN result qualifies for another mergeability check."""
    for attempt, delay in enumerate(MERGEABILITY_RETRY_DELAYS, start=1):
        if not pending:
            return
        print(f"Retry {attempt}/{len(MERGEABILITY_RETRY_DELAYS)}: rechecking {len(pending)} unresolved PRs in {delay}s")
        time.sleep(delay)
        next_pending = {}
        for ids in batches(list(pending), PAGE_SIZE):
            try:
                data, label_id = api.query_conflicts(PRS_BY_ID, ids=ids)
            except READ_ERRORS as error:
                print(f"::error::Could not recheck PRs {[pending[i] for i in ids]}: {error!r}")
                continue
            next_pending.update(process_page(api, data["nodes"], label_id, "Recheck"))
        pending = next_pending
    if pending:
        print(
            f"::warning::Mergeability still unknown for PRs {list(pending.values())}. Conflict labels left unchanged."
        )


def batches(items, size):
    for start in range(0, len(items), size):
        yield items[start : start + size]


# =========================================================================================
# Label changes and conflict reminders
# =========================================================================================


def process_page(api, prs, conflict_id, source, pushed_sha=None):
    pending = {}
    updates = []
    changed = 0
    for pr in prs:
        if pr["state"] != "OPEN":
            continue
        add, remove, unknown = plan_changes(api, pr, conflict_id, pushed_sha)
        if unknown:
            pending[pr["id"]] = pr["number"]
        if add or remove:
            updates.append((pr, add, remove))
            changed += 1
            if len(updates) == LABEL_BATCH_SIZE:
                update_labels(api, updates)
                updates.clear()
    if updates:
        update_labels(api, updates)
    print(f"{source}: checked {len(prs)}, {changed} to update, {len(pending)} UNKNOWN")
    return pending


def plan_changes(api, pr, conflict_id, pushed_sha):
    """Plan only the changes to the two labels managed by the sync command."""
    number = pr["number"]
    names = {label["name"] for label in pr["labels"]["nodes"]}
    conflicting = {"CONFLICTING": True, "MERGEABLE": False, "UNKNOWN": None}[pr["mergeable"]]
    add, remove = {}, {}
    if FAST_TRACK_LABEL in names and (pushed_sha or conflicting):
        try:
            live = read_managed_pr(api, number, FAST_TRACK_LABEL)
        except REQUEST_ERRORS as error:
            print(f"::warning::Could not check fast-track on PR #{number}: {error}")
            live = None
        if live is not None:
            if live["state"] != "open":
                return add, remove, False
            label_ids = {label["name"]: label["node_id"] for label in live["labels"]}
            names = set(label_ids)
            conflicting = None if live["mergeable"] is None else not live["mergeable"]
            clear = live["head"]["sha"] == pushed_sha if pushed_sha else conflicting
            if clear and FAST_TRACK_LABEL in names:
                remove[FAST_TRACK_LABEL] = label_ids[FAST_TRACK_LABEL]

    if conflicting is not None and conflicting != (CONFLICT_LABEL in names):
        target = add if conflicting else remove
        target[CONFLICT_LABEL] = conflict_id
    return add, remove, conflicting is None


def update_labels(api, updates):
    """Group changes per PR and direction. Never replay a write after an ambiguous failure."""
    inputs, fields = [], []
    variables, operations = {}, {}
    for pr, add, remove in updates:
        for action, labels in (("add", add), ("remove", remove)):
            if not labels:
                continue
            alias = f"{action}{pr['number']}"
            if action == "add":
                inputs.append(f"${alias}: AddLabelsToLabelableInput!")
                fields.append(f"{alias}: addLabelsToLabelable(input: ${alias}) {{ clientMutationId }}")
            else:
                inputs.append(f"${alias}: RemoveLabelsFromLabelableInput!")
                fields.append(f"{alias}: removeLabelsFromLabelable(input: ${alias}) {{ clientMutationId }}")
            variables[alias] = {"labelableId": pr["id"], "labelIds": list(labels.values())}
            operations[alias] = (pr["number"], action, labels)

    query = f"mutation({', '.join(inputs)}) {{ {' '.join(fields)} }}"
    try:
        result = api.request("POST", "graphql", {"query": query, "variables": variables})
    except REQUEST_ERRORS as error:
        print(f"::error::Could not confirm label updates for PRs {[pr['number'] for pr, _, _ in updates]}: {error!r}")
        return

    # GitHub may accept one operation and reject another in the same response.
    data = result.get("data") or {}
    for alias, (number, action, labels) in operations.items():
        if data.get(alias) is None:
            print(f"::error::Failed to update {', '.join(labels)} on #{number}")
            continue
        print(f"PR #{number}: {'added' if action == 'add' else 'removed'} {', '.join(labels)}")
        if action == "add" and CONFLICT_LABEL in labels:
            post_conflict_reminder(api, number)


def post_conflict_reminder(api, number):
    try:
        api.request("POST", f"issues/{number}/comments", {"body": CONFLICT_REMINDER})
    except REQUEST_ERRORS as error:
        print(f"::error::Failed to post conflict reminder on #{number}: {error!r}")
    else:
        print(f"PR #{number}: posted conflict reminder")


# =========================================================================================
# CI Gate Status (update-fast-track)
# =========================================================================================

REVIEW_FOLLOWUP = """
query($owner: String!, $repo: String!, $number: Int!, $sha: GitObjectID!, $after: String) {
  repository(owner: $owner, name: $repo) {
    head: object(oid: $sha) { ... on Commit { committedDate } }
    pullRequest(number: $number) {
      reviews(first: 100, after: $after) {
        nodes {
          submittedAt
          author { type: __typename login ... on User { id: databaseId } }
        }
        pageInfo { hasNextPage endCursor }
      }
    }
  }
}
"""


def update_fast_track(api, number, sha, result, scope):
    # Keep this import local. PR Create and PR Labeler download only
    # pr_labeler.py. Only CI Gate Status checks out the other scripts.
    from pr_ci_prepare import test_scope

    def is_current(live):
        labels = label_names(live)
        return live["head"]["sha"] == sha and scope == test_scope(
            has_ready_precise="ready-precise" in labels, has_main2main="main2main" in labels
        )

    if result == "failed":
        change_label(api, number, FAST_TRACK_LABEL, False, "required tests failed", is_current)
        return

    pr = api.request("GET", f"pulls/{number}")
    if pr["state"] != "open" or not is_current(pr):
        return
    if FAST_TRACK_LABEL in label_names(pr):
        # The conflict scan can have seen UNKNOWN while GitHub was computing
        # mergeability. A later test result may be the first confirmed conflict.
        if has_merge_conflict(pr):
            change_label(
                api,
                number,
                FAST_TRACK_LABEL,
                False,
                "merge conflict",
                lambda live: is_current(live) and has_merge_conflict(live),
            )
        return

    def is_ready(live):
        return (
            not live["draft"]
            and not has_merge_conflict(live)
            and FIRST_TIME_LABEL not in label_names(live)
            and not is_first_timer(live)
        )

    if not is_ready(pr) or is_bot(pr["user"]):
        print(f"PR #{number}: no fast-track addition needed")
        return
    reason = fast_track_reason(api, pr)
    if reason:
        change_label(api, number, FAST_TRACK_LABEL, True, reason, lambda live: is_current(live) and is_ready(live))
    else:
        print(f"PR #{number}: author does not qualify for fast-track")


def has_merge_conflict(pr):
    return pr["mergeable"] is False or CONFLICT_LABEL in label_names(pr)


def fast_track_reason(api, pr):
    login = pr["user"]["login"].casefold()
    if login in FAST_TRACK_DENYLIST:
        return None
    if login in FAST_TRACK_ALLOWLIST:
        return "allowlisted author"
    merged = api.merged_count(login)
    if merged >= MIN_MERGED_PRS:
        return f"{merged} merged PRs"
    if has_review_followup(api, pr):
        return "head commit after the latest human review"
    return None


def has_review_followup(api, pr):
    """The tested commit must be newer than the latest submitted human review."""
    reviewed = False
    cursor = None
    while True:
        data = api.query(REVIEW_FOLLOWUP, number=pr["number"], sha=pr["head"]["sha"], after=cursor)
        repo = data["repository"]
        if not repo["head"]:
            return False
        reviews = repo["pullRequest"]["reviews"]
        for review in reviews["nodes"]:
            reviewer = review["author"]
            if not review["submittedAt"] or not reviewer or reviewer["type"] != "User":
                continue
            if reviewer["id"] == pr["user"]["id"] or is_bot(reviewer):
                continue
            # Both timestamps are UTC. A single review at or after the commit rules it out.
            if review["submittedAt"] >= repo["head"]["committedDate"]:
                return False
            reviewed = True
        if not reviews["pageInfo"]["hasNextPage"]:
            return reviewed
        cursor = reviews["pageInfo"]["endCursor"]


# =========================================================================================
# Command-line entry point
# =========================================================================================


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("label-first-timer", help="Label a first-time contributor when a PR opens.")
    commands.add_parser("sync", help="Sync merge-conflicts and clear fast-track on pushes or conflicts.")
    update = commands.add_parser("update-fast-track", help="Update fast-track based on test results.")
    update.add_argument("--pr", type=int, required=True)
    update.add_argument("--head-sha", required=True)
    update.add_argument("--result", choices=("passed", "failed"), required=True)
    update.add_argument("--scope", required=True)
    args = parser.parse_args()

    api = GitHub(os.environ["GITHUB_REPOSITORY"], os.environ["GH_TOKEN"])
    if args.command == "label-first-timer":
        label_first_timer(api, read_event()["pull_request"])
    elif args.command == "update-fast-track":
        update_fast_track(api, args.pr, args.head_sha, args.result, args.scope)
    else:
        sync_labels(api)


if __name__ == "__main__":
    main()
