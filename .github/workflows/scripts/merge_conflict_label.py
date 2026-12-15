# Copyright (c) 2026 vLLM Ascend contributors.
# Licensed under the Apache License, Version 2.0.
"""Maintain the merge-conflicts label without checking out PR code."""

import json
import os
import time
import urllib.error
import urllib.request
from http.client import IncompleteRead
from itertools import count
from pathlib import Path

LABEL = "merge-conflicts"
COMMENT = "This pull request has conflicts, please resolve those before we can evaluate the pull request."
PAGE_SIZE = 100
WRITE_BATCH_SIZE = 20
RETRY_DELAYS = (10, 10, 10)
REQUEST_ERRORS = (urllib.error.URLError, TimeoutError, ConnectionError, IncompleteRead, json.JSONDecodeError)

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
PENDING_PRS = (
    """
query($owner: String!, $repo: String!, $label: String!, $ids: [ID!]!) {
  repository(owner: $owner, name: $repo) { label(name: $label) { id } }
  nodes(ids: $ids) { ...ConflictStatus }
}
"""
    + PR_FIELDS
)


class QueryError(Exception):
    """The GraphQL response cannot be used to decide label changes."""


READ_ERRORS = REQUEST_ERRORS + (QueryError,)


class GitHub:
    def __init__(self, repo):
        self.repo = repo

    def request(self, method, path, body=None):
        """Send one request. Never replay writes after an ambiguous failure."""
        request = urllib.request.Request(
            f"https://api.github.com/{path}",
            method=method,
            headers={"Authorization": f"Bearer {os.environ['GH_TOKEN']}", "Content-Type": "application/json"},
            data=json.dumps(body).encode() if body is not None else None,
        )
        with urllib.request.urlopen(request, timeout=30) as response:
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
        variables.update(owner=owner, repo=name, label=LABEL)
        result = self.read("POST", "graphql", {"query": query, "variables": variables})
        if result.get("errors"):
            raise QueryError("GraphQL query failed")
        data = result["data"]
        label = data["repository"]["label"]
        if label is None:
            raise QueryError(f"Missing label {LABEL}")
        return data, label["id"]


def has_conflict_label(labels):
    return any(label["name"] == LABEL for label in labels)


def on_label_change(api, number, added):
    """Report confirmed changes only. A failed comment does not undo the label."""
    if not added:
        print(f"PR #{number}: removed {LABEL}")
        return
    print(f"PR #{number}: added {LABEL}")
    try:
        api.request("POST", f"repos/{api.repo}/issues/{number}/comments", {"body": COMMENT})
    except REQUEST_ERRORS as error:
        print(f"::error::Failed to post conflict reminder on #{number}: {error!r}")
    else:
        print(f"PR #{number}: posted conflict reminder")


def reconcile_pr(api, number):
    """Check only the PR that triggered this run. Defer an unknown result to the batch query."""
    try:
        pr = api.read("GET", f"repos/{api.repo}/pulls/{number}")
    except REQUEST_ERRORS as error:
        print(f"::error::Could not read PR #{number}: {error!r}")
        return {}
    if pr["state"] != "open":
        print(f"PR #{number}: closed, skipped")
        return {}
    if pr["mergeable"] is None:
        print(f"PR #{number}: UNKNOWN, deferring label check")
        return {pr["node_id"]: number}

    needs_label = not pr["mergeable"]
    if needs_label == has_conflict_label(pr["labels"]):
        status = "CONFLICTING" if needs_label else "MERGEABLE"
        print(f"PR #{number}: {status}, {LABEL} {'present' if needs_label else 'absent'}, unchanged")
        return {}

    labels = f"repos/{api.repo}/issues/{number}/labels"
    try:
        if needs_label:
            api.request("POST", labels, {"labels": [LABEL]})
        else:
            api.request("DELETE", f"{labels}/{LABEL}")
    except REQUEST_ERRORS as error:
        # A concurrent scan may already have removed the label.
        if not needs_label and isinstance(error, urllib.error.HTTPError) and error.code == 404:
            print(f"PR #{number}: {LABEL} already absent")
            return {}
        print(f"::error::Failed to update {LABEL} on #{number}: {error!r}")
    else:
        on_label_change(api, number, needs_label)
    return {}


def update_labels(api, prs, label_id):
    """Send one mutation and notify only PRs whose addition succeeded."""
    inputs = ["$label: ID!"]
    fields = []
    variables = {"label": label_id}
    for pr in prs:
        alias = f"pr{pr['number']}"
        action = "addLabelsToLabelable" if pr["mergeable"] == "CONFLICTING" else "removeLabelsFromLabelable"
        inputs.append(f"${alias}: ID!")
        fields.append(f"{alias}: {action}(input: {{labelableId: ${alias}, labelIds: [$label]}}) {{ clientMutationId }}")
        variables[alias] = pr["id"]

    query = f"mutation({', '.join(inputs)}) {{ {' '.join(fields)} }}"
    try:
        result = api.request("POST", "graphql", {"query": query, "variables": variables})
    except REQUEST_ERRORS as error:
        print(f"::error::Could not confirm label updates for PRs {[pr['number'] for pr in prs]}: {error!r}")
        return

    # A partial GraphQL failure can leave successful sibling mutations in data.
    data = result.get("data") or {}
    for pr in prs:
        number = pr["number"]
        if data.get(f"pr{number}") is None:
            print(f"::error::Failed to update {LABEL} on #{number}")
        else:
            on_label_change(api, number, pr["mergeable"] == "CONFLICTING")


def batches(items, size):
    for start in range(0, len(items), size):
        yield items[start : start + size]


def process_page(api, prs, label_id, source):
    pending = {}
    updates = []
    for pr in prs:
        if pr["state"] != "OPEN":
            continue
        if pr["mergeable"] == "UNKNOWN":
            pending[pr["id"]] = pr["number"]
            continue
        labeled = has_conflict_label(pr["labels"]["nodes"])
        if labeled != (pr["mergeable"] == "CONFLICTING"):
            updates.append(pr)

    print(f"{source}: {len(prs)} PRs, {len(updates)} to update, {len(pending)} UNKNOWN")
    for batch in batches(updates, WRITE_BATCH_SIZE):
        update_labels(api, batch, label_id)
    return pending


def scan_open_prs(api, base):
    """Apply each page before fetching the next. Keep pending PRs if pagination fails."""
    pending = {}
    cursor = None
    for page_number in count(1):
        try:
            data, label_id = api.query(OPEN_PRS, base=base, after=cursor, first=PAGE_SIZE)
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
    for attempt, delay in enumerate(RETRY_DELAYS, start=1):
        if not pending:
            return
        print(f"Retry {attempt}/{len(RETRY_DELAYS)}: rechecking {len(pending)} unresolved PRs in {delay}s")
        time.sleep(delay)
        next_pending = {}
        for ids in batches(list(pending), PAGE_SIZE):
            try:
                data, label_id = api.query(PENDING_PRS, ids=ids)
            except READ_ERRORS as error:
                print(f"::error::Could not recheck PRs {[pending[i] for i in ids]}: {error!r}")
                continue
            next_pending.update(process_page(api, data["nodes"], label_id, "Recheck"))
        pending = next_pending
    if pending:
        print(f"::warning::Mergeability still unknown for PRs {list(pending.values())}. Labels left unchanged.")


def main():
    event = os.environ["GITHUB_EVENT_NAME"]
    api = GitHub(os.environ["GITHUB_REPOSITORY"])
    if event == "pull_request_target":
        payload = json.loads(Path(os.environ["GITHUB_EVENT_PATH"]).read_text())
        pending = reconcile_pr(api, payload["number"])
    else:
        base = os.environ["GITHUB_REF_NAME"] if event == "push" else None
        pending = scan_open_prs(api, base)
    retry_unknown(api, pending)


if __name__ == "__main__":
    main()
