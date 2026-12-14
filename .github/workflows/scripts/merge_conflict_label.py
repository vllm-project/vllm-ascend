# Copyright (c) 2026 vLLM Ascend contributors.
# Licensed under the Apache License, Version 2.0.
"""Maintain the merge-conflicts label without checking out PR code."""

import http.client
import json
import os
import time
import urllib.error
import urllib.request
from collections import Counter
from pathlib import Path

LABEL = "merge-conflicts"
COMMENT = "This pull request has conflicts, please resolve those before we can evaluate the pull request."
PAGE_SIZE = 100
WRITE_BATCH_SIZE = 20
RETRY_DELAYS = (10, 10, 10)
REQUEST_ERRORS = (urllib.error.URLError, TimeoutError, ConnectionError, http.client.IncompleteRead)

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


def github(method, path, body=None):
    request = urllib.request.Request(
        f"https://api.github.com/{path}",
        method=method,
        headers={"Authorization": f"Bearer {os.environ['GH_TOKEN']}", "Content-Type": "application/json"},
        data=json.dumps(body).encode() if body is not None else None,
    )
    with urllib.request.urlopen(request, timeout=30) as response:
        return json.load(response)


def github_read(*args):
    """Retry reads only. A failed response to a write may hide a successful mutation or comment."""
    for attempt, delay in enumerate((1, 2, 4), start=1):
        try:
            return github(*args)
        except urllib.error.HTTPError as error:
            if error.code not in (408, 429, 500, 502, 503, 504):
                raise
            if error.code == 429:
                delay = int(error.headers.get("Retry-After", 60))
            reason = f"HTTP {error.code}"
        except REQUEST_ERRORS as error:
            reason = str(error)
        print(f"GitHub read failed ({reason}). Retry {attempt}/3 in {delay}s")
        time.sleep(delay)
    return github(*args)


def graphql(repo, query, **variables):
    owner, name = repo.split("/")
    variables.update(owner=owner, repo=name, label=LABEL)
    result = github_read("POST", "graphql", {"query": query, "variables": variables})
    if result.get("errors"):
        raise RuntimeError(result["errors"])
    return result["data"]


def open_pr_pages(repo, base):
    cursor = None
    while True:
        data = graphql(repo, OPEN_PRS, base=base, after=cursor, first=PAGE_SIZE)
        page = data["repository"]["pullRequests"]
        yield page["nodes"], data["repository"]["label"]["id"]
        if not page["pageInfo"]["hasNextPage"]:
            return
        cursor = page["pageInfo"]["endCursor"]


def post_reminder(repo, number, changes):
    try:
        github("POST", f"repos/{repo}/issues/{number}/comments", {"body": COMMENT})
    except REQUEST_ERRORS as error:
        changes["comments_failed"] += 1
        print(f"::error::Failed to post conflict reminder on #{number}: {error!r}")
        return
    print(f"Posted conflict reminder on #{number}")


def reconcile(repo, number, changes):
    """Handle a single PR event directly, without a repository scan."""
    pr = github_read("GET", f"repos/{repo}/pulls/{number}")
    if pr["state"] != "open":
        print(f"PR #{number} is closed. Skipping.")
        return
    if pr["mergeable"] is None:
        print(f"PR #{number}: mergeability unknown. Deferring.")
        return pr["node_id"]

    labeled = any(label["name"] == LABEL for label in pr["labels"])
    status = "MERGEABLE" if pr["mergeable"] else "CONFLICTING"
    print(f"PR #{number}: live status={status}, {LABEL}={'present' if labeled else 'absent'}")
    issue = f"repos/{repo}/issues/{number}"
    if not pr["mergeable"] and not labeled:
        github("POST", f"{issue}/labels", {"labels": [LABEL]})
        changes["added"] += 1
        print(f"Added {LABEL} to #{number}")
        post_reminder(repo, number, changes)
    elif pr["mergeable"] and labeled:
        try:
            github("DELETE", f"{issue}/labels/{LABEL}")
            changes["removed"] += 1
            print(f"Removed {LABEL} from #{number}")
        except urllib.error.HTTPError as error:
            # A concurrent PR update may already have removed the label.
            if error.code != 404:
                raise
            print(f"PR #{number}: {LABEL} already absent.")
    else:
        print(f"PR #{number}: label already matches. No change needed.")


def update_labels(repo, prs, label_id, changes):
    """Use one mutation per batch, with an independent result for each PR."""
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
    # GraphQL can return both data and errors. Keep successful writes even when a sibling failed.
    try:
        result = github("POST", "graphql", {"query": query, "variables": variables})
    except REQUEST_ERRORS as error:
        changes["labels_failed"] += len(prs)
        print(f"::error::Could not confirm label updates for {len(prs)} PRs: {error!r}")
        return
    for error in result.get("errors", []):
        print(f"::error::{error['message']}")
    if not result.get("data"):
        changes["labels_failed"] += len(prs)
        print(f"::error::No mutation results for {len(prs)} PRs")
        return
    for pr in prs:
        number = pr["number"]
        if result["data"].get(f"pr{number}") is None:
            print(f"::error::Failed to update {LABEL} on #{number}")
            changes["labels_failed"] += 1
        elif pr["mergeable"] == "CONFLICTING":
            changes["added"] += 1
            print(f"Added {LABEL} to #{number}")
            post_reminder(repo, number, changes)
        else:
            changes["removed"] += 1
            print(f"Removed {LABEL} from #{number}")


def scan(repo, prs, label_id, changes):
    """Apply each page's differences directly. Only unknown PRs need another query."""
    pending = {}
    updates = []
    for pr in prs:
        if pr["state"] != "OPEN":
            continue
        if pr["mergeable"] == "UNKNOWN":
            pending[pr["id"]] = pr["number"]
            continue
        labeled = any(label["name"] == LABEL for label in pr["labels"]["nodes"])
        if labeled != (pr["mergeable"] == "CONFLICTING"):
            updates.append(pr)

    for start in range(0, len(updates), WRITE_BATCH_SIZE):
        batch = updates[start : start + WRITE_BATCH_SIZE]
        print(f"Updating {LABEL} on {len(batch)} PRs: {[pr['number'] for pr in batch]}")
        update_labels(repo, batch, label_id, changes)
    return pending


def main():
    repo = os.environ["GITHUB_REPOSITORY"]
    event = os.environ["GITHUB_EVENT_NAME"]
    changes = Counter()
    if event == "pull_request_target":
        payload = json.loads(Path(os.environ["GITHUB_EVENT_PATH"]).read_text())
        number = payload["number"]
        print(f"{event}.{payload['action']}: checking {repo} PR #{number}")
        scanned = 1
        node_id = reconcile(repo, number, changes)
        pending = {node_id: number} if node_id else {}
    else:
        base = os.environ["GITHUB_REF_NAME"] if event == "push" else None
        print(f"{event}: scanning open PRs in {repo} (base={base or 'all branches'})")
        scanned = 0
        pending = {}
        for page, (prs, label_id) in enumerate(open_pr_pages(repo, base), start=1):
            scanned += len(prs)
            states = Counter(pr["mergeable"] for pr in prs)
            print(
                f"Page {page}: {len(prs)} PRs, mergeable={states['MERGEABLE']}, "
                f"conflicting={states['CONFLICTING']}, unknown={states['UNKNOWN']}"
            )
            pending.update(scan(repo, prs, label_id, changes))

    # Finish every page before waiting. Retry only unresolved PRs, in batches.
    for attempt, delay in enumerate(RETRY_DELAYS, start=1):
        if not pending:
            break
        print(f"Retry {attempt}/{len(RETRY_DELAYS)}: checking {len(pending)} unresolved PRs in {delay}s")
        time.sleep(delay)
        ids = list(pending)
        pending = {}
        for start in range(0, len(ids), PAGE_SIZE):
            data = graphql(repo, PENDING_PRS, ids=ids[start : start + PAGE_SIZE])
            pending.update(scan(repo, data["nodes"], data["repository"]["label"]["id"], changes))
    if pending:
        print(f"::warning::Mergeability still unknown for PRs {list(pending.values())}. Labels left unchanged.")
    print(
        f"Summary: scanned={scanned}, added={changes['added']}, removed={changes['removed']}, unknown={len(pending)}, "
        f"labels_failed={changes['labels_failed']}, comments_failed={changes['comments_failed']}"
    )
    if changes["labels_failed"] or changes["comments_failed"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
