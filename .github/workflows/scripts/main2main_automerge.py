# Copyright (c) 2026 vLLM Ascend contributors.
# Licensed under the Apache License, Version 2.0.

"""Request GitHub auto-merge after publishing a successful main2main result."""

from __future__ import annotations

import json
import os
import urllib.request
from typing import Any

PR_QUERY = """
query($owner: String!, $repo: String!, $number: Int!) {
  repository(owner: $owner, name: $repo) {
    pullRequest(number: $number) {
      id
      state
      isDraft
      baseRefName
      headRefOid
      labels(first: 100) { nodes { name } }
      autoMergeRequest { mergeMethod }
      mergeStateStatus
    }
  }
}
"""

ENABLE_MUTATION = """
mutation($pullRequestId: ID!, $expectedHeadOid: GitObjectID!) {
  enablePullRequestAutoMerge(input: {
    pullRequestId: $pullRequestId
    expectedHeadOid: $expectedHeadOid
    mergeMethod: SQUASH
  }) {
    pullRequest { autoMergeRequest { mergeMethod } }
  }
}
"""


def graphql(query: str, **variables: Any) -> dict[str, Any]:
    request = urllib.request.Request(
        os.environ["GITHUB_GRAPHQL_URL"],
        data=json.dumps({"query": query, "variables": variables}).encode(),
        headers={
            "Authorization": f"Bearer {os.environ['AUTO_MERGE_TOKEN']}",
            "Content-Type": "application/json",
        },
    )
    with urllib.request.urlopen(request, timeout=20) as response:
        result = json.load(response)
    if result.get("errors"):
        raise RuntimeError(" ".join(error["message"] for error in result["errors"]))
    return result["data"]


def skip_reason(pr: dict[str, Any], head_sha: str) -> str | None:
    """Recheck live PR metadata because it can change during the full suite."""
    if pr["state"] != "OPEN" or pr["isDraft"] or pr["baseRefName"] != "main":
        return "PR must be open, ready for review and targeting main"
    if pr["headRefOid"] != head_sha:
        return "PR head changed during CI"
    if not any(label["name"] == "main2main" for label in pr["labels"]["nodes"]):
        return "main2main label was removed"
    if pr["autoMergeRequest"]:
        return "auto-merge is already enabled"
    if pr["mergeStateStatus"] == "CLEAN":
        return "PR is already mergeable and can be merged manually"
    return None


def enable_auto_merge() -> None:
    owner, repo = os.environ["GITHUB_REPOSITORY"].split("/")
    number = int(os.environ["PR_NUMBER"])
    head_sha = os.environ["HEAD_SHA"]
    data = graphql(PR_QUERY, owner=owner, repo=repo, number=number)
    pr = data["repository"]["pullRequest"]
    reason = skip_reason(pr, head_sha)
    if reason:
        print(f"Skipping auto-merge for PR #{number}. {reason}.")
        return

    # A push can still race the live query. Bind the mutation to the tested commit.
    result = graphql(ENABLE_MUTATION, pullRequestId=pr["id"], expectedHeadOid=head_sha)
    enabled = result["enablePullRequestAutoMerge"]["pullRequest"]["autoMergeRequest"]
    if not enabled:
        raise RuntimeError("GitHub did not confirm the auto-merge request")
    print(f"Enabled {enabled['mergeMethod']} auto-merge for PR #{number} at {head_sha[:12]}.")


if __name__ == "__main__":
    try:
        enable_auto_merge()
    except (OSError, RuntimeError, json.JSONDecodeError) as error:
        print(f"::warning::Could not enable main2main auto-merge. {error}")
