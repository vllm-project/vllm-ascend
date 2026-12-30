# Copyright (c) 2026 vLLM Ascend contributors.
# Licensed under the Apache License, Version 2.0.

"""Request GitHub auto-merge after publishing a successful main2main result."""

from __future__ import annotations

import json
import os
import time
import urllib.error
import urllib.request
from http.client import HTTPException, HTTPMessage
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


class GitHubError(RuntimeError):
    def __init__(self, message: str, headers: HTTPMessage, *, permanent: bool):
        super().__init__(message)
        # A throttled request can look like a permission error (HTTP 403).
        value = headers.get("Retry-After", "")
        self.retry_after = int(value) if value.isdecimal() else 0
        self.stop_retrying = self.retry_after > 60 or (permanent and not self.retry_after)


def graphql(query: str, **variables: Any) -> dict[str, Any]:
    request = urllib.request.Request(
        os.environ["GITHUB_GRAPHQL_URL"],
        data=json.dumps({"query": query, "variables": variables}).encode(),
        headers={
            "Authorization": f"Bearer {os.environ['AUTO_MERGE_TOKEN']}",
            "Content-Type": "application/json",
        },
    )
    try:
        with urllib.request.urlopen(request, timeout=20) as response:
            result = json.load(response)
    except urllib.error.HTTPError as error:
        permanent = error.code in {400, 401, 403, 404, 405, 410, 422}
        raise GitHubError(str(error), error.headers, permanent=permanent) from error
    if errors := result.get("errors"):
        message = " ".join(error["message"] for error in errors)
        codes = {error.get("type") for error in errors}
        permanent = bool(codes & {"FORBIDDEN", "NOT_FOUND", "UNAUTHORIZED", "UNPROCESSABLE"})
        raise GitHubError(message, response.headers, permanent=permanent)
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


def main() -> None:
    for attempt in range(3):
        try:
            # Re-read the PR before retrying a mutation whose response may have been lost.
            enable_auto_merge()
            return
        except (OSError, HTTPException, ValueError, RuntimeError) as error:
            if attempt == 2 or (isinstance(error, GitHubError) and error.stop_retrying):
                print(f"::warning::Could not enable main2main auto-merge. {error}")
                return
            delay = max(2**attempt, error.retry_after) if isinstance(error, GitHubError) else 2**attempt
            print(f"Retrying auto-merge in {delay}s. {error}")
            time.sleep(delay)


if __name__ == "__main__":
    main()
