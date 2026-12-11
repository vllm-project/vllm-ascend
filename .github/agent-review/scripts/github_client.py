"""Pure GitHub REST & GraphQL API client scoped to one repository and pull request."""

from __future__ import annotations

import json
import subprocess
import sys
from functools import cached_property
from typing import Any
from urllib.parse import quote


class GitHubClient:
    """Authenticated GitHub REST & GraphQL client (API transport only, no Markdown rendering)."""

    def __init__(self, repo: str, pr: int):
        self.repo = repo
        self.pr = pr

    def api(self, endpoint: str, *args: str, payload: dict[str, Any] | None = None) -> Any:
        """Return the JSON response from the authenticated GitHub CLI."""
        command = ["gh", "api", endpoint, *args]
        if payload is not None:
            command.extend(["--input", "-"])

        response = subprocess.run(
            command, input=json.dumps(payload) if payload is not None else None, text=True, capture_output=True
        )
        if response.returncode:
            print(response.stderr, file=sys.stderr, end="")
            response.check_returncode()

        return json.loads(response.stdout) if response.stdout.strip() else None

    def graphql(self, name: str, fields: str, **values: Any) -> Any:
        """Run one GraphQL mutation taking a single `$input` argument."""
        input_type = name[0].upper() + name[1:] + "Input"
        query = f"mutation($input: {input_type}!) {{ {name}(input: $input) {{ {fields} }} }}"

        return self.api("graphql", payload={"query": query, "variables": {"input": values}})["data"][name]

    @cached_property
    def bot_id(self) -> int:
        return int(self.api("user")["id"])

    def get_pull(self) -> dict[str, Any]:
        return self.api(f"{self.repo}/pulls/{self.pr}")

    def _paginated_comments(self, resource: str) -> list[dict[str, Any]]:
        pages = self.api(f"{self.repo}/{resource}/{self.pr}/comments?per_page=100", "--paginate", "--slurp")
        return [comment for page in pages for comment in page]

    def issue_comments(self) -> list[dict[str, Any]]:
        return self._paginated_comments("issues")

    def review_comments(self) -> list[dict[str, Any]]:
        return self._paginated_comments("pulls")

    def get_issue_comment(self, comment_id: int) -> dict[str, Any]:
        return self.api(f"{self.repo}/issues/comments/{comment_id}")

    def create_issue_comment(self, body: str) -> dict[str, Any]:
        return self.api(f"{self.repo}/issues/{self.pr}/comments", payload={"body": body})

    def update_issue_comment(self, comment_id: int, body: str) -> dict[str, Any]:
        return self.api(f"{self.repo}/issues/comments/{comment_id}", "--method", "PATCH", payload={"body": body})

    def delete_issue_comment(self, comment_id: int) -> None:
        self.api(f"{self.repo}/issues/comments/{comment_id}", "--method", "DELETE")

    def get_review_comment(self, comment_id: int) -> dict[str, Any]:
        return self.api(f"{self.repo}/pulls/comments/{comment_id}")

    def reply_review_comment(self, comment_id: int, body: str) -> dict[str, Any]:
        return self.api(f"{self.repo}/pulls/{self.pr}/comments/{comment_id}/replies", payload={"body": body})

    def update_review_comment(self, comment_id: int, body: str) -> dict[str, Any]:
        return self.api(f"{self.repo}/pulls/comments/{comment_id}", "--method", "PATCH", payload={"body": body})

    def delete_review_comment(self, comment_id: int) -> None:
        self.api(f"{self.repo}/pulls/comments/{comment_id}", "--method", "DELETE")

    def add_labels(self, *names: str) -> None:
        if names:
            self.api(f"{self.repo}/issues/{self.pr}/labels", payload={"labels": list(names)})

    def remove_labels(self, existing: set[str], *names: str) -> None:
        for name in names:
            if name in existing:
                self.api(f"{self.repo}/issues/{self.pr}/labels/{name}", "--method", "DELETE")

    def set_commit_status(self, head: str, status: str, target_url: str) -> None:
        self.api(
            f"{self.repo}/statuses/{head}",
            payload={"state": status, "context": "ai-review", "target_url": target_url},
        )

    def resolve_thread(self, thread_id: str) -> None:
        self.graphql("resolveReviewThread", "thread { id }", threadId=thread_id)

    def resolve_commit_sha(self, repo_slug: str, ref: str) -> str:
        return self.api(f"repos/{repo_slug}/commits/{quote(ref, safe='')}")["sha"]
