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

"""Select candidate workflow runs to rerun for `/ci rerun`.

Combines two run sources for a PR head SHA:
1. Suite commit statuses (Combined Status API ``/commits/{sha}/status``) for
   ``ci-basic``, ``ci-e2e``, and ``ci-e2e-main2main``, resolving
   each dispatched run's ID from its ``target_url`` so every suite deduplicates
   independently (a passing main2main run never shadows a failing precise run).
2. Direct ``actions/runs?head_sha=<sha>`` runs for legacy release branches
   (``E2E``) and other PR workflows, excluding cancellation-only pushes
   and ignored labels. Runs present in both sources are only rerun once.
"""

from __future__ import annotations

import json
import os
import sys
import urllib.request
from collections.abc import Callable
from typing import Any

API_ROOT = "https://api.github.com"
SUITE_CONTEXTS = ("ci-basic", "ci-e2e", "ci-e2e-main2main")
PR_TEST_PATH = ".github/workflows/pr_test.yaml"
PR_CANCEL_PATH = ".github/workflows/pr_cancel_command.yml"
IGNORED_E2E_PREFIX = "E2E (ignored label): "


def extract_run_id(target_url: str) -> int | None:
    """Extract a GitHub Actions workflow run ID from a status target_url."""
    marker = "/actions/runs/"
    if marker not in target_url:
        return None
    tail = target_url.rsplit(marker, 1)[-1].split("/", 1)[0].split("?", 1)[0]
    return int(tail) if tail.isdigit() else None


def select_candidate_runs(
    head_sha_runs: list[dict[str, Any]],
    combined_statuses: list[dict[str, Any]],
    fetch_run: Callable[[int], dict[str, Any] | None],
) -> list[dict[str, Any]]:
    """Return deduplicated latest candidate runs across suites and head-SHA runs."""
    latest_by_name: dict[str, dict[str, Any]] = {}
    seen_ids: set[int] = set()
    seen_ctx: set[str] = set()

    # 1. Suite commit statuses (new flow: each suite keeps its own bucket).
    for status in combined_statuses:
        ctx = status.get("context", "")
        if ctx not in SUITE_CONTEXTS or ctx in seen_ctx:
            continue
        seen_ctx.add(ctx)
        run_id = extract_run_id(status.get("target_url") or "")
        if run_id is None or run_id in seen_ids:
            continue
        run = fetch_run(run_id)
        if not run:
            continue
        seen_ids.add(run_id)
        label = f"PR CI ({ctx})"
        latest_by_name[label] = {
            "id": run_id,
            "name": label,
            "status": run.get("status", ""),
            "conclusion": run.get("conclusion") or "null",
            "event": run.get("event", ""),
        }

    # 2. Direct head_sha runs (legacy release branches + non-pr_test workflows).
    for run in head_sha_runs:
        run_id = int(run["id"])
        if run_id in seen_ids:
            continue
        path = run.get("path", "")
        # Replaying a push cancellation would cancel the current PR CI run.
        if path == PR_CANCEL_PATH and run.get("event") == "pull_request":
            continue
        title = run.get("display_title") or ""
        if path == PR_TEST_PATH and title.startswith(IGNORED_E2E_PREFIX):
            continue
        name = "E2E" if path == PR_TEST_PATH else (run.get("name") or "")
        prev = latest_by_name.get(name)
        if prev is None or run_id > prev["id"]:
            latest_by_name[name] = {
                "id": run_id,
                "name": name,
                "status": run.get("status", ""),
                "conclusion": run.get("conclusion") or "null",
                "event": run.get("event", ""),
            }

    return list(latest_by_name.values())


def main() -> int:
    repo = os.environ["REPO"]
    sha = os.environ["PR_SHA"]
    token = os.environ["GITHUB_TOKEN"]
    headers = {
        "Authorization": f"Bearer {token}",
        "Accept": "application/vnd.github+json",
    }

    def get_json(url: str) -> Any:
        req = urllib.request.Request(url, headers=headers)
        with urllib.request.urlopen(req, timeout=30) as resp:
            return json.loads(resp.read().decode("utf-8"))

    runs_data = get_json(
        f"{API_ROOT}/repos/{repo}/actions/runs?head_sha={sha}&per_page=100&sort=created&direction=desc"
    )
    combined = get_json(f"{API_ROOT}/repos/{repo}/commits/{sha}/status?per_page=100")
    statuses = (combined or {}).get("statuses", []) if isinstance(combined, dict) else []

    def fetch_run(run_id: int) -> dict[str, Any] | None:
        try:
            data = get_json(f"{API_ROOT}/repos/{repo}/actions/runs/{run_id}")
            return data if isinstance(data, dict) else None
        except Exception:  # noqa: BLE001 - tolerate deleted/inaccessible runs
            return None

    candidates = select_candidate_runs(
        (runs_data or {}).get("workflow_runs", []),
        statuses,
        fetch_run,
    )
    for item in candidates:
        print(f"{item['id']}|{item['name']}|{item['status']}|{item['conclusion']}|{item['event']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
