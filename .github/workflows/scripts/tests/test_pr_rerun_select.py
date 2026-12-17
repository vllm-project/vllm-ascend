# Copyright (c) 2026 vLLM Ascend contributors.
# Licensed under the Apache License, Version 2.0 (the "License");

"""Unit tests for .github/workflows/scripts/pr_rerun_select.py."""

from __future__ import annotations

import unittest

import pr_rerun_select as prs


class TestPrRerunSelect(unittest.TestCase):
    def test_dispatched_suites_deduplicate_independently(self) -> None:
        # Passing A5 must not shadow a failing precise E2E run on the same SHA.
        runs_by_id = {
            100: {"id": 100, "status": "completed", "conclusion": "success", "event": "pull_request"},
            200: {"id": 200, "status": "completed", "conclusion": "failure", "event": "repository_dispatch"},
            300: {"id": 300, "status": "completed", "conclusion": "success", "event": "repository_dispatch"},
        }
        statuses = [
            {"context": "ci-basic", "state": "success", "target_url": "https://github.com/o/r/actions/runs/100"},
            {"context": "ci-e2e", "state": "failure", "target_url": "https://github.com/o/r/actions/runs/200"},
            {"context": "ci-e2e-a5", "state": "success", "target_url": "https://github.com/o/r/actions/runs/300"},
        ]
        # Run 100 also appears in head_sha runs; must be deduplicated by run_id.
        head_sha_runs = [
            {
                "id": 100,
                "path": prs.PR_TEST_PATH,
                "name": "PR CI",
                "display_title": "PR CI · basic · PR #1",
                "status": "completed",
                "conclusion": "success",
                "event": "pull_request",
            }
        ]
        result = prs.select_candidate_runs(head_sha_runs, statuses, runs_by_id.get)
        by_name = {item["name"]: item for item in result}
        self.assertEqual(set(by_name), {"PR CI (ci-basic)", "PR CI (ci-e2e)", "PR CI (ci-e2e-a5)"})
        self.assertEqual(by_name["PR CI (ci-e2e)"]["id"], 200)
        self.assertEqual(by_name["PR CI (ci-e2e)"]["conclusion"], "failure")

    def test_legacy_e2e_filters_ignored_label_runs_and_keeps_latest(self) -> None:
        head_sha_runs = [
            {
                "id": 100,
                "path": prs.PR_TEST_PATH,
                "name": "E2E",
                "display_title": "[BugFix] old",
                "status": "completed",
                "conclusion": "success",
                "event": "pull_request",
            },
            {
                "id": 200,
                "path": prs.PR_TEST_PATH,
                "name": "E2E",
                "display_title": "[BugFix] current",
                "status": "completed",
                "conclusion": "failure",
                "event": "pull_request",
            },
            {
                "id": 300,
                "path": prs.PR_TEST_PATH,
                "name": "E2E",
                "display_title": "E2E (ignored label): ai-review",
                "status": "completed",
                "conclusion": "skipped",
                "event": "pull_request",
            },
        ]
        result = prs.select_candidate_runs(head_sha_runs, [], lambda _rid: None)
        self.assertEqual(len(result), 1)
        self.assertEqual(result[0]["id"], 200)
        self.assertEqual(result[0]["name"], "E2E")
        self.assertEqual(result[0]["conclusion"], "failure")


if __name__ == "__main__":
    unittest.main()
