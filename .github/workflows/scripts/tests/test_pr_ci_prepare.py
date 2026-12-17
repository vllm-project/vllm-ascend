# Copyright (c) 2026 vLLM Ascend contributors.
# Licensed under the Apache License, Version 2.0 (the "License");

"""Unit tests for .github/workflows/scripts/pr_ci_prepare.py."""

from __future__ import annotations

import json
import unittest

import pr_ci_prepare as prep


class TestPrCiPrepare(unittest.TestCase):
    def test_extract_run_id(self) -> None:
        self.assertEqual(
            prep.extract_run_id("https://github.com/vllm-project/vllm-ascend/actions/runs/123456789"),
            123456789,
        )
        self.assertEqual(
            prep.extract_run_id("https://github.com/org/repo/actions/runs/42/job/99"),
            42,
        )
        self.assertIsNone(prep.extract_run_id(""))
        self.assertIsNone(prep.extract_run_id("https://github.com/org/repo/pull/1"))

    def test_has_valid_title(self) -> None:
        for title in (
            "[BugFix] Fix OOM",
            "[CI] Refactor pr_test",
            "Add feature [Feature]",
            "[revert] Undo change",
        ):
            with self.subTest(title=title):
                self.assertTrue(prep.has_valid_title(title))
        for title in ("", "   ", "Fix bug without tag", "[Unknown] Foo"):
            with self.subTest(title=title):
                self.assertFalse(prep.has_valid_title(title))

    def test_path_filters(self) -> None:
        cases = [
            # Docs only: nothing matches src/non_ut_src/ci_pipeline_logic/ut_relevant
            (["docs/source/guide.md", "vllm_ascend/README.md"], False, False, False, False, False),
            # Comment-only patch catalog excluded from src & non_ut_src
            (["vllm_ascend/patch/__init__.py"], False, False, False, False, False),
            # UT-only PR: src=True, non_ut_src=False, ut_relevant=False (test_*.py excluded)
            (["tests/ut/worker/test_foo.py"], False, True, False, False, False),
            # Shared test helper: src=False, ut_relevant=True
            (["tests/e2e/common/helper.py"], False, False, False, False, True),
            # Core source change: src=True, non_ut_src=True
            (["vllm_ascend/worker/model_runner.py"], False, True, True, False, False),
            # Requirements change: lint_tracker + src + non_ut_src + ci_pipeline_logic
            (["requirements.txt"], True, True, True, True, False),
            # Workflow-only CI logic change: ci_pipeline_logic=True, ut_relevant=True, src=False
            ([".github/workflows/pr_test.yaml"], False, False, False, True, True),
            # Dockerfile: ut_relevant=True
            (["Dockerfile.a3"], False, False, False, False, True),
        ]
        for files, lint_t, src, non_ut, ci_logic, ut_rel in cases:
            with self.subTest(files=files):
                res = prep.evaluate_path_filters(files)
                self.assertEqual(res["lint_tracker"], lint_t)
                self.assertEqual(res["src"], src)
                self.assertEqual(res["non_ut_src"], non_ut)
                self.assertEqual(res["ci_pipeline_logic"], ci_logic)
                self.assertEqual(res["ut_relevant"], ut_rel)

    def test_resolve_vllm_refs(self) -> None:
        main_out = prep.resolve_vllm_refs("main", False, "v0.19.0", "ebf0f0c00ceaff5d77d097b8aedd73dfe8d06c71")
        self.assertEqual(main_out["target"], "main")
        self.assertEqual(json.loads(main_out["vllm_versions"]), ["ebf0f0c00ceaff5d77d097b8aedd73dfe8d06c71"])
        self.assertEqual(
            json.loads(main_out["cpu_ut_versions"]),
            ["ebf0f0c00ceaff5d77d097b8aedd73dfe8d06c71", "v0.19.0"],
        )

        mm_out = prep.resolve_vllm_refs("main", True, "v0.19.0", "ebf0f0c00ceaff5d77d097b8aedd73dfe8d06c71")
        self.assertEqual(
            json.loads(mm_out["vllm_versions"]),
            ["ebf0f0c00ceaff5d77d097b8aedd73dfe8d06c71", "v0.19.0"],
        )

        rel_out = prep.resolve_vllm_refs(
            "releases/v0.34.0", True, "v0.19.0", "ebf0f0c00ceaff5d77d097b8aedd73dfe8d06c71"
        )
        self.assertEqual(rel_out["target"], "release")
        self.assertEqual(json.loads(rel_out["vllm_versions"]), ["v0.19.0"])
        self.assertEqual(json.loads(rel_out["cpu_ut_versions"]), ["v0.19.0"])

    def test_classify_e2e_guard(self) -> None:
        # Active pending run -> busy
        self.assertEqual(
            prep.classify_e2e_guard(
                {"ci-basic": ("pending", "https://github.com/o/r/actions/runs/1")},
                {"ci-basic"},
                has_ready_precise=False,
                has_ready_a5=False,
                has_main2main=False,
            ),
            "busy",
        )
        # Stale pending (cancelled run, not in active_contexts) -> idle (not busy, not passed)
        self.assertEqual(
            prep.classify_e2e_guard(
                {"ci-basic": ("pending", "https://github.com/o/r/actions/runs/1")},
                set(),
                has_ready_precise=False,
                has_ready_a5=False,
                has_main2main=False,
            ),
            "idle",
        )
        # Fresh commit on unlabeled PR (no statuses yet) -> idle (must NOT be already_passed!)
        self.assertEqual(
            prep.classify_e2e_guard(
                {},
                set(),
                has_ready_precise=False,
                has_ready_a5=False,
                has_main2main=False,
            ),
            "idle",
        )
        # Unlabeled PR with green ci-basic -> already_passed
        self.assertEqual(
            prep.classify_e2e_guard(
                {"ci-basic": ("success", "")},
                set(),
                has_ready_precise=False,
                has_ready_a5=False,
                has_main2main=False,
            ),
            "already_passed",
        )
        # Incremental A5 after precise passed -> idle
        self.assertEqual(
            prep.classify_e2e_guard(
                {"ci-basic": ("success", ""), "ci-e2e": ("success", "")},
                set(),
                has_ready_precise=True,
                has_ready_a5=True,
                has_main2main=False,
            ),
            "idle",
        )
        # Failed required suite -> already_failed
        self.assertEqual(
            prep.classify_e2e_guard(
                {"ci-basic": ("success", ""), "ci-e2e": ("failure", "")},
                set(),
                has_ready_precise=True,
                has_ready_a5=True,
                has_main2main=False,
            ),
            "already_failed",
        )

    def test_is_actor_authorized(self) -> None:
        # Any PR author (including first-time contributors) -> allowed
        self.assertTrue(prep.is_actor_authorized("alice", "alice", "")[0])
        # Triage+ maintainer -> allowed
        self.assertTrue(prep.is_actor_authorized("maint", "alice", "triage")[0])
        # Non-author without triage+ -> denied
        self.assertFalse(prep.is_actor_authorized("other", "alice", "read")[0])

    def test_codeql_languages(self) -> None:
        self.assertEqual(prep.codeql_languages(["docs/guide.md"]), [])
        self.assertEqual(
            prep.codeql_languages(["vllm_ascend/a.py", ".github/workflows/pr_test.yaml", "csrc/op.cpp"]),
            [
                {"language": "python"},
                {"language": "actions"},
                {"language": "cpp", "build-mode": "none"},
            ],
        )

    def test_resolve_lint_image(self) -> None:
        self.assertTrue(prep.resolve_lint_image("main").endswith(":lint-main"))
        self.assertTrue(prep.resolve_lint_image("releases/v0.35.0").endswith(":lint-releases-v0.35.0"))


if __name__ == "__main__":
    unittest.main()
