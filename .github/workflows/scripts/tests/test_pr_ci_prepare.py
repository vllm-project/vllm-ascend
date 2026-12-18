# Copyright (c) 2026 vLLM Ascend contributors.
# Licensed under the Apache License, Version 2.0 (the "License");

"""Unit tests for .github/workflows/scripts/pr_ci_prepare.py."""

from __future__ import annotations

import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest import mock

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

        for bad_tag in ("0.19.0", "v1.2", "v1.2.x", ""):
            with self.subTest(bad_tag=bad_tag), self.assertRaises(ValueError):
                prep.resolve_vllm_refs("main", False, bad_tag, "ebf0f0c0")
        for bad_sha in ("123456", "not-a-hex-sha", "ABCDEF12", ""):
            with self.subTest(bad_sha=bad_sha), self.assertRaises(ValueError):
                prep.resolve_vllm_refs("main", False, "v0.19.0", bad_sha)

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

    def test_codeql_gate_is_ci_pipeline_logic(self) -> None:
        res = prep.evaluate_path_filters([".github/workflows/scripts/codeql_gate.py"])
        self.assertTrue(res["ci_pipeline_logic"])

    def _run_cmd(self, fn, env: dict[str, str]) -> tuple[int, dict[str, str]]:
        with tempfile.TemporaryDirectory() as tmp:
            out_file = Path(tmp) / "out.txt"
            with mock.patch.dict(os.environ, env, clear=True):
                rc = fn(str(out_file))
            parsed: dict[str, str] = {}
            if out_file.exists():
                for line in out_file.read_text(encoding="utf-8").splitlines():
                    if "=" in line:
                        k, v = line.split("=", 1)
                        parsed[k] = v
            return rc, parsed

    def test_cmd_resolve_basic_mode(self) -> None:
        rc, out = self._run_cmd(
            prep.cmd_resolve,
            {
                "EVENT_NAME": "pull_request",
                "GITHUB_REPOSITORY": "o/r",
                "GITHUB_RUN_ID": "10",
                "PR_LABELS_JSON": '["ready-precise"]',
                "PR_NUMBER_EV": "42",
                "PR_HEAD_SHA_EV": "deadbeef",
                "PR_HEAD_REPO_EV": "fork/r",
                "PR_BASE_REF_EV": "main",
                "PR_BASE_SHA_EV": "cafebabe",
                "PR_TITLE_EV": "[CI] test",
            },
        )
        self.assertEqual(rc, 0)
        self.assertEqual(out["mode"], "basic")
        self.assertEqual(out["proceed"], "true")
        self.assertEqual(out["has_ready_precise"], "true")

    @staticmethod
    def _make_pr(state="open", merged=False, base_ref="main", author="alice", labels=()):
        return {
            "number": 42,
            "state": state,
            "merged": merged,
            "title": "[CI] ok",
            "user": {"login": author},
            "head": {"sha": "abc1234", "repo": {"full_name": "fork/r"}},
            "base": {"ref": base_ref, "sha": "def5678"},
            "labels": [{"name": lbl} for lbl in labels],
        }

    def test_cmd_resolve_dispatch_refusals_and_inflight_basic(self) -> None:
        base_env = {
            "EVENT_NAME": "repository_dispatch",
            "EVENT_ACTION": "pr-ci-run",
            "GITHUB_REPOSITORY": "o/r",
            "GITHUB_RUN_ID": "99",
            "GITHUB_TOKEN": "tok",
            "PAYLOAD_PR": "42",
            "PAYLOAD_COMMENT": "77",
            "PAYLOAD_ACTOR": "alice",
        }
        make_pr = self._make_pr

        # Unauthorized non-author
        with mock.patch.object(
            prep,
            "gh_request",
            side_effect=[
                (200, make_pr(author="bob")),
                (200, {"role_name": "read"}),
            ],
        ):
            rc, out = self._run_cmd(prep.cmd_resolve, base_env)
        self.assertEqual((rc, out["proceed"], out["refuse_state"]), (0, "false", "unauthorized"))

        # Merged PR / uncovered base branch
        for pr_obj in (make_pr(merged=True), make_pr(state="closed"), make_pr(base_ref="feature/x")):
            with mock.patch.object(prep, "gh_request", return_value=(200, pr_obj)):
                rc, out = self._run_cmd(prep.cmd_resolve, base_env)
            self.assertEqual((rc, out["proceed"], out["refuse_state"]), (0, "false", "refused"))

        # In-flight basic-mode run blocks /ci run as busy (F010)
        with mock.patch.object(
            prep,
            "gh_request",
            side_effect=[
                (200, make_pr()),
                (200, {"state": "pending", "statuses": []}),
                (
                    200,
                    {
                        "workflow_runs": [
                            {
                                "id": 55,
                                "path": ".github/workflows/pr_test.yaml",
                                "event": "pull_request",
                                "status": "in_progress",
                            }
                        ]
                    },
                ),
            ],
        ):
            rc, out = self._run_cmd(prep.cmd_resolve, base_env)
        self.assertEqual((rc, out["proceed"], out["guard"]), (0, "false", "busy"))

        # Idle e2e run writes pending ci-basic AND resets ci-gate check run to in_progress
        posted_contexts: list[str] = []
        responses = iter(
            [
                (200, make_pr()),
                (200, {"state": "pending", "statuses": []}),
                (200, {"workflow_runs": []}),
                (201, {}),
                (200, {"check_runs": []}),
                (201, {}),
            ]
        )

        def fake_req(url, token, body=None, method=None):
            if method == "POST" and isinstance(body, dict) and "context" in body:
                posted_contexts.append(f"{body['context']}:{body['state']}:{token}")
            elif method == "POST" and isinstance(body, dict) and body.get("name") == "ci-gate":
                posted_contexts.append(f"ci-gate:{body['status']}:{token}")
            return next(responses)

        with mock.patch.object(prep, "gh_request", side_effect=fake_req):
            rc, out = self._run_cmd(prep.cmd_resolve, {**base_env, "CHECK_TOKEN": "gh-tok"})
        self.assertEqual((rc, out["proceed"], out["accepted"]), (0, "true", "true"))
        self.assertEqual(posted_contexts, ["ci-basic:pending:gh-tok", "ci-gate:in_progress:gh-tok"])

    def test_cmd_resolve_accepts_legacy_write_permission_fallback(self) -> None:
        base_env = {
            "GITHUB_REPOSITORY": "o/r",
            "GITHUB_TOKEN": "tok",
            "CHECK_TOKEN": "gh-tok",
            "GITHUB_SERVER_URL": "https://github.com",
            "GITHUB_RUN_ID": "10",
            "EVENT_NAME": "repository_dispatch",
            "EVENT_ACTION": "pr-ci-run",
            "PAYLOAD_PR": "42",
            "PAYLOAD_COMMENT": "77",
            "PAYLOAD_ACTOR": "reviewer",
        }
        responses = iter(
            [
                (200, self._make_pr(labels=["ready-precise"])),
                (200, {"role_name": "custom-writer", "permission": "write"}),
                (200, {"state": "success", "statuses": [{"context": "ci-basic", "state": "success"}]}),
                (200, {"workflow_runs": []}),
                (201, {}),
                (200, {"check_runs": []}),
                (201, {}),
            ]
        )
        with mock.patch.object(prep, "gh_request", side_effect=lambda *a, **k: next(responses)):
            rc, out = self._run_cmd(prep.cmd_resolve, base_env)
        self.assertEqual((rc, out["proceed"], out["accepted"]), (0, "true", "true"))

    def test_cmd_resolve_a5_and_main2main_guards_and_gate_reset(self) -> None:
        cases = [
            ("pr-ci-a5", ["ready-a5"], [], [], "false", []),
            (
                "pr-ci-a5",
                ["ready-a5"],
                [{"context": "ci-basic", "state": "success"}, {"context": "ci-e2e-a5", "state": "success"}],
                [],
                "false",
                [],
            ),
            (
                "pr-ci-main2main",
                ["main2main"],
                [
                    {"context": "ci-basic", "state": "success"},
                    {
                        "context": "ci-e2e-main2main",
                        "state": "pending",
                        "target_url": "https://github.com/o/r/actions/runs/888",
                    },
                ],
                [(200, {"status": "in_progress"})],
                "false",
                [],
            ),
            (
                "pr-ci-a5",
                ["ready-a5"],
                [{"context": "ci-basic", "state": "success"}],
                [(201, {}), (200, {"check_runs": []}), (201, {})],
                "true",
                ["ci-e2e-a5:pending", "ci-gate:in_progress"],
            ),
        ]
        for action, labels, statuses, extra_responses, expected_proceed, expected_posts in cases:
            with self.subTest(action=action, statuses=statuses):
                env = {
                    "GITHUB_REPOSITORY": "o/r",
                    "GITHUB_TOKEN": "tok",
                    "CHECK_TOKEN": "gh-tok",
                    "GITHUB_SERVER_URL": "https://github.com",
                    "GITHUB_RUN_ID": "10",
                    "EVENT_NAME": "repository_dispatch",
                    "EVENT_ACTION": action,
                    "PAYLOAD_PR": "42",
                    "PAYLOAD_COMMENT": "0",
                    "PAYLOAD_ACTOR": "alice",
                }
                posted_contexts: list[str] = []
                responses = iter(
                    [
                        (200, self._make_pr(labels=labels)),
                        (200, {"state": "pending", "statuses": statuses}),
                        *extra_responses,
                    ]
                )

                def fake_req(url, token, body=None, method=None, _responses=responses, _posted=posted_contexts):
                    if method == "POST" and isinstance(body, dict) and "context" in body:
                        _posted.append(f"{body['context']}:{body['state']}")
                    elif method == "POST" and isinstance(body, dict) and body.get("name") == "ci-gate":
                        _posted.append(f"ci-gate:{body['status']}")
                    return next(_responses)

                with mock.patch.object(prep, "gh_request", side_effect=fake_req):
                    rc, out = self._run_cmd(prep.cmd_resolve, env)
                self.assertEqual((rc, out["proceed"]), (0, expected_proceed))
                self.assertEqual(posted_contexts, expected_posts)

    def test_write_gate_pending_patches_existing_and_falls_back_on_422(self) -> None:
        existing_run = {
            "id": 901,
            "name": "ci-gate",
            "app": {"slug": "github-actions"},
            "external_id": prep.GATE_CHECK_EXTERNAL_ID,
            "status": "in_progress",
        }
        # Happy path: PATCHes existing in_progress check run
        methods: list[str] = []
        responses = iter([(200, {"check_runs": [existing_run]}), (200, {})])

        def fake_req(url, token, body=None, method=None):
            methods.append(method or "GET")
            return next(responses)

        with mock.patch.object(prep, "gh_request", side_effect=fake_req):
            prep.write_gate_pending("o/r", "abc", "https://example/run/1", "gh-tok")
        self.assertEqual(methods, ["GET", "PATCH"])

        # Fallback path: PATCH 422 -> POST new check run
        methods2: list[str] = []
        responses2 = iter([(200, {"check_runs": [existing_run]}), (422, {}), (201, {})])

        def fake_req2(url, token, body=None, method=None):
            methods2.append(method or "GET")
            return next(responses2)

        with mock.patch.object(prep, "gh_request", side_effect=fake_req2):
            prep.write_gate_pending("o/r", "abc", "https://example/run/1", "gh-tok")
        self.assertEqual(methods2, ["GET", "PATCH", "POST"])

    def test_cmd_context_selects_basic_checks_for_the_pr_target(self) -> None:
        repo = "vllm-project/vllm-ascend"
        guide = "docs/source/getting_started/quick_start.md"
        tools = ".github/workflows/dockerfiles/dockerfile.tools"
        mixed = [guide, "recipes/config.yaml", "requirements-dev.txt", tools]
        checks = {"docs_linkcheck", "doc_test", "recipes", "build_lint", "build_tools"}
        cases = [
            (repo, "main", ["README.md"], set(), []),
            (repo, "main", ["docs/source/index.md"], {"docs_linkcheck"}, ["docs/source/index.md"]),
            (repo, "main", [".github/workflows/scripts/check_md_links.py"], {"docs_linkcheck"}, []),
            (repo, "main", [guide, "mkdocs.yml"], {"docs_linkcheck", "doc_test"}, []),
            (repo, "main", mixed, checks, [guide]),
            (repo, "releases/v0.35.0", mixed, checks - {"docs_linkcheck"}, []),
            (repo, "feature-dev", mixed, set(), []),
            ("fork/vllm-ascend", "main", ["recipes/config.yaml", tools], {"build_tools"}, []),
        ]
        for repository, branch, files, selected, pages in cases:
            env = {
                "GITHUB_REPOSITORY": repository,
                "GH_TOKEN": "tok",
                "PR_NUMBER": "42",
                "HEAD_SHA": "abc1234",
                "BASE_REF": branch,
                "PR_TITLE": "[CI] test",
            }
            with (
                self.subTest(repository=repository, branch=branch, files=files),
                mock.patch.object(prep, "fetch_pr_changed_files", return_value=files),
                mock.patch.object(prep, "fetch_repo_file_text", side_effect=["v0.19.0", "ebf0f0c0"]),
            ):
                rc, out = self._run_cmd(prep.cmd_context, env)
                self.assertEqual(rc, 0)
                self.assertEqual(
                    {key: out[key] for key in checks}, {key: str(key in selected).lower() for key in checks}
                )
                self.assertEqual(out.get("changed_docs", ""), json.dumps(pages) if pages else "")

    def test_cmd_context_validates_title_and_falls_back_to_base_repo(self) -> None:
        base_env = {
            "GITHUB_REPOSITORY": "o/r",
            "GH_TOKEN": "tok",
            "PR_NUMBER": "42",
            "HEAD_SHA": "abc1234",
            "HEAD_REPO": "fork/r",
            "BASE_REF": "main",
            "HAS_MAIN2MAIN": "false",
            "PR_TITLE": "missing tag",
        }
        rc, _ = self._run_cmd(prep.cmd_context, base_env)
        self.assertEqual(rc, 1)

        ok_env = {**base_env, "PR_TITLE": "[CI] valid"}
        with (
            mock.patch.object(prep, "fetch_pr_changed_files", return_value=["vllm_ascend/a.py"]),
            mock.patch.object(
                prep,
                "fetch_repo_file_text",
                side_effect=[RuntimeError("fork 404"), "v0.19.0", "ebf0f0c00ceaff5d77d097b8aedd73dfe8d06c71"],
            ),
        ):
            rc, out = self._run_cmd(prep.cmd_context, ok_env)
        self.assertEqual(rc, 0)
        self.assertEqual(out["src"], "true")
        self.assertEqual(out["has_codeql"], "true")
        self.assertTrue(out["lint_image"].endswith(":lint-main"))


if __name__ == "__main__":
    unittest.main()
