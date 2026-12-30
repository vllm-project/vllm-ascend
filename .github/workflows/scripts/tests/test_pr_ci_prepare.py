# Copyright (c) 2026 vLLM Ascend contributors.
# Licensed under the Apache License, Version 2.0 (the "License");

"""Unit tests for .github/workflows/scripts/pr_ci_prepare.py."""

from __future__ import annotations

import json
import os
import tempfile
import unittest
import urllib.error
from pathlib import Path
from unittest import mock

import pr_ci_prepare as prep


class TestPrCiPrepare(unittest.TestCase):
    @mock.patch("time.sleep")
    @mock.patch("urllib.request.urlopen")
    def test_gh_request_retries_get_timeouts(self, urlopen, sleep) -> None:
        response = mock.MagicMock()
        response.__enter__.return_value = response
        response.status = 200
        response.read.side_effect = [TimeoutError(), b'[{"filename": "test.py"}]']
        urlopen.side_effect = [urllib.error.URLError(TimeoutError()), response, response]

        self.assertEqual(prep.fetch_pr_changed_files("org/repo", 42, "token"), ["test.py"])
        self.assertEqual(sleep.call_args_list, [mock.call(2), mock.call(4)])

    def test_gh_request_propagates_failures(self) -> None:
        for method, error, attempts in (
            ("GET", urllib.error.URLError(TimeoutError()), 3),
            ("GET", urllib.error.URLError("unknown host"), 1),
            ("POST", TimeoutError(), 1),
            ("PATCH", urllib.error.URLError(TimeoutError()), 1),
        ):
            with (
                self.subTest(method=method, error=error),
                mock.patch("time.sleep") as sleep,
                mock.patch("urllib.request.urlopen", side_effect=error) as urlopen,
            ):
                with self.assertRaises(type(error)) as raised:
                    prep.gh_request("https://api.github.com/repos/org/repo/check-runs", "token", method=method)
                self.assertIs(raised.exception, error)
                self.assertEqual(urlopen.call_count, attempts)
                self.assertEqual(sleep.call_count, attempts - 1)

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
            ([".github/workflows/scripts/main2main_automerge.py"], False, False, False, True, False),
            # Workflow-only CI logic change: ci_pipeline_logic=True, ut_relevant=True, src=False
            ([".github/workflows/pr_test.yaml"], False, False, False, True, True),
            ([".github/workflows/pr_cancel_command.yml"], False, False, False, True, True),
            ([".github/workflows/scripts/runner_labels.py"], False, False, False, True, False),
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

        # PEP 440 rc pins (e.g. v0.36.0rc0) are valid release tags.
        rc_out = prep.resolve_vllm_refs("main", True, "v0.36.0rc0", "ebf0f0c00ceaff5d77d097b8aedd73dfe8d06c71")
        self.assertEqual(
            json.loads(rc_out["vllm_versions"]),
            ["ebf0f0c00ceaff5d77d097b8aedd73dfe8d06c71", "v0.36.0rc0"],
        )

        for bad_tag in ("0.19.0", "v1.2", "v1.2.x", "", "v0.36.0rc"):
            with self.subTest(bad_tag=bad_tag), self.assertRaises(ValueError):
                prep.resolve_vllm_refs("main", False, bad_tag, "ebf0f0c0")
        for bad_sha in ("123456", "not-a-hex-sha", "ABCDEF12", ""):
            with self.subTest(bad_sha=bad_sha), self.assertRaises(ValueError):
                prep.resolve_vllm_refs("main", False, "v0.19.0", bad_sha)

    def test_release_tag_gate_is_version_agnostic(self) -> None:
        # The gate is a grammar check, not a version allowlist: any
        # vMAJOR.MINOR.PATCH with an optional PEP 440 rc pre-release (rc0,
        # rc1, ...) must pass. A few representative tags cover the grammar;
        # future pins (v0.38.0, v0.39.0rc0, ...) follow the same shape.
        for tag in ("v0.35.0", "v0.36.0rc0", "v0.39.0rc1", "v1.0.0rc12"):
            with self.subTest(tag=tag):
                self.assertTrue(prep.is_valid_release_tag(tag), tag)
        for bad in (
            "0.19.0",
            "v1.2",
            "v1.2.x",
            "v0.36.0rc",
            "v0.36.0rcx",
            "",
            "vv0.36.0",
            "v\u0660.36.0",
            "v0.36.0\u00b2",
            "v0.36.0rc\u0660",
        ):
            with self.subTest(bad=bad):
                self.assertFalse(prep.is_valid_release_tag(bad), bad)

    def test_resolve_suites_guard(self) -> None:
        passed = ("success", "")
        pending = ("pending", "https://github.com/o/r/actions/runs/1")
        cases = [
            (set(), {"ci-basic": pending}, True, "busy", []),
            # A cancelled run can leave a stale pending status.
            (set(), {"ci-basic": pending}, False, "idle", ["ci-basic"]),
            (set(), {"ci-basic": passed}, False, "already_passed", []),
            ({"ready-precise"}, {"ci-basic": passed, "ci-e2e": passed}, False, "already_passed", []),
            ({"ready-precise"}, {"ci-basic": passed, "ci-e2e": ("failure", "")}, False, "already_failed", []),
            ({"main2main"}, {"ci-basic": passed, "ci-e2e-main2main": passed}, False, "already_passed", []),
            ({"main2main"}, {"ci-basic": ("failure", "")}, False, "already_failed", []),
        ]
        for labels, statuses, busy, guard, missing in cases:
            with self.subTest(labels=labels, statuses=statuses, busy=busy):
                self.assertEqual(prep.resolve_suites(labels, statuses, busy), (guard, missing))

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

    def test_resolve_codeql_image(self) -> None:
        self.assertTrue(prep.resolve_codeql_image("main").endswith(":codeql-main"))
        self.assertTrue(prep.resolve_codeql_image("releases/v0.35.0").endswith(":codeql-releases-v0.35.0"))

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
        self.assertEqual(out["basic_missing"], "true")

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

    @staticmethod
    def _dispatch_env() -> dict[str, str]:
        return {
            "EVENT_NAME": "repository_dispatch",
            "GITHUB_REPOSITORY": "o/r",
            "GITHUB_SERVER_URL": "https://github.com",
            "GITHUB_RUN_ID": "99",
            "GITHUB_TOKEN": "tok",
            "CHECK_TOKEN": "gh-tok",
            "PAYLOAD_PR": "42",
            "PAYLOAD_HEAD_SHA": "abc1234",
            "PAYLOAD_COMMENT": "77",
            "PAYLOAD_ACTOR": "alice",
        }

    def test_cmd_resolve_dispatch_refusals(self) -> None:
        env = self._dispatch_env()
        with mock.patch.object(
            prep,
            "gh_request",
            side_effect=[
                (200, self._make_pr(author="bob", labels=["main2main"])),
                (200, {"role_name": "read"}),
            ],
        ):
            rc, out = self._run_cmd(prep.cmd_resolve, env)
        self.assertEqual((rc, out["proceed"], out["refuse_state"]), (0, "false", "unauthorized"))

        for pr in (
            self._make_pr(merged=True),
            self._make_pr(state="closed"),
            self._make_pr(base_ref="feature/x"),
            self._make_pr(base_ref="legacy-dev"),
        ):
            with mock.patch.object(prep, "gh_request", side_effect=[(200, pr)]):
                rc, out = self._run_cmd(prep.cmd_resolve, env)
            self.assertEqual((rc, out["proceed"], out["refuse_state"]), (0, "false", "refused"))

        # A queued request for an earlier head must not start suites or reset the new head's gate.
        env["PAYLOAD_HEAD_SHA"] = "deadbeef"
        with mock.patch.object(prep, "gh_request", side_effect=[(200, self._make_pr(labels=["main2main"]))]):
            rc, out = self._run_cmd(prep.cmd_resolve, env)
        self.assertEqual((rc, out["proceed"], out["refuse_state"]), (0, "false", "refused"))
        self.assertIn("head changed", out["refuse_reason"])

    def test_cmd_resolve_accepts_legacy_write_permission_fallback(self) -> None:
        responses = [
            (200, self._make_pr(labels=["ready-precise"])),
            (200, {"role_name": "custom-writer", "permission": "write"}),
            (200, {"statuses": [{"context": "ci-basic", "state": "success"}]}),
            (201, {}),
            (200, {"check_runs": []}),
            (201, {}),
        ]
        with mock.patch.object(prep, "gh_request", side_effect=responses):
            rc, out = self._run_cmd(prep.cmd_resolve, {**self._dispatch_env(), "PAYLOAD_ACTOR": "reviewer"})
        self.assertEqual((rc, out["proceed"], out["accepted"]), (0, "true", "true"))

    def test_cmd_resolve_busy_main2main(self) -> None:
        pending = {
            "context": "ci-e2e-main2main",
            "state": "pending",
            "target_url": "https://github.com/o/r/actions/runs/888",
        }
        responses = [
            (200, self._make_pr(labels=["main2main"])),
            (200, {"statuses": [pending]}),
            (200, {"status": "in_progress"}),
        ]
        with mock.patch.object(prep, "gh_request", side_effect=responses):
            rc, out = self._run_cmd(prep.cmd_resolve, self._dispatch_env())
        self.assertEqual((rc, out["proceed"], out["guard"]), (0, "false", "busy"))

    def test_cmd_resolve_selected_suites_share_one_run(self) -> None:
        cases = [
            ([], [], "basic", ["ci-basic"]),
            (["ready-precise"], [], "e2e", ["ci-basic", "ci-e2e"]),
            (["ready-precise"], ["ci-basic"], "e2e", ["ci-e2e"]),
            (["ready-precise"], ["ci-e2e"], "basic", ["ci-basic"]),
            (["main2main", "ready-precise"], [], "main2main", ["ci-basic", "ci-e2e-main2main"]),
            (["main2main"], ["ci-basic"], "main2main", ["ci-e2e-main2main"]),
            (["main2main"], ["ci-e2e-main2main"], "basic", ["ci-basic"]),
        ]
        for labels, passed, mode, expected in cases:
            with self.subTest(labels=labels, passed=passed):
                statuses = [{"context": ctx, "state": "success"} for ctx in passed]
                responses = [
                    (200, self._make_pr(labels=labels)),
                    (200, {"statuses": statuses}),
                    *[(201, {}) for _ in expected],
                    (200, {"check_runs": []}),
                    (201, {}),
                ]
                with mock.patch.object(prep, "gh_request", side_effect=responses) as api:
                    rc, out = self._run_cmd(prep.cmd_resolve, self._dispatch_env())
                self.assertEqual((rc, out["proceed"], out["accepted"], out["mode"]), (0, "true", "true", mode))
                self.assertEqual(out["basic_missing"], str("ci-basic" in expected).lower())
                posts = [call.args for call in api.call_args_list if call.kwargs.get("method") == "POST"]
                run_url = "https://github.com/o/r/actions/runs/99"
                self.assertEqual([body["context"] for _, _, body in posts[:-1]], expected)
                for url, token, body in posts[:-1]:
                    self.assertTrue(url.endswith("/statuses/abc1234"))
                    self.assertEqual((token, body["state"], body["target_url"]), ("gh-tok", "pending", run_url))
                gate_url, gate_token, gate = posts[-1]
                self.assertTrue(gate_url.endswith("/check-runs"))
                self.assertEqual(
                    (gate_token, gate["name"], gate["status"], gate["details_url"]),
                    ("gh-tok", "ci-gate", "queued", run_url),
                )

    def test_write_gate_pending_patches_existing_and_falls_back_on_422(self) -> None:
        existing_run = {
            "id": 901,
            "name": "ci-gate",
            "app": {"slug": "github-actions"},
            "external_id": prep.GATE_CHECK_EXTERNAL_ID,
            "status": "in_progress",
        }
        # Happy path: PATCHes the existing non-terminal (legacy in_progress) check run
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
        self.assertTrue(out["codeql_image"].endswith(":codeql-main"))


if __name__ == "__main__":
    unittest.main()
