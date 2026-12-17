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

"""Request resolver, duplicate guard, and PR context evaluator for pr_test.yaml.

Runs on a bare CPU runner (stdlib only, no container startup) in two subcommands:

- ``resolve``: maps the triggering event (``pull_request`` or
  ``repository_dispatch``) to a mode (``basic`` / ``e2e`` / ``a5`` /
  ``main2main``), enforces authorization, eligibility, and the commit-status
  duplicate guard, writes ``pending`` suite statuses, and fans out ``a5`` /
  ``main2main`` immediately when ``ci-basic`` is already green.
- ``context``: validates the PR title prefix, evaluates PR path filters via
  the GitHub Pull Request Files API (works identically on ``pull_request`` and
  ``repository_dispatch`` with zero git clone), and resolves the pinned vLLM
  refs from ``head_sha``.
"""

from __future__ import annotations

import argparse
import base64
import fnmatch
import json
import os
import sys
import urllib.error
import urllib.request
from functools import cache
from typing import Any

API_ROOT = "https://api.github.com"
API_VERSION = "2022-11-28"

VALID_TITLE_TAGS = (
    "[bugfix]",
    "[performance]",
    "[test]",
    "[ci]",
    "[feature]",
    "[doc]",
    "[misc]",
    "[community]",
    "[refactor]",
    "[revert]",
)

ALLOWED_ROLES = frozenset({"triage", "write", "maintain", "admin"})
SUITE_CONTEXTS = ("ci-basic", "ci-e2e", "ci-e2e-a5", "ci-e2e-main2main")

# Path filter definitions matching dorny/paths-filter `some-with-excludes`
# semantics: a file matches a filter iff it matches at least one positive
# pattern and zero `!`-prefixed exclude patterns.
PATH_FILTERS: dict[str, tuple[str, ...]] = {
    "lint_tracker": (
        "requirements.txt",
        "requirements-dev.txt",
        "requirements-lint.txt",
    ),
    "docs_linkcheck_full": (
        "docs/requirements-linkcheck.txt",
        "mkdocs.yml",
        ".github/workflows/schedule_doc_linkcheck.yaml",
        ".github/workflows/scripts/check_md_links.py",
    ),
    "doc_test": (
        ".github/workflows/schedule_doc_getting_started_test.yaml",
        "mkdocs.yml",
        "docs/source/getting_started/**",
        "tests/e2e/doctests/**",
    ),
    "recipes": (
        "recipes/**",
        ".github/workflows/recipes.yml",
        ".github/workflows/_recipes_validate_ascend.yaml",
    ),
    "build_lint": (
        ".github/workflows/schedule_lint_image_build.yaml",
        ".github/vllm-main-verified.commit",
        ".github/workflows/dockerfiles/Dockerfile.lint",
        "requirements-lint.txt",
        "requirements-dev.txt",
        "requirements.txt",
    ),
    "build_tools": (
        ".github/workflows/dockerfiles/dockerfile.tools",
        ".github/workflows/tools_image_build.yaml",
    ),
    "src": (
        "vllm_ascend/**",
        "setup.py",
        "csrc/**",
        "packages.txt",
        "requirements.txt",
        "requirements-dev.txt",
        "pyproject.toml",
        "cmake/**",
        "tests/ut/**",
        "tests/e2e/pull_request/**",
        "tests/e2e/*.py",
        "tests/e2e/*.sh",
        "tools/**",
        "!tools/tests/**",
        "CMakeLists.txt",
        ".github/workflows/scripts/test_selector.py",
        "!**/*.md",
        "!vllm_ascend/patch/__init__.py",
        "!tools/collect_contributors.py",
    ),
    "non_ut_src": (
        "vllm_ascend/**",
        "setup.py",
        "csrc/**",
        "packages.txt",
        "requirements.txt",
        "requirements-dev.txt",
        "pyproject.toml",
        "cmake/**",
        "!tests/ut/**",
        "CMakeLists.txt",
        "tests/e2e/pull_request/**",
        "tests/e2e/*.py",
        "tests/e2e/*.sh",
        "tools/**",
        "!tools/tests/**",
        "!**/*.md",
        "!vllm_ascend/patch/__init__.py",
        "!tools/collect_contributors.py",
        ".github/workflows/scripts/test_selector.py",
    ),
    "ci_pipeline_logic": (
        ".github/workflows/pr_test.yaml",
        ".github/workflows/bot_ci_gate_status.yaml",
        ".github/workflows/_selected_tests.yaml",
        ".github/workflows/_selected_tests_upstream.yaml",
        ".github/workflows/scripts/pr_ci_prepare.py",
        ".github/workflows/scripts/select_tests.py",
        ".github/workflows/scripts/run_selected_tests.sh",
        ".github/workflows/scripts/coverage.py",
        ".github/workflows/scripts/command_router.py",
        ".github/workflows/scripts/ci_gate_status.py",
        ".github/workflows/scripts/ci_gate.py",
        ".github/workflows/scripts/codeql_gate.py",
        ".github/workflows/scripts/selection_mode.py",
        ".github/workflows/scripts/resolve_vllm_refs.py",
        ".github/workflows/configs/test_config.yaml",
        ".github/workflows/scripts/resolve_csrc_cache_targets.py",
        ".github/workflows/_ensure_csrc_cache.yaml",
        ".github/workflows/_build_csrc_cache.yaml",
        "requirements.txt",
        "requirements-dev.txt",
        "pyproject.toml",
    ),
    "ut_relevant": (
        "setup.py",
        "packages.txt",
        "CMakeLists.txt",
        "cmake/**",
        "csrc/**",
        "tests/**",
        "!tests/ut/test_*.py",
        "!tests/ut/**/test_*.py",
        "!tests/e2e/pull_request/test_*.py",
        "!tests/e2e/pull_request/**/test_*.py",
        "examples/**",
        "tools/**",
        "!tools/tests/**",
        "Dockerfile*",
        ".github/workflows/*.yml",
        ".github/workflows/*.yaml",
        ".github/vllm-main-verified.commit",
        ".github/vllm-release-tag.commit",
        "!**/*.md",
    ),
}


def gh_request(
    url: str,
    token: str,
    body: dict[str, Any] | None = None,
    method: str | None = None,
) -> tuple[int, Any]:
    """Execute one GitHub REST API request and return (status_code, parsed_json)."""
    data = json.dumps(body).encode("utf-8") if body is not None else None
    headers = {
        "Accept": "application/vnd.github+json",
        "X-GitHub-Api-Version": API_VERSION,
    }
    if token:
        headers["Authorization"] = f"Bearer {token}"
    if data is not None:
        headers["Content-Type"] = "application/json"
    req = urllib.request.Request(url, data=data, headers=headers, method=method)
    try:
        with urllib.request.urlopen(req, timeout=30) as resp:
            raw = resp.read().decode("utf-8").strip()
            return resp.status, (json.loads(raw) if raw else None)
    except urllib.error.HTTPError as exc:
        raw = exc.read().decode("utf-8", errors="replace").strip()
        try:
            parsed = json.loads(raw) if raw else None
        except ValueError:
            parsed = raw
        return exc.code, parsed


def extract_run_id(target_url: str) -> int | None:
    """Extract the workflow run ID from a GitHub Actions target_url."""
    marker = "/actions/runs/"
    if marker not in target_url:
        return None
    tail = target_url.rsplit(marker, 1)[-1].split("/", 1)[0].split("?", 1)[0]
    return int(tail) if tail.isdigit() else None


def is_base_branch_covered(base_ref: str) -> bool:
    """Whether pr_test.yaml covers this target branch."""
    return base_ref == "main" or base_ref.endswith("-dev") or base_ref.startswith("releases/v")


def has_valid_title(title: str) -> bool:
    """Whether the PR title contains one of the accepted change-type tags."""
    lowered = title.strip().casefold()
    if not lowered:
        return False
    return any(tag in lowered for tag in VALID_TITLE_TAGS)


def _match_segments(path_parts: tuple[str, ...], pat_parts: tuple[str, ...]) -> bool:
    @cache
    def dp(i: int, j: int) -> bool:
        if j == len(pat_parts):
            return i == len(path_parts)
        if pat_parts[j] == "**":
            return dp(i, j + 1) or (i < len(path_parts) and dp(i + 1, j))
        if i == len(path_parts):
            return False
        return fnmatch.fnmatchcase(path_parts[i], pat_parts[j]) and dp(i + 1, j + 1)

    return dp(0, 0)


def glob_match(path: str, pattern: str) -> bool:
    """Match a POSIX relative path against a picomatch-style glob pattern."""
    norm_path = path.strip("/")
    norm_pat = pattern.strip("/")
    if not norm_path or not norm_pat:
        return False
    return _match_segments(tuple(norm_path.split("/")), tuple(norm_pat.split("/")))


CODEQL_LANGUAGE_PATTERNS: tuple[tuple[str, tuple[str, ...], dict[str, str]], ...] = (
    ("python", ("**/*.py",), {}),
    (
        "actions",
        (".github/workflows/**", ".github/actions/**", "**/action.yml", "**/action.yaml"),
        {},
    ),
    (
        "javascript-typescript",
        ("**/*.js", "**/*.mjs", "**/*.cjs", "**/*.ts", "**/*.tsx", "**/*.jsx"),
        {},
    ),
    ("cpp", ("**/*.c", "**/*.cc", "**/*.cpp", "**/*.h", "**/*.hpp"), {"build-mode": "none"}),
)


def codeql_languages(changed_files: list[str]) -> list[dict[str, str]]:
    """Return the CodeQL matrix entries for languages touched by changed_files."""
    entries: list[dict[str, str]] = []
    for language, patterns, extra in CODEQL_LANGUAGE_PATTERNS:
        if any(glob_match(path, pat) for path in changed_files for pat in patterns):
            entry = {"language": language}
            entry.update(extra)
            entries.append(entry)
    return entries


def evaluate_path_filters(changed_files: list[str]) -> dict[str, bool]:
    """Evaluate all PATH_FILTERS with `some-with-excludes` semantics."""
    results: dict[str, bool] = {}
    for name, patterns in PATH_FILTERS.items():
        positives = [p for p in patterns if not p.startswith("!")]
        excludes = [p[1:] for p in patterns if p.startswith("!")]
        matched = False
        for path in changed_files:
            if any(glob_match(path, p) for p in positives) and not any(glob_match(path, e) for e in excludes):
                matched = True
                break
        results[name] = matched
    return results


def is_valid_release_tag(value: str) -> bool:
    """Match ^v[0-9]+\\.[0-9]+\\.[0-9]+([.-].*)?$ without third-party regex."""
    if not value.startswith("v"):
        return False
    rest = value[1:]
    sep_idx = len(rest)
    for ch in ("-",):
        idx = rest.find(ch)
        if idx != -1:
            sep_idx = min(sep_idx, idx)
    parts = rest[:sep_idx].split(".")
    if len(parts) < 3:
        return False
    return all(part.isdigit() for part in parts[:3])


def is_valid_commit_sha(value: str) -> bool:
    """Match ^[0-9a-f]{7,40}$ without third-party regex."""
    return 7 <= len(value) <= 40 and all(c in "0123456789abcdef" for c in value)


LINT_IMAGE_REPO = "swr.ap-southeast-1.myhuaweicloud.com/base_image/ascend-ci/vllm-ascend/vllm-ascend-ci"


def resolve_lint_image(base_ref: str) -> str:
    """Resolve the pre-commit container image tag from the PR's base_ref."""
    if base_ref.startswith("releases/"):
        tag = f"lint-{base_ref.replace('/', '-')}"
        return f"{LINT_IMAGE_REPO}:{tag}"
    return f"{LINT_IMAGE_REPO}:lint-main"


def resolve_vllm_refs(base_ref: str, has_main2main: bool, release_tag: str, main_commit: str) -> dict[str, str]:
    """Mirror resolve_vllm_refs.py policy using pre-fetched ref strings."""
    if not is_valid_release_tag(release_tag):
        raise ValueError(f"invalid vLLM release tag: {release_tag}")
    if not is_valid_commit_sha(main_commit):
        raise ValueError(f"invalid vLLM main commit: {main_commit}")

    if base_ref.startswith("releases/"):
        target = "release"
        primary_ref = release_tag
        cpu_ut_versions = [release_tag]
        vllm_versions = [release_tag]
        if has_main2main:
            print(f"::notice::'main2main' is ignored on {base_ref}; release branches test {release_tag} only.")
    else:
        target = "main"
        primary_ref = main_commit
        cpu_ut_versions = [main_commit, release_tag]
        vllm_versions = [main_commit, release_tag] if has_main2main else [main_commit]

    return {
        "target": target,
        "vllm_ref": primary_ref,
        "lint_vllm_ref": main_commit,
        "vllm_versions": json.dumps(vllm_versions, separators=(",", ":")),
        "cpu_ut_versions": json.dumps(cpu_ut_versions, separators=(",", ":")),
    }


def latest_suite_statuses(statuses: list[dict[str, Any]]) -> dict[str, tuple[str, str]]:
    """Return {context: (state, target_url)} for the newest status per suite."""
    latest: dict[str, tuple[str, str]] = {}
    for item in statuses:
        ctx = item.get("context", "")
        if ctx in SUITE_CONTEXTS and ctx not in latest:
            latest[ctx] = (item.get("state", ""), item.get("target_url") or "")
    return latest


def classify_e2e_guard(
    statuses: dict[str, tuple[str, str]],
    active_contexts: set[str],
    *,
    has_ready_precise: bool,
    has_ready_a5: bool,
    has_main2main: bool,
) -> str:
    """Decide the /ci run duplicate guard state: busy | already_failed | idle | already_passed."""
    if active_contexts:
        return "busy"

    required_contexts = ["ci-basic"]
    if has_main2main:
        required_contexts.append("ci-e2e-main2main")
    elif has_ready_precise:
        required_contexts.append("ci-e2e")
    if has_ready_a5:
        required_contexts.append("ci-e2e-a5")

    required_failed = False
    required_missing = False
    for ctx in required_contexts:
        state = statuses.get(ctx, ("", ""))[0]
        if state in ("failure", "error"):
            required_failed = True
        elif state != "success":
            # Empty or stale pending (not in active_contexts) means new work.
            required_missing = True

    if required_failed:
        return "already_failed"
    if required_missing:
        return "idle"
    return "already_passed"


def is_run_in_flight(repo: str, run_id: int | None, current_run_id: int, token: str) -> bool:
    """Return True if run_id refers to another workflow run that is still active."""
    if run_id is None or run_id == current_run_id:
        return False
    code, data = gh_request(f"{API_ROOT}/repos/{repo}/actions/runs/{run_id}", token)
    if code != 200 or not isinstance(data, dict):
        return False
    return data.get("status") != "completed"


def has_in_flight_basic_run(repo: str, head_sha: str, current_run_id: int, token: str) -> bool:
    """Return True if a pull_request (basic mode) run of pr_test.yaml is active on head_sha."""
    code, data = gh_request(f"{API_ROOT}/repos/{repo}/actions/runs?head_sha={head_sha}&per_page=100", token)
    if code != 200 or not isinstance(data, dict):
        return False
    for run in data.get("workflow_runs") or []:
        if (
            run.get("path") == ".github/workflows/pr_test.yaml"
            and run.get("event") == "pull_request"
            and run.get("status") != "completed"
            and int(run.get("id") or 0) != current_run_id
        ):
            return True
    return False


GATE_CHECK_EXTERNAL_ID = "vllm-ascend-ci-gate"


def write_gate_pending(repo: str, sha: str, target_url: str, token: str) -> None:
    """Reset the required ci-gate Check Run to in_progress before new suites run."""
    output = {
        "title": "Waiting for the required CI suites to finish",
        "summary": "Newly triggered PR CI suite(s) are running; `ci-gate` will re-evaluate when they finish.",
    }
    lcode, ldata = gh_request(
        f"{API_ROOT}/repos/{repo}/commits/{sha}/check-runs?check_name=ci-gate&per_page=100",
        token,
    )
    existing_in_progress = None
    if lcode == 200 and isinstance(ldata, dict):
        for cr in sorted(ldata.get("check_runs") or [], key=lambda c: int(c.get("id") or 0), reverse=True):
            if (
                cr.get("name") == "ci-gate"
                and (cr.get("app") or {}).get("slug") == "github-actions"
                and cr.get("external_id") == GATE_CHECK_EXTERNAL_ID
                and cr.get("status") in ("queued", "in_progress")
            ):
                existing_in_progress = cr
                break

    payload = {
        "status": "in_progress",
        "details_url": target_url,
        "external_id": GATE_CHECK_EXTERNAL_ID,
        "output": output,
    }
    if existing_in_progress is not None:
        code, _ = gh_request(
            f"{API_ROOT}/repos/{repo}/check-runs/{existing_in_progress['id']}",
            token,
            payload,
            method="PATCH",
        )
        print(f"ci-gate -> in_progress (PATCH HTTP {code})")
        if code == 200:
            return
        if code not in (403, 404, 422):
            raise RuntimeError(f"Failed to update pending check run for ci-gate (HTTP {code})")

    code, _ = gh_request(
        f"{API_ROOT}/repos/{repo}/check-runs",
        token,
        {"name": "ci-gate", "head_sha": sha, **payload},
        method="POST",
    )
    print(f"ci-gate -> in_progress (POST HTTP {code})")
    if code != 201:
        raise RuntimeError(f"Failed to create pending check run for ci-gate (HTTP {code})")


def write_pending_status(repo: str, sha: str, context: str, target_url: str, token: str) -> None:
    code, _ = gh_request(
        f"{API_ROOT}/repos/{repo}/statuses/{sha}",
        token,
        {
            "state": "pending",
            "context": context,
            "description": "suite queued",
            "target_url": target_url,
        },
        method="POST",
    )
    print(f"{context} -> pending (HTTP {code})")
    if code != 201:
        raise RuntimeError(f"Failed to write pending status for {context} (HTTP {code})")


def dispatch_suite(
    repo: str,
    event_type: str,
    *,
    pr_number: int,
    head_sha: str,
    base_ref: str,
    base_sha: str,
    actor: str,
    comment_id: int,
    token: str,
) -> None:
    payload = {
        "event_type": event_type,
        "client_payload": {
            "github": {
                "payload": {
                    "comment": {
                        "id": comment_id,
                        "body": "/ci run (suite fan-out)",
                        "html_url": "",
                        "user": {"login": actor},
                    },
                    "issue": {"number": pr_number},
                    "repository": {"full_name": repo},
                }
            },
            "pull_request": {
                "number": pr_number,
                "state": "open",
                "merged": False,
                "title": "",
                "body": "",
                "user": {"login": actor},
                "head": {"sha": head_sha, "ref": ""},
                "base": {"ref": base_ref, "sha": base_sha},
                "labels": [],
            },
        },
    }
    code, _ = gh_request(f"{API_ROOT}/repos/{repo}/dispatches", token, payload, method="POST")
    print(f"Dispatched {event_type}: HTTP {code}")
    if code != 204:
        raise RuntimeError(f"Failed to dispatch {event_type} (HTTP {code})")


def emit_outputs(outputs: dict[str, str], output_path: str) -> None:
    with open(output_path, "a", encoding="utf-8") as handle:
        for key, value in outputs.items():
            clean = str(value).replace("\r", " ").replace("\n", " ")
            handle.write(f"{key}={clean}\n")


def is_actor_authorized(actor: str, pr_author: str, role_name: str) -> tuple[bool, str]:
    """Allow the PR author (including first-time contributors) or triage+ users."""
    if actor == pr_author or role_name in ALLOWED_ROLES:
        return True, ""
    return (
        False,
        "only the PR author or users with triage+ permission can trigger `/ci run`",
    )


def cmd_resolve(output_path: str) -> int:
    """Resolve mode, auth, eligibility, duplicate guard, pending statuses, and immediate fan-out."""
    env = os.environ
    event_name = env["EVENT_NAME"]
    event_action = env.get("EVENT_ACTION", "")
    repo = env["GITHUB_REPOSITORY"]
    run_id = int(env.get("GITHUB_RUN_ID") or "0")
    target_url = f"{env.get('GITHUB_SERVER_URL', 'https://github.com')}/{repo}/actions/runs/{run_id}"

    if event_name == "pull_request":
        labels = set(json.loads(env.get("PR_LABELS_JSON") or "[]"))
        has_rp = "ready-precise" in labels
        has_a5 = "ready-a5" in labels
        has_mm = "main2main" in labels
        emit_outputs(
            {
                "mode": "basic",
                "proceed": "true",
                "pr_number": env["PR_NUMBER_EV"],
                "head_sha": env["PR_HEAD_SHA_EV"],
                "head_repo": env.get("PR_HEAD_REPO_EV") or repo,
                "base_ref": env["PR_BASE_REF_EV"],
                "base_sha": env["PR_BASE_SHA_EV"],
                "pr_title": env.get("PR_TITLE_EV", ""),
                "comment_id": "",
                "has_ready_precise": str(has_rp).lower(),
                "has_ready_a5": str(has_a5).lower(),
                "has_main2main": str(has_mm).lower(),
                "has_no_run_label": str(not (has_rp or has_a5 or has_mm)).lower(),
                "basic_missing": "true",
                "precise_skip": "false",
            },
            output_path,
        )
        return 0

    mode_map = {
        "pr-ci-run": "e2e",
        "pr-ci-a5": "a5",
        "pr-ci-main2main": "main2main",
    }
    mode = mode_map.get(event_action, "main2main")
    token = env["GITHUB_TOKEN"]
    pr_number = int(env["PAYLOAD_PR"])
    comment_id = env.get("PAYLOAD_COMMENT") or "0"
    actor = env.get("PAYLOAD_ACTOR") or ""

    base_out: dict[str, str] = {"mode": mode, "comment_id": comment_id}

    def refuse(state: str, reason: str) -> int:
        base_out.update({"proceed": "false", "refuse_state": state, "refuse_reason": reason})
        emit_outputs(base_out, output_path)
        return 0

    code, pr = gh_request(f"{API_ROOT}/repos/{repo}/pulls/{pr_number}", token)
    if code != 200 or not isinstance(pr, dict):
        print(f"::error::Failed to fetch PR #{pr_number} (HTTP {code}).")
        return 1

    if mode == "e2e":
        pr_author = (pr.get("user") or {}).get("login") or ""
        role = ""
        if actor != pr_author:
            pcode, pdata = gh_request(f"{API_ROOT}/repos/{repo}/collaborators/{actor}/permission", token)
            data = pdata if pcode == 200 and isinstance(pdata, dict) else {}
            role = data.get("role_name") or ""
            if data.get("permission") in ("write", "admin") and role not in ALLOWED_ROLES:
                role = "write"
        ok, auth_reason = is_actor_authorized(actor, pr_author, role)
        if not ok:
            print(f"::error::User {actor} denied /ci run ({auth_reason}).")
            return refuse("unauthorized", auth_reason)

    state = pr.get("state", "")
    merged = bool(pr.get("merged", False))
    head_sha = (pr.get("head") or {}).get("sha", "")
    head_repo = ((pr.get("head") or {}).get("repo") or {}).get("full_name") or repo
    base_ref = (pr.get("base") or {}).get("ref", "")
    base_sha = (pr.get("base") or {}).get("sha", "")
    pr_title = pr.get("title") or ""
    labels = {lbl.get("name", "") for lbl in pr.get("labels", [])}

    if merged:
        return refuse("refused", "this pull request has already been merged")
    if state != "open":
        return refuse("refused", f"this pull request is no longer open (state: {state})")
    if not is_base_branch_covered(base_ref):
        return refuse(
            "refused",
            f"its base branch ({base_ref}) is not covered by the PR CI workflow, "
            "which only runs for main, *-dev and releases/v*",
        )

    has_rp = "ready-precise" in labels
    has_a5 = "ready-a5" in labels
    has_mm = "main2main" in labels
    has_no_label = not (has_rp or has_a5 or has_mm)

    base_out.update(
        {
            "pr_number": str(pr_number),
            "head_sha": head_sha,
            "head_repo": head_repo,
            "base_ref": base_ref,
            "base_sha": base_sha,
            "pr_title": pr_title,
            "has_ready_precise": str(has_rp).lower(),
            "has_ready_a5": str(has_a5).lower(),
            "has_main2main": str(has_mm).lower(),
            "has_no_run_label": str(has_no_label).lower(),
        }
    )

    # Combined Status API returns the single latest status per context (never
    # truncated by >100 historical status entries).
    scode, sdata = gh_request(f"{API_ROOT}/repos/{repo}/commits/{head_sha}/status?per_page=100", token)
    if scode != 200 or not isinstance(sdata, dict):
        print(f"::error::Failed to fetch combined commit status for {head_sha} (HTTP {scode}).")
        return 1
    suites = latest_suite_statuses(sdata.get("statuses") or [])
    basic_state = suites.get("ci-basic", ("", ""))[0]
    e2e_state = suites.get("ci-e2e", ("", ""))[0]
    a5_state = suites.get("ci-e2e-a5", ("", ""))[0]
    mm_state = suites.get("ci-e2e-main2main", ("", ""))[0]
    basic_missing = basic_state != "success"
    base_out["basic_missing"] = str(basic_missing).lower()

    gh_app_token = env.get("CHECK_TOKEN") or token
    if mode != "e2e":
        if basic_missing:
            print(f"::notice::ci-basic is not green on {head_sha}; skipping {mode} suite.")
            base_out["proceed"] = "false"
            emit_outputs(base_out, output_path)
            return 0
        own_ctx = "ci-e2e-a5" if mode == "a5" else "ci-e2e-main2main"
        own_state, own_url = suites.get(own_ctx, ("", ""))
        if own_state == "success":
            print(f"::notice::{own_ctx} already passed on {head_sha}; nothing to do.")
            base_out["proceed"] = "false"
            emit_outputs(base_out, output_path)
            return 0
        if own_state == "pending" and is_run_in_flight(repo, extract_run_id(own_url), run_id, gh_app_token):
            print(f"::notice::{own_ctx} is already running on {head_sha}; nothing to do.")
            base_out["proceed"] = "false"
            emit_outputs(base_out, output_path)
            return 0
        write_pending_status(repo, head_sha, own_ctx, target_url, gh_app_token)
        write_gate_pending(repo, head_sha, target_url, gh_app_token)
        base_out.update({"guard": "idle", "precise_skip": "false", "proceed": "true"})
        emit_outputs(base_out, output_path)
        return 0

    # e2e mode: check active pending runs via each status's target_url run_id,
    # plus any in-flight pull_request (basic mode) run on head_sha (which has
    # no pending status because fork pull_request runs have no secrets).
    active_contexts: set[str] = set()
    for ctx, (st, url) in suites.items():
        if st == "pending" and is_run_in_flight(repo, extract_run_id(url), run_id, gh_app_token):
            active_contexts.add(ctx)
    if "ci-basic" not in active_contexts and has_in_flight_basic_run(repo, head_sha, run_id, gh_app_token):
        active_contexts.add("ci-basic")

    guard = classify_e2e_guard(
        suites,
        active_contexts,
        has_ready_precise=has_rp,
        has_ready_a5=has_a5,
        has_main2main=has_mm,
    )
    base_out["guard"] = guard
    if guard != "idle":
        base_out.update({"precise_skip": "false", "proceed": "false"})
        emit_outputs(base_out, output_path)
        return 0

    precise_skip = has_rp and not has_mm and e2e_state == "success"
    base_out["precise_skip"] = str(precise_skip).lower()

    if basic_missing:
        write_pending_status(repo, head_sha, "ci-basic", target_url, gh_app_token)
    if has_rp and not has_mm and not precise_skip:
        write_pending_status(repo, head_sha, "ci-e2e", target_url, gh_app_token)

    # Reset ci-gate to in_progress immediately before dispatching/running new suites
    # (e.g. adding ready-a5 or main2main after ci-e2e already passed) so the PR
    # cannot be merged while the newly requested suite is in flight.
    write_gate_pending(repo, head_sha, target_url, gh_app_token)

    # When ci-basic is already green, fan out a5 / main2main right away (no extra job).
    if not basic_missing:
        if has_mm and mm_state != "success":
            dispatch_suite(
                repo,
                "pr-ci-main2main",
                pr_number=pr_number,
                head_sha=head_sha,
                base_ref=base_ref,
                base_sha=base_sha,
                actor=actor,
                comment_id=int(comment_id) if str(comment_id).isdigit() else 0,
                token=token,
            )
        if has_a5 and a5_state != "success":
            dispatch_suite(
                repo,
                "pr-ci-a5",
                pr_number=pr_number,
                head_sha=head_sha,
                base_ref=base_ref,
                base_sha=base_sha,
                actor=actor,
                comment_id=int(comment_id) if str(comment_id).isdigit() else 0,
                token=token,
            )

    # If ci-basic is green AND precise is skipped (or not requested) AND we only
    # fanned out a5/main2main, this e2e run has no remaining work of its own.
    e2e_has_work = basic_missing or (has_rp and not has_mm and not precise_skip)
    base_out["proceed"] = "true" if e2e_has_work else "false"
    base_out["accepted"] = "true"
    emit_outputs(base_out, output_path)
    return 0


def fetch_pr_changed_files(repo: str, pr_number: int, token: str) -> list[str]:
    """Fetch all changed file paths for a PR via paginated REST API."""
    files: list[str] = []
    page = 1
    while True:
        code, data = gh_request(
            f"{API_ROOT}/repos/{repo}/pulls/{pr_number}/files?per_page=100&page={page}",
            token,
        )
        if code != 200 or not isinstance(data, list):
            raise RuntimeError(f"Failed to list files for PR #{pr_number} (HTTP {code})")
        if not data:
            break
        for item in data:
            filename = item.get("filename")
            if filename:
                files.append(filename)
            prev = item.get("previous_filename")
            if prev:
                files.append(prev)
        if len(data) < 100:
            break
        page += 1
    return files


def fetch_repo_file_text(repo: str, path: str, ref: str, token: str) -> str:
    """Fetch a small text file from a repository at a specific ref via Contents API."""
    code, data = gh_request(f"{API_ROOT}/repos/{repo}/contents/{path}?ref={ref}", token)
    if code != 200 or not isinstance(data, dict) or "content" not in data:
        raise RuntimeError(f"Cannot read {path}@{ref} from {repo} (HTTP {code})")
    raw = base64.b64decode(data["content"]).decode("utf-8")
    return "".join(raw.split())


def cmd_context(output_path: str) -> int:
    """Validate PR title, compute path filters, and resolve pinned vLLM refs."""
    env = os.environ
    repo = env["GITHUB_REPOSITORY"]
    token = env["GH_TOKEN"]
    pr_number = int(env["PR_NUMBER"])
    head_sha = env["HEAD_SHA"]
    head_repo = env.get("HEAD_REPO") or repo
    base_ref = env["BASE_REF"]
    has_main2main = env.get("HAS_MAIN2MAIN") == "true"
    pr_title = env.get("PR_TITLE", "")

    if not pr_title:
        code, pr = gh_request(f"{API_ROOT}/repos/{repo}/pulls/{pr_number}", token)
        if code != 200 or not isinstance(pr, dict):
            print(f"::error::Failed to fetch PR #{pr_number} title (HTTP {code}).")
            return 1
        pr_title = pr.get("title") or ""

    print(f"Checking PR title: {pr_title}")
    if not has_valid_title(pr_title):
        print(
            "::error::PR title must contain one of the following prefixes: "
            "[BugFix], [Performance], [Test], [CI], [Feature], [Doc], [Misc], [Community], [Refactor], [Revert]"
        )
        return 1
    print("✓ PR title prefix is valid")

    changed_files = fetch_pr_changed_files(repo, pr_number, token)
    filters = evaluate_path_filters(changed_files)
    # Use the same decisions for scheduling and the ci-basic verdict. Dispatch
    # also accepts *-dev, where Recipes and Tools still run independently.
    pr_ci_branch = base_ref == "main" or glob_match(base_ref, "releases/v*")
    changed_docs = [path for path in changed_files if glob_match(path, "docs/source/**/*.md")]
    filters["docs_linkcheck"] = base_ref == "main" and (filters["docs_linkcheck_full"] or bool(changed_docs))
    filters["doc_test"] &= pr_ci_branch
    filters["recipes"] &= pr_ci_branch and repo.startswith("vllm-project/")
    filters["build_lint"] &= pr_ci_branch
    filters["build_tools"] &= pr_ci_branch
    codeql_entries = codeql_languages(changed_files)
    print(f"Changed files ({len(changed_files)}): filters={filters}, codeql={codeql_entries}")

    # Try head_repo first (handles fork PRs), falling back to base repo.
    try:
        release_tag = fetch_repo_file_text(head_repo, ".github/vllm-release-tag.commit", head_sha, token)
        main_commit = fetch_repo_file_text(head_repo, ".github/vllm-main-verified.commit", head_sha, token)
    except RuntimeError:
        release_tag = fetch_repo_file_text(repo, ".github/vllm-release-tag.commit", head_sha, token)
        main_commit = fetch_repo_file_text(repo, ".github/vllm-main-verified.commit", head_sha, token)

    refs = resolve_vllm_refs(base_ref, has_main2main, release_tag, main_commit)
    print(
        f"vLLM target: {refs['target']} "
        f"(base_ref={base_ref}, test ref={refs['vllm_ref']}, lint ref={refs['lint_vllm_ref']})"
    )

    outputs = {k: str(v).lower() for k, v in filters.items()}
    if filters["docs_linkcheck"] and not filters["docs_linkcheck_full"]:
        # The checker ignores deleted paths, including the old side of renames.
        outputs["changed_docs"] = json.dumps(changed_docs)
    outputs["has_codeql"] = str(bool(codeql_entries)).lower()
    outputs["codeql_matrix"] = json.dumps(codeql_entries, separators=(",", ":"))
    outputs["lint_image"] = resolve_lint_image(base_ref)
    outputs.update(refs)
    emit_outputs(outputs, output_path)
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("resolve", "context"))
    parser.add_argument("--output", default=os.environ.get("GITHUB_OUTPUT"))
    args = parser.parse_args(argv)
    if not args.output:
        parser.error("no --output given and GITHUB_OUTPUT is not set")
    if args.command == "resolve":
        return cmd_resolve(args.output)
    return cmd_context(args.output)


if __name__ == "__main__":
    sys.exit(main())
