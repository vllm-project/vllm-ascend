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

- ``resolve``: selects the test scope for the current run. PR events run only
  ``basic``. For ``/ci run``, authorize the request, check the current head
  and suite statuses, then mark only the missing suites as pending.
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
import time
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
SUITE_MODES = {"ci-basic": "basic", "ci-e2e": "e2e", "ci-e2e-main2main": "main2main"}
SCOPE_SUITES = {
    "basic": ("ci-basic",),
    "precise": ("ci-basic", "ci-e2e"),
    "main2main": ("ci-basic", "ci-e2e-main2main"),
}

# Path filter definitions matching dorny/paths-filter `some-with-excludes`
# semantics: a file matches a filter iff it matches at least one positive
# pattern and zero `!`-prefixed exclude patterns.
PATH_FILTERS: dict[str, tuple[str, ...]] = {
    "lint_tracker": (
        "requirements.txt",
        "requirements-dev.txt",
        "requirements-lint.txt",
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
    ),
    "ci_pipeline_logic": (
        ".github/workflows/pr_test.yaml",
        ".github/workflows/pr_cancel_command.yml",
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
        ".github/workflows/scripts/main2main_automerge.py",
        ".github/workflows/scripts/selection_mode.py",
        ".github/workflows/scripts/resolve_vllm_refs.py",
        # Routing metadata — controls which tests run and on which runner.
        # estimated_times.yaml and e2e_runners.yaml are intentionally omitted:
        # they only affect load-balanced partitioning and runner assignment,
        # not which tests are recommended, so routing-only PRs keep the
        # recommendation.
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
    """Return (status_code, parsed_json), retrying timed-out GitHub reads."""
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
    # A write may have succeeded even if its response timed out.
    if req.get_method() == "GET":
        for delay in (2, 4):
            try:
                return _send_request(req)
            except (TimeoutError, urllib.error.URLError) as exc:
                if isinstance(exc, urllib.error.URLError) and not isinstance(exc.reason, TimeoutError):
                    raise
                print(f"::warning::GitHub GET {req.selector} timed out, retrying in {delay}s", file=sys.stderr)
                time.sleep(delay)
    return _send_request(req)


def _send_request(req: urllib.request.Request) -> tuple[int, Any]:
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
    return base_ref == "main" or base_ref.startswith("releases/v")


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


def _is_ascii_digits(part: str) -> bool:
    """Match [0-9]+ with ASCII digits only (str.isdigit accepts Unicode digits)."""
    return bool(part) and all(c in "0123456789" for c in part)


def _is_patch_with_optional_rc(part: str) -> bool:
    """Match [0-9]+ optionally followed by a PEP 440 rcN pre-release (0, 0rc0)."""
    if _is_ascii_digits(part):
        return True
    base, sep, rc = part.partition("rc")
    return bool(sep) and _is_ascii_digits(base) and _is_ascii_digits(rc)


def is_valid_release_tag(value: str) -> bool:
    r"""Accept the same grammar as ``resolve_vllm_refs.TAG_PATTERN``, stdlib only.

    Matches ^v[0-9]+\.[0-9]+\.[0-9]+(rc[0-9]+)?([.-].*)?$ without importing the
    third-party ``regex`` module: prepare and the ci-gate evaluator run on a
    bare runner that only guarantees the standard library.
    """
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
    return _is_ascii_digits(parts[0]) and _is_ascii_digits(parts[1]) and _is_patch_with_optional_rc(parts[2])


def is_valid_commit_sha(value: str) -> bool:
    """Match ^[0-9a-f]{7,40}$ without third-party regex."""
    return 7 <= len(value) <= 40 and all(c in "0123456789abcdef" for c in value)


LINT_IMAGE_REGISTRY = os.environ.get("CI_IMAGE_REGISTRY", "swr.ap-southeast-1.myhuaweicloud.com")
LINT_IMAGE_REPO = f"{LINT_IMAGE_REGISTRY}/base_image/ascend-ci/vllm-ascend/vllm-ascend-ci"


def resolve_lint_image(base_ref: str) -> str:
    """Resolve the pre-commit container image tag from the PR's base_ref."""
    if base_ref.startswith("releases/"):
        tag = f"lint-{base_ref.replace('/', '-')}"
        return f"{LINT_IMAGE_REPO}:{tag}"
    return f"{LINT_IMAGE_REPO}:lint-main"


def resolve_codeql_image(base_ref: str) -> str:
    """Resolve the prebuilt CodeQL container image tag from the PR's base_ref."""
    if base_ref.startswith("releases/"):
        tag = f"codeql-{base_ref.replace('/', '-')}"
        return f"{LINT_IMAGE_REPO}:{tag}"
    return f"{LINT_IMAGE_REPO}:codeql-main"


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
        if ctx in SUITE_MODES and ctx not in latest:
            latest[ctx] = (item.get("state", ""), item.get("target_url") or "")
    return latest


def test_scope(*, has_ready_precise: bool, has_main2main: bool) -> str:
    """Tests requested by the PR's labels, independent of merge requirements."""
    if has_main2main:
        return "main2main"
    return "precise" if has_ready_precise else "basic"


def scoped_test_result(scope: str, suite_states: dict[str, str]) -> str | None:
    """A missing or pending suite cannot establish a pass. A known failure takes precedence."""
    states = {suite_states.get(context) for context in SCOPE_SUITES[scope]}
    if states & {"failure", "error"}:
        return "failed"
    return "passed" if states == {"success"} else None


def resolve_suites(labels: set[str], statuses: dict[str, tuple[str, str]], busy: bool) -> tuple[str, list[str]]:
    """Return the /ci run decision and missing suites in execution order."""
    if busy:
        return "busy", []

    scope = test_scope(has_ready_precise="ready-precise" in labels, has_main2main="main2main" in labels)
    states = {ctx: state for ctx, (state, _) in statuses.items()}
    result = scoped_test_result(scope, states)
    if result:
        return f"already_{result}", []

    # A cancelled run may have left a stale pending status.
    return "idle", [context for context in SCOPE_SUITES[scope] if states.get(context) != "success"]


def is_run_in_flight(repo: str, run_id: int | None, current_run_id: int, token: str) -> bool:
    """Return True if run_id refers to another workflow run that is still active."""
    if run_id is None or run_id == current_run_id:
        return False
    code, data = gh_request(f"{API_ROOT}/repos/{repo}/actions/runs/{run_id}", token)
    if code != 200 or not isinstance(data, dict):
        return False
    return data.get("status") != "completed"


GATE_CHECK_EXTERNAL_ID = "vllm-ascend-ci-gate"


def write_gate_pending(repo: str, sha: str, target_url: str, token: str) -> None:
    """Reset the required ci-gate Check Run to queued before new suites run."""
    output = {
        "title": "Waiting for the required CI suites to finish",
        "summary": "Newly triggered PR CI suite(s) are running; `ci-gate` will re-evaluate when they finish.",
    }
    lcode, ldata = gh_request(
        f"{API_ROOT}/repos/{repo}/commits/{sha}/check-runs?check_name=ci-gate&per_page=100",
        token,
    )
    existing_active = None
    if lcode == 200 and isinstance(ldata, dict):
        for cr in sorted(ldata.get("check_runs") or [], key=lambda c: int(c.get("id") or 0), reverse=True):
            if (
                cr.get("name") == "ci-gate"
                and (cr.get("app") or {}).get("slug") == "github-actions"
                and cr.get("external_id") == GATE_CHECK_EXTERNAL_ID
                and cr.get("status") in ("queued", "in_progress")
            ):
                existing_active = cr
                break

    # "queued" reads as a static "Queued" badge: nothing of this gate is
    # executing while the suites run, and it is non-terminal for branch
    # protection exactly like "in_progress".
    payload = {
        "status": "queued",
        "details_url": target_url,
        "external_id": GATE_CHECK_EXTERNAL_ID,
        "output": output,
    }
    if existing_active is not None:
        code, _ = gh_request(
            f"{API_ROOT}/repos/{repo}/check-runs/{existing_active['id']}",
            token,
            payload,
            method="PATCH",
        )
        print(f"ci-gate -> queued (PATCH HTTP {code})")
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
    print(f"ci-gate -> queued (POST HTTP {code})")
    if code != 201:
        raise RuntimeError(f"Failed to create pending check run for ci-gate (HTTP {code})")


def write_pending_status(repo: str, sha: str, context: str, target_url: str, token: str) -> None:
    # Written by the prepare job of the run that is about to execute the
    # suite, so "running" (not "queued") is the honest display for the whole
    # window until publish-suite-status posts the final state.
    code, _ = gh_request(
        f"{API_ROOT}/repos/{repo}/statuses/{sha}",
        token,
        {
            "state": "pending",
            "context": context,
            "description": "suite running",
            "target_url": target_url,
        },
        method="POST",
    )
    print(f"{context} -> pending (HTTP {code})")
    if code != 201:
        raise RuntimeError(f"Failed to write pending status for {context} (HTTP {code})")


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
    """Resolve the scope and mark each selected suite as running on this commit."""
    env = os.environ
    repo = env["GITHUB_REPOSITORY"]
    if env["EVENT_NAME"] == "pull_request":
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
                "basic_missing": "true",
            },
            output_path,
        )
        return 0

    token = env["GITHUB_TOKEN"]
    pr_number = int(env["PAYLOAD_PR"])
    actor = env["PAYLOAD_ACTOR"]
    base_out = {"comment_id": env["PAYLOAD_COMMENT"]}

    def refuse(state: str, reason: str) -> int:
        base_out.update({"proceed": "false", "refuse_state": state, "refuse_reason": reason})
        emit_outputs(base_out, output_path)
        return 0

    code, pr = gh_request(f"{API_ROOT}/repos/{repo}/pulls/{pr_number}", token)
    if code != 200 or not isinstance(pr, dict):
        print(f"::error::Failed to fetch PR #{pr_number} (HTTP {code}).")
        return 1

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
            "which only runs for main and releases/v*",
        )

    # A request can sit in the PR concurrency group while a newer commit is pushed.
    if head_sha != env["PAYLOAD_HEAD_SHA"]:
        return refuse("refused", "the PR head changed after this request. Comment `/ci run` on the new commit")

    base_out.update(
        {
            "pr_number": str(pr_number),
            "head_sha": head_sha,
            "head_repo": head_repo,
            "base_ref": base_ref,
            "base_sha": base_sha,
            "pr_title": pr_title,
        }
    )

    # Combined Status API returns the single latest status per context (never
    # truncated by >100 historical status entries).
    scode, sdata = gh_request(f"{API_ROOT}/repos/{repo}/commits/{head_sha}/status?per_page=100", token)
    if scode != 200 or not isinstance(sdata, dict):
        print(f"::error::Failed to fetch combined commit status for {head_sha} (HTTP {scode}).")
        return 1
    suites = latest_suite_statuses(sdata.get("statuses") or [])
    run_id = int(env["GITHUB_RUN_ID"])
    gh_app_token = env["CHECK_TOKEN"]
    # One dispatch can own both pending statuses. Check each run only once.
    pending_ids = {extract_run_id(url) for state, url in suites.values() if state == "pending"}
    busy = any(is_run_in_flight(repo, rid, run_id, gh_app_token) for rid in pending_ids)
    guard, missing = resolve_suites(labels, suites, busy)
    base_out["guard"] = guard
    if not missing:
        base_out["proceed"] = "false"
        emit_outputs(base_out, output_path)
        return 0

    target_url = f"{env['GITHUB_SERVER_URL']}/{repo}/actions/runs/{run_id}"
    for context in missing:
        write_pending_status(repo, head_sha, context, target_url, gh_app_token)
    write_gate_pending(repo, head_sha, target_url, gh_app_token)

    # The last missing suite determines selection. Basic checks can run alongside it.
    base_out.update(
        {
            "mode": SUITE_MODES[missing[-1]],
            "basic_missing": str("ci-basic" in missing).lower(),
            "proceed": "true",
            "accepted": "true",
        }
    )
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
    outputs["has_codeql"] = str(bool(codeql_entries)).lower()
    outputs["codeql_matrix"] = json.dumps(codeql_entries, separators=(",", ":"))
    outputs["lint_image"] = resolve_lint_image(base_ref)
    outputs["codeql_image"] = resolve_codeql_image(base_ref)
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
