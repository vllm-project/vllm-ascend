#!/usr/bin/env python3
#
# Copyright (c) 2025 Huawei Technologies Co., Ltd. All Rights Reserved.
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
# This file is a part of the vllm-ascend project.
#
"""Compose fix PRs and/or commits on top of a base ref.

The nightly image is built from a single ref. When the nightly itself is
broken, testers need to rebuild it with one or more fix PRs (or bare commit
SHAs) applied on top. This script does that deterministically:

* ``extra_prs`` are fetched from ``refs/pull/<n>/head`` and applied in order.
* ``extra_commits`` are validated and applied after the PRs, in order.
* Commits already contained in the base are skipped (idempotent reruns).
* A conflict aborts the whole composition; nothing partial is published.

The result is a detached commit whose only parent is the base commit, plus an
optional temporary branch that the image build can check out.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Iterable


class ComposeError(RuntimeError):
    """A composition failure with a stable machine-readable code."""

    def __init__(self, code: str, message: str, **details: object) -> None:
        super().__init__(message)
        self.code = code
        self.message = message
        self.details = details


def parse_list(value: str | None) -> list[str]:
    """Split a comma/whitespace separated list, preserving order."""
    if not value:
        return []
    items: list[str] = []
    for part in value.replace(",", " ").split():
        part = part.strip()
        if part and part not in items:
            items.append(part)
    return items


def _git_env() -> dict[str, str]:
    env = os.environ.copy()
    # Deterministic commits make reruns reproducible and keep the composed SHA
    # stable for a given (base, fixes) pair.
    env.setdefault("GIT_AUTHOR_NAME", "vllm-ascend-ci")
    env.setdefault("GIT_AUTHOR_EMAIL", "ci@vllm-ascend.invalid")
    env.setdefault("GIT_COMMITTER_NAME", "vllm-ascend-ci")
    env.setdefault("GIT_COMMITTER_EMAIL", "ci@vllm-ascend.invalid")
    env.setdefault("GIT_AUTHOR_DATE", "2000-01-01T00:00:00+0000")
    env.setdefault("GIT_COMMITTER_DATE", "2000-01-01T00:00:00+0000")
    return env


def run_git(
    args: Iterable[str],
    cwd: Path | str,
    *,
    check: bool = True,
    input_text: str | None = None,
) -> subprocess.CompletedProcess[str]:
    cmd = ["git", *args]
    proc = subprocess.run(
        cmd,
        cwd=str(cwd),
        input=input_text,
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        env=_git_env(),
    )
    if check and proc.returncode != 0:
        raise ComposeError(
            "GIT_FAILED",
            f"git {' '.join(args)} failed: {proc.stderr.strip()} {proc.stdout.strip()}",
            args=list(args),
            returncode=proc.returncode,
        )
    return proc


def ensure_repo(repo: Path) -> None:
    if not (repo / ".git").exists() and run_git(
        ["rev-parse", "--git-dir"], repo, check=False
    ).returncode != 0:
        raise ComposeError("NOT_A_REPO", f"{repo} is not a git repository")


def rev_parse(repo: Path, revision: str) -> str:
    proc = run_git(["rev-parse", "--verify", revision], repo, check=False)
    if proc.returncode != 0:
        raise ComposeError("COMMIT_MISSING", f"cannot resolve {revision}")
    return proc.stdout.strip()


def resolve_commit(repo: Path, revision: str) -> str:
    return rev_parse(repo, f"{revision}^{{commit}}")


def is_ancestor(repo: Path, ancestor: str, descendant: str) -> bool:
    return (
        run_git(
            ["merge-base", "--is-ancestor", ancestor, descendant], repo, check=False
        ).returncode
        == 0
    )


_COMMIT_RE = re.compile(r"^[0-9a-fA-F]{7,40}$")


def fetch_commit(repo: Path, remote: str, sha: str) -> str:
    """Fetch a commit that is not part of the already-fetched history."""
    if not _COMMIT_RE.match(sha):
        raise ComposeError("INVALID_COMMIT", f"invalid commit SHA: {sha!r}", sha=sha)
    ref = f"refs/presmoke/commit/{sha}"
    proc = run_git(
        ["fetch", "--no-tags", "--force", remote, f"{sha}:{ref}"],
        repo,
        check=False,
    )
    if proc.returncode != 0:
        raise ComposeError(
            "COMMIT_MISSING",
            f"cannot fetch commit {sha} from {remote}: {proc.stderr.strip()}",
            sha=sha,
        )
    return resolve_commit(repo, ref)


def fetch_pr(repo: Path, remote: str, pr_number: str) -> str:
    if not pr_number.isdigit() or int(pr_number) <= 0:
        raise ComposeError("INVALID_PR", f"invalid PR number: {pr_number!r}")
    local_ref = f"refs/presmoke/pr/{pr_number}"
    proc = run_git(
        ["fetch", "--no-tags", "--force", remote, f"refs/pull/{pr_number}/head:{local_ref}"],
        repo,
        check=False,
    )
    if proc.returncode != 0:
        raise ComposeError(
            "PR_REF_MISSING",
            f"cannot fetch refs/pull/{pr_number}/head from {remote}: "
            f"{proc.stderr.strip()}",
            pr=pr_number,
        )
    return resolve_commit(repo, local_ref)


def _commit_message(repo: Path, sha: str) -> str:
    return run_git(["log", "-1", "--format=%s", sha], repo).stdout.strip()


def _is_merge_commit(repo: Path, sha: str) -> bool:
    parents = run_git(["rev-list", "--parents", "-n", "1", sha], repo).stdout.split()
    return len(parents) > 2


def _conflict_files(repo: Path) -> list[str]:
    proc = run_git(
        ["diff", "--name-only", "--diff-filter=U"], repo, check=False
    )
    return [line for line in proc.stdout.splitlines() if line.strip()]


def apply_commit(repo: Path, sha: str, label: str) -> bool:
    """Cherry-pick one commit; return False when it is already included."""
    if is_ancestor(repo, sha, "HEAD"):
        return False

    args = ["cherry-pick", "--no-commit"]
    if _is_merge_commit(repo, sha):
        # Keep the change set of the merge relative to its first parent.
        args += ["-m", "1"]
    args.append(sha)

    before = rev_parse(repo, "HEAD")
    proc = run_git(args, repo, check=False)
    if proc.returncode != 0:
        conflicts = _conflict_files(repo)
        run_git(["cherry-pick", "--abort"], repo, check=False)
        raise ComposeError(
            "CONFLICT",
            f"conflict while applying {label} ({_commit_message(repo, sha)}): "
            f"{proc.stderr.strip()}",
            label=label,
            sha=sha,
            commit=_commit_message(repo, sha),
            files=conflicts,
        )

    if rev_parse(repo, "HEAD") != before:
        # Some git versions commit the picked change directly even with
        # --no-commit; treat that as a successful application.
        return True
    if run_git(["diff", "--cached", "--quiet"], repo, check=False).returncode == 0:
        return False

    message = _commit_message(repo, sha)
    trailer = f"(cherry picked from commit {sha})"
    run_git(["commit", "-m", f"{message}\n\n{trailer}"], repo)
    return True


def push_ref(repo: Path, remote: str, ref: str) -> None:
    run_git(["push", "--force", remote, f"HEAD:{ref}"], repo)


def write_outputs(
    plan: dict[str, object],
    output_path: Path | None,
    github_output: Path | None,
) -> None:
    text = json.dumps(plan, indent=2, sort_keys=True)
    if output_path is not None:
        output_path.write_text(text + "\n", encoding="utf-8")
    if github_output is not None:
        lines = []
        for key in (
            "status",
            "base_ref",
            "base_sha",
            "composed_sha",
            "tree_sha",
            "pushed_ref",
            "applied_shas",
        ):
            value = plan.get(key, "")
            if isinstance(value, list):
                value = ",".join(str(item) for item in value)
            lines.append(f"{key}={value}")
        with github_output.open("a", encoding="utf-8") as handle:
            handle.write("\n".join(lines) + "\n")


def compose(args: argparse.Namespace) -> dict[str, object]:
    repo = Path(args.repo).resolve()
    ensure_repo(repo)

    base_sha = resolve_commit(repo, args.base_ref)
    prs = parse_list(args.extra_prs)
    commits = parse_list(args.extra_commits)

    entries: list[dict[str, object]] = []
    apply_plan: list[tuple[str, str, str]] = []
    for pr_number in prs:
        sha = fetch_pr(repo, args.remote, pr_number)
        apply_plan.append(("pr", pr_number, sha))
    for sha in commits:
        try:
            resolved = resolve_commit(repo, sha)
        except ComposeError as exc:
            if exc.code != "COMMIT_MISSING":
                raise
            # The commit may live on a fix branch that is not part of the base
            # history fetched by actions/checkout, so try the remote by SHA.
            resolved = fetch_commit(repo, args.remote, sha)
        apply_plan.append(("commit", sha, resolved))

    if not apply_plan:
        plan: dict[str, object] = {
            "status": "noop",
            "base_ref": args.base_ref,
            "base_sha": base_sha,
            "entries": [],
            "applied_shas": [],
            "composed_sha": base_sha,
            "tree_sha": run_git(["rev-parse", f"{base_sha}^{{tree}}"], repo).stdout.strip(),
            "pushed_ref": "",
        }
        write_outputs(plan, args.output, args.github_output)
        return plan

    worktree = Path(tempfile.mkdtemp(prefix="vllm-ascend-compose-"))
    # ``git worktree add`` requires an empty target directory.
    shutil.rmtree(worktree)
    added = False
    try:
        run_git(["worktree", "add", "--detach", str(worktree), base_sha], repo)
        added = True

        applied: list[str] = []
        for kind, label, sha in apply_plan:
            is_ancestor(worktree, sha, "HEAD")
            changed = apply_commit(
                worktree, sha, f"{kind} {label}" if kind == "pr" else f"commit {sha}"
            )
            if changed:
                applied.append(sha)
            entries.append(
                {
                    "kind": kind,
                    "label": label,
                    "sha": sha,
                    "subject": _commit_message(repo, sha),
                    "status": "applied" if changed else "already_included",
                }
            )

        composed_sha = resolve_commit(worktree, "HEAD")
        tree_sha = rev_parse(worktree, "HEAD^{tree}")
        pushed_ref = ""
        if args.push_ref:
            push_ref(worktree, args.remote, args.push_ref)
            pushed_ref = args.push_ref

        plan = {
            "status": "composed",
            "base_ref": args.base_ref,
            "base_sha": base_sha,
            "entries": entries,
            "applied_shas": applied,
            "composed_sha": composed_sha,
            "tree_sha": tree_sha,
            "pushed_ref": pushed_ref,
        }
        write_outputs(plan, args.output, args.github_output)
        return plan
    finally:
        if added:
            run_git(["worktree", "remove", "--force", str(worktree)], repo, check=False)
        shutil.rmtree(worktree, ignore_errors=True)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", default=".", help="Repository to operate on")
    parser.add_argument("--base-ref", default="HEAD", help="Base revision")
    parser.add_argument("--extra-prs", default="", help="Comma-separated PR numbers")
    parser.add_argument("--extra-commits", default="", help="Comma-separated commit SHAs")
    parser.add_argument("--remote", default="origin", help="Git remote used for fetch/push")
    parser.add_argument(
        "--push-ref",
        default="",
        help="Optional ref to publish the composed commit to (e.g. refs/heads/foo)",
    )
    parser.add_argument("--output", type=Path, default=None, help="JSON plan output path")
    parser.add_argument(
        "--github-output",
        type=Path,
        default=None,
        help="Path to $GITHUB_OUTPUT",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        plan = compose(args)
    except ComposeError as exc:
        plan = {
            "status": "failed",
            "error": exc.code,
            "message": exc.message,
            **exc.details,
        }
        write_outputs(plan, args.output, args.github_output)
        print(json.dumps(plan, indent=2, sort_keys=True), file=sys.stderr)
        return 1
    print(json.dumps(plan, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
