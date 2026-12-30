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

"""Resolve which vLLM refs this PR tests against.

Decision core of the "Prepare CI metadata" step in pr_test.yaml's
pre-commit job. Reads the branch's pinned vLLM refs from the repo and
writes the ref outputs every downstream job consumes.

Ref policy (pr_test.yaml, "Prepare CI metadata"):
  main        tracks the verified vLLM main commit; the main2main label
              widens the NPU jobs to the matched release tag as well.
  releases/v* are frozen: tests only use the matched release tag, and
              main2main is ignored there with a notice.

The verified main commit is always emitted as ``lint_vllm_ref``: pre-commit
(mypy) resolves imports statically and cannot evaluate vllm_version_is, so
its source tree must contain every module the branch references.

Environment variables:
  BASE_REF       the pull_request target branch (github.base_ref)
  HAS_MAIN2MAIN  "true" when the PR carries the main2main label

The ref policy is pinned by ``tests/test_resolve_vllm_refs.py``.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import regex as re

RELEASE_TAG_FILE = ".github/vllm-release-tag.commit"
MAIN_COMMIT_FILE = ".github/vllm-main-verified.commit"
TAG_PATTERN = re.compile(r"^v[0-9]+\.[0-9]+\.[0-9]+(rc[0-9]+)?([.-].*)?$")
SHA_PATTERN = re.compile(r"^[0-9a-f]{7,40}$")


def read_pinned_ref(repo_root: Path, name: str, pattern: re.Pattern[str], kind: str) -> str:
    """Read a pinned ref file, stripping all whitespace as tr -d did."""
    path = repo_root / name
    try:
        value = re.sub(r"\s+", "", path.read_text(encoding="utf-8"))
    except OSError as error:
        print(f"::error file={name}::cannot read pinned vLLM {kind}: {error}")
        raise SystemExit(1) from error
    if not pattern.match(value):
        print(f"::error file={name}::invalid vLLM {kind}: {value}")
        raise SystemExit(1)
    return value


def resolve(base_ref: str, has_main2main: bool, repo_root: Path) -> dict[str, str]:
    """Return the ref outputs; the policy lives in the module docstring."""
    release_tag = read_pinned_ref(repo_root, RELEASE_TAG_FILE, TAG_PATTERN, "release tag")
    main_commit = read_pinned_ref(repo_root, MAIN_COMMIT_FILE, SHA_PATTERN, "main commit")

    if base_ref.startswith("releases/"):
        # Release branches are frozen: upstream vLLM main may already be
        # incompatible with this branch, so tests only use the release tag.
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


def main(argv: list[str] | None = None, env: dict[str, str] | None = None) -> int:
    """Write the ref outputs to GITHUB_OUTPUT and echo the decision."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--repo-root",
        default=".",
        help="Repository root holding the pinned ref files; '.' in CI.",
    )
    parser.add_argument(
        "--output",
        default=os.environ.get("GITHUB_OUTPUT"),
        help="Output file; defaults to the GITHUB_OUTPUT the runner provides.",
    )
    args = parser.parse_args(argv)
    env = env if env is not None else os.environ
    if not args.output:
        parser.error("no --output given and GITHUB_OUTPUT is not set")

    outputs = resolve(
        base_ref=env.get("BASE_REF", ""),
        has_main2main=env.get("HAS_MAIN2MAIN") == "true",
        repo_root=Path(args.repo_root),
    )
    with open(args.output, "a", encoding="utf-8") as output:
        for key, value in outputs.items():
            output.write(f"{key}={value}\n")
    print(
        f"vLLM target: {outputs['target']}"
        f" (base_ref={env.get('BASE_REF', '')},"
        f" test ref={outputs['vllm_ref']},"
        f" lint ref={outputs['lint_vllm_ref']})"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
