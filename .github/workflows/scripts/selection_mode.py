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

"""Decide the select-tests mode: recommended / all / smoke / none.

Decision core of the "Decide test selection mode" step in pr_test.yaml's
select-tests job. The step passes the label facts and the path-filter
categories as environment variables and points ``--paths-in`` at the
recommendation file; this script writes ``mode`` (and, for the recommended
mode, the final selection list via ``--paths-out``) to the GITHUB_OUTPUT
file and prints the one-line selection summary for the run log.

Modes:
  all         - main2main: the label explicitly requests the full suite on
                both the verified vLLM main commit and the release tag.
  smoke       - the PR changes the CI pipeline logic itself without touching
                source paths: select the curated smoke suite (one UT and one
                E2E file, see ``curated_tests.smoke`` in configs/test_config.yaml)
                to exercise the selection -> routing -> allocation ->
                execution -> gate path end to end. E2E still waits for
                ready-precise or main2main.
  recommended - ready-precise or an unlabeled PR, with coverage paths. A
                ut_relevant diff appends the cpu-ut alias to those paths
                first, so the CPU UT suite runs with the same mechanism as
                any recommended target. A PR that changes both the pipeline
                and source paths (e.g. requirements.txt) takes this branch:
                the source change needs real coverage, not the smoke pair.
  none        - ready-precise or unlabeled, but the diff recommends no
                tests and ut_relevant is not set.

Inputs:
  Environment variables:
    HAS_MAIN2MAIN, HAS_READY_PRECISE, HAS_NO_RUN_LABEL  (pre-commit outputs)
    CI_PIPELINE_LOGIC, UT_RELEVANT, SRC                 (pre-commit outputs)
    RECOMMEND_RESULT                                    (recommend step outcome)
  Files:
    --paths-in   recommended_pytest_paths.txt, written by the recommend
                 steps into the same workspace (one path per line)
    --output     GITHUB_OUTPUT-style file; this script writes ``mode`` and
                 --paths-out (the final one-path-per-line selection list
                 consumed by select_tests.py --test-list-file)

The selection list travels as a FILE on purpose, never as a GITHUB_OUTPUT
value: output values are scanned against registered secrets and masks in
the runner, and a list that collides with one of them is dropped entirely
(observed as ut_test_groups silently emptied, losing the whole CPU UT
suite).

The branch semantics are pinned by ``tests/test_selection_mode.py``.
"""

from __future__ import annotations

import argparse
import os
import sys
from collections.abc import Mapping

CPU_UT_ALIAS = "cpu-ut"


def has_no_run_label(env: Mapping[str, str]) -> bool:
    """No main2main / ready-precise / ready-a5 anywhere on the PR.

    The fact is defined once as the pre-commit ``has_no_run_label`` output
    and passed through the step environment; other labels (module, ci-run,
    skip_ci) do not count: this path selects the recommendation so CPU UT
    can run, and never starts E2E.
    """
    return env.get("HAS_NO_RUN_LABEL") == "true"


def decide(env: Mapping[str, str], coverage_paths: list[str]) -> tuple[str, list[str] | None]:
    """Return (mode, final paths); paths is None when the mode needs none.

    ``coverage_paths`` is the recommendation list read from --paths-in;
    for the recommended mode the returned list is what select_tests.py
    consumes via --test-list-file (the cpu-ut alias appended here when
    ut_relevant). Exits non-zero instead of falling back to the full
    suite when the recommendation failed, and when no label branch
    matches (ready-a5 alone) - the latter is a workflow bug, not a
    selection mode.
    """
    forced_ut = False
    if env.get("HAS_MAIN2MAIN") == "true":
        # The label requests the full suite on both the verified vLLM main
        # commit and the release tag: coverage cannot be used.
        return "all", None
    if env.get("CI_PIPELINE_LOGIC") == "true":
        if env.get("SRC") != "true":
            # Pipeline-only PR: the smoke pair exercises the machinery
            # (selection, routing, runner allocation, execution, gate)
            # without burning the full suite. Recommendation outputs are
            # not consulted; recommend-tests is skipped for these runs.
            return "smoke", None
        # The PR also touches source paths (requirements.txt and
        # pyproject.toml sit in both filters): the source change needs the
        # normal label-driven coverage, so fall through to the branches
        # below instead of selecting either the smoke pair or "all".
        forced_ut = True
    if env.get("HAS_READY_PRECISE") == "true" or has_no_run_label(env):
        recommend_result = env.get("RECOMMEND_RESULT", "")
        if recommend_result != "success":
            print(
                f"::error::Coverage test recommendation did not succeed (result:"
                f" {recommend_result}); not falling back to all tests"
            )
            raise SystemExit(1)
        # A dependency/build change (pipeline+src) can affect any UT without
        # the recommender being able to map it, so it forces the CPU UT
        # fallback the same way ut_relevant does - a pipeline+src PR with an
        # empty recommendation would otherwise merge with zero tests run.
        if env.get("UT_RELEVANT") == "true" or forced_ut:
            coverage_paths.append(CPU_UT_ALIAS)
        mode = "recommended" if coverage_paths else "none"
        return mode, coverage_paths
    print("::error::select-tests ran without a run-enabling label; this is a workflow bug")
    raise SystemExit(1)


def write_outputs(
    output_path: str,
    mode: str,
    paths_out: str | None,
    final_paths: list[str] | None,
) -> None:
    """Write mode and the final selection list file (see module docstring)."""
    if final_paths is not None and paths_out:
        with open(paths_out, "w", encoding="utf-8") as handle:
            handle.write("\n".join(final_paths) + "\n")
    with open(output_path, "a", encoding="utf-8") as output:
        output.write(f"mode={mode}\n")


def read_paths(paths_in: str | None) -> list[str]:
    """Read the recommendation file; a missing or empty file means none."""
    if not paths_in:
        return []
    try:
        with open(paths_in, encoding="utf-8") as handle:
            return [line.strip() for line in handle if line.strip()]
    except OSError:
        print(f"::notice::{paths_in} not found; no recommended paths")
        return []


def main(argv: list[str] | None = None, env: Mapping[str, str] | None = None) -> int:
    """Write the selection outputs and echo the decision for the run log."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--paths-in",
        default=os.environ.get("COVERAGE_PATHS_FILE"),
        help="Recommendation file to read; defaults to $COVERAGE_PATHS_FILE.",
    )
    parser.add_argument(
        "--paths-out",
        default=os.environ.get("COVERAGE_PATHS_OUT_FILE"),
        help="Where the final selection list is written; defaults to $COVERAGE_PATHS_OUT_FILE.",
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

    coverage_paths = read_paths(args.paths_in)
    mode, final_paths = decide(env, coverage_paths)
    write_outputs(args.output, mode, args.paths_out, final_paths)
    print(
        f"Selection mode: {mode}"
        f" ({len(final_paths or [])} selected paths"
        f" (src={env.get('SRC') or 'unknown'}"
        f" ci_pipeline_logic={env.get('CI_PIPELINE_LOGIC') or 'unknown'}"
        f" ut_relevant={env.get('UT_RELEVANT') or 'unknown'})"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
