#!/usr/bin/env python3
# Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.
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

"""Merge per-partition coverage artifacts into one PR comment input.

The CPU UT matrix in _selected_tests.yaml runs several partitions per vllm
version, and each partition uploads a coverage-report-vllm-<vllm>-cpu-<n>card-
<part> artifact. post_fork_coverage_comment.yaml can only post one comment, so
this script merges those artifacts on the PR side:

* The overall totals (the first three rows of the comment table) are the union
  of *every* artifact, including every vllm version.
* Per-version rows come from merging the artifacts of that version alone.

Merging uses ``slipcover --merge``, which unions the executed/missing line
sets, so percentages are recomputed from the union and never averaged.
Per-partition diff coverage cannot be combined arithmetically either (hits on
the same diff line overlap across partitions), so diff-cover is re-run on each
merged XML.

Outputs in --work-dir:
* coverage.json / diff_coverage.md: overall totals for coverage_comment.py.
* refs.json: [{"ref", "covered", "missing", "diff_pct"}, ...] for --refs-json.
"""

import argparse
import json
import subprocess
import sys
from pathlib import Path

import regex as re

ARTIFACT_RE = re.compile(
    r"^coverage-report-vllm-(?P<version>.+)-(?P<npu_type>[a-z0-9_]+)-"
    r"(?P<npus>\d+)card-(?P<partition>\d+)$"
)


def run(cmd: list[str]) -> None:
    print("+ " + " ".join(cmd), file=sys.stderr)
    subprocess.run(cmd, check=True)


def merge(json_files: list[Path], out_json: Path, out_xml: Path) -> dict:
    """Union the slipcover line sets and return the merged summary dict."""
    files = [str(path) for path in json_files]
    # sys.executable keeps the merge on the interpreter that has slipcover
    # installed, locally and in the lite-tools container alike.
    run([sys.executable, "-m", "slipcover", "--merge", *files, "--json", "--out", str(out_json)])
    run([sys.executable, "-m", "slipcover", "--merge", *files, "--xml", "--out", str(out_xml)])
    with open(out_json, encoding="utf-8") as handle:
        return json.load(handle)["summary"]


def diff_report(xml: Path, compare_branch: str, md: Path, json_out: Path) -> float | None:
    """Re-run diff-cover on a merged XML; return total_percent_covered."""
    # -m (not the console script) so the run does not depend on the script
    # directory being on PATH.
    run(
        [
            sys.executable,
            "-m",
            "diff_cover.diff_cover_tool",
            str(xml),
            "--compare-branch=" + compare_branch,
            "--markdown-report",
            str(md),
            "--json-report",
            str(json_out),
        ]
    )
    try:
        with open(json_out, encoding="utf-8") as handle:
            data = json.load(handle)
        return float(data["total_percent_covered"])
    except (json.JSONDecodeError, KeyError, TypeError, ValueError):
        print(f"::warning::could not read diff-cover json report {json_out}", file=sys.stderr)
        return None


def collect_groups(root: Path) -> dict[str, list[Path]]:
    """Map each vllm version to the coverage.json files of its partitions."""
    groups: dict[str, list[Path]] = {}
    for entry in sorted(root.iterdir()):
        if not entry.is_dir():
            continue
        match = ARTIFACT_RE.match(entry.name)
        if not match:
            continue
        json_files = sorted(entry.rglob("coverage.json"))
        if not json_files:
            print(f"::warning::artifact {entry.name} has no coverage.json; skipped", file=sys.stderr)
            continue
        groups.setdefault(match.group("version"), []).extend(json_files)
    return groups


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--artifacts-root",
        required=True,
        type=Path,
        help="Directory holding the downloaded coverage-report-vllm-* artifacts",
    )
    parser.add_argument(
        "--work-dir", required=True, type=Path, help="Directory to write coverage.json, diff_coverage.md and refs.json"
    )
    parser.add_argument("--compare-branch", required=True, help="git ref to diff against, e.g. origin/main")
    args = parser.parse_args()

    work = args.work_dir
    work.mkdir(parents=True, exist_ok=True)
    groups = collect_groups(args.artifacts_root)
    if not groups:
        print("::warning::no coverage-report-vllm-* artifacts found; nothing to merge", file=sys.stderr)
        return 0

    all_files: list[Path] = []
    refs: list[dict] = []
    # Sorted by name so the SHA comes before the release tag, matching the
    # expected row order in the PR comment.
    for version, files in sorted(groups.items()):
        all_files.extend(files)
        summary = merge(files, work / f"coverage-{version}.json", work / f"coverage-{version}.xml")
        diff_pct = diff_report(
            work / f"coverage-{version}.xml",
            args.compare_branch,
            work / f"diff-{version}.md",
            work / f"diff-{version}.json",
        )
        if diff_pct is None:
            print(f"::warning::no diff coverage for vllm {version}; per-version row omitted", file=sys.stderr)
            continue
        refs.append(
            {
                "ref": version,
                "covered": int(summary["covered_lines"]),
                "missing": int(summary["missing_lines"]),
                "diff_pct": diff_pct,
            }
        )

    merge(all_files, work / "coverage.json", work / "coverage.xml")
    diff_report(work / "coverage.xml", args.compare_branch, work / "diff_coverage.md", work / "diff.json")

    with open(work / "refs.json", "w", encoding="utf-8") as handle:
        json.dump(refs, handle, indent=2)
    print(f"Merged {len(groups)} vllm version(s) from {len(all_files)} coverage file(s)")
    for entry in refs:
        print(f"  {entry['ref']}: {entry['covered']} covered / {entry['missing']} missing, diff {entry['diff_pct']}%")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
