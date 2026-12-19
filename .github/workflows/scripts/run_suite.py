import argparse
import json
import multiprocessing
import os
import subprocess
import sys
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

import tabulate
import yaml

multiprocessing.set_start_method("spawn", force=True)

_CONFIG_UPSTREAM = Path(__file__).parent.parent / "configs" / "upstream_config_rerun11.yaml"

# Each entry: (config_path, is_upstream)
# When is_upstream is True, sanity_check is skipped for tests from that config.
_DEFAULT_CONFIGS: list[tuple[Path, bool]] = [
    (_CONFIG_UPSTREAM, True),
]


class _Color:
    HEADER = "\033[95m"
    GREEN = "\033[92m"
    RED = "\033[91m"
    RESET = "\033[0m"


@dataclass
class TestFile:
    name: str
    estimated_time: float = 60
    is_skipped: bool = False


@dataclass
class TestRecord:
    name: str
    passed: bool
    elapsed: float
    estimated: float

    def to_dict(self) -> dict:
        return {
            "name": self.name,
            "passed": self.passed,
            "elapsed": self.elapsed,
            "estimated": self.estimated,
        }


def _escape_github_actions_value(value: str) -> str:
    return value.replace("%", "%25").replace("\r", "%0D").replace("\n", "%0A")


def _print_github_actions_group_start(title: str) -> None:
    if os.environ.get("GITHUB_ACTIONS") == "true":
        print(f"::group::{_escape_github_actions_value(title)}", flush=True)


def _print_github_actions_group_end() -> None:
    if os.environ.get("GITHUB_ACTIONS") == "true":
        print("::endgroup::", flush=True)


def _print_github_actions_annotation(annotation: str, message: str) -> None:
    if os.environ.get("GITHUB_ACTIONS") == "true":
        print(f"::{annotation}::{_escape_github_actions_value(message)}", flush=True)


def run_tests(
    files: list[TestFile],
    continue_on_error: bool = False,
) -> tuple[int, list[TestRecord]]:
    """
    Run each TestFile with pytest and collect timing results.

    NOTE:
        The emitted START / PASSED / FAILED log lines are parsed by
        ci_log_summary.py to recover per-test invocation boundaries.
        Keep this output format stable, or update the corresponding
        regexes in those CI log summarizers together.

    Args:
        files: Tests to run (skipped entries should already be filtered out).
        continue_on_error: If True, keep running after a failure.
        report_path: If provided, write a Markdown timing report here.

    Returns:
        (exit_code, records) — exit_code is 0 on full success, 1 otherwise.
    """
    records: list[TestRecord] = []
    all_passed = True
    total_start = time.perf_counter()

    for i, test in enumerate(files):
        _print_github_actions_group_start(f"[{i + 1}/{len(files)}] {test.name}")
        try:
            print(f"\n{'.' * 60}", flush=True)
            # NOTE: ci_log_summary.py depend on this
            # START line format when splitting suite-level logs into test runs.
            print(
                f"{_Color.HEADER}[{i + 1}/{len(files)}] START  {test.name}{_Color.RESET}",
                flush=True,
            )

            start = time.perf_counter()
            result = subprocess.run(["pytest", "-sv", "--durations=0", "--color=yes", test.name])
            elapsed = time.perf_counter() - start
            passed = result.returncode == 0

            records.append(TestRecord(name=test.name, passed=passed, elapsed=elapsed, estimated=test.estimated_time))

            color = _Color.GREEN if passed else _Color.RED
            status = "PASSED" if passed else f"FAILED (exit code {result.returncode})"
            # NOTE: ci_log_summary.py depend on this
            # PASSED / FAILED (exit code X) line format for suite end detection.
            print(
                f"{color}[{i + 1}/{len(files)}] {status}  {test.name}  ({elapsed:.0f}s){_Color.RESET}",
                flush=True,
            )
        finally:
            _print_github_actions_group_end()

        if not passed:
            _print_github_actions_annotation(
                "error",
                f"[{i + 1}/{len(files)}] FAILED {test.name}. "
                "Please go to the Summary section to quickly review the error overview, "
                "or expand the logs to view the error details.",
            )
            all_passed = False
            if not continue_on_error:
                break

    total_elapsed = time.perf_counter() - total_start
    passed_count = sum(1 for r in records if r.passed)

    print(f"\n{'=' * 60}")
    color = _Color.GREEN if all_passed else _Color.RED
    print(f"{color}Summary: {passed_count}/{len(files)} passed  ({total_elapsed:.2f}s total){_Color.RESET}")
    print("=" * 60)
    for r in records:
        icon = f"{_Color.GREEN}✓{_Color.RESET}" if r.passed else f"{_Color.RED}✗{_Color.RESET}"
        print(f"  {icon} {r.name}  ({r.elapsed:.0f}s)")
    print(flush=True)

    return (0 if all_passed else 1), records


def load_suites(
    config_paths: list[tuple[Path, bool]] | None = None,
) -> tuple[dict[str, list[TestFile]], set[str]]:
    """Load all test suites from config yaml files.

    Each entry in config_paths is a (path, is_upstream) tuple.
    Returns (all_suites, upstream_files) where upstream_files is the set of
    test file names originating from upstream configs (sanity_check is skipped
    for these).
    """
    if config_paths is None:
        config_paths = _DEFAULT_CONFIGS

    all_suites: dict[str, list[TestFile]] = {}
    upstream_files: set[str] = set()
    for config_path, is_upstream in config_paths:
        if not config_path.exists():
            continue
        print(f"Loading suites from {config_path}" + (" (upstream)" if is_upstream else ""))
        with open(config_path) as f:
            data = yaml.safe_load(f) or {}
        for suite_name, tests in data.items():
            files = []
            for entry in tests or []:
                name = entry["name"]
                files.append(
                    TestFile(
                        name=name,
                        estimated_time=entry.get("estimated_time", 60),
                        is_skipped=entry.get("is_skipped", False),
                    )
                )
                if is_upstream:
                    upstream_files.add(name.split("::")[0])
            all_suites[suite_name] = files
    return all_suites, upstream_files


def partition(files: list[TestFile], rank: int, size: int) -> list[TestFile]:
    """
    Split non-skipped files into `size` groups of approximately equal estimated
    time using a greedy algorithm, and return the group at index `rank`.
    Files within the returned group are sorted ascending by estimated_time.
    """
    active = [f for f in files if not f.is_skipped]
    if not active or size <= 0 or size > len(active):
        return []

    # Sort descending by weight; use original index as tiebreaker to be stable
    indexed = sorted(enumerate(active), key=lambda x: (-x[1].estimated_time, x[0]))

    buckets: list[list[int]] = [[] for _ in range(size)]
    sums = [0.0] * size

    for idx, test in indexed:
        lightest = sums.index(min(sums))
        buckets[lightest].append(idx)
        sums[lightest] += test.estimated_time
    # Sort each bucket ascending by estimated_time for better feedback and developer experience
    return sorted([active[i] for i in buckets[rank]], key=lambda f: f.estimated_time, reverse=True)


def _find_project_root() -> Path:
    root = Path.cwd()
    if (root / "tests").exists():
        return root
    # Fall back: assume script lives at .github/workflows/scripts/
    return Path(__file__).parents[3]


def _minimal_covered_dirs(file_paths: set[str], root: Path) -> set[Path]:
    """Return the minimal set of directories that covers all file_paths."""
    dirs: set[Path] = set()
    for fp in file_paths:
        candidate = (root / fp).parent
        if not candidate.exists():
            continue
        try:
            rel = candidate.relative_to(root)
        except ValueError:
            continue
        # Drop any existing entries that are subdirectories of rel
        dirs = {d for d in dirs if rel not in d.parents}
        # Only add rel if no ancestor already covers it
        if not any(d == rel or d in rel.parents for d in dirs):
            dirs.add(rel)
    return dirs


def sanity_check(suites: dict[str, list[TestFile]], upstream_files: set[str]) -> None:
    """
    Verify that:
    1. Every local test file in any suite exists on disk.
    2. No test_*.py files exist on disk (in covered dirs) that are absent from all suites.

    Files from upstream configs are skipped — they live in a separate checkout
    and we only register a subset of them.
    Raises SystemExit with a descriptive message on failure.
    """
    if upstream_files:
        return
    suite_files = {f.name.split("::")[0] for tests in suites.values() for f in tests}

    # Only check files that belong to this repo (not from upstream configs).
    local_files = suite_files - upstream_files
    print("local_files>>>", local_files)
    root = _find_project_root()
    covered = _minimal_covered_dirs(local_files, root)
    print("covered>>>", covered)
    disk_files = {str(p.relative_to(root)) for d in covered for p in (root / d).rglob("test_*.py")}

    missing_from_suite = sorted(disk_files - local_files)
    if missing_from_suite:
        entries = "\n".join(f'  TestFile("{f}"),' for f in missing_from_suite)
        raise SystemExit(f"Test files on disk are not in any suite (add them or mark is_skipped=True):\n{entries}")

    missing_from_disk = sorted(local_files - disk_files)
    if missing_from_disk:
        entries = "\n".join(f'  TestFile("{f}"),' for f in missing_from_disk)
        raise SystemExit(f"Test files listed in suite do not exist on disk:\n{entries}")


def _print_plan(
    suite: str,
    files: list[TestFile],
    skipped: list[TestFile],
    partition_info: str,
) -> None:
    print(tabulate.tabulate([[suite, partition_info]], headers=["Suite", "Partition"], tablefmt="psql"))
    total_est = sum(f.estimated_time for f in files)
    print(f"✅ Enabled {len(files)} test(s)  (est. total {total_est:.1f}s):")
    for f in files:
        print(f"  - {f.name}  (est={f.estimated_time}s)")
    if skipped:
        print(f"\n❌ Skipped {len(skipped)} test(s) (consider recovering):")
        for f in skipped:
            print(f"  - {f.name}")
    print(flush=True)


def _print_results(
    suite: str,
    records: list[TestRecord],
    skipped: list[TestFile],
    partition_info: str,
) -> None:
    print(tabulate.tabulate([[suite, partition_info]], headers=["Suite", "Partition"], tablefmt="psql"))
    total_elapsed = sum(r.elapsed for r in records)
    passed_count = sum(1 for r in records if r.passed)
    print(f"Results: {passed_count}/{len(records)} passed  (actual total {total_elapsed:.1f}s):")
    for r in records:
        status = "✅ PASSED" if r.passed else "❌ FAILED"
        print(f"  {status}  {r.name}  (actual={r.elapsed:.0f}s  est={r.estimated:.0f}s)")
    if skipped:
        print(f"\n❌ Skipped {len(skipped)} test(s) (consider recovering):")
        for f in skipped:
            print(f"  - {f.name}")
    print(flush=True)


def _save_timing_json(
    records: list[TestRecord],
    suite: str,
    partition_id: int | None,
    partition_size: int | None,
    output_path: Path,
) -> None:
    passed_suites = [r.to_dict() for r in records if r.passed]
    payload = {
        "suite": suite,
        "partition_id": partition_id,
        "partition_size": partition_size,
        "commit_sha": os.environ.get("GITHUB_SHA", ""),
        "github_run_id": os.environ.get("GITHUB_RUN_ID", ""),
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "tests": passed_suites,
    }
    output_path.write_text(json.dumps(payload, indent=2))
    print(
        f"Timing data written to {output_path}  ({len(passed_suites)}/{len(records)} passed)",
        flush=True,
    )


def _guard_upstream_dynamo_cleanup() -> None:
    # TODO: Remove this workaround and its call once vllm-ascend and the
    # upstream-test CI image use matching torch/torch-npu versions >= 2.13.0.
    # vLLM #68790 added this test-only cleanup hook from a newer PyTorch.
    # Keep the fixture active when the API is available in the runner image.
    conftest = Path("tests/conftest.py")
    source = conftest.read_text(encoding="utf-8")
    guarded = source.replace(
        "    original = convert_frame.clear_compile_context_weakrefs\n",
        '    original = getattr(convert_frame, "clear_compile_context_weakrefs", None)\n'
        "    if original is None:\n"
        "        yield\n"
        "        return\n",
    )
    if guarded != source:
        conftest.write_text(guarded, encoding="utf-8")


def main() -> None:
    suites, upstream_files = load_suites()

    parser = argparse.ArgumentParser(description="Run a named e2e test suite")
    parser.add_argument(
        "--suite",
        required=True,
        choices=list(suites.keys()),
        help="Name of the test suite to run",
    )
    parser.add_argument(
        "--auto-partition-id",
        type=int,
        default=None,
        metavar="ID",
        help="Zero-based partition index (requires --auto-partition-size)",
    )
    parser.add_argument(
        "--auto-partition-size",
        type=int,
        default=None,
        metavar="N",
        help="Total number of partitions",
    )
    parser.add_argument(
        "--auto-upgrade-estimated-times",
        action="store_true",
        help="Automatically write timing data based on actual timings (default: False) \
If enabled, the script always exit with 0, even if some tests fail, since the primary purpose is to gather \
timing data to improve estimates.",
    )
    parser.add_argument(
        "--continue-on-error",
        action="store_true",
        help="Continue running after a test failure (default: True)",
    )
    parser.add_argument(
        "--timing-report-json",
        type=Path,
        default=Path("test_timing_data.json"),
        help="Path to write the JSON timing data for CI aggregation",
    )
    args = parser.parse_args()

    sanity_check(suites, upstream_files)

    all_files = suites[args.suite]
    skipped = [f for f in all_files if f.is_skipped]

    if args.auto_partition_size is not None:
        files = partition(all_files, args.auto_partition_id, args.auto_partition_size)
        partition_info = f"{args.auto_partition_id + 1}/{args.auto_partition_size}"
    else:
        files = [f for f in all_files if not f.is_skipped]
        partition_info = "full"

    _print_plan(args.suite, files, skipped, partition_info)

    if args.suite == "e2e-upstream_pr":
        _guard_upstream_dynamo_cleanup()

    exit_code, records = run_tests(
        files,
        continue_on_error=args.continue_on_error,
    )

    _save_timing_json(records, args.suite, args.auto_partition_id, args.auto_partition_size, args.timing_report_json)

    _print_results(args.suite, records, skipped, partition_info)
    if args.auto_upgrade_estimated_times:
        sys.exit(0)
    sys.exit(exit_code)


if __name__ == "__main__":
    main()
