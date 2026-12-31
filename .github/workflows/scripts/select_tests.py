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
"""Determine which tests to run.

Test selection is driven by the precision-test plugin recommendation and four
mutually exclusive input modes:

- ``--test-list-file``: File-driven. The input is a text file with one
  pytest target per line (UT or E2E). Lines starting with ``#`` and
  blank lines are ignored. Supports file paths, directories, and
  ``::nodeid`` suffixes for test classes or methods. This mode is used by
  the precision-testing recommendation flow.

- ``--explicit-e2e-tests``: Slash-command driven. The input is a list of
  e2e test paths (files or directories) supplied via the ``/e2e`` PR
  comment. Each path is routed directly to the appropriate runner.

- ``--all-tests``: Full-suite mode. Scans ``tests/ut`` (routed to the CPU
  runner) and ``tests/e2e/pull_request`` (routed by the runner
  manifest). Used for full-suite runs and scheduled full scans.

- ``--curated``: Curated-suite mode. Reads the named test list from
  ``curated_tests:`` in the routing config and routes each path.

Pipeline (all modes):
  1. Collect    -- gather test paths (always resolved to individual files).
  2. Skip       -- remove configured ``skip_tests`` entries.
  3. Route      -- map tests to logical partitions via e2e_runners.yaml.
  4. Partition  -- select exact runner labels and split groups by estimated time.
  5. Output     -- write test_groups / has_tests / matched_modules.

Routing is driven by ``e2e_runners.yaml``: a manifest grouping every test
under ``tests/e2e/pull_request/`` into partition blocks (partition key ->
list of test files). Each entry in ``configs/test_config.yaml`` ``partition:``
selects an exact label from runner_label.json and defines the number of
load-balanced groups. Per-file estimated times come from
``configs/estimated_times.yaml``. A partition's optional ``also`` entry
copies its selected files onto extra partitions after dedup.
See ``configs/test_config.yaml`` for details.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from collections import defaultdict
from dataclasses import dataclass
from enum import Enum
from pathlib import Path

import yaml

_SCRIPT_DIR = Path(__file__).parent
_CONFIG_PATH = _SCRIPT_DIR.parent / "configs" / "test_config.yaml"
_RUNNER_LABEL_PATH = _SCRIPT_DIR.parent / "configs" / "runner_label.json"
_ACTIONLINT_PATH = _SCRIPT_DIR.parents[1] / "actionlint.yaml"


class NpuType(str, Enum):
    A2 = "a2"
    A3 = "a3"
    _310P = "310p"
    A5 = "a5"
    CPU = "cpu"


@dataclass(frozen=True)
class RunnerInfo:
    num_npus: int
    npu_type: NpuType
    label: str
    image_tag: str = ""
    csrc_cache_target: str = ""


@dataclass(frozen=True)
class PartitionInfo:
    runner_label: str
    count: int
    # Extra partitions that receive a copy of this partition's selected
    # tests after dedup (``also`` in test_config.yaml).
    also: tuple[PartitionKey, ...] = ()


PartitionKey = str
_DEFAULT_KEY: PartitionKey = "cpu-0"

# The coverage-based recommendation emits this batch label (not a real pytest
# path) to represent the CPU UT suite. Map it to ``tests/ut`` so the
# ``--test-list-file`` flow runs that suite. All UTs run on CPU.
CPU_UT_BATCH_ALIAS = "cpu-ut"
CPU_UT_BATCH_PATH = "tests/ut"

# Full-suite mode roots scanned by --all-tests.
_ALL_TESTS_ROOTS = ("tests/ut", "tests/e2e/pull_request")

# When set via --skip-cpu-ut, tests/ut targets are dropped from every selection
# mode. The PR workflow uses --separate-cpu-ut instead: CPU UT stays in the
# selection, but is emitted separately so it can run before E2E and only when
# the selection actually contains UT. Scheduled full-suite coverage runs
# (schedule_test_coverage.yaml) pass neither flag, so their --all-tests runs
# keep collecting CPU UT coverage in the main matrix.
_SKIP_CPU_UT = False

# Generic ``linux-aarch64-a3-N`` labels are mixed pools of 560T and 752T
# machines (i.e. random machine class). When accuracy tests are selected (or
# the full suite runs), reroute those partitions to the dedicated 560T labels.
# Accuracy tests are exactly the files listed in ``accuracy_tests`` in
# test_config.yaml; they must run on 560T machines (800i labels), so 752T
# machines are not started for runs that include them.
_A3_560T_LABEL_MAP = {
    "linux-aarch64-a3-2": "linux-aarch64-a3-800i-2",
    "linux-aarch64-a3-4": "linux-aarch64-a3-800i-4",
}

# Operator tests stay on the generic A3 2-card pool. They do not need the
# 560T machines used by accuracy runs, and a full-suite run must not move them.
_A3_OPS_PARTITION = "a3-2-ops"
# Used only if the operator partition is given more than one group. The
# configured count is 1, so scheduling does not split these files. The run
# script places one pytest process on each card of that runner.
_OPS_ESTIMATED_SECONDS = 45.0

# Populated by _load_e2e_runners(). Maps every e2e test file (posix
# repo-relative path) to its logical partition key.
_E2E_RUNNERS: dict[str, PartitionKey] = {}
# Files registered as manual-only (e.g. the operator tree staged by upstream
# #28292): they must be listed so the completeness invariant holds, but they
# get no runner and are not scheduled by PR CI until promoted to a partition.
_E2E_UNSCHEDULED: set[str] = set()


def _load_e2e_runners(path: Path) -> None:
    """Expand the partition-grouped runner manifest into ``_E2E_RUNNERS``.

    The e2e test tree mirrors the ``vllm_ascend/`` source layout, so the
    runner (chip type + card count) cannot be derived from the path; it is
    declared in ``e2e_runners.yaml`` (top-level key ``e2e_runners:``), which
    maps each partition key to the list of test files routed to it. A file
    listed in two blocks is rejected instead of silently overriding.
    A missing file is treated as an empty mapping so callers that pass a
    temporary ``--config`` without a sibling manifest still work.
    """
    global _E2E_RUNNERS, _E2E_UNSCHEDULED
    _E2E_RUNNERS = {}
    _E2E_UNSCHEDULED = set()
    if not path.is_file():
        return
    meta = yaml.safe_load(path.read_text()) or {}
    raw = meta.get("e2e_runners", {}) or {}
    if not isinstance(raw, dict):
        raise ValueError("e2e_runners must be a mapping of partition keys to test file lists")
    for partition_key, file_paths in raw.items():
        if not isinstance(partition_key, str) or not isinstance(file_paths, list):
            raise ValueError("e2e_runners entries must map partition key strings to lists of file paths")
        for file_path in file_paths:
            if not isinstance(file_path, str):
                raise ValueError("e2e_runners file lists must contain file path strings")
            file_path = _as_posix_path(file_path)
            if file_path in _E2E_RUNNERS:
                raise ValueError(f"e2e_runners lists {file_path!r} in more than one partition block")
            _E2E_RUNNERS[file_path] = partition_key
    unscheduled = meta.get("unscheduled", []) or []
    if not isinstance(unscheduled, list):
        raise ValueError("unscheduled must be a list of test file paths")
    for file_path in unscheduled:
        if not isinstance(file_path, str):
            raise ValueError("unscheduled entries must be test file path strings")
        posix = _as_posix_path(file_path)
        if posix in _E2E_RUNNERS:
            raise ValueError(f"file listed both as routed and unscheduled: {posix}")
        _E2E_UNSCHEDULED.add(posix)


def _check_manifest_completeness(e2e_runners_path: Path) -> None:
    """Fail fast when a test file in the manifest's own tree has no entry.

    An unregistered test would silently never run (coverage.py checks the
    reverse: stale entries for deleted files). The tree is resolved from the
    manifest location, not the process CWD: a caller may pass a manifest whose
    own tree is sparse in (or entirely without) tests while the CWD is a
    different tree checked out as data, so a manifest tree without tests skips
    the check instead of failing on the CWD's unregistered files.
    """
    resolved = e2e_runners_path.resolve()
    # The manifest sits three directories below the repo root
    # (<root>/.github/workflows/<dir>/e2e_runners.yaml).
    if len(resolved.parents) < 4:
        return
    repo_root = resolved.parents[3]
    e2e_root = repo_root / "tests" / "e2e" / "pull_request"
    if not e2e_root.is_dir():
        return
    unregistered = []
    for test_file in e2e_root.rglob("test_*.py"):
        rel = _as_posix_path(str(test_file.relative_to(repo_root)))
        if rel not in _E2E_RUNNERS and rel not in _E2E_UNSCHEDULED:
            unregistered.append(rel)
    if unregistered:
        print("ERROR: e2e test files missing from e2e_runners.yaml:", file=sys.stderr)
        for rel in sorted(unregistered):
            print(f"  {rel}", file=sys.stderr)
        sys.exit(1)


def _resolve_partition(file_path: str) -> PartitionKey | None:
    """Look up the logical partition for an e2e test file in the manifest."""
    route_path = _as_posix_path(_pytest_node_file_path(file_path))
    return _E2E_RUNNERS.get(route_path)


def _as_posix_path(path: str) -> str:
    return path.replace("\\", "/")


def _pytest_node_file_path(path: str) -> str:
    """Return the real file path for a pytest nodeid target."""
    return path.split("::", 1)[0]


def _load_runners() -> dict[str, RunnerInfo]:
    with open(_RUNNER_LABEL_PATH) as f:
        raw = json.load(f)
    return {
        label: RunnerInfo(
            num_npus=info["npu_num"],
            npu_type=NpuType(info["chip"]),
            label=label,
            image_tag=info.get("image_tag", ""),
            csrc_cache_target=info.get("csrc_cache_target", ""),
        )
        for label, info in raw.items()
    }


def _load_actionlint_labels() -> set[str]:
    """Load self-hosted runner labels declared in .github/actionlint.yaml."""
    if not _ACTIONLINT_PATH.is_file():
        raise ValueError(f"Missing actionlint allowlist: {_ACTIONLINT_PATH}")
    data = yaml.safe_load(_ACTIONLINT_PATH.read_text()) or {}
    section = data.get("self-hosted-runner") if isinstance(data, dict) else None
    raw = section.get("labels") if isinstance(section, dict) else None
    if not isinstance(raw, list) or not raw:
        raise ValueError(f"{_ACTIONLINT_PATH} must define self-hosted-runner.labels as a non-empty list")
    labels = set()
    for item in raw:
        if not isinstance(item, str) or not item or item.strip() != item:
            raise ValueError(f"Invalid runner label {item!r} in {_ACTIONLINT_PATH}")
        labels.add(item)
    return labels


def _is_skipped_test_target(target: str, skip_tests: set[str]) -> bool:
    target = target.rstrip("/")
    return target in skip_tests or _pytest_node_file_path(target) in skip_tests


def _is_ut_path(path: str) -> bool:
    return path == "tests/ut" or path.startswith("tests/ut/")


def _is_e2e_path(path: str) -> bool:
    return path == "tests/e2e" or path.startswith("tests/e2e/")


def _is_test_path(path: str) -> bool:
    return _is_ut_path(path) or _is_e2e_path(path)


def _scan_ut_test_dir(
    dir_path: str,
    groups: dict[PartitionKey, list[str]],
) -> None:
    """Scan a UT directory into the CPU group.

    All UTs run on CPU, so every test file under ``tests/ut`` is appended to
    the default CPU partition. Individual file paths are always emitted to
    avoid test pollution when pytest runs a whole directory.
    """
    path = Path(_pytest_node_file_path(dir_path))
    if not path.exists():
        groups[_DEFAULT_KEY].append(dir_path)
        return

    if path.is_file():
        groups[_DEFAULT_KEY].append(dir_path)
        return

    for f in sorted(path.rglob("test_*.py")):
        if "__pycache__" in f.parts:
            continue
        groups[_DEFAULT_KEY].append(str(f))


def _scan_e2e_test_dir(
    dir_path: str,
    groups: dict[PartitionKey, list[str]],
) -> None:
    """Scan an E2E directory or single file and route via the runner manifest.

    *dir_path* may be either a directory (all ``test_*.py`` under it are
    collected) or a single test file. Each file is routed by its entry in
    ``e2e_runners.yaml``; files without an entry are skipped with a warning.
    """
    path = Path(_pytest_node_file_path(dir_path))
    if not path.exists():
        print(
            f"Warning: Path does not exist: {dir_path}",
            file=sys.stderr,
        )
        return

    if path.is_file():
        test_files = [dir_path]
    else:
        test_files = sorted(str(f) for f in path.rglob("test_*.py"))
    for f in test_files:
        posix = _as_posix_path(_pytest_node_file_path(f))
        if posix in _E2E_UNSCHEDULED:
            # Registered as manual-only: silent in directory scans, accurate
            # notice when explicitly requested.
            if path.is_file():
                print(
                    f"Warning: E2E test file {f} is listed under unscheduled (manual-only), skipping.",
                    file=sys.stderr,
                )
            continue
        key = _resolve_partition(f)
        if key is not None:
            groups[key].append(f)
        else:
            print(
                f"Warning: E2E test file {f} has no e2e_runners.yaml entry, skipping.",
                file=sys.stderr,
            )


def _load_test_list_file(path: Path) -> list[str]:
    """Load pytest targets from *path*, one per non-empty, non-comment line."""
    targets: list[str] = []
    for raw_line in path.read_text(encoding="utf-8").splitlines():
        line = raw_line.split("#", 1)[0].strip()
        if line:
            targets.append(_as_posix_path(line))
    return targets


def _route_explicit_test_target(
    target: str,
    groups: dict[PartitionKey, list[str]],
) -> None:
    """Route a single explicit UT/E2E target to the appropriate runner group."""
    if _SKIP_CPU_UT and (target == CPU_UT_BATCH_ALIAS or _is_ut_path(_pytest_node_file_path(target))):
        print(
            f"Warning: Skipping CPU UT target (--skip-cpu-ut is set): {target}",
            file=sys.stderr,
        )
        return
    # The coverage recommender emits "cpu-ut" (the batch label of the
    # default_cpu_ut module) instead of the real pytest path "tests/ut".
    # Map it back so the recommended path runs the same CPU UTs the
    # diff-based select-tests path selects for default_cpu_ut.
    if target == CPU_UT_BATCH_ALIAS:
        target = CPU_UT_BATCH_PATH
    file_path = _pytest_node_file_path(target)
    if not _is_test_path(file_path):
        print(
            f"Warning: Skipping non-test path: {target}",
            file=sys.stderr,
        )
        return

    path = Path(file_path)
    if not path.exists():
        print(
            f"Warning: Path does not exist: {target}",
            file=sys.stderr,
        )
        return

    if _is_ut_path(file_path):
        # All UTs run on CPU, so UT targets always go to the CPU group.
        if "::" in target or path.is_file():
            groups[_DEFAULT_KEY].append(target)
        else:
            _scan_ut_test_dir(target, groups)
        return

    if _is_e2e_path(file_path):
        _scan_e2e_test_dir(target, groups)
        return

    print(
        f"Warning: Skipping unrecognized test path: {target}",
        file=sys.stderr,
    )


def _apply_also_partitions(
    groups: dict[PartitionKey, list[str]],
    partition_config: dict[PartitionKey, PartitionInfo],
) -> None:
    """Copy selected tests onto every ``also`` partition of their partition.

    The primary route still sends each file to its manifest partition.
    This copy runs after skip filtering and dedup so the extra groups keep
    the same targets without being collapsed by the global dedup pass.
    """
    extras: dict[PartitionKey, list[str]] = defaultdict(list)
    seen: dict[PartitionKey, set[str]] = defaultdict(set)
    for partition, tests in groups.items():
        info = partition_config.get(partition)
        if info is None:
            continue
        for target in tests:
            normalized = _as_posix_path(target)
            for extra in info.also:
                if normalized in seen[extra]:
                    continue
                extras[extra].append(target)
                seen[extra].add(normalized)
    for partition, targets in extras.items():
        existing = {_as_posix_path(target) for target in groups.get(partition, [])}
        groups.setdefault(partition, []).extend(target for target in targets if _as_posix_path(target) not in existing)


def _dedup_groups(groups: dict[PartitionKey, list[str]]) -> None:
    """Deduplicate exact targets and file/nodeid containment across groups.

    A bare file target already executes every test in that file, so any
    ``file.py::nodeid`` target for the same file must be discarded. This is
    intentionally global: selection paths can add the two targets to different
    logical partitions before pinned routes are applied.
    """
    bare_files = {_as_posix_path(target) for tests in groups.values() for target in tests if "::" not in target}
    seen: set[str] = set()
    for key in groups:
        deduped: list[str] = []
        for target in groups[key]:
            normalized = _as_posix_path(target)
            if "::" in normalized and _pytest_node_file_path(normalized) in bare_files:
                continue
            if normalized in seen:
                continue
            deduped.append(target)
            seen.add(normalized)
        groups[key] = deduped


def _load_estimated_times(path: Path) -> dict[str, float]:
    """Load per-file estimated times from ``estimated_times.yaml``.

    Tests not listed default to 600s when used by _partition_tests.
    A missing file is treated as an empty mapping so unit tests that
    pass a temporary ``--config`` without a sibling times file still work.
    """
    if not path.is_file():
        return {}
    meta = yaml.safe_load(path.read_text()) or {}
    return {k: float(v) for k, v in (meta.get("estimated_times") or {}).items()}


def _parse_also_partitions(partition_key: str, raw_also: object) -> tuple[PartitionKey, ...]:
    """Normalize the optional ``also`` field of one partition entry."""
    if raw_also is None:
        return ()
    if isinstance(raw_also, str) and raw_also:
        return (raw_also,)
    if isinstance(raw_also, list) and raw_also and all(isinstance(item, str) and item for item in raw_also):
        return tuple(raw_also)
    raise ValueError(f"Partition {partition_key!r} has an invalid 'also' value")


def _load_partition_config(meta: dict) -> dict[PartitionKey, PartitionInfo]:
    """Load partition configuration from the config meta dict.

    Each logical partition key selects an exact label from runner_label.json
    and declares how many load-balanced groups to create. An optional
    ``also`` field names extra partitions that receive a copy of the
    partition's selected tests after the global dedup pass.
    """
    result: dict[PartitionKey, PartitionInfo] = {}
    for key, value in (meta.get("partition", {}) or {}).items():
        if not isinstance(value, dict):
            raise ValueError(f"Partition {key!r} must be a mapping with runner_label and count")
        runner_label = value.get("runner_label")
        if not isinstance(runner_label, str) or not runner_label:
            raise ValueError(f"Partition {key!r} must define a non-empty runner_label")
        count = int(value.get("count", 1))
        if count < 1:
            raise ValueError(f"Partition {key!r} count must be at least 1")
        result[str(key)] = PartitionInfo(
            runner_label=runner_label,
            count=count,
            also=_parse_also_partitions(str(key), value.get("also")),
        )
    return result


def _load_accuracy_tests(meta: dict) -> set[str]:
    """Load the accuracy test files from the config meta dict.

    These are the tests whose selection forces A3 partitions onto the
    dedicated 560T runner labels.
    """
    raw = meta.get("accuracy_tests", []) or []
    if not isinstance(raw, list) or not all(isinstance(t, str) and t for t in raw):
        raise ValueError("accuracy_tests must be a list of test file paths")
    tests = set()
    for t in raw:
        normalized = _as_posix_path(t.rstrip("/"))
        if "::" in normalized:
            raise ValueError(f"accuracy_tests must use file-level paths, not nodeids: {t}")
        tests.add(normalized)
    return tests


def _load_curated_tests(meta: dict) -> dict[str, list[str]]:
    """Load curated test suites from the config meta dict.

    Each ``curated_tests`` key names a suite; the value is a list of test
    paths routed through the explicit-target flow by ``--curated``.
    """
    result: dict[str, list[str]] = {}
    for name, tests in (meta.get("curated_tests", {}) or {}).items():
        if not isinstance(tests, list) or not all(isinstance(t, str) and t for t in tests):
            raise ValueError(f"Curated suite {name!r} must define a non-empty list of test paths")
        result[str(name)] = [_as_posix_path(t.rstrip("/")) for t in tests]
    return result


def _load_skip_tests(meta: dict) -> set[str]:
    """Load globally skipped test files from the config meta dict."""
    raw = meta.get("skip_tests", []) or []
    if not isinstance(raw, list) or not all(isinstance(t, str) and t for t in raw):
        raise ValueError("skip_tests must be a list of test file paths")
    return {t.rstrip("/") for t in raw}


def _validate_runner_config(
    runners: dict[str, RunnerInfo],
    partition_config: dict[PartitionKey, PartitionInfo],
) -> None:
    actionlint_labels = _load_actionlint_labels()
    undeclared_labels = sorted(set(runners) - actionlint_labels)
    if undeclared_labels:
        raise ValueError(
            "Runner label(s) in runner_label.json are missing from .github/actionlint.yaml: "
            + ", ".join(undeclared_labels)
        )

    unknown_labels = sorted(
        {info.runner_label for info in partition_config.values() if info.runner_label not in runners}
    )
    if unknown_labels:
        raise ValueError("Partition configuration references unknown runner label(s): " + ", ".join(unknown_labels))

    referenced_partitions = set(_E2E_RUNNERS.values())
    referenced_partitions.update(partition for info in partition_config.values() for partition in info.also)
    unknown_partitions = sorted(referenced_partitions - partition_config.keys())
    if unknown_partitions:
        raise ValueError(
            "Routing configuration references undefined logical partition(s): " + ", ".join(unknown_partitions)
        )

    # E2E tests need NPUs; a manifest must not route them onto the CPU pool
    # (cpu-0 is reserved for tests/ut). Reject even though the label is valid.
    cpu_partitions = sorted(
        key
        for key in referenced_partitions
        if key in partition_config and runners[partition_config[key].runner_label].npu_type == NpuType.CPU
    )
    if cpu_partitions:
        raise ValueError("E2E tests must not route to CPU partition(s): " + ", ".join(cpu_partitions))


def _has_accuracy_tests(
    all_groups: dict[PartitionKey, list[str]],
    accuracy_tests: set[str],
) -> bool:
    """Check whether any selected test is an accuracy test."""
    return any(
        _as_posix_path(_pytest_node_file_path(target)) in accuracy_tests
        for tests in all_groups.values()
        for target in tests
    )


def _prefer_560t_partitions(
    partition_config: dict[PartitionKey, PartitionInfo],
) -> dict[PartitionKey, PartitionInfo]:
    """Reroute generic A3 partitions to their dedicated 560T labels.

    The generic ``linux-aarch64-a3-N-`` labels are mixed 560T/752T pools;
    accuracy runs must land on 560T only, so swap the labels. Counts are kept
    because the 800i partitions declare the same group counts. The operator
    partition stays on its configured 2-card pool.
    """
    updated = dict(partition_config)
    for key, info in updated.items():
        if key == _A3_OPS_PARTITION:
            continue
        target_label = _A3_560T_LABEL_MAP.get(info.runner_label)
        if target_label is not None:
            updated[key] = PartitionInfo(runner_label=target_label, count=info.count, also=info.also)
    return updated


def _apply_runner_label_override(
    all_groups: dict[PartitionKey, list[str]],
    runner_label: str,
    runners: dict[str, RunnerInfo],
    partition_config: dict[PartitionKey, PartitionInfo],
) -> tuple[dict[PartitionKey, list[str]], dict[PartitionKey, PartitionInfo]]:
    """Route every non-CPU group to an exact runner label.

    The override is intentionally transient: it does not need a static entry
    in ``test_config.yaml``. CPU groups retain their configured partitions.
    """
    override_runner = runners.get(runner_label)
    if override_runner is None:
        raise ValueError(f"Unknown runner label for --runner-label-override: {runner_label}")
    if override_runner.npu_type == NpuType.CPU:
        raise ValueError("--runner-label-override requires a non-CPU runner label")

    override_key = f"{override_runner.npu_type.value}-{override_runner.num_npus}"
    overridden: dict[PartitionKey, list[str]] = {}
    for partition_key, tests in all_groups.items():
        partition_info = partition_config.get(partition_key)
        runner = runners.get(partition_info.runner_label) if partition_info else None
        if runner is not None and runner.npu_type == NpuType.CPU:
            overridden[partition_key] = tests
        else:
            overridden.setdefault(override_key, []).extend(tests)

    updated_partition_config = dict(partition_config)
    updated_partition_config[override_key] = PartitionInfo(
        runner_label=runner_label,
        count=1,
    )
    return overridden, updated_partition_config


def _lookup_estimated_time(
    test_name: str,
    estimated_times: dict[str, float],
    default: float = 600.0,
) -> float:
    """Look up the estimated time for *test_name*, falling back to defaults.

    Strip any ``::nodeid`` suffix and look up the file-level estimate first.
    If no estimate exists, use the shorter operator fallback for files in the
    ``a3-2-ops`` partition and *default* for all other files. Membership comes
    from the runner manifest, not the path: the ops/ tree also holds
    multi-card tests routed to other partitions.
    """
    base = _pytest_node_file_path(test_name)
    val = estimated_times.get(base)
    if val is not None:
        return val
    if _E2E_RUNNERS.get(_as_posix_path(base)) == _A3_OPS_PARTITION:
        return _OPS_ESTIMATED_SECONDS
    return default


def _partition_tests(
    tests: list[str],
    partition_size: int,
    estimated_times: dict[str, float],
) -> list[list[str]]:
    """Split *tests* into *partition_size* groups of roughly equal total time.

    Uses a greedy algorithm: sort tests descending by estimated time, then
    place each test into the currently lightest bucket.
    """
    if not tests or partition_size <= 1:
        return [tests]

    indexed = sorted(
        enumerate(tests),
        key=lambda x: (-_lookup_estimated_time(x[1], estimated_times), x[0]),
    )

    buckets: list[list[int]] = [[] for _ in range(partition_size)]
    sums = [0.0] * partition_size

    for idx, test in indexed:
        lightest = sums.index(min(sums))
        buckets[lightest].append(idx)
        sums[lightest] += _lookup_estimated_time(test, estimated_times)

    result = []
    for bucket in buckets:
        result.append(
            sorted(
                (tests[i] for i in bucket),
                key=lambda t: -_lookup_estimated_time(t, estimated_times),
            )
        )
    return result


def _build_test_group(
    runner: RunnerInfo,
    tests: list[str],
    partition_name: str,
    partition: str,
) -> dict:
    group: dict = {
        "num_npus": runner.num_npus,
        "npu_type": runner.npu_type.value,
        "runner": runner.label,
        "tests": " ".join(sorted(tests)),
        "partition_name": partition_name,
        "partition": partition,
    }
    if runner.image_tag:
        group["image_tag"] = runner.image_tag
    if runner.csrc_cache_target:
        group["csrc_cache_target"] = runner.csrc_cache_target
    return group


def _resolve_to_runners(
    all_groups: dict[PartitionKey, list[str]],
    runners: dict[str, RunnerInfo],
    partition_config: dict[PartitionKey, PartitionInfo],
    estimated_times: dict[str, float] | None = None,
) -> list[dict]:
    result: list[dict] = []
    estimated_times = estimated_times or {}

    def partition_sort_key(item: tuple[PartitionKey, list[str]]) -> tuple[int, str, str]:
        partition_key = item[0]
        partition_info = partition_config[partition_key]
        runner = runners[partition_info.runner_label]
        return (runner.num_npus, runner.npu_type.value, partition_key)

    nonempty_groups = (item for item in all_groups.items() if item[1])
    for partition_key, tests in sorted(nonempty_groups, key=partition_sort_key):
        partition_info = partition_config[partition_key]
        runner = runners[partition_info.runner_label]

        psize = partition_info.count

        if psize > 1:
            buckets = _partition_tests(sorted(tests), psize, estimated_times)
            for i, bucket in enumerate(buckets):
                if not bucket:
                    continue
                result.append(
                    _build_test_group(
                        runner,
                        bucket,
                        partition_key,
                        f"{i + 1}-{psize}",
                    )
                )
        else:
            result.append(_build_test_group(runner, tests, partition_key, "1-1"))

    return result


def _separate_cpu_ut_groups(test_groups: list[dict]) -> tuple[list[dict], list[dict]]:
    """Split CPU UT groups out of the E2E matrix.

    The PR workflow runs the CPU groups in the cpu-ut job, and only when this
    list is non-empty. ``partition_name`` is renamed to ``cpu-ut`` so the
    reusable-workflow job name still matches the ci-gate check.
    """
    ut_groups: list[dict] = []
    other_groups: list[dict] = []
    for group in test_groups:
        if group.get("npu_type") == NpuType.CPU.value:
            ut_group = dict(group)
            ut_group["partition_name"] = "cpu-ut"
            ut_groups.append(ut_group)
        else:
            other_groups.append(group)
    return ut_groups, other_groups


def _assert_output_safe(value) -> None:
    """Reject selection values that could break the consuming shell steps.

    Collected paths come from the repository tree - including files a PR
    adds - and are consumed later inside double-quoted shell contexts, so a
    name carrying a shell metacharacter must fail the job here rather than
    flow into the downstream steps.
    """
    unsafe_chars = "\"'`$;&|\\\n\r"
    if isinstance(value, dict):
        for item in value.values():
            _assert_output_safe(item)
    elif isinstance(value, list):
        for item in value:
            _assert_output_safe(item)
    elif isinstance(value, str):
        if value.startswith("-") or any(ch in unsafe_chars for ch in value):
            print(f"::error::Refusing unsafe value in test selection output: {value!r}")
            raise SystemExit(1)


def _write_output(
    test_groups: list[dict],
    matched_modules: list[str],
    ut_groups: list[dict] | None = None,
) -> None:
    _assert_output_safe(test_groups)
    _assert_output_safe(matched_modules)
    if ut_groups is not None:
        _assert_output_safe(ut_groups)

    has_tests = len(test_groups) > 0
    groups_json = json.dumps(test_groups, separators=(",", ":"))
    cache_target_ids = sorted({group["csrc_cache_target"] for group in test_groups if group.get("csrc_cache_target")})

    outputs = {
        "test_groups": groups_json,
        "has_tests": str(has_tests).lower(),
        "csrc_cache_target_ids": json.dumps(cache_target_ids, separators=(",", ":")),
        "matched_modules": ",".join(matched_modules),
    }
    if ut_groups is not None:
        outputs["ut_test_groups"] = json.dumps(ut_groups, separators=(",", ":"))
        outputs["has_ut"] = str(bool(ut_groups)).lower()

    github_output = os.environ.get("GITHUB_OUTPUT")
    if github_output:
        with open(github_output, "a") as f:
            for key, value in outputs.items():
                f.write(f"{key}={value}\n")
    else:
        for key, value in outputs.items():
            print(f"{key}={value}")

    _print_summary(test_groups, matched_modules, has_tests, ut_groups)


def _print_summary(
    test_groups: list[dict],
    matched_modules: list[str],
    has_tests: bool,
    ut_groups: list[dict] | None = None,
) -> None:
    divider = "=" * 60
    print(f"\n{divider}", file=sys.stderr)
    print("Selective Test Scope Summary", file=sys.stderr)
    print(divider, file=sys.stderr)
    print(f"Matched modules: {matched_modules or '(none)'}", file=sys.stderr)
    print(f"Has tests to run: {has_tests}", file=sys.stderr)
    if ut_groups is not None:
        print(f"Has CPU UT to run: {bool(ut_groups)}", file=sys.stderr)

    for group in list(ut_groups or []) + list(test_groups):
        runner = group["runner"]
        tests = group["tests"].split()
        partition_name = group["partition_name"]
        partition_info = group.get("partition", "full")
        header = f"### {partition_name} ({len(tests)} tests) part {partition_info} -> `{runner}`"
        print(f"\n  {header}", file=sys.stderr)
        for t in tests:
            print(f"    - {t}", file=sys.stderr)

    print(f"{divider}\n", file=sys.stderr)


def main():
    parser = argparse.ArgumentParser(
        description="Determine test scope from recommended, explicit, curated, or full-suite inputs",
    )
    input_group = parser.add_mutually_exclusive_group(required=True)
    input_group.add_argument(
        "--explicit-e2e-tests",
        nargs="+",
        help="List of explicit e2e test paths (files or directories) to run. "
        "Routes each path directly to the appropriate runner. "
        "Use this for the /e2e slash command to run a specific subset of tests. "
        "Supports ``::nodeid`` suffix (e.g. ``test_foo.py::TestClass::test_method``) "
        "to run a single test method.",
    )
    input_group.add_argument(
        "--test-list-file",
        type=Path,
        help="Path to a text file listing pytest targets to run (one per line). "
        "Supports UT and E2E paths, directories, and ``::nodeid`` suffixes for "
        "test classes or methods. Blank lines and ``#`` comments are ignored. "
        "Used by the precision-test plugin recommendation flow.",
    )
    input_group.add_argument(
        "--all-tests",
        action="store_true",
        help="Run the full test suite: scan tests/ut (CPU) and "
        "tests/e2e/pull_request, routing e2e tests via e2e_runners.yaml",
    )
    input_group.add_argument(
        "--curated",
        type=str,
        metavar="SUITE",
        help="Run a curated test suite by name from curated_tests in test_config.yaml",
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=_CONFIG_PATH,
        help="Path to test_config.yaml",
    )
    parser.add_argument(
        "--estimated-times",
        type=Path,
        default=None,
        help="Path to estimated_times.yaml (defaults to a sibling of --config)",
    )
    parser.add_argument(
        "--e2e-runners",
        type=Path,
        default=None,
        help="Path to e2e_runners.yaml (defaults to a sibling of --config)",
    )
    parser.add_argument(
        "--runner-label-override",
        type=str,
        default=None,
        help="Force route all non-CPU tests to an exact label from runner_label.json",
    )
    parser.add_argument(
        "--skip-cpu-ut",
        action="store_true",
        help="Drop tests/ut targets from every selection mode. Scheduled "
        "full-suite coverage runs do not pass this flag, so --all-tests keeps "
        "collecting CPU UT coverage.",
    )
    parser.add_argument(
        "--separate-cpu-ut",
        action="store_true",
        help="Emit CPU UT groups as ut_test_groups/has_ut and keep test_groups "
        "for the remaining runners. The PR workflow runs UT only when has_ut "
        "is true, then runs E2E after that UT succeeds.",
    )
    args = parser.parse_args()
    if args.skip_cpu_ut and args.separate_cpu_ut:
        parser.error("--skip-cpu-ut and --separate-cpu-ut cannot be used together")
    global _SKIP_CPU_UT
    _SKIP_CPU_UT = args.skip_cpu_ut
    meta = yaml.safe_load(args.config.read_text()) or {}
    runners = _load_runners()
    partition_config = _load_partition_config(meta)
    estimated_times_path = args.estimated_times or args.config.parent / "estimated_times.yaml"
    estimated_times = _load_estimated_times(estimated_times_path)
    e2e_runners_path = args.e2e_runners or args.config.parent / "e2e_runners.yaml"
    _load_e2e_runners(e2e_runners_path)
    _check_manifest_completeness(e2e_runners_path)
    accuracy_tests = _load_accuracy_tests(meta)
    curated_tests = _load_curated_tests(meta)
    skip_tests = _load_skip_tests(meta)
    _validate_runner_config(runners, partition_config)

    all_groups: dict[PartitionKey, list[str]] = defaultdict(list)
    matched_modules: list[str] = []

    if args.explicit_e2e_tests:
        for path in args.explicit_e2e_tests:
            if not _is_e2e_path(_pytest_node_file_path(path)):
                print(
                    f"Warning: Skipping non-e2e path: {path}",
                    file=sys.stderr,
                )
                continue
            _scan_e2e_test_dir(path, all_groups)
    elif args.test_list_file:
        if not args.test_list_file.is_file():
            print(
                f"ERROR: Test list file does not exist: {args.test_list_file}",
                file=sys.stderr,
            )
            sys.exit(1)
        explicit_targets = _load_test_list_file(args.test_list_file)
        if not explicit_targets:
            print(
                f"Warning: Test list file is empty: {args.test_list_file}",
                file=sys.stderr,
            )
        for target in explicit_targets:
            _route_explicit_test_target(target, all_groups)
    elif args.all_tests:
        matched_modules = ["all"]
        for root in _ALL_TESTS_ROOTS:
            if _SKIP_CPU_UT and _is_ut_path(root):
                print(
                    f"  Skipping {root} (--skip-cpu-ut is set)",
                    file=sys.stderr,
                )
                continue
            path = Path(root)
            if _is_ut_path(root):
                _scan_ut_test_dir(root, all_groups)
            elif path.is_dir():
                _scan_e2e_test_dir(root, all_groups)
            else:
                print(
                    f"Warning: Path does not exist: {root}",
                    file=sys.stderr,
                )
    else:
        if args.curated not in curated_tests:
            print(
                f"ERROR: unknown curated suite: {args.curated}. Available: {', '.join(sorted(curated_tests))}",
                file=sys.stderr,
            )
            sys.exit(1)
        matched_modules = [args.curated]
        for target in curated_tests[args.curated]:
            _route_explicit_test_target(target, all_groups)

    _dedup_groups(all_groups)

    if skip_tests:
        for key in list(all_groups.keys()):
            filtered: list[str] = []
            for t in all_groups[key]:
                if _is_skipped_test_target(t, skip_tests):
                    continue
                p = Path(_pytest_node_file_path(t))
                if p.is_dir():
                    sub = [
                        str(f) for f in sorted(p.rglob("test_*.py")) if not _is_skipped_test_target(str(f), skip_tests)
                    ]
                    if sub:
                        filtered.extend(sub)
                else:
                    filtered.append(t)
            all_groups[key] = filtered
        _dedup_groups(all_groups)

    # Normalize every input mode. A bare file contains all of its nodeids,
    # even when the targets came from different selection modes.
    _dedup_groups(all_groups)

    # Full-suite runs and any run that includes accuracy tests
    # (files listed in accuracy_tests) are pinned to 560T machines: replace
    # the mixed-pool A3 labels before resolving partitions to runners.
    if args.all_tests or _has_accuracy_tests(all_groups, accuracy_tests):
        partition_config = _prefer_560t_partitions(partition_config)

    # A command-line override is an explicit, transient choice and therefore
    # has higher priority than static routing.
    if args.runner_label_override:
        try:
            all_groups, partition_config = _apply_runner_label_override(
                all_groups,
                args.runner_label_override,
                runners,
                partition_config,
            )
        except ValueError as exc:
            parser.error(str(exc))
    else:
        # An override already places every non-CPU test on one runner.
        # Copying onto ``also`` partitions again would run those files twice.
        _apply_also_partitions(all_groups, partition_config)

    test_groups = _resolve_to_runners(all_groups, runners, partition_config, estimated_times)

    ut_groups = None
    if args.separate_cpu_ut:
        ut_groups, test_groups = _separate_cpu_ut_groups(test_groups)

    _write_output(test_groups, matched_modules, ut_groups)


if __name__ == "__main__":
    main()
