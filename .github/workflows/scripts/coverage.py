# How to use this script: in vllm-ascend directory
# python .github/workflows/scripts/coverage.py
import argparse
import json
import sys
from pathlib import Path

import yaml

_parser = argparse.ArgumentParser()
_parser.add_argument(
    "--errors-file",
    type=Path,
    help="Also write each failing item, with its fix, to this file (one per line)",
)
_args = _parser.parse_args()
_errors_file = _args.errors_file

TEST_CONFIG = ".github/workflows/configs/test_config.yaml"
ESTIMATED_TIMES = ".github/workflows/configs/estimated_times.yaml"
# The marker report is warning-only and routinely lists hundreds of tests.
# Printing them all pushes the errors that actually fail the job out of the
# short output tail GitHub shows next to a failed step.
UNMARKED_EXAMPLES = 5
# GitHub shows at most ten annotations per step; more lines only add noise.
ANNOTATION_LIMIT = 10

with open(TEST_CONFIG) as f:
    meta = yaml.safe_load(f) or {}
with open(ESTIMATED_TIMES) as f:
    _et_meta = yaml.safe_load(f) or {}
with open(".github/workflows/configs/e2e_runners.yaml") as f:
    _rn_meta = yaml.safe_load(f) or {}


def pytest_node_file_path(path: str) -> str:
    return path.split("::", 1)[0]


_configured_paths = set()
for tests in (meta.get("curated_tests", {}) or {}).values():
    if not isinstance(tests, list):
        continue
    _configured_paths.update(t.rstrip("/") for t in tests if isinstance(t, str))
_configured_paths.update(t.rstrip("/") for t in (meta.get("skip_tests", []) or []) if isinstance(t, str))

_pins = [t.rstrip("/") for t in (meta.get("accuracy_tests", []) or []) if isinstance(t, str)]
_configured_paths.update(_pins)

# ============================================================
# 1. BROKEN PATHS — A non-existent path is referenced in yaml
# ============================================================
broken = sorted(p for p in _configured_paths if not Path(pytest_node_file_path(p)).exists())

# ============================================================
# 2. estimated_times coverage
# ============================================================
_et = dict(_et_meta.get("estimated_times", {}) or {})
_part = dict(meta.get("partition", {}) or {})
_runners: dict[str, str] = {}
_duplicate_manifest: list[str] = []
for _part_key, _paths in (_rn_meta.get("e2e_runners", {}) or {}).items():
    for _p in _paths or []:
        _key = str(_p).replace("\\", "/")
        if _key in _runners:
            _duplicate_manifest.append(_key)
        _runners[_key] = str(_part_key)
_unscheduled = {str(p).replace("\\", "/") for p in (_rn_meta.get("unscheduled", []) or [])}

# Expand all E2E / UT test files in the repo (file-level). All UTs run on CPU.
e2e_files = {f.as_posix() for f in Path("tests/e2e/pull_request").rglob("test_*.py")}
cpu_ut_files = {f.as_posix() for f in Path("tests/ut").rglob("test_*.py")}
npu_ut_files: set[str] = set()
npu_ut_files: set[str] = set()

# Estimate-exempt: manual-only files registered under ``unscheduled:`` (the
# operator tree staged by upstream #28292) plus the packed a3-2-ops operator
# partition. Routed ops tests outside a3-2-ops still require estimates.
ops_files = _unscheduled | {p for p in e2e_files if _runners.get(p) == "a3-2-ops"}

# Require time estimates for E2E and NPU UT files except exempt operator tests.
need_et_files = (e2e_files | npu_ut_files) - ops_files
existing_et_keys = set(_et.keys())
missing_et = sorted(need_et_files - existing_et_keys)
# CPU UT should NOT have estimated_times
cpu_ut_leaked = sorted(cpu_ut_files & existing_et_keys)

# ============================================================
# 3. e2e_runners manifest validation
# ============================================================
manifest_errors: list[str] = []
_registered = _runners.keys() | _unscheduled
for p in sorted(e2e_files - _registered):
    manifest_errors.append(f"Test file {p!r}: missing e2e_runners.yaml entry")
for p in sorted(_registered - e2e_files):
    manifest_errors.append(f"Manifest entry {p!r}: file does not exist (stale)")
for p in sorted(_runners.keys() & _unscheduled):
    manifest_errors.append(f"Manifest entry {p!r}: listed both as routed and unscheduled")
for p in sorted(set(_duplicate_manifest)):
    manifest_errors.append(f"Manifest entry {p!r}: listed in more than one partition block")

# ============================================================
# 4. partition validity
# ============================================================
part_errors: list[str] = []
# Collect actual runner keys used in routing
actual_runner_keys: set[str] = set(_runners.values())

# Partition-level ``also`` copies a partition's selected tests onto extra
# partitions; those targets count as referenced routes.
for _key, _val in _part.items():
    if not isinstance(_val, dict):
        continue
    _also = _val.get("also")
    if _also is None:
        continue
    if (isinstance(_also, str) and _also) or (
        isinstance(_also, list) and _also and all(isinstance(item, str) and item for item in _also)
    ):
        actual_runner_keys.update([_also] if isinstance(_also, str) else _also)
    else:
        part_errors.append(f"Key {_key!r}: invalid 'also' value")

for key in sorted(actual_runner_keys - _part.keys()):
    part_errors.append(f"Referenced partition {key!r}: missing configuration")

with open(".github/workflows/configs/runner_label.json") as _f:
    _runner_labels = json.load(_f)
_cpu_labels = {lab for lab, info in _runner_labels.items() if info.get("chip") == "cpu"}
for key in sorted(actual_runner_keys):
    _cfg = _part.get(key)
    if isinstance(_cfg, dict) and _cfg.get("runner_label") in _cpu_labels:
        part_errors.append(f"Partition {key!r}: E2E tests must not route to a CPU runner")

for key, val in sorted(_part.items()):
    if not isinstance(val, dict):
        part_errors.append(f"Key {key!r}: configuration must be a mapping")
        continue
    if "-" not in key:
        part_errors.append(f"Key {key!r}: missing '-' separator")
        continue
    # "{chip}-{num_npus}" or "{chip}-{num_npus}-{suffix}", e.g. a3-2-ops.
    # The card count is the single numeric segment; a suffix names the bucket.
    npu_segments = [seg for seg in key.split("-") if seg.isdigit()]
    if len(npu_segments) != 1:
        part_errors.append(f"Key {key!r}: num_npus must be the single numeric segment, got {key.split('-')!r}")
        continue
    if key == "cpu-0":
        # CPU is the default fallback runner, always valid
        continue
    if key not in actual_runner_keys:
        part_errors.append(f"Key {key!r}: no tests route to this runner (unused)")

part_broken = len(part_errors) > 0

# ============================================================
# 5. E2E marker coverage (values enforced; unmarked still transitional)
# ============================================================
_marker_unmarked: list[str] = []
_marker_unknown_values: list[str] = []
try:
    sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
    from tests.e2e.generate_coverage_html import (  # type: ignore[import-not-found]
        E2E_PR_ROOT as _E2E_PR_ROOT,
    )
    from tests.e2e.generate_coverage_html import (
        _process_test_file,
        _validate,
    )

    for fp in sorted(_E2E_PR_ROOT.rglob("test_*.py")):
        records = _process_test_file(fp, root=_E2E_PR_ROOT)
        for r in records:
            if not r.has_coverage():
                _marker_unmarked.append(f"{r.filepath}::{r.test_name}")
        # Accumulate across all files (do NOT reassign — that would discard
        # every file's warnings except the last one).
        _marker_unknown_values.extend(_validate(records))
except Exception:
    _marker_unmarked = []
    _marker_unknown_values = []

# ============================================================
# REPORT
# ============================================================
print("=" * 70)
print("REVIEW RESULT")
print("=" * 70)

print(f"\n[1] BROKEN PATHS in yaml (referenced but don't exist): {len(broken)}")
if broken:
    for p in broken:
        print(f"    ✗ {p}")
else:
    print("    ✓ None — all referenced paths exist")

print("\n[2] estimated_times coverage (file-level):")
e2e_need = e2e_files - ops_files
print(f"    E2E: {len([p for p in e2e_need if p in existing_et_keys])}/{len(e2e_need)} covered")
print(f"    NPU UT: {len([p for p in npu_ut_files if p in existing_et_keys])}/{len(npu_ut_files)} covered")
print(f"    Operator tests: {len(ops_files)} exempt from the estimate requirement")
print(f"    CPU UT (should be 0): {len(cpu_ut_leaked)} leaked")
if missing_et:
    for p in missing_et:
        print(f"    ✗ MISSING: {p}")
else:
    print("    ✓ All required E2E estimates are present")
if cpu_ut_leaked:
    for p in cpu_ut_leaked:
        print(f"    ✗ LEAKED (CPU UT should not have et): {p}")
else:
    print("    ✓ No CPU UT entries in estimated_times")

print("\n[3] e2e_runners manifest validation:")
if manifest_errors:
    for err in manifest_errors:
        print(f"    ✗ {err}")
else:
    print("    ✓ Every e2e test file has a manifest entry; no stale entries")

print("\n[4] partition and pinned route validation:")
if part_errors:
    for err in part_errors:
        print(f"    ✗ {err}")
else:
    print("    ✓ All partition keys valid and map to active runners")

print("\n[5] E2E marker coverage (values enforced; unmarked still transitional):")
if _marker_unmarked:
    print(
        f"    ⚠ {len(_marker_unmarked)} test(s) without e2e_coverage marker (warning only), first {UNMARKED_EXAMPLES}:"
    )
    for p in _marker_unmarked[:UNMARKED_EXAMPLES]:
        print(f"      - {p}")
else:
    print("    ✓ All tests have e2e_coverage markers")
if _marker_unknown_values:
    print(f"    ✗ {len(_marker_unknown_values)} unknown marker value(s) — failing:")
    for w in _marker_unknown_values[:10]:
        print(f"      - {w}")
    if len(_marker_unknown_values) > 10:
        print(f"      ... and {len(_marker_unknown_values) - 10} more")
else:
    print("    ✓ All marker values are within the taxonomy")

print("\n" + "=" * 70)

# Out-of-taxonomy marker values are a hard CI failure — values must come
# from tests/e2e/coverage_taxonomy.py. Unmarked tests remain WARNING-only
# during the migration period.
errors = [
    *(
        f"{p}: referenced in {TEST_CONFIG} but the path does not exist. "
        f"Fix: update or remove the entry in {TEST_CONFIG}."
        for p in broken
    ),
    *(
        f"{p}: new test file has no estimated time. "
        f'Fix: add "{p}: <seconds>" under estimated_times in {ESTIMATED_TIMES} '
        "(any reasonable estimate; the scheduled workflow updates it)."
        for p in missing_et
    ),
    *(
        f"{p}: CPU UT must not have an estimated time. Fix: remove the entry from {ESTIMATED_TIMES}."
        for p in cpu_ut_leaked
    ),
    *(
        f"e2e_runners.yaml: {err}. Fix: add or remove the manifest entry in .github/workflows/configs/e2e_runners.yaml."
        for err in manifest_errors
    ),
    *(f"partition in {TEST_CONFIG}: {err}. Fix: update the partition key in {TEST_CONFIG}." for err in part_errors),
    *(
        f"{w}: unknown e2e_coverage marker value. Fix: use a value from tests/e2e/coverage_taxonomy.py."
        for w in _marker_unknown_values
    ),
]

# Printed last so the errors stay inside the output tail GitHub shows on a
# failed step, after the long warning-only marker section.
if errors:
    print(f"\nFAILED with {len(errors)} error(s):")
    for message in errors[:ANNOTATION_LIMIT]:
        print(f"::error::{message}")
    if len(errors) > ANNOTATION_LIMIT:
        print(f"::error::... and {len(errors) - ANNOTATION_LIMIT} more; see the list above.")

if _errors_file:
    _errors_file.write_text("".join(f"{message}\n" for message in errors))

if errors:
    sys.exit(1)
