#!/usr/bin/env python3
"""Shared-input performance benchmark for the mixed W2/W4 operator.

Unlike run_perf_msprof.py (which regenerates every case on every run), this
wrapper generates each case's inputs ONCE into --cache-dir and reuses them
across versions/rounds via absolute-path symlinks. Design points:

  * Input-only generation: gen_data.py unconditionally writes ~37G of golden
    files for the m1m case, which cannot fit the ~27G of free disk. Cache
    generation uses scripts/gen_data_input_only.py instead, which reuses
    gen_data.py's own functions with the identical rng consumption order.
  * Cache validity: the manifest records BOTH an sha256 of every input file
    AND a fingerprint (sha256) of the case config; reuse requires both to
    match, so a config change or a partially written cache aborts the run.
  * Own msprof TASK parsing (run_perf_msprof.run_msprof is intentionally NOT
    reused because it returns every TASK row without filtering non-target
    tasks): optional target-kernel filter --task-filter, strict validation
    that filtered rows == warmup + test_iters, then warmup skip.
  * Disk hygiene: each case's output/ directory is deleted after the
    durations are extracted; the msprof db, logs and summary are kept.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import sqlite3
import subprocess
import sys
from pathlib import Path

import run_perf_msprof as rpm

SCRIPTS = Path(__file__).resolve().parent / "scripts"
PYTHON = "/home/Anaconda3/envs/xxz/bin/python3"


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def case_fingerprint(case: dict) -> str:
    payload = json.dumps(case, sort_keys=True)
    return hashlib.sha256(payload.encode()).hexdigest()


def input_manifest(case_dir: Path) -> dict:
    files = {}
    for p in sorted((case_dir / "input").rglob("*")):
        if p.is_file():
            files[str(p.relative_to(case_dir))] = sha256_file(p)
    return files


def generate_input_only(case: dict, case_dir: Path) -> None:
    gl = ",".join(str(v) for v in case["group_list"])
    gw4 = ",".join(str(v) for v in case["gate_up_w4"])
    dw4 = ",".join(str(v) for v in case["down_w4"])
    cmd = [
        PYTHON, str(SCRIPTS / "gen_data_input_only.py"),
        str(len(case["group_list"])), str(case["k"]), str(case["n"]), str(case["d"]),
        "--group-list", gl,
        "--is-gate-up-weight-w4", gw4,
        "--is-down-weight-w4", dw4,
        "--seed", str(case.get("seed", 1234)),
        "--swiglu-variant", str(case.get("swiglu_variant", 0)),
    ]
    if case.get("x_mode"):
        cmd += ["--x-mode", case["x_mode"]]
    log_path = case_dir / "gen_input_only.log"
    with log_path.open("w") as log:
        subprocess.run(cmd, cwd=str(case_dir), stdout=log, stderr=subprocess.STDOUT, check=True)


def ensure_cache(case: dict, cache_dir: Path) -> None:
    """Generate the case into the cache once; verify the manifest on reuse."""
    case_dir = cache_dir / case["name"]
    manifest_path = case_dir / "input_manifest.json"
    fingerprint = case_fingerprint(case)
    if manifest_path.exists():
        manifest = rpm.read_json(manifest_path)
        if manifest.get("schema") != 2 or manifest.get("fingerprint") != fingerprint:
            raise RuntimeError(
                f"cache invalidated for {case['name']}: manifest fingerprint "
                f"{manifest.get('fingerprint')!r} != current config fingerprint "
                f"{fingerprint!r}; remove {case_dir} to regenerate")
        if input_manifest(case_dir) != manifest["files"]:
            raise RuntimeError(f"cache integrity check FAILED for {case['name']}")
        return
    case_dir.mkdir(parents=True, exist_ok=True)
    generate_input_only(case, case_dir)
    rpm.write_json(manifest_path,
                   {"schema": 2, "fingerprint": fingerprint, "files": input_manifest(case_dir)})


def find_db(prof_dir: Path) -> Path:
    prof_dirs = [d for d in prof_dir.iterdir() if d.is_dir() and d.name.startswith("PROF_")]
    if not prof_dirs:
        raise RuntimeError(f"No PROF_ directory found in {prof_dir}")
    prof_root = prof_dirs[0]
    legacy = prof_root / "device_0" / "sqlite" / "ai_core_op_summary.db"
    if legacy.exists():
        return legacy  # CANN 9.2.0 layout
    import glob
    cands = sorted(glob.glob(str(prof_root / "msprof_*.db")))
    if not cands:
        raise RuntimeError(f"No ai_core_op_summary.db and no msprof_*.db under {prof_root}")
    return Path(cands[0])  # CANN 9.3.0 layout


def run_msprof_filtered(case, run_dir, harness, warmup, test_iters, task_filter):
    """Run the harness under msprof and parse ONLY target-kernel TASK rows."""
    case_dir = run_dir / case["name"]
    input_dir = case_dir / "input"
    output_dir = case_dir / "output"
    output_dir.mkdir(parents=True, exist_ok=True)
    variant = case.get("swiglu_variant", 0)
    prof_dir = case_dir / "prof"
    if prof_dir.exists():
        shutil.rmtree(prof_dir)

    cmd = ["msprof", f"--output={prof_dir}",
           harness, "0", str(warmup), str(test_iters),
           str(input_dir), str(output_dir), str(variant)]
    log_path = case_dir / "msprof.log"
    with log_path.open("w") as log:
        result = subprocess.run(cmd, stdout=log, stderr=subprocess.STDOUT)
    if result.returncode != 0:
        raise RuntimeError(f"msprof failed (exit {result.returncode}): {log_path}")

    db_path = find_db(prof_dir)
    where = f" WHERE {task_filter}" if task_filter else ""
    db = sqlite3.connect(str(db_path))
    try:
        if db_path.name.startswith("msprof_"):
            rows = db.execute(f"SELECT startNs, endNs FROM TASK{where} ORDER BY startNs").fetchall()
            durations_ns = [e - s for s, e in rows]
        else:
            rows = db.execute(
                f"SELECT task_id, duration_time FROM task_time{where} ORDER BY start_time"
            ).fetchall()
            durations_ns = [r[1] for r in rows]
    finally:
        db.close()

    if len(durations_ns) != warmup + test_iters:
        raise RuntimeError(
            f"{case['name']}: got {len(durations_ns)} TASK rows, expected exactly "
            f"{warmup}+{test_iters} — configure --task-filter from the msprof "
            f"validation experiment (db: {db_path})")
    return durations_ns[warmup:], db_path


def stats(us):
    n = len(us)
    mean = sum(us) / n
    return {
        "n_samples": n,
        "min_us": round(us[0], 3),
        "mean_us": round(mean, 3),
        "median_us": round(us[n // 2] if n % 2 else (us[n // 2 - 1] + us[n // 2]) / 2, 3),
        "p95_us": round(us[min(n - 1, int(n * 0.95))], 3),
        "max_us": round(us[-1], 3),
        "std_us": round((sum((v - mean) ** 2 for v in us) / n) ** 0.5, 3),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    parser.add_argument("--cache-dir", required=True)
    parser.add_argument("--harness", required=True)
    parser.add_argument("--run-dir", required=True)
    parser.add_argument("--warmup", type=int, default=10)
    parser.add_argument("--test-iters", type=int, default=100)
    parser.add_argument("--task-filter", default=None,
                        help="SQL WHERE clause selecting target-kernel TASK rows, "
                             "e.g. \"opName LIKE '%%MixedW2W4%%'\"; determined by "
                             "the msprof validation experiment")
    args = parser.parse_args()

    cases = rpm.read_json(Path(args.config))["cases"]
    cache_dir = Path(args.cache_dir).resolve()  # absolute symlink targets
    run_dir = Path(args.run_dir)
    run_dir.mkdir(parents=True, exist_ok=False)

    for case in cases:
        ensure_cache(case, cache_dir)

    results = []
    for case in cases:
        case_dir = run_dir / case["name"]
        case_dir.mkdir(parents=True, exist_ok=True)
        link = case_dir / "input"
        if link.is_symlink() or link.exists():
            raise RuntimeError(f"unexpected existing input at {link}")
        os.symlink(cache_dir / case["name"] / "input", link)
        durations_ns, db_path = run_msprof_filtered(
            case, run_dir, args.harness, args.warmup, args.test_iters, args.task_filter)
        us = sorted(d / 1000.0 for d in durations_ns)
        entry = {"name": case["name"], "db_path": str(db_path), "status": "PASS"}
        entry.update(stats(us))
        results.append(entry)
        print(entry, flush=True)
        # Disk hygiene: output tensors are not needed once durations are extracted.
        shutil.rmtree(case_dir / "output", ignore_errors=True)

    summary = {"cases": results, "status": "PASS"}
    rpm.write_json(run_dir / "perf_summary.json", summary)
    print(f"\nPASS -> {run_dir / 'perf_summary.json'}")
    return 0


if __name__ == "__main__":
    main()
