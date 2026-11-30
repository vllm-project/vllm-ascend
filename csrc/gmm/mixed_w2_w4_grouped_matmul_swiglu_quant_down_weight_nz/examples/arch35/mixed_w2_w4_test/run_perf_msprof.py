#!/usr/bin/env python3
"""Performance benchmark using msprof for kernel-level timing.

Flow: generate data → run harness under msprof → parse task_time from ai_core_op_summary.db → report stats.
The harness runs warmup + test_iters iterations; we skip the first warmup entries.
"""

from __future__ import annotations
import argparse, json, os, sqlite3, subprocess, sys
from datetime import datetime, timezone
from pathlib import Path
from uuid import uuid4

ROOT = Path(__file__).resolve().parent
SCRIPTS = ROOT / "scripts"


def parse_args():
    p = argparse.ArgumentParser(description="Performance benchmark (msprof) for mixed_w2_w4 operator")
    p.add_argument("--config", default="precision_cases.json")
    p.add_argument("--suite", choices=["smoke"])
    p.add_argument("--case", action="append", default=[])
    p.add_argument("--list", action="store_true")
    p.add_argument("--warmup", type=int, default=5)
    p.add_argument("--test-iters", type=int, default=100)
    p.add_argument("--harness", default=str(ROOT / "test_mixed_w2_w4_perf"))
    p.add_argument("--run-dir", default=None)
    return p.parse_args()


def read_json(path):
    with path.open(encoding="utf-8") as f:
        return json.load(f)


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def gen_data(case, run_dir):
    case_dir = run_dir / case["name"]
    case_dir.mkdir(parents=True, exist_ok=True)
    gl = ",".join(str(v) for v in case["group_list"])
    gw4 = ",".join(str(v) for v in case["gate_up_w4"])
    dw4 = ",".join(str(v) for v in case["down_w4"])
    variant = case.get("swiglu_variant", 0)
    cmd = [
        "/home/Anaconda3/envs/xxz/bin/python3", str(SCRIPTS / "gen_data.py"),
        str(len(case["group_list"])), str(case["k"]), str(case["n"]), str(case["d"]),
        "--group-list", gl,
        "--is-gate-up-weight-w4", gw4,
        "--is-down-weight-w4", dw4,
        "--seed", str(case.get("seed", 1234)),
        "--swiglu-variant", str(variant),
    ]
    log_path = case_dir / "gen_data.log"
    with log_path.open("w") as log:
        subprocess.run(cmd, stdout=log, stderr=subprocess.STDOUT, check=True, cwd=str(case_dir))


def run_msprof(case, run_dir, harness, warmup, test_iters):
    """Run the harness under msprof and parse the task_time from ai_core_op_summary.db."""
    case_dir = run_dir / case["name"]
    input_dir = case_dir / "input"
    output_dir = case_dir / "output"
    output_dir.mkdir(parents=True, exist_ok=True)
    variant = case.get("swiglu_variant", 0)
    prof_dir = case_dir / "prof"
    if prof_dir.exists():
        import shutil
        shutil.rmtree(prof_dir)

    cmd = [
        "msprof", f"--output={prof_dir}",
        harness, "0", str(warmup), str(test_iters), str(input_dir), str(output_dir), str(variant),
    ]
    log_path = case_dir / "msprof.log"
    with log_path.open("w") as log:
        result = subprocess.run(cmd, stdout=log, stderr=subprocess.STDOUT)
    if result.returncode != 0:
        raise RuntimeError(f"msprof failed (exit {result.returncode}): {log_path}")

    # Find the profiling directory (PROF_XXXXXX_timestamp_hash)
    prof_dirs = [d for d in prof_dir.iterdir() if d.is_dir() and d.name.startswith("PROF_")]
    if not prof_dirs:
        raise RuntimeError(f"No PROF_ directory found in {prof_dir}")
    prof_root = prof_dirs[0]
    db_path = prof_root / "device_0" / "sqlite" / "ai_core_op_summary.db"
    if db_path.exists():
        # CANN 9.2.0 layout
        db = sqlite3.connect(str(db_path))
        cur = db.cursor()
        cur.execute("SELECT task_id, duration_time FROM task_time ORDER BY start_time")
        rows = cur.fetchall()
        db.close()
        all_durations_ns = [r[1] for r in rows]
    else:
        # CANN 9.3.0 layout: TASK table (startNs/endNs) in msprof_*.db at prof root
        import glob as _glob
        cands = sorted(_glob.glob(str(prof_root / "msprof_*.db")))
        if not cands:
            raise RuntimeError(f"No ai_core_op_summary.db and no msprof_*.db under {prof_root}")
        db_path = Path(cands[0])
        db = sqlite3.connect(str(db_path))
        cur = db.cursor()
        rows = cur.execute("SELECT startNs, endNs FROM TASK ORDER BY startNs").fetchall()
        db.close()
        all_durations_ns = [e - s for s, e in rows]

    if not all_durations_ns:
        raise RuntimeError("task_time table is empty")

    # duration in nanoseconds. Skip warmup iterations.
    if len(all_durations_ns) < warmup + 1:
        raise RuntimeError(f"Only {len(all_durations_ns)} iterations found, need at least {warmup + 1}")
    test_durations_ns = all_durations_ns[warmup:]

    return test_durations_ns, str(db_path)


def main():
    args = parse_args()
    config = read_json(ROOT / args.config)
    cases = config["cases"]
    if args.list:
        for c in cases:
            print(f"  {c['suite']:10s}  {c['name']}")
        return 0
    if args.suite:
        cases = [c for c in cases if c["suite"] == args.suite]
    elif args.case:
        cases = [c for c in cases if c["name"] in args.case]
    if not cases:
        print("No cases selected.", file=sys.stderr)
        return 2

    run_dir = Path(args.run_dir) if args.run_dir else ROOT / "perf_runs" / f"{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')}_{uuid4().hex[:8]}"
    run_dir.mkdir(parents=True, exist_ok=True)
    print(f"run_dir: {run_dir}", flush=True)

    results = []
    for case in cases:
        name = case["name"]
        print(f"\n=== {name} ===", flush=True)
        gen_data(case, run_dir)
        print(f"  data generated", flush=True)
        try:
            durations_ns, db_path = run_msprof(case, run_dir, args.harness, args.warmup, args.test_iters)
            durations_us = [d / 1000.0 for d in durations_ns]
            mn = min(durations_us)
            mx = max(durations_us)
            mean = sum(durations_us) / len(durations_us)
            std = (sum((v - mean) ** 2 for v in durations_us) / len(durations_us)) ** 0.5
            entry = {
                "name": name, "suite": case["suite"],
                "k": case["k"], "n": case["n"], "d": case["d"],
                "m": sum(case["group_list"]), "e": len(case["group_list"]),
                "swiglu_variant": case.get("swiglu_variant", 0),
                "warmup": args.warmup, "test_iters": args.test_iters,
                "n_samples": len(durations_us),
                "min_us": round(mn, 3), "mean_us": round(mean, 3),
                "max_us": round(mx, 3), "std_us": round(std, 3),
                "db_path": db_path,
                "status": "PASS",
            }
            print(f"  n={len(durations_us)} min={mn:.2f}us mean={mean:.2f}us max={mx:.2f}us std={std:.2f}us", flush=True)
            results.append(entry)
        except Exception as e:
            entry = {"name": name, "status": "ERROR", "error": str(e)}
            results.append(entry)
            print(f"  ERROR: {e}", flush=True)

    summary = {"cases": results, "status": "PASS" if all(r["status"] == "PASS" for r in results) else "ERROR"}
    write_json(run_dir / "perf_summary.json", summary)
    print(f"\n{summary['status']} -> {run_dir / 'perf_summary.json'}", flush=True)
    return 0 if summary["status"] == "PASS" else 1


if __name__ == "__main__":
    sys.exit(main())
