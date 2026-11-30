#!/usr/bin/env python3
"""Compare perf_summary.json files from run_perf_shared_inputs.py runs.

Usage: python3 perf_compare.py RUN_DIR_A RUN_DIR_B [RUN_DIR_C ...]
Prints per-case median/mean/min/p95/std for each run plus speedups vs the
first run (baseline).
"""

import json
import sys
from pathlib import Path


def load(run_dir):
    summary = json.loads((Path(run_dir) / "perf_summary.json").read_text())
    return {c["name"]: c for c in summary["cases"]}


def main():
    runs = [(p, load(p)) for p in sys.argv[1:]]
    if not runs:
        raise SystemExit("usage: perf_compare.py RUN_DIR [RUN_DIR ...]")
    baseline_name, baseline = runs[0]
    cases = list(baseline.keys())
    fields = ("median_us", "mean_us", "min_us", "p95_us", "std_us", "n_samples")
    for case in cases:
        print(f"=== {case} ===")
        base_med = baseline[case]["median_us"]
        for run_dir, data in runs:
            c = data[case]
            vals = " ".join(f"{f}={c[f]}" for f in fields)
            line = f"{run_dir:<28} {vals}"
            if run_dir != baseline_name:
                line += f"  speedup={base_med / c['median_us']:.3f}x"
            print(line)


if __name__ == "__main__":
    main()
