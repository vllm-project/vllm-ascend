#!/usr/bin/env python3
"""first_task cursor tables driven by the perf JSON config and the REAL tiling builders.

For every case in --config this script:
  - compiles scripts/tiling_dump.cpp for the gate/down builder selected by the
    case's weight routes (gate_w2 / gate_w4 / down_w2 / down_w4),
  - runs it with (K, N) for the gate side and (hidden=N/2, D) for the down side,
  - reads narrow_nbs (word 0), wide_nbs (word 1), n_only_mode (word 3) and
    wide_m_start (word 10) from the dumped MixedW2W4TilingData,
  - asserts n_only_mode == 0, so every expert — including M=1 decode experts —
    takes the narrow or wide branch, never the n_only branch,
  - computes per-expert task counts T_j (wide: 2*ceil(n/wide_nbs), narrow:
    ceil(n/narrow_nbs)) and prints the cursor sequence for --block-dim.

Scheduling under test (gate_w2_aic_impl.h:542-543, same pattern everywhere):
cursor starts at 0; expert j uses first_task = (coreid + B - cursor_j) % B and
cursor_{j+1} = (cursor_j + T_j) % B. V1 scheduling is the cursor==0 special
case (first_task == coreid), so an expert's first_task differs from V1 iff
cursor_j != 0.
"""

import argparse
import json
import re
import subprocess
import sys
from pathlib import Path

SCRIPTS = Path(__file__).resolve().parent
OP_ROOT = SCRIPTS.parents[3]
BUILDERS = ("gate_w2", "gate_w4", "down_w2", "down_w4")


def build_dumps(workdir: Path) -> dict:
    bins = {}
    for builder in BUILDERS:
        out = workdir / builder
        subprocess.run(
            ["g++", "-std=c++17", "-O1", "-I", str(OP_ROOT),
             f"-DBUILDER_HEADER="
             f"\"op_kernel/arch35/components/{builder}/{builder}_tiling_builder.h\"",
             "-o", str(out), str(SCRIPTS / "tiling_dump.cpp")],
            check=True)
        bins[builder] = out
    return bins


def dump_words(binpath: Path, k: int, n: int) -> dict:
    proc = subprocess.run([str(binpath), str(k), str(n)],
                          stdout=subprocess.PIPE, text=True, check=True)
    words = {}
    for line in proc.stdout.splitlines():
        match = re.match(r"(\d+)=(\d+)$", line.strip())
        if match:
            words[int(match.group(1))] = int(match.group(2))
    if not words:
        raise RuntimeError(f"tiling_dump produced no words for k={k} n={n}: {proc.stdout!r}")
    return words


def side_tj(binpath: Path, k: int, n: int, group_list, label: str):
    """Per-expert task counts for one side; also validates n_only_mode."""
    words = dump_words(binpath, k, n)
    narrow_nbs, wide_nbs = words[0], words[1]
    n_only_mode, wide_m_start = words[3], words[10]
    if n_only_mode != 0:
        raise RuntimeError(f"{label}: n_only_mode={n_only_mode} != 0")
    narrow = -(-n // narrow_nbs)
    wide = 2 * (-(-n // wide_nbs))
    tj = [wide if m >= wide_m_start else narrow for m in group_list]
    return tj, {"narrow_nbs": narrow_nbs, "wide_nbs": wide_nbs,
                "n_only_mode": n_only_mode, "wide_m_start": wide_m_start}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, help="perf JSON config with the 11 cases")
    parser.add_argument("--block-dim", type=int, required=True)
    parser.add_argument("--work-dir", default=None,
                        help="dir for the compiled tiling_dump binaries (default: mkdtemp)")
    args = parser.parse_args()

    b = args.block_dim
    workdir = Path(args.work_dir) if args.work_dir else Path(
        __import__("tempfile").mkdtemp(prefix="tiling_dump_"))
    workdir.mkdir(parents=True, exist_ok=True)
    bins = build_dumps(workdir)

    cases = json.loads(Path(args.config).read_text())["cases"]
    print(f"B = {b}")
    for case in cases:
        name = case["name"]
        gate_builder = "gate_w4" if all(case["gate_up_w4"]) else "gate_w2"
        down_builder = "down_w4" if all(case["down_w4"]) else "down_w2"
        gate_tj, gate_info = side_tj(bins[gate_builder], case["k"], case["n"],
                                     case["group_list"], f"{name}/gate")
        down_tj, down_info = side_tj(bins[down_builder], case["n"] // 2, case["d"],
                                     case["group_list"], f"{name}/down")
        for side, tj, info in (("gate", gate_tj, gate_info), ("down", down_tj, down_info)):
            seq, cur = [], 0
            for t in tj:
                seq.append(cur)
                cur = (cur + t) % b
            changed = sum(1 for c in seq if c != 0)
            print(f"{name:40s} {side:5s} "
                  f"nbs={info['narrow_nbs']}/{info['wide_nbs']} "
                  f"n_only={info['n_only_mode']} wms={info['wide_m_start']} "
                  f"T={','.join(map(str, tj)):40s} "
                  f"cursor={','.join(map(str, seq)):40s} "
                  f"first_task!=V1: {changed}/8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
