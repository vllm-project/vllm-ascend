#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Ascend project
# Usage: bash benchmarks/run_hc_mid.sh [dispatch|quick|smoke|full|custom <probe options>]
set -euo pipefail
cd "$(dirname "$0")/.."
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"
suite=${1:-quick}
case "$suite" in
    dispatch|smoke|quick|full) ;;
    custom) shift ;;
    *) echo "Usage: $0 [dispatch|quick|smoke|full|custom <probe options>]" >&2; exit 2 ;;
esac
lab=$(mktemp -d "${TMPDIR:-/tmp}/hc-mid.XXXXXXXX")
out="$lab/results"
mkdir "$out"
echo "Working directory: $lab"

# Keep the logs and any completed pairs even if compilation or accuracy fails.
finish() {
    local status=$?
    echo "$status" > "$out/exit_code.txt"
    python - "$out" <<'PY'
import csv
import statistics
import sys
from collections import defaultdict
from pathlib import Path

out = Path(sys.argv[1])
groups = defaultdict(list)
fields = "M H R final raw mode banks cube vector stock candidate".split()
for src in sorted(out.glob("*.csv")):
    if src.stem.startswith("smoke"):
        continue
    with src.open() as f:
        for row in csv.DictReader(f):
            groups[(src.stem, *(row[k] for k in fields))].append(row)
with (out / "summary.csv").open("w", newline="") as f:
    writer = csv.writer(f)
    writer.writerow(["run", *fields, "pairs", "wins", "stock_med_us", "cand_med_us", "med_gain_pct"])
    for key, rows in groups.items():
        wins = sum(float(row["gain_pct"]) > 0 for row in rows)
        medians = [statistics.median(float(row[k]) for row in rows) for k in ("stock_us", "candidate_us", "gain_pct")]
        writer.writerow([*key, len(rows), wins, *(round(v, 4) for v in medians)])
PY
    tar -czf "$lab/hc-mid-results.tar.gz" -C "$out" .
    echo "Exit code $status. Results: $lab/hc-mid-results.tar.gz"
}
trap finish EXIT

{
    git rev-parse HEAD
    git status --short -- benchmarks/hc_mid_probe.py benchmarks/run_hc_mid.sh vllm_ascend/ops/triton/qwen4_exp
    echo "Suite: $suite"
    echo "Visible devices: ${ASCEND_RT_VISIBLE_DEVICES:-default}"
    python -V
    python -m pip list --disable-pip-version-check | grep -Ei 'torch|vllm|triton|cann' || true
} 2>&1 | tee "$out/environment.log"

probe() {
    local tag=$1
    shift
    python -u benchmarks/hc_mid_probe.py --out "$out/$tag.csv" "$@" 2>&1 | tee "$out/$tag.log"
}

if [[ $suite == custom ]]; then
    probe custom "$@"
    exit 0
fi

if [[ $suite == dispatch ]]; then
    opts=(--arms AUTO --banks 4 --rounds 12 --iters 10 --seed 307)
    probe small "${opts[@]}" --mode graph --rows 1,4,16,32,33
    probe small320 "${opts[@]}" --mode graph --hidden 2560 --rows 1,4,16,32,33
    rows=$(python - "$out/small.csv" <<'PY'
import csv
import sys
from vllm_ascend.ops.triton.qwen4_exp import hc_prefill
with open(sys.argv[1]) as f:
    wave = int(next(csv.DictReader(f))["cube"]) * hc_prefill.PROJECTION_TILE[0]
rows = {128, 255, 256, 257, 511, 512, 513, 1024, 2048, 3071, 3072, 4096, wave - 1, wave, wave + 1}
print(",".join(str(m) for m in sorted(rows) if 33 <= m <= 4096))
PY
)
    probe mid "${opts[@]}" --rows "$(printf '%s\n' "$rows" | tail -1)"
    probe final "${opts[@]}" --mode graph --rows 16,257,512,3072 --final
    probe raw "${opts[@]}" --mode graph --rows 16,257,512 --raw
    exit 0
fi

probe smoke --rows 65 --arms B,N128 --rounds 2 --iters 3
probe smoke320 --hidden 2560 --rows 65 --arms N128 --rounds 2 --iters 3
if [[ $suite == smoke ]]; then exit 0; fi

rows=33,64,65,128,256,512,1024,1536,2048,2560,2816,3071
probe previous --rows "$rows,3072,4096" --arms P
probe direct --rows "$rows" --arms B,N128
if [[ $suite == quick ]]; then exit 0; fi

probe split --rows 33,65,128,256,512,1024 --arms K2,K4,N64
probe final --rows 33,65,512,1024,2048,3071 --arms B,N128,K2 --final
probe wide --hidden 2560 --rows 33,65,512,1024,2048,3071 --arms N128,N64
probe widefinal --hidden 2560 --rows 65,512,2048 --arms N128,N64 --final
probe raw256 --rows 65,512,2048,3071 --arms B,N128 --raw
probe raw320 --hidden 2560 --rows 65,512,2048,3071 --arms N128 --raw
probe edge --rows 63,127,129,255,257,511,513,1023,1025,2047,2049,2815,2817,3072,3073,4096 --arms B,N128
# BM=64 in the full-rank candidates. Read the measured Cube count from this run.
waves=$(python - "$out/direct.csv" <<'PY'
import csv
import sys
with open(sys.argv[1]) as f:
    p = int(next(csv.DictReader(f))["cube"])
rows = {i * p * 64 + offset for i in (1, 2) for offset in (-1, 0, 1)}
print(",".join(str(m) for m in sorted(rows) if 33 <= m <= 4096))
PY
)
if [[ -n $waves ]]; then
    probe waves --rows "$waves" --arms B,N128,K2
fi
probe rotate --rows 128,512,1024,2048 --arms N128 --banks 4 --rounds 12 --iters 10 --seed 307
