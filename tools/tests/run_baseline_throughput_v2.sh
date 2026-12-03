#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# Baseline client workflow from feat/vq2a8_v0.4 at da4c70a47.

set +eu
set -o pipefail
REPO_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)"
export PYTHONPATH="$REPO_DIR${PYTHONPATH:+:$PYTHONPATH}"

MODEL=/mnt/share/g00872988/DeepSeek-V4-Flash-0731
MODE=tp4
PORT=8006
PARALLEL_MODE=tp-ep
MAX_NUM_SEQS=64
RESULT_ROOT="$REPO_DIR/benchmark-results/baseline-batch-throughput-v2"
RUN_DIR="$RESULT_ROOT/$(date +%Y%m%d_%H%M%S)-bench-$MODE"
SERVE_DIR=$(readlink -e "$RESULT_ROOT/current-baseline-$MODE-$PORT")
mkdir -p "$RUN_DIR"
printf '[RUN] Results: %s\n[RUN] Server logs: %s/serve.log\n' "$RUN_DIR" "$SERVE_DIR"
git -C "$REPO_DIR" rev-parse HEAD > "$RUN_DIR/commit.txt"
git -C "$REPO_DIR" status --short > "$RUN_DIR/worktree.txt"
python -m pip freeze > "$RUN_DIR/packages.txt"
printf '%s\n' "$SERVE_DIR" > "$RUN_DIR/service-dir.txt"
for NAME in commit.txt worktree.txt model-path.txt settings.txt model-files.sha256; do
  cp -- "$SERVE_DIR/$NAME" "$RUN_DIR/server-$NAME"
done

BENCH_CMD=(
  python -u "$REPO_DIR/tools/tests/run_vq2a8_long_context_throughput.py"
  --base-url "http://127.0.0.1:$PORT" --model baseline --tokenizer "$MODEL"
  --tokenizer-mode deepseek_v4
  --parallel-mode "$PARALLEL_MODE" --ep-size 4 --max-num-seqs "$MAX_NUM_SEQS"
  --concurrency 1 2 4 8 16 32 64
  --workloads 1k-1k-p0 16k-1k-p0 64k-1k-p0 64k-1k-p90 256k-1k-p90
  --output-len 1024
  --num-warmups 1 --repeats 1 --seed 0
  --result-dir "$RUN_DIR"
  --note "baseline-v2; source=feat/vq2a8_v0.4@da4c70a47; declared mode=$MODE; max_num_seqs=$MAX_NUM_SEQS; gpu_memory_utilization=0.8; context=263168; APC on; mode=0; npugraph_ex=false; synchronous scheduling; no DSpark"
)
# Optional CLI arguments override defaults, e.g. --concurrency 1 --workloads 1k-1k-p0.
# The original client defaults to four requests per concurrent slot.
printf '[BENCHMARK] Starting original token-ID client; warmup is excluded from timing.\n'
"${BENCH_CMD[@]}" "$@" 2>&1 | tee "$RUN_DIR/benchmark.log"
BENCH_STATUS=$?
printf '%s\n' "$BENCH_STATUS" > "$RUN_DIR/benchmark-exit.txt"
printf '[BENCHMARK END] exit_code=%s; summary=%s/long-context/summary.json\n' "$BENCH_STATUS" "$RUN_DIR"
