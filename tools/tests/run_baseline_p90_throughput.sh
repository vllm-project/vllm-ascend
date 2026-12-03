#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

set +eu
set -o pipefail
REPO_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)"
export PYTHONPATH="$REPO_DIR${PYTHONPATH:+:$PYTHONPATH}"

MODEL=/mnt/share/g00872988/DeepSeek-V4-Flash-0731
BASE_URL=http://127.0.0.1:8006
RANKS=(0)
CONCURRENCIES=(1 2 4 8 16 32 64)
NAME=128k-1k-p90
INPUT=131072
OUTPUT=1024
PREFIX=117964
SUFFIX=$((INPUT - PREFIX))
RUN_DIR="$REPO_DIR/benchmark-results/dsv4-throughput/tp4/pc90/$(date +%Y%m%d_%H%M%S)"
mkdir -p "$RUN_DIR"
printf '[RUN] Results: %s\n' "$RUN_DIR"
git -C "$REPO_DIR" rev-parse HEAD > "$RUN_DIR/commit.txt"
python -m pip freeze > "$RUN_DIR/packages.txt"
curl --fail --silent --show-error "$BASE_URL/health"
curl --fail --silent --show-error "$BASE_URL/v1/models" | tee "$RUN_DIR/models.json"
printf 'scenario\tconcurrency\trequests\tseed\treset_exit\twarmup_exit\tmetrics_before_exit\tbench_exit\tmetrics_after_exit\n' > "$RUN_DIR/status.tsv"

COMMON=(
  python -u -m vllm.entrypoints.cli.main bench serve
  --backend openai --base-url "$BASE_URL" --endpoint /v1/completions
  --model "$MODEL" --served-model-name deepseek-v4-flash-0731
  --tokenizer "$MODEL" --tokenizer-mode deepseek_v4
  --dataset-name prefix_repetition --prefix-repetition-num-prefixes 1
  --prefix-repetition-prefix-len "$PREFIX"
  --disable-shuffle --temperature 0 --ignore-eos
  --extra-body '{"add_special_tokens":false}'
  --request-rate inf --num-warmups 0 --ready-check-timeout-sec 0
  --percentile-metrics ttft,tpot,itl,e2el --metric-percentiles 50,90,95,99
  --save-result --save-detailed
)

ROUND=0
for C in "${CONCURRENCIES[@]}"; do
  N=$((C * 4))
  SEED=$((20261121 + 40000 + C * 10 + 1))
  ROUND_DIR="$RUN_DIR/${NAME}_c${C}"
  mkdir -p "$ROUND_DIR"
  ROUND=$((ROUND + 1))
  printf '\n[ROUND %s/%s] %s: input_tokens=%s output_tokens=%s concurrency=%s requests=%s\n' \
    "$ROUND" "${#CONCURRENCIES[@]}" "$NAME" "$INPUT" "$OUTPUT" "$C" "$N"

  # Reset once per round, before warming any rank. Keep other traffic stopped.
  printf '[RESET] Clearing prefix cache; response=%s\n' "$ROUND_DIR/reset.json"
  curl --fail --silent --show-error -X POST "$BASE_URL/reset_prefix_cache" > "$ROUND_DIR/reset.json"
  RESET_STATUS=$?
  printf '[RESET END] exit_code=%s; response=%s\n' "$RESET_STATUS" "$ROUND_DIR/reset.json"

  # Warm only the shared prefix with the same seed as the timed run.
  WARMUP_STATUS=0
  for RANK in "${RANKS[@]}"; do
    printf '[WARMUP] rank=%s input_tokens=%s requests=1 output_tokens=1 (excluded from benchmark); log=%s\n' \
      "$RANK" "$PREFIX" "$ROUND_DIR/warm-rank${RANK}.log"
    "${COMMON[@]}" --seed "$SEED" --prefix-repetition-suffix-len 0 \
      --prefix-repetition-output-len 1 --num-prompts 1 --max-concurrency 1 \
      --header "X-data-parallel-rank=$RANK" --result-dir "$ROUND_DIR" \
      --result-filename "warm-rank${RANK}.json" > "$ROUND_DIR/warm-rank${RANK}.log" 2>&1
    RANK_STATUS=$?
    ((RANK_STATUS == 0)) || WARMUP_STATUS=$RANK_STATUS
    printf '[WARMUP END] rank=%s exit_code=%s; details=%s\n' \
      "$RANK" "$RANK_STATUS" "$ROUND_DIR/warm-rank${RANK}.log"
  done

  curl --fail --silent --show-error "$BASE_URL/metrics" > "$ROUND_DIR/metrics-before.prom"
  METRICS_BEFORE_STATUS=$?
  printf '[BENCHMARK] %s concurrency=%s requests=%s output_tokens_per_request=%s expected_total_output_tokens=%s\n' \
    "$NAME" "$C" "$N" "$OUTPUT" "$((N * OUTPUT))" | tee "$ROUND_DIR/bench.log"
  printf '[BENCHMARK] Starting CLI; initialization may print plugin warnings. Log: %s\n' \
    "$ROUND_DIR/bench.log" | tee -a "$ROUND_DIR/bench.log"
  "${COMMON[@]}" --seed "$SEED" --prefix-repetition-suffix-len "$SUFFIX" \
    --prefix-repetition-output-len "$OUTPUT" --num-prompts "$N" --max-concurrency "$C" \
    --result-dir "$ROUND_DIR" --result-filename result.json 2>&1 | tee -a "$ROUND_DIR/bench.log"
  BENCH_STATUS=$?
  curl --fail --silent --show-error "$BASE_URL/metrics" > "$ROUND_DIR/metrics-after.prom"
  METRICS_AFTER_STATUS=$?
  printf '[BENCHMARK END] exit_code=%s; result=%s\n' \
    "$BENCH_STATUS" "$ROUND_DIR/result.json" | tee -a "$ROUND_DIR/bench.log"
  # Retain all statuses and continue; failed rounds are not valid P90 results.
  printf '%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\n' \
    "$NAME" "$C" "$N" "$SEED" "$RESET_STATUS" "$WARMUP_STATUS" \
    "$METRICS_BEFORE_STATUS" "$BENCH_STATUS" "$METRICS_AFTER_STATUS" >> "$RUN_DIR/status.tsv"
done

printf '\nResults: %s\nCheck status.tsv, reset.json, warm-*.json and result.json before comparing throughput.\n' "$RUN_DIR"
