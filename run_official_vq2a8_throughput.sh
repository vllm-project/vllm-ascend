#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

# Usage and TP4/DP4 settings: docs/vq2a8/vq2a8_batch_throughput_2.md
set -euo pipefail
cd /home/g00872988/vllm-ascend-vq2a8

MODEL_PATH=/mnt/share/g00872988/DeepSeek-V4-Flash-0731-32x32-noperm-hot5050125-identity-v3-20261113-scale13zero
PORT=8003
RANKS=(0)
: "${GROUP:?Set GROUP to pc0 or pc90 to match the server}"
MODEL_NAME=${MODEL_NAME:-vq2a8}
RESULT_ROOT=${RESULT_ROOT:-/home/g00872988/vllm-ascend-vq2a8/benchmark-results/batch-throughput}
case "$GROUP" in
    pc0) CASES=(4k-2k-p0 16k-1k-p0 64k-1k-p0) ;;
    pc90) CASES=(128k-1k-p90) ;;
    *) exit 2 ;;
esac

DEFAULT_CASES=("${CASES[@]}")
if (( $# )); then
    if [[ "$1" != --cases || $# -lt 2 ]]; then
        echo "Usage: GROUP=pc0 CONCURRENCIES='1 2' bash $0 [--cases CASE ...]" >&2
        exit 2
    fi
    shift
    CASES=()
    for SELECTED in "$@"; do
        ALLOWED=false
        for CANDIDATE in "${DEFAULT_CASES[@]}"; do
            if [[ "$SELECTED" == "$CANDIDATE" ]]; then ALLOWED=true; fi
        done
        if [[ "$ALLOWED" != true || " ${CASES[*]-} " == *" $SELECTED "* ]]; then
            echo "Invalid or repeated case for GROUP=$GROUP: $SELECTED (allowed: ${DEFAULT_CASES[*]})" >&2
            exit 2
        fi
        CASES+=("$SELECTED")
    done
fi

BASE_URL=${BASE_URL:-http://127.0.0.1:$PORT}
read -r -a CONCURRENCY_LIST <<< "${CONCURRENCIES:-1 2 4 8 16 32 64}"
REPEATS=${REPEATS:-1}
RUN_DIR="$RESULT_ROOT/tp4/$GROUP/$(date +%Y%m%d-%H%M%S)"
mkdir -p "$RUN_DIR"
python -m tools.tests.official_throughput_summary init "$RUN_DIR" \
    --model-path "$MODEL_PATH" --model-name "$MODEL_NAME" --mode tp4 --group "$GROUP" \
    --expected-points "$((${#CASES[@]} * ${#CONCURRENCY_LIST[@]} * REPEATS))"
ln -sfn "$RUN_DIR" "$RESULT_ROOT/current-official-tp4-$GROUP"
STAGE=setup
POINT_ARGS=()
ROUND_DIR="$RUN_DIR"
SERVE_LINK="$PWD/benchmark-results/batch-throughput/current-native-tp4-8003"
SERVE_DIR="$SERVE_LINK"
record_exit() {
    local exit_code=$1
    trap - EXIT
    if (( exit_code != 0 )); then
        local command=abort
        if (( ${#POINT_ARGS[@]} )); then command=fail; fi
        python -m tools.tests.official_throughput_summary "$command" "$RUN_DIR" \
            ${POINT_ARGS[@]+"${POINT_ARGS[@]}"} --stage "$STAGE" --exit-code "$exit_code" \
            --log-dir "$ROUND_DIR" --serve-log "$SERVE_DIR/serve.log" \
            || echo "Could not publish failure; inspect $ROUND_DIR and $SERVE_DIR/serve.log" >&2
    fi
    exit "$exit_code"
}
trap 'record_exit $?' EXIT
trap 'exit 130' INT
trap 'exit 143' TERM
RESOLVED_SERVE_DIR=$(readlink -e "$SERVE_LINK")
SERVE_DIR="$RESOLVED_SERVE_DIR"
test -s "$SERVE_DIR/service-runtime.json"
curl --fail --silent --show-error "$BASE_URL/health"
curl --fail --silent --show-error "$BASE_URL/v1/models" > "$RUN_DIR/models.json"
python - "$RUN_DIR/models.json" "$MODEL_NAME" "$MODEL_PATH" <<'PYMODEL'
import json
import sys
with open(sys.argv[1]) as stream:
    models = json.load(stream)['data']
assert any(m['id'] == sys.argv[2] and m.get('root') == sys.argv[3] for m in models), "Wrong model"
PYMODEL
python - "$SERVE_DIR/service-runtime.json" "$RUN_DIR" "$MODEL_NAME" "$MODEL_PATH" "$GROUP" "${#RANKS[@]}" "$PORT" <<'PYRUNTIME'
import json
import sys
from pathlib import Path

from tools.tests.vq2a8_benchmark_common import match_runtime_record

record_path, run_dir, model_name, model_path, group, dp, port = sys.argv[1:]
run_dir = Path(run_dir)
snapshot = json.loads((run_dir / 'models.json').read_text())
context = match_runtime_record(Path(record_path), model_name, snapshot)
record = context['record']
assert record['model_path'] == model_path
assert record['port'] == int(port)
dp = int(dp)
expected = {
    'tensor_parallel_size': 4 // dp,
    'data_parallel_size': dp,
    'expert_parallel_size': 4,
    'max_num_seqs': 64 // dp,
    'max_num_batched_tokens': 8192,
    'max_model_len': 136192,
    'block_size': 32,
    'enable_prefix_caching': group == 'pc90',
    'enable_log_stats': True,
}
for key, value in expected.items():
    assert record['serving_config'][key] == value, f'Startup record mismatch: {key}'
(run_dir / 'service-runtime.json').write_bytes(context['raw_record'])
PYRUNTIME
vllm --version > "$RUN_DIR/vllm-version.txt"
python -m pip freeze > "$RUN_DIR/pip-freeze.txt"
git rev-parse HEAD > "$RUN_DIR/commit.txt"
git status --short > "$RUN_DIR/worktree.txt"
for FILE in tokenizer.json tokenizer_config.json special_tokens_map.json added_tokens.json; do
    if [[ -f "$MODEL_PATH/$FILE" ]]; then
        (cd "$MODEL_PATH" && sha256sum "$FILE")
    fi
done > "$RUN_DIR/tokenizer-files.sha256"

COMMON=(
    --backend openai
    --base-url "$BASE_URL"
    --endpoint /v1/completions
    --model "$MODEL_PATH"
    --served-model-name "$MODEL_NAME"
    --tokenizer "$MODEL_PATH"
    --tokenizer-mode deepseek_v4
    --dataset-name prefix_repetition
    --prefix-repetition-num-prefixes 1
    --disable-shuffle
    --temperature 0
    --ignore-eos
    --extra-body '{"add_special_tokens":false}'
    --request-rate inf
    --num-warmups 0
    --ready-check-timeout-sec 0
    --percentile-metrics ttft,tpot,itl,e2el
    --metric-percentiles 50,90,95,99
    --save-result
    --save-detailed
)

for CASE in "${CASES[@]}"; do
    case "$CASE" in
        4k-2k-p0) INPUT=4096; OUTPUT=2048; PREFIX=0; CASE_ID=1 ;;
        16k-1k-p0) INPUT=16384; OUTPUT=1024; PREFIX=0; CASE_ID=2 ;;
        64k-1k-p0) INPUT=65536; OUTPUT=1024; PREFIX=0; CASE_ID=3 ;;
        128k-1k-p90) INPUT=131072; OUTPUT=1024; PREFIX=117964; CASE_ID=4 ;;
    esac
    SUFFIX=$((INPUT - PREFIX))
    for C in "${CONCURRENCY_LIST[@]}"; do
        N=$((4 * C))
        N=${NUM_PROMPTS:-$N}
        for ((REP=1; REP<=REPEATS; REP++)); do
            # 两种权重和 TP/DP 使用相同的负载种子。
            SEED=$((20261121 + CASE_ID * 10000 + C * 10 + REP))
            ROUND_DIR="$RUN_DIR/${CASE}_c${C}_r${REP}"
            POINT_ARGS=(--case "$CASE" --concurrency "$C" --repeat "$REP" --seed "$SEED"
                --num-prompts "$N" --input-tokens "$INPUT" --output-tokens "$OUTPUT" --prefix-tokens "$PREFIX")
            STAGE=reset_prefix_cache
            mkdir -p "$ROUND_DIR"
            curl --fail --silent --show-error -X POST \
                "$BASE_URL/reset_prefix_cache" > "$ROUND_DIR/reset.json"
            python -c 'import json,sys; assert json.load(open(sys.argv[1])).get("success") is True, "Cache reset failed; drain requests before retrying"' \
                "$ROUND_DIR/reset.json"

            # PC90 只预热共享前缀，不预热正式请求的随机后缀。
            # PC0 预热完整输入但 APC 已关闭，不会影响命中率。
            WARM_SUFFIX=0
            if [[ "$GROUP" == pc0 ]]; then WARM_SUFFIX=$INPUT; fi
            for RANK in "${RANKS[@]}"; do
                STAGE="warmup_rank${RANK}"
                vllm bench serve "${COMMON[@]}" \
                    --seed "$SEED" \
                    --header "X-data-parallel-rank=$RANK" \
                    --prefix-repetition-prefix-len "$PREFIX" \
                    --prefix-repetition-suffix-len "$WARM_SUFFIX" \
                    --prefix-repetition-output-len 1 \
                    --num-prompts 1 --max-concurrency 1 \
                    --result-dir "$ROUND_DIR" \
                    --result-filename "warm-rank${RANK}.json" \
                    2>&1 | tee "$ROUND_DIR/warm-rank${RANK}.log"
                python -c 'import json,sys; x=json.load(open(sys.argv[1])); assert x["completed"] == 1 and x["failed"] == 0, "Warmup failed"' \
                    "$ROUND_DIR/warm-rank${RANK}.json"
            done

            STAGE=metrics_before
            curl --fail --silent --show-error "$BASE_URL/metrics" > "$ROUND_DIR/metrics-before.prom"
            # 不传 rank header，正式请求走官方的 DP 自动路由。
            STAGE=benchmark
            vllm bench serve "${COMMON[@]}" \
                --seed "$SEED" \
                --prefix-repetition-prefix-len "$PREFIX" \
                --prefix-repetition-suffix-len "$SUFFIX" \
                --prefix-repetition-output-len "$OUTPUT" \
                --num-prompts "$N" --max-concurrency "$C" \
                --result-dir "$ROUND_DIR" \
                --result-filename result.json \
                --metadata "mode=tp4" "ep=4" "case=$CASE" "concurrency=$C" "repeat=$REP" "seed=$SEED" \
                2>&1 | tee "$ROUND_DIR/bench.log"
            STAGE=validate_result
            python -m tools.tests.official_throughput_summary update "$RUN_DIR" "${POINT_ARGS[@]}" \
                2>&1 | tee "$ROUND_DIR/validation.log"
            POINT_ARGS=()
            # Missing final metrics must not discard a completed benchmark.
            if ! curl --fail --silent --show-error "$BASE_URL/metrics" > "$ROUND_DIR/metrics-after.prom"; then
                echo 'Final metrics unavailable; cache hit rate cannot be calculated for this point.' \
                    | tee "$ROUND_DIR/metrics-error.log" >&2
            fi
        done
    done
done
