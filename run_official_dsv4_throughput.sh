#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

# Usage and TP4/DP4 settings: docs/vq2a8/baseline_batch_throughput_2.md
set -euo pipefail
cd /home/g00872988/vllm-ascend-vq2a8

MODEL_PATH=/mnt/share/g00872988/DeepSeek-V4-Flash-0731
PORT=8006
RANKS=(0)
: "${GROUP:?Set GROUP to pc0 or pc90 to match the server}"
MODEL_NAME=${MODEL_NAME:-deepseek-v4-flash-0731}
RESULT_ROOT=${RESULT_ROOT:-/home/g00872988/vllm-ascend-vq2a8/benchmark-results/dsv4-throughput}
RUN_DIR="$RESULT_ROOT/tp4/$GROUP/$(date +%Y%m%d-%H%M%S)"
mkdir -p "$RUN_DIR"

case "$GROUP" in
    pc0) CASES=(4k-2k-p0 16k-1k-p0 64k-1k-p0) ;;
    pc90) CASES=(128k-1k-p90) ;;
    *) exit 2 ;;
esac

BASE_URL=${BASE_URL:-http://127.0.0.1:$PORT}
read -r -a CONCURRENCY_LIST <<< "${CONCURRENCIES:-1 2 4 8 16 32 64}"
REPEATS=${REPEATS:-1}
curl --fail --silent --show-error "$BASE_URL/health"
curl --fail --silent --show-error "$BASE_URL/v1/models" > "$RUN_DIR/models.json"
python - "$RUN_DIR/models.json" "$MODEL_NAME" "$MODEL_PATH" <<'PYMODEL'
import json
import sys
with open(sys.argv[1]) as stream:
    models = json.load(stream)['data']
assert any(m['id'] == sys.argv[2] and m.get('root') == sys.argv[3] for m in models), "Wrong model"
PYMODEL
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
        N=$((8 * C))
        if ((N < 128)); then N=128; fi
        N=${NUM_PROMPTS:-$N}
        for ((REP=1; REP<=REPEATS; REP++)); do
            # 两种权重和 TP/DP 使用相同的负载种子。
            SEED=$((20261121 + CASE_ID * 10000 + C * 10 + REP))
            ROUND_DIR="$RUN_DIR/${CASE}_c${C}_r${REP}"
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

            curl --fail --silent --show-error "$BASE_URL/metrics" > "$ROUND_DIR/metrics-before.prom"
            # 不传 rank header，正式请求走官方的 DP 自动路由。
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
            curl --fail --silent --show-error "$BASE_URL/metrics" > "$ROUND_DIR/metrics-after.prom"
            python - "$ROUND_DIR/result.json" "$N" "$INPUT" "$OUTPUT" <<'PY'
import json
import sys

path, n, input_len, output_len = sys.argv[1:]
n, input_len, output_len = int(n), int(input_len), int(output_len)
with open(path) as stream:
    result = json.load(stream)
assert result["completed"] == n and result["failed"] == 0, "Incomplete run"
assert len(result["input_lens"]) == n
assert len(result["output_lens"]) == n
assert all(value == input_len for value in result["input_lens"]), "Input token mismatch"
assert all(value == output_len for value in result["output_lens"]), "Output token mismatch"
assert result["total_input_tokens"] == n * input_len
assert result["total_output_tokens"] == n * output_len
print(path, "validated:", result["output_throughput"], "output tokens/s")
PY
        done
    done
done
