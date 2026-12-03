#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

# Usage: docs/vq2a8/vq2a8_profiling_16k.md
set -euo pipefail
cd /home/g00872988/vllm-ascend-vq2a8

MODEL_PATH=/mnt/share/g00872988/DeepSeek-V4-Flash-0731-32x32-noperm-hot5050125-identity-v3-20261113-scale13zero
PORT=8003
PROFILE_ROOT=${PROFILE_ROOT:-$PWD/benchmark-results/vq2a8-profile-16k}
SERVE_LINK="$PROFILE_ROOT/current-tp4-$PORT"
ACTION=${1:-run}

case "$ACTION" in
    serve)
        mkdir -p "$PROFILE_ROOT"
        SERVE_DIR=$(mktemp -d "$PROFILE_ROOT/serve-tp4-$(date +%Y%m%d-%H%M%S)-XXXXXX")
        mkdir "$SERVE_DIR/traces"
        git rev-parse HEAD > "$SERVE_DIR/commit.txt"
        git status --short > "$SERVE_DIR/worktree.txt"
        python -m pip freeze > "$SERVE_DIR/packages.txt"
        ln -sfnT "$SERVE_DIR" "$SERVE_LINK"
        echo "PROFILE_SERVE_DIR=$SERVE_DIR"
        TMPDIR=/tmp VLLM_RPC_BASE_PATH=/tmp \
        ASCEND_RT_VISIBLE_DEVICES=0,1,2,3 \
        VLLM_USE_V2_MODEL_RUNNER=1 VLLM_USE_BREAKABLE_CUDAGRAPH=0 \
        VLLM_SERVER_DEV_MODE=1 \
        VLLM_WORKER_MULTIPROC_METHOD=spawn OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \
        python -u tools/serve_vq2a8.py \
            --model "$MODEL_PATH" --no-dspark \
            --parallel-mode tp-ep --ep-size 4 \
            --max-model-len 136192 --max-num-batched-tokens 8192 --max-num-seqs 64 \
            --memory-fraction 0.9 --block-size 32 --no-enable-prefix-caching \
            --enable-log-stats --enable-prompt-tokens-details \
            --tokenizer-mode deepseek_v4 --reasoning-parser deepseek_v4 \
            --profile-dir "$SERVE_DIR/traces" \
            --runtime-record "$SERVE_DIR/service-runtime.json" \
            --host 127.0.0.1 --port "$PORT" \
            2>&1 | tee "$SERVE_DIR/serve.log"
        exit 0
        ;;
    run) ;;
    -h|--help)
        echo 'Usage: bash tools/run_vq2a8_profile_16k.sh serve | run'
        echo 'Client: CONCURRENCY=1 (1..64); 16384 input tokens, 10 output tokens, TP4/EP4, PC0.'
        exit 0
        ;;
    *) echo "Unknown action: $ACTION; expected serve or run" >&2; exit 2 ;;
esac

C=${CONCURRENCY:-1}
if [[ ! "$C" =~ ^[1-9][0-9]*$ ]] || ((C > 64)); then
    echo 'CONCURRENCY must be an integer in [1,64]' >&2
    exit 2
fi
SERVE_DIR=$(readlink -e "$SERVE_LINK")
test -s "$SERVE_DIR/service-runtime.json"
# Lock the service, not just this result directory: profiling controls all ranks.
exec 9> "$SERVE_DIR/profile.lock"
flock -n 9 || { echo 'Another profiling client is using this service' >&2; exit 1; }
RUN_DIR=$(mktemp -d "$SERVE_DIR/run-c$C-$(date +%Y%m%d-%H%M%S)-XXXXXX")
BASE_URL="http://127.0.0.1:$PORT"
SEED=20261129
INPUT=16384
OUTPUT=10
PROFILE_ACTIVE=0

cleanup() {
    local status=$?
    trap - EXIT
    if ((PROFILE_ACTIVE)); then
        curl --fail --silent --show-error --connect-timeout 10 --max-time 600 \
            -X POST "$BASE_URL/stop_profile" > "$RUN_DIR/stop-profile-cleanup.log" 2>&1 \
            || echo "Could not stop profiler; inspect $RUN_DIR/stop-profile-cleanup.log" >&2
    fi
    exit "$status"
}
trap cleanup EXIT
trap 'exit 130' INT
trap 'exit 143' TERM

echo "PROFILE_RUN_DIR=$RUN_DIR"
curl --fail --silent --show-error "$BASE_URL/health"
curl --fail --silent --show-error "$BASE_URL/v1/models" > "$RUN_DIR/models.json"
python - "$SERVE_DIR/service-runtime.json" "$RUN_DIR" "$MODEL_PATH" "$PORT" <<'PY'
import json
import sys
from pathlib import Path

from tools.tests.vq2a8_benchmark_common import match_runtime_record

record_path, run_dir, model_path, port = sys.argv[1:]
run_dir = Path(run_dir)
snapshot = json.loads((run_dir / "models.json").read_text())
context = match_runtime_record(Path(record_path), "vq2a8", snapshot)
record = context["record"]
assert record["model_path"] == model_path and record["port"] == int(port)
for key, value in {
    "tensor_parallel_size": 4, "data_parallel_size": 1, "expert_parallel_size": 4,
    "max_num_batched_tokens": 8192, "max_num_seqs": 64, "max_model_len": 136192,
    "enable_prefix_caching": False, "block_size": 32,
}.items():
    assert record["serving_config"][key] == value, f"Startup record mismatch: {key}"
(run_dir / "service-runtime.json").write_bytes(context["raw_record"])
PY
git rev-parse HEAD > "$RUN_DIR/client-commit.txt"
python -m tools.tests.official_throughput_summary init "$RUN_DIR" \
    --model-path "$MODEL_PATH" --model-name vq2a8 --mode tp4 --group pc0 --expected-points 2

COMMON=(
    --backend openai --base-url "$BASE_URL" --endpoint /v1/completions
    --model "$MODEL_PATH" --served-model-name vq2a8 --tokenizer "$MODEL_PATH"
    --tokenizer-mode deepseek_v4 --dataset-name prefix_repetition
    --prefix-repetition-num-prefixes 1 --prefix-repetition-prefix-len 0
    --prefix-repetition-suffix-len "$INPUT" --prefix-repetition-output-len "$OUTPUT"
    --disable-shuffle --seed "$SEED" --temperature 0 --ignore-eos
    --extra-body '{"add_special_tokens":false}' --request-rate inf
    --num-warmups 0 --ready-check-timeout-sec 0 --max-concurrency "$C"
    --percentile-metrics 'ttft,tpot,itl,e2el' --metric-percentiles '50,90,95,99'
    --save-result --save-detailed --result-filename result.json
)
benchmark() {
    local name=$1 count=$2 directory="$RUN_DIR/$1"
    mkdir "$directory"
    vllm bench serve "${COMMON[@]}" --num-prompts "$count" --result-dir "$directory" \
        --metadata "mode=tp4" "ep=4" "phase=$name" "concurrency=$C" \
        2>&1 | tee "$directory/bench.log"
}
publish() {
    python -m tools.tests.official_throughput_summary update "$RUN_DIR" \
        --case "$1" --concurrency "$C" --repeat 1 --seed "$SEED" --num-prompts "$2" \
        --input-tokens "$INPUT" --output-tokens "$OUTPUT" --prefix-tokens 0
}

# Warm both prefill and decode at the selected concurrency, outside profiling.
benchmark warmup "$C"
python - "$RUN_DIR/warmup/result.json" "$C" <<'PY'
import json
import sys
from types import SimpleNamespace

from tools.tests.vq2a8_benchmark_common import validate_result

result = json.load(open(sys.argv[1]))
count = int(sys.argv[2])
validate_result(result, SimpleNamespace(num_prompts=count, output_len=10), count)
assert result["input_lens"] == [16384] * count
assert result["total_input_tokens"] == 16384 * count
PY

# Retain the throughput suite's four waves for the unprofiled reference.
benchmark "16k-10-p0-unprofiled_c${C}_r1" "$((4 * C))"
publish 16k-10-p0-unprofiled "$((4 * C))"

python - "$SERVE_DIR/traces" "$RUN_DIR/traces-before.json" <<'PY'
import json
import sys
from pathlib import Path

Path(sys.argv[2]).write_text(json.dumps([str(p) for p in Path(sys.argv[1]).rglob("*_ascend_pt") if p.is_dir()]))
PY
curl --fail --silent --show-error "$BASE_URL/metrics" > "$RUN_DIR/metrics-before-profile.prom"
# Mark active before starting so a partially failed start also gets cleanup.
PROFILE_ACTIVE=1
curl --fail --silent --show-error --connect-timeout 10 --max-time 600 \
    -X POST "$BASE_URL/start_profile" > "$RUN_DIR/start-profile.log"
# One wave keeps the trace short; every request includes full prefill and 10 outputs.
benchmark "16k-10-p0-profiled_c${C}_r1" "$C"
curl --fail --silent --show-error --connect-timeout 10 --max-time 600 \
    -X POST "$BASE_URL/stop_profile" > "$RUN_DIR/stop-profile.log"
PROFILE_ACTIVE=0
publish 16k-10-p0-profiled "$C"
curl --fail --silent --show-error "$BASE_URL/metrics" > "$RUN_DIR/metrics-after-profile.prom"
python - "$SERVE_DIR/traces" "$RUN_DIR" <<'PY'
import json
import sys
from pathlib import Path

from tools.tests.vq2a8_benchmark_common import write_json

trace_root, run_dir = map(Path, sys.argv[1:])
before = set(json.loads((run_dir / "traces-before.json").read_text()))
directories = sorted(p for p in trace_root.rglob("*_ascend_pt") if p.is_dir() and str(p) not in before)
traces = [p / "ASCEND_PROFILER_OUTPUT/trace_view.json" for p in directories]
exported = [str(p) for p in traces if p.is_file() and p.stat().st_size > 0]
manifest = {
    "expected_worker_traces": 4,
    "trace_directories": [str(p) for p in directories],
    "exported_traces": exported,
    "exports_complete": len(directories) == len(exported) == 4,
}
write_json(run_dir / "trace-manifest.json", manifest)
print(json.dumps(manifest, indent=2))
if not manifest["exports_complete"]:
    print("Trace export incomplete; inspect serve.log and follow the offline analysis instructions.", file=sys.stderr)
    raise SystemExit(1)
PY
echo "Summary: $RUN_DIR/summary.json"
echo "Trace manifest: $RUN_DIR/trace-manifest.json"
