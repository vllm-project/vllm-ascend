#!/usr/bin/env bash
set -euo pipefail

MODEL="${MODEL:-Qwen/Qwen2.5-VL-7B-Instruct}"
LOG_PATH="${LOG_PATH:-./logs}"
ENCODE_PORT="${ENCODE_PORT:-19534}"
PREFILL_DECODE_PORT="${PREFILL_DECODE_PORT:-19535}"
PROXY_PORT="${PROXY_PORT:-10001}"
CARD_E="${CARD_E:-0}"
CARD_PD="${CARD_PD:-1}"
TIMEOUT_SECONDS="${TIMEOUT_SECONDS:-1200}"
NUM_PROMPTS="${NUM_PROMPTS:-100}"

if [[ ! -f "${MM_IMAGE_PATH:-}" || ! -r "${MM_IMAGE_PATH:-}" ]]; then
    echo "Set MM_IMAGE_PATH to a readable local image." >&2
    exit 2
fi

script_dir=$(cd -- "$(dirname -- "$0")" && pwd)
mkdir -p -- "$LOG_PATH"
run_dir=$(mktemp -d)
cache_dir=${EC_SHARED_STORAGE_PATH:-$run_dir/ec}
pids=()

cleanup() {
    local pid
    trap - EXIT
    for pid in "${pids[@]}"; do kill -TERM "$pid" 2>/dev/null || true; done
    local deadline=$((SECONDS + 15))
    for pid in "${pids[@]}"; do
        while kill -0 -- "-$pid" 2>/dev/null && (( SECONDS < deadline )); do sleep 0.2; done
        kill -KILL -- "-$pid" 2>/dev/null || true
        wait "$pid" 2>/dev/null || true
    done
    rm -rf -- "$run_dir"
}
trap cleanup EXIT
trap 'exit 130' INT
trap 'exit 143' TERM
trap 'exit 138' USR1
mkdir -p -- "$cache_dir"

wait_for_server() {
    local port=$1 pid=$2 deadline=$((SECONDS + TIMEOUT_SECONDS))
    while kill -0 "$pid" 2>/dev/null && (( SECONDS < deadline )); do
        if curl -fsS --max-time 2 "http://127.0.0.1:$port/health" >/dev/null 2>&1; then return 0; fi
        sleep 1
    done
    echo "Service on port $port failed readiness. See $LOG_PATH." >&2
    return 1
}

ec_config() {
    python -c 'import json, sys; print(json.dumps({"ec_connector":"ECExampleConnector", "ec_role":sys.argv[1],
        "ec_connector_extra_config":{"shared_storage_path":sys.argv[2]}}))' "$1" "$cache_dir"
}

# A prior service on one of these ports could otherwise satisfy readiness.
python - "$ENCODE_PORT" "$PREFILL_DECODE_PORT" "$PROXY_PORT" <<'PY'
import socket
import sys
from contextlib import ExitStack

with ExitStack() as stack:
    for port in sys.argv[1:]:
        sock = stack.enter_context(socket.socket())
        sock.bind(("127.0.0.1", int(port)))
PY

stamp=$(date +%Y%m%d_%H%M%S)
common=(--host 127.0.0.1 --enforce-eager --shutdown-timeout 30 --enable-request-id-headers --max-model-len 8192
        --max-num-batched-tokens 8192 --max-num-seqs 4 --limit-mm-per-prompt '{"image":2,"video":0}')
ASCEND_RT_VISIBLE_DEVICES="$CARD_E" setsid vllm serve "$MODEL" "${common[@]}" \
    --port "$ENCODE_PORT" --mm-encoder-only --gpu-memory-utilization 0.35 --no-enable-prefix-caching \
    --ec-transfer-config "$(ec_config ec_producer)" >"$LOG_PATH/encoder_$stamp.log" 2>&1 &
pids+=($!)
ASCEND_RT_VISIBLE_DEVICES="$CARD_PD" setsid vllm serve "$MODEL" "${common[@]}" \
    --port "$PREFILL_DECODE_PORT" --gpu-memory-utilization 0.75 \
    --ec-transfer-config "$(ec_config ec_consumer)" >"$LOG_PATH/pd_$stamp.log" 2>&1 &
pids+=($!)
wait_for_server "$ENCODE_PORT" "${pids[0]}"
wait_for_server "$PREFILL_DECODE_PORT" "${pids[1]}"

setsid python "$script_dir/disagg_epd_proxy.py" --host 127.0.0.1 --port "$PROXY_PORT" \
    --encode-servers-urls "http://127.0.0.1:$ENCODE_PORT" --prefill-servers-urls disable \
    --decode-servers-urls "http://127.0.0.1:$PREFILL_DECODE_PORT" >"$LOG_PATH/proxy_$stamp.log" 2>&1 &
pids+=($!)
wait_for_server "$PROXY_PORT" "${pids[2]}"

python - "$MODEL" "$MM_IMAGE_PATH" >"$run_dir/request.json" <<'PY'
import base64
import json
import mimetypes
import sys
from pathlib import Path

model, path = sys.argv[1:]
mime = mimetypes.guess_type(path)[0] or "application/octet-stream"
url = f"data:{mime};base64," + base64.b64encode(Path(path).read_bytes()).decode()
content = [{"type": "image_url", "image_url": {"url": url}}, {"type": "text", "text": "What is in this image?"}]
json.dump({"model": model, "messages": [{"role": "user", "content": content}], "max_tokens": 32}, sys.stdout)
PY
curl -fsS --max-time "$TIMEOUT_SECONDS" "http://127.0.0.1:$PROXY_PORT/v1/chat/completions" \
    -H "Content-Type: application/json" --data-binary "@$run_dir/request.json"

vllm bench serve --model "$MODEL" --backend openai-chat --endpoint /v1/chat/completions \
    --dataset-name random-mm --random-mm-base-items-per-request 1 --random-mm-limit-mm-per-prompt '{"image":1,"video":0}' \
    --seed 0 --num-prompts "$NUM_PROMPTS" --port "$PROXY_PORT"
