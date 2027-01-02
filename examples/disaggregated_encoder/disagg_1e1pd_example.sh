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

for tool in setsid ps pkill; do
    if ! command -v "$tool" >/dev/null; then
        echo "Service cleanup requires $tool." >&2
        exit 127
    fi
done

script_dir=$(cd -- "$(dirname -- "$0")" && pwd)
mkdir -p -- "$LOG_PATH"
run_dir=$(mktemp -d)
cache_dir=${EC_SHARED_STORAGE_PATH:-$run_dir/ec}
pids=()
client_pid=
readonly client_exit_timeout=5
readonly shutdown_timeout=30
# Allow each service extra time for resource cleanup after request draining.
readonly service_exit_timeout=$((shutdown_timeout + 15))

wait_for_session_exit() {
    local pid=$1 deadline=$2
    # Each setsid launch owns a session. Ignore zombies awaiting reaping by init.
    while ps -s "$pid" -o stat= | grep '^[^Z]' >/dev/null; do
        (( SECONDS < deadline )) || return 1
        sleep 0.2
    done
}

run_client() {
    local status=0
    # Bash defers signal traps for foreground commands. Its wait builtin is
    # interruptible, so cleanup can run even if a request or benchmark hangs.
    setsid "$@" &
    client_pid=$!
    wait "$client_pid" || status=$?
    client_pid=
    return "$status"
}

stop_service() {
    local pid=$1 log=$2 deadline=$((SECONDS + service_exit_timeout))
    local status=0 failed=0
    # Let the API server manage worker shutdown before signalling any remaining helpers.
    kill -TERM "$pid" 2>/dev/null || true
    while kill -0 "$pid" 2>/dev/null && (( SECONDS < deadline )); do sleep 0.2; done
    if ! kill -0 "$pid" 2>/dev/null; then
        pkill -TERM -s "$pid" || true
    fi
    if ! wait_for_session_exit "$pid" "$deadline"; then
        echo "Service $pid did not stop in ${service_exit_timeout}s, forcing shutdown. See $log." >&2
        failed=1
        pkill -KILL -s "$pid" || true
        if ! wait_for_session_exit "$pid" "$((SECONDS + 5))"; then
            echo "Service session $pid still has live processes after SIGKILL." >&2
            return 1
        fi
    fi
    wait "$pid" 2>/dev/null || status=$?
    # Uvicorn can re-raise SIGTERM after completing graceful shutdown.
    if (( status != 0 && status != 143 )); then
        echo "Service $pid exited with status $status. See $log." >&2
        failed=1
    fi
    if grep -Eq -e '(Process|Subprocess) manager: force killing remaining process' \
        -e 'DP server .* did not exit within .*; force killing' "$log"; then
        echo "Service $pid forced worker shutdown. See $log." >&2
        failed=1
    fi
    return "$failed"
}

cleanup() {
    local status=$? failed=0 i
    trap - EXIT
    trap '' INT TERM USR1 HUP
    if [[ -n "$client_pid" ]]; then
        # The client can still be starting its session when the signal arrives.
        pkill -TERM -s "$client_pid" || kill -TERM "$client_pid" 2>/dev/null || true
        if ! wait_for_session_exit "$client_pid" "$((SECONDS + client_exit_timeout))"; then
            pkill -KILL -s "$client_pid" || true
        fi
        wait "$client_pid" 2>/dev/null || true
    fi
    # Drain the proxy first, then stop PD before the encoder, even on partial startup.
    for ((i=${#pids[@]} - 1; i >= 0; --i)); do
        stop_service "${pids[i]}" "${logs[i]}" || failed=1
    done
    rm -rf -- "$run_dir" || failed=1
    if (( status != 0 )); then exit "$status"; fi
    exit "$failed"
}
trap cleanup EXIT
trap 'exit 129' HUP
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
logs=("$LOG_PATH/encoder_$stamp.log" "$LOG_PATH/pd_$stamp.log" "$LOG_PATH/proxy_$stamp.log")
common=(--host 127.0.0.1 --enforce-eager --shutdown-timeout "$shutdown_timeout" --enable-request-id-headers
        --max-model-len 8192 --max-num-batched-tokens 8192 --max-num-seqs 4 --limit-mm-per-prompt '{"image":2,"video":0}')
ASCEND_RT_VISIBLE_DEVICES="$CARD_E" setsid vllm serve "$MODEL" "${common[@]}" \
    --port "$ENCODE_PORT" --mm-encoder-only --gpu-memory-utilization 0.35 --no-enable-prefix-caching \
    --ec-transfer-config "$(ec_config ec_producer)" >"${logs[0]}" 2>&1 &
pids+=($!)
wait_for_server "$ENCODE_PORT" "${pids[0]}"
ASCEND_RT_VISIBLE_DEVICES="$CARD_PD" setsid vllm serve "$MODEL" "${common[@]}" \
    --port "$PREFILL_DECODE_PORT" --gpu-memory-utilization 0.75 \
    --ec-transfer-config "$(ec_config ec_consumer)" >"${logs[1]}" 2>&1 &
pids+=($!)
wait_for_server "$PREFILL_DECODE_PORT" "${pids[1]}"

setsid python "$script_dir/disagg_epd_proxy.py" --host 127.0.0.1 --port "$PROXY_PORT" \
    --encode-servers-urls "http://127.0.0.1:$ENCODE_PORT" --prefill-servers-urls disable \
    --decode-servers-urls "http://127.0.0.1:$PREFILL_DECODE_PORT" --shutdown-drain-seconds "$shutdown_timeout" \
    >"${logs[2]}" 2>&1 &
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
run_client curl -fsS --max-time "$TIMEOUT_SECONDS" "http://127.0.0.1:$PROXY_PORT/v1/chat/completions" \
    -H "Content-Type: application/json" --data-binary "@$run_dir/request.json"

run_client vllm bench serve --model "$MODEL" --backend openai-chat --endpoint /v1/chat/completions \
    --dataset-name random-mm --random-mm-base-items-per-request 1 --random-mm-limit-mm-per-prompt '{"image":1,"video":0}' \
    --seed 0 --num-prompts "$NUM_PROMPTS" --port "$PROXY_PORT" \
    --save-result --result-dir "$run_dir" --result-filename bench.json

# vLLM can exit successfully even when individual benchmark requests failed.
python - "$run_dir/bench.json" "$NUM_PROMPTS" <<'PY'
import json
import sys

with open(sys.argv[1], encoding="utf-8") as result:
    data = json.load(result)
expected = int(sys.argv[2])
if expected <= 0 or data["completed"] != expected or data["failed"] != 0:
    sys.exit(f"Benchmark completed {data['completed']}/{expected} requests with {data['failed']} failures.")
PY
