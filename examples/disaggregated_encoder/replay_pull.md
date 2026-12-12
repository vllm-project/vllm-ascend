# Replay the four Qwen2.5-VL-3B topologies

This reproduces the 16-prompt streaming table in the
[EPD design document](../../docs/source/developer_guide/Design_Documents/epd_disaggregation.md#hardware-validation).
The separate 12-request `vllm bench serve` measurement uses a different workload.

## Run on one host

Use five idle NPUs, a local Qwen2.5-VL-3B-Instruct checkpoint and the same
vLLM 0.34 and Ascend environment for all services. The original host used
910B3 and CANN 9.2.1. Install the Ascend build of Mooncake, the batch-invariant
operators, `requests`, `Pillow`, `prometheus-client` and `regex`. Check that
`vllm`, `python`, `curl` and `npu-smi` are available in that environment.
Reserve the HTTP ports below and KV ports 32700 and 32800. Keep other traffic
off these services for the entire comparison.

| Client endpoint | Route | Encoder dispatch |
| --- | --- | --- |
| 19230 | Standalone | In process |
| 19235 | E 19231 → PD 19232 | Single |
| 19236 | E 19231 → P 19233 → D 19234 | Single |
| 19238 | E 19231 → P 19233 → D 19234 | One child per image |

Run this block from the repository root with Bash. Replace the model directory
and the five allocated device IDs in standalone, E, PD, P, D order. The block
creates a new directory for logs, EC files and results. It checks each
`/health` endpoint before proceeding. On success, failure or interruption it
sends SIGTERM to the processes it launched in reverse order and waits for
each to exit. The 30-second vLLM shutdown allowance is an addition to the
historical launch settings.

```bash
bash -s -- /path/to/Qwen2.5-VL-3B-Instruct 0 1 2 3 4 <<'BASH'
set -euo pipefail
model=$1
test -d "$model"
out=$(mktemp -d "$PWD/epd-replay.XXXXXXXX")
echo "Replay directory: $out"
mkdir "$out/ec"
export TORCH_DEVICE_BACKEND_AUTOLOAD=0 VLLM_BATCH_INVARIANT=1 HF_HUB_OFFLINE=1
export PYTHONHASHSEED=0 OMP_NUM_THREADS=4 TOKENIZERS_PARALLELISM=false
export NO_PROXY=127.0.0.1,localhost no_proxy=127.0.0.1,localhost
host=http://127.0.0.1
pids=()
logs=()

stop_replay() {
    local status=$? i pid code
    trap - EXIT
    trap '' HUP INT TERM
    for ((i=${#pids[@]}-1; i>=0; --i)); do
        pid=${pids[i]}
        kill -TERM "$pid" 2>/dev/null || true
        code=0
        wait "$pid" || code=$?
        if (( code != 0 && code != 143 )) || grep -q 'force killing' "${logs[i]}"; then
            echo "Check shutdown of $pid in ${logs[i]} (exit $code)" >&2
            status=1
        fi
    done
    exit "$status"
}
trap stop_replay EXIT
trap 'exit 129' HUP
trap 'exit 130' INT
trap 'exit 143' TERM

launch_replay() {
    local port=$1 log="$out/$1.log" deadline=$((SECONDS + 1200)) pid
    shift
    "$@" --host 127.0.0.1 --port "$port" >"$log" 2>&1 &
    pid=$!
    pids+=("$pid")
    logs+=("$log")
    while kill -0 "$pid" 2>/dev/null && (( SECONDS < deadline )); do
        if curl -fs --max-time 5 "$host:$port/health" >/dev/null; then
            echo "Ready: $port (pid $pid)"
            return 0
        fi
        sleep 1
    done
    echo "Startup failed on $port; see $log" >&2
    return 1
}

ec_config() {
    python -c 'import json, sys; print(json.dumps({"ec_connector":"ECExampleConnector","ec_role":sys.argv[1],
        "ec_connector_extra_config":{"shared_storage_path":sys.argv[2]}}))' "$1" "$out/ec"
}
kv_config() {
    printf '{"kv_connector":"MooncakeConnectorV1","kv_role":"%s","kv_port":%s,"engine_id":"%s","kv_connector_extra_config":{"prefill":{"tp_size":1,"dp_size":1},"decode":{"tp_size":1,"dp_size":1}}}' "$1" "$2" "$3"
}
serve=(vllm serve "$model" --served-model-name t3-vl --enforce-eager --dtype bfloat16
       --shutdown-timeout 30 --max-num-seqs 4 --max-model-len 4096 --max-num-batched-tokens 4096
       --limit-mm-per-prompt '{"image":2,"video":0}' --enable-request-id-headers
       --no-enable-prefix-caching --additional-config '{"ascend_compilation_config":{"fuse_norm_quant":false}}')
launch_replay 19230 env ASCEND_RT_VISIBLE_DEVICES="$2" "${serve[@]}" --gpu-memory-utilization 0.45
launch_replay 19231 env ASCEND_RT_VISIBLE_DEVICES="$3" "${serve[@]}" --gpu-memory-utilization 0.30 \
    --mm-encoder-only --ec-transfer-config "$(ec_config ec_producer)"
launch_replay 19232 env ASCEND_RT_VISIBLE_DEVICES="$4" "${serve[@]}" --gpu-memory-utilization 0.45 \
    --ec-transfer-config "$(ec_config ec_consumer)"
launch_replay 19233 env ASCEND_RT_VISIBLE_DEVICES="$5" "${serve[@]}" --gpu-memory-utilization 0.45 \
    --ec-transfer-config "$(ec_config ec_consumer)" --kv-transfer-config "$(kv_config kv_producer 32700 t3p)"
launch_replay 19234 env ASCEND_RT_VISIBLE_DEVICES="$6" "${serve[@]}" --gpu-memory-utilization 0.45 \
    --kv-transfer-config "$(kv_config kv_consumer 32800 t3d)"

proxy=(python examples/disaggregated_encoder/disagg_epd_proxy.py --encode-servers-urls "$host:19231"
       --encode-timeout-seconds 45 --prefill-timeout-seconds 45 --decode-timeout-seconds 60
       --shutdown-drain-seconds 3)
launch_replay 19235 "${proxy[@]}" --prefill-servers-urls disable \
    --decode-servers-urls "$host:19232" --encoder-dispatch-mode single
launch_replay 19236 "${proxy[@]}" --prefill-servers-urls "$host:19233" \
    --decode-servers-urls "$host:19234" --encoder-dispatch-mode single
launch_replay 19238 "${proxy[@]}" --prefill-servers-urls "$host:19233" \
    --decode-servers-urls "$host:19234" --encoder-dispatch-mode fanout

python -m examples.disaggregated_encoder.replay_pull "$out/results"
cat "$out/results/serving-summary.json"
BASH
```

Review the logs and confirm the workers exited before reclaiming the dedicated
EC directory. The block leaves the files in place for inspection. With these
services already running, use the same Python command with a fresh output
directory to repeat just the client workload.

## Interpret the run

The client first checks a direct two-image E → P → D handoff against the
standalone model. This checks the returned handles and KV parameters. It
does not trace which EC files P opened. For each row of the table, four
threads send 16 non-streaming requests and then replay them in streaming
mode. The inputs include two text-only prompts, twelve single-image prompts
and two image pairs. Each generated 224 × 224 PNG has an indexed pixel.
Each row uses temperature 0, seed 42 and at most 12 output tokens.

The comparison requires exact text, finish reason and token counts on all
128 responses, plus exact non-streaming completion IDs. Each streamed event
must carry the expected request ID and each stream must end once. The proxy
stage counts assume no retries. Both three-stage rows must increase the
decoder's external KV hit counter. This aggregate counter does not prove
that every request consumed remote KV.

- `results/serving-summary.json` reports streaming requests and output tokens
  per second. TTFT starts before payload generation and ends at the first
  nonempty content delta. P50 and P99 use nearest rank.
- `*-accuracy.json` and `*-stream.json` retain individual results. Prometheus
  snapshots bracket only the streaming round. Proxy stage means use the
  increase in duration sum divided by the increase in attempt count. Stage
  percentiles are histogram bucket bounds.
- `*-hbm.txt` contains `npu-smi info` after each round. Match process IDs to
  the server logs for sampled process memory including reserved KV space.
  These samples cannot establish peak HBM usage.
- Historical HTTP bytes counted IPv4 loopback TCP payload once per packet
  on the active proxy and service ports during streaming. That measurement
  excluded the Mooncake KV data plane and filesystem EC traffic. This replay
  omits packet capture and does not report network bytes.
