# Replay the four Qwen2.5-VL-3B topologies

This reproduces the 16-prompt streaming table in the
[EPD regression report](../../docs/source/developer_guide/Design_Documents/epd_disaggregation.md#regression-results).

## Run on one host

Use five idle NPUs, a local Qwen2.5-VL-3B-Instruct checkpoint and the same
vLLM and Ascend revisions for all services. The reference host used
910B3 and CANN 9.2.1. Install the Ascend build of Mooncake, the batch-invariant
operators, `requests`, `Pillow`, `prometheus-client` and `regex`. Check that
`vllm`, `python`, `curl` and `npu-smi` are available in that environment.
Reserve the HTTP ports below and KV ports 32700 and 32800. Keep other traffic
off these services for the entire comparison.

### Torch 2.13 binding on A2

The aarch64 replay used the installed 910B 2.0.0 device operators from
`csrc/build_batch_invariant_ops.sh`. If the Python binding needs rebuilding,
use the same archive in an isolated directory. Torch 2.13 removed the named
tensor APIs used by its two matrix wrappers. With CANN active, GCC 13 and
the serving Python environment selected, run this once in the replay shell.

```bash
build=$(mktemp -d)
(
    set -e
    cd "$build"
    url=https://vllm-ascend.obs.cn-north-4.myhuaweicloud.com/vllm-ascend
    curl -fsSL "$url/batch_invariant-torch_ops_extension-2.0.0.zip" -o torch.zip
    echo '88c0a69d5a9487ccc54bc71ef4e3581756098f47d87188da52c299e792ab76c2  torch.zip' | sha256sum -c -
    python -m zipfile -e torch.zip .
    cd torch_ops_extension/batch_invariant_ops
    sed -i '/at::namedinference::/d; /at::NoNamesGuard guard;/d' csrc/npu_{mm,matmul}_batch_invariant.cpp
    CFLAGS=-g0 CXXFLAGS=-g0 MAX_JOBS=12 python setup.py bdist_wheel
    python -m pip install --no-deps --target "$build/site" dist/*.whl
)
export PYTHONPATH="$build/site${PYTHONPATH:+:$PYTHONPATH}"
```

### Launch and compare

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
each to exit. It checks the logs for forced termination, failed KV cleanup
and allocator errors even when the parent exits successfully. Each engine
has a 30-second vLLM shutdown allowance.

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
export VLLM_MOONCAKE_ABORT_REQUEST_TIMEOUT=30
host=http://127.0.0.1
pids=()
logs=()

stop_replay() {
    local status=$? i pid code
    local failure='force killing|unregistration failed|threads must stop before unregistering'
    failure+='|sending SIGKILL count=[1-9][0-9]*'
    failure+='|Timed out stopping Mooncake KV sender|Mooncake KV receiver did not drain'
    failure+='|AclrtUnmapMem.*507899|Resource_Busy\(EL0005\)|malloc\(\): .*corrupted'
    failure+='|corrupted double-linked list|double free or corruption'
    trap - EXIT
    trap '' HUP INT TERM
    for ((i=${#pids[@]}-1; i>=0; --i)); do
        pid=${pids[i]}
        kill -TERM "$pid" 2>/dev/null || true
        code=0
        wait "$pid" || code=$?
        if (( code != 0 && code != 143 )) || grep -Eq "$failure" "${logs[i]}"; then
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
       --no-enable-prefix-caching --additional-config '{"ascend_compilation_config":{"fuse_norm_quant":false},
       "runtime_config":{"ascend_log":{"debug":["vllm_ascend.patch.platform.patch_example_connector"]}}}')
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

python -m examples.disaggregated_encoder.replay_pull "$out/results" --kv-logs "$out" --check-recovery
cat "$out/results/serving-summary.json"
BASH
```

Review the logs and confirm the workers exited before reclaiming the dedicated
EC directory. The block leaves the files in place for inspection. With these
services already running, repeat just the client workload with a fresh output
directory and omit `--kv-logs`. Reusing logs would duplicate request IDs.

## Interpret the run

The client first checks a direct two-image E → P → D handoff against the
standalone model. This checks the returned handles and KV parameters. It
does not trace which EC files P opened. For each row of the table, four
threads send 16 non-streaming requests and then replay them in streaming
mode. The inputs include two text-only prompts, twelve single-image prompts
and two image pairs. Each generated 224 × 224 PNG has an indexed pixel.
Each row uses temperature 0, seed 42 and at most 12 output tokens.
The accuracy round primes the same images used for streaming. Report the
streaming numbers as warm-cache results.

`--check-recovery` repeats each split topology with new images and its own
standalone reference. See `results/cold/` for the 48 comparisons, EC file
hashes and consumer DEBUG records. If cleanup removes a file before its size
can be read, `ec_bytes` is `null`. The 16 new hashes must still match the
consumer's load records. The client then delays one handoff beyond
the 30-second reservation, consumes another and tries both again. Expect two
HTTP 500 responses and two rejected pull IDs before a new request succeeds.
Omit the flag for the warm comparison alone.

The comparison requires exact text, finish reason and token counts on all
128 responses, plus exact non-streaming completion token IDs. Each streamed event
must carry the expected request ID and each stream must end once. The proxy
stage counts require exactly the expected number of successful attempts and
no new errors, even if a connection fails after `[DONE]`. Both three-stage
rows must increase the decoder's external KV hit counter.

With `--kv-logs`, the client also checks the single-rank Mooncake INFO logs
for all 64 three-stage requests. Each external request ID must have one P
block reservation and one successful D transfer with the same full internal
P ID, including its random suffix. D's local ID must match the same external
request after removing its own suffix. Missing, duplicate or mismatched records
and any logged expiry of a replay reservation fail the run. Keep Mooncake's
P reservation timeout above the full D queue and transfer time.
`results/kv-handoffs.json` records the block count, transfer time and KV bytes
per request. The byte count sums the lengths submitted to Mooncake and excludes
transport overhead. A missing or zero byte count or a rejected
acknowledgement fails the replay.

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

### HTTP body bytes

Each topology in `serving-summary.json` has an `http_body_bytes` entry for
the 16 successful streaming requests. `client` covers the client connection
to the standalone server or proxy. `encode`, `prefill` and `decode` cover the
proxy's connections to the active stages. For E+PD, `decode` covers PD and
`prefill` is absent. Each link reports `request` and `response` bytes.
`total` sums both directions across those links, counting each hop once.

To verify the result, sum the client values in `*-stream.json` and subtract
the before values of `epd_stage_http_body_bytes_total` from the after values
for each stage and direction in `*-metrics-*.txt`. The JSON POST size comes
from the outgoing Content-Length. Response sizes include the decoded HTTP
body, with SSE framing and original line endings. The replay requires both
counters to increase at each active stage. The decoder response total must
match the bytes received by the client because this proxy forwards the
complete SSE events unchanged.

These application counters exclude HTTP headers, transfer coding, filesystem
EC traffic and the Mooncake data plane. See the [ordinary PD and MRV2
controls](../disaggregated_prefill_v1/replay_text.md) for the text-only comparisons.
