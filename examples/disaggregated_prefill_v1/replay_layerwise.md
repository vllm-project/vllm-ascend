# Layerwise PD text regression

Compare a single Qwen3-0.6B instance with a layerwise P+D pair on a
single Ascend host. Use the same vLLM environment, model directory
and tokenizer for all three processes. From the repository root, replace
the model path and the P, D and single device IDs. Leave ports 19400–19407,
33400 and 33500 free. The proxy listens on 19403. Its four workers reserve
19404–19407 for callbacks. Launch any additional proxy outside that range.
The command saves responses, per-service logs and
decoder metrics in a fresh directory. It stops only the processes it starts.

The check compares generated text, token IDs, finish reasons and usage for
five prompts. It also checks that every prompt token came from P and that the
`cmpl-<UUID>` IDs in the send and receive logs match each response exactly once.
Run against fresh servers with no other requests so the cache counters and logs
cover only this test.

```bash
bash -s -- /path/to/Qwen3-0.6B 5 6 7 <<'BASH'
set -euo pipefail
export MODEL="$1" TORCH_DEVICE_BACKEND_AUTOLOAD=0 VLLM_BATCH_INVARIANT=1
test -d "$MODEL"
export OMP_NUM_THREADS=4 PYTHONHASHSEED=0 HF_HUB_OFFLINE=1
export NO_PROXY=127.0.0.1,localhost no_proxy=127.0.0.1,localhost
out=$(mktemp -d "$PWD/pd-control.XXXXXXXX")
echo "$out"
pids=()
stop_control() {
    local rc=$? i code
    trap - EXIT
    for ((i=${#pids[@]}-1; i>=0; --i)); do
        kill -TERM "${pids[i]}" 2>/dev/null || true
        code=0
        wait "${pids[i]}" || code=$?
        if (( code != 0 && code != 143 )); then rc=1; fi
    done
    if grep -E 'force killing|sending SIGKILL count=[1-9]|malloc\(\):|507899|unregistration failed' "$out"/*.log; then
        rc=1
    fi
    exit "$rc"
}
trap stop_control EXIT
trap 'exit 130' INT
trap 'exit 143' TERM
common=(serve "$MODEL" --host 127.0.0.1 --enforce-eager --shutdown-timeout 30
        --max-model-len 2048 --max-num-batched-tokens 2048 --max-num-seqs 8
        --gpu-memory-utilization 0.3 --additional-config '{"ascend_compilation_config":{"fuse_norm_quant":false}}')
config() {
    printf '{"kv_connector":"MooncakeLayerwiseConnector","kv_role":"%s","kv_port":"%s","engine_id":"%s",
    "kv_connector_extra_config":{"use_ascend_direct":true,"prefill":{"tp_size":1,"dp_size":1},
    "decode":{"tp_size":1,"dp_size":1}}}' "$@"
}
ASCEND_RT_VISIBLE_DEVICES="$2" VLLM_LOGGING_LEVEL=DEBUG vllm "${common[@]}" --port 19400 \
    --kv-transfer-config "$(config kv_producer 33400 t3text0)" >"$out/p.log" 2>&1 &
pids+=("$!")
ASCEND_RT_VISIBLE_DEVICES="$3" vllm "${common[@]}" --port 19401 \
    --kv-transfer-config "$(config kv_consumer 33500 t3text1)" >"$out/d.log" 2>&1 &
pids+=("$!")
ASCEND_RT_VISIBLE_DEVICES="$4" vllm "${common[@]}" --port 19402 >"$out/single.log" 2>&1 &
pids+=("$!")
ready() {
    local deadline=$((SECONDS + 1200))
    until curl -fs --max-time 3 "http://127.0.0.1:$1/$2" >/dev/null; do
        for pid in "${pids[@]}"; do kill -0 "$pid" 2>/dev/null || return 1; done
        if (( SECONDS >= deadline )); then return 1; fi
        sleep 1
    done
}
for port in 19400 19401 19402; do ready "$port" health; done
python examples/disaggregated_prefill_v1/load_balance_proxy_layerwise_server_example.py \
    --host 127.0.0.1 --port 19403 --workers 4 --prefiller-hosts 127.0.0.1 --prefiller-ports 19400 \
    --decoder-hosts 127.0.0.1 --decoder-ports 19401 >"$out/proxy.log" 2>&1 &
pids+=("$!")
ready 19403 healthcheck
python - "$out" <<'PY'
import json
import os
import re
import sys
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import requests
from prometheus_client.parser import text_string_to_metric_families

out = Path(sys.argv[1])
prompts = ["The capital of France is", "Explain why a cache helps model inference.",
           "用一句话描述蓝色的大海。", "def add(a, b):\n    ",
           "Summarize the following paragraph. " + "The tokenizer splits each sentence into words. " * 80]

def send(port, prompt):
    body = dict(model=os.environ["MODEL"], prompt=prompt, seed=42, temperature=0,
                max_tokens=16, ignore_eos=True, return_token_ids=True)
    response = requests.post(f"http://127.0.0.1:{port}/v1/completions", json=body, timeout=90)
    response.raise_for_status()
    return response.json()

with ThreadPoolExecutor(max_workers=3) as pool:
    results = {p: list(pool.map(lambda prompt: send(p, prompt), prompts)) for p in (19402, 19403)}
(out / "responses.json").write_text(json.dumps(results))
for single, split in zip(results[19402], results[19403], strict=True):
    assert single["usage"] == split["usage"]
    for key in ("text", "token_ids", "finish_reason"):
        assert single["choices"][0][key] == split["choices"][0][key]
metrics = requests.get("http://127.0.0.1:19401/metrics", timeout=5)
metrics.raise_for_status()
(out / "metrics.txt").write_text(metrics.text)
hits = sum(s.value for family in text_string_to_metric_families(metrics.text)
           for s in family.samples if s.name == "vllm:external_prefix_cache_hits_total")
tokens = sum(row["usage"]["prompt_tokens"] for row in results[19403])
assert hits == tokens and hits > 0

def handoffs(log, marker):
    ids = Counter()
    for line in log.splitlines():
        if marker in line:
            ids.update(re.findall(r"cmpl-[0-9a-f]{8}-(?:[0-9a-f]{4}-){3}[0-9a-f]{12}", line))
    return ids

prefill = (out / "p.log").read_text(errors="replace")
decode = (out / "d.log").read_text(errors="replace")
ids = Counter(row["id"] for row in results[19403])
assert len(ids) == len(prompts)
assert ids == handoffs(prefill, "Sending transmitting signal b'done_sending_msg'")
assert ids == handoffs(decode, "Number of completed KV cache recv requests:")
transfers = re.findall(r"KV cache transfer task (\d+)KB", prefill)
assert transfers
print("5 matching requests, remote KV hits", hits,
      "transfers", len(transfers), "logged KiB", sum(map(int, transfers)))
PY
BASH
```
