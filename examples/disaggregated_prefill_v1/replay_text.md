# Text controls for the EPD replay

## Ordinary P + D

Use the same environment as the [EPD replay](../disaggregated_encoder/replay_pull.md)
and two idle devices. This checks MooncakeConnectorV1 without an encoder, an EC config
or a proxy. The D server first answers locally, then receives P's remote blocks for
three concurrent requests. Compare the text, completion token IDs, finish reason,
usage and the increase in external cache hits. Run from the repository root.

```bash
bash -s -- /path/to/Qwen3-0.6B 0 1 <<'BASH'
set -euo pipefail
export MODEL="$1" TORCH_DEVICE_BACKEND_AUTOLOAD=0 VLLM_BATCH_INVARIANT=1
test -d "$MODEL"
export OMP_NUM_THREADS=4 PYTHONHASHSEED=0 HF_HUB_OFFLINE=1
export NO_PROXY=127.0.0.1,localhost no_proxy=127.0.0.1,localhost
out=$(mktemp -d "$PWD/ordinary.XXXXXXXX")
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
    if grep -E 'force killing|sending SIGKILL count=[1-9]|malloc\(\):|507899|unregistration failed|unmapHandles|^Process EngineCore:|resource_tracker:|did not drain|EngineDeadError' "$out"/*.log; then
        rc=1
    fi
    exit "$rc"
}
trap stop_control EXIT
trap 'exit 130' INT
trap 'exit 143' TERM
export VLLM_MOONCAKE_ABORT_REQUEST_TIMEOUT=12
common=(serve "$MODEL" --served-model-name t3-vl --enable-request-id-headers --no-enable-prefix-caching --host 127.0.0.1 --enforce-eager --shutdown-timeout 65
        --num-gpu-blocks-override 64 --max-model-len 2048 --max-num-batched-tokens 2048 --max-num-seqs 8
        --gpu-memory-utilization 0.3 --additional-config '{"ascend_compilation_config":{"fuse_norm_quant":false}}')
config() {
    printf '{"kv_connector":"MooncakeConnectorV1","kv_role":"%s","kv_port":"%s","engine_id":"%s",
    "kv_connector_extra_config":{"prefill":{"tp_size":1,"dp_size":1},
    "decode":{"tp_size":1,"dp_size":1}}}' "$@"
}
ASCEND_RT_VISIBLE_DEVICES="$2" VLLM_LOGGING_LEVEL=DEBUG vllm "${common[@]}" --port 19710 \
    --kv-transfer-config "$(config kv_producer 33720 t3text0)" >"$out/p.log" 2>&1 &
pids+=("$!")
ASCEND_RT_VISIBLE_DEVICES="$3" vllm "${common[@]}" --port 19711 \
    --kv-transfer-config "$(config kv_consumer 34720 t3text1)" >"$out/d.log" 2>&1 &
pids+=("$!")
ready() {
    local deadline=$((SECONDS + 1200))
    until curl -fs --max-time 3 "http://127.0.0.1:$1/$2" >/dev/null; do
        for pid in "${pids[@]}"; do kill -0 "$pid" 2>/dev/null || return 1; done
        if (( SECONDS >= deadline )); then return 1; fi
        sleep 1
    done
}
for port in 19710 19711; do ready "$port" health; done
python - <<'PY'
import requests
from concurrent.futures import ThreadPoolExecutor
from prometheus_client.parser import text_string_to_metric_families
from examples.disaggregated_encoder.replay_pull import payload, post

def send(port, data, key):
    with post(port, data, key) as response:
        response.raise_for_status()
        return response.json()

def fingerprint(row):
    choice = row["choices"][0]
    assert choice["token_ids"] and choice["finish_reason"] in ("stop", "length")
    return choice["message"]["content"], choice["token_ids"], choice["finish_reason"], row["usage"]

def hits():
    stats = requests.get("http://127.0.0.1:19711/metrics", timeout=10)
    stats.raise_for_status()
    return sum(s.value for f in text_string_to_metric_families(stats.text) for s in f.samples
               if s.name == "vllm:external_prefix_cache_hits_total")

requests_by_id = {}
for topic in ("China", "Germany", "Japan"):
    body = dict(payload(5), return_token_ids=True, chat_template_kwargs={"enable_thinking": False})
    body["messages"][0]["content"] = f"Name the capital of {topic}. Only give the city name."
    requests_by_id[topic] = body
refs = {k: fingerprint(send(19711, v, "local-" + k)) for k, v in requests_by_id.items()}

def compare(key):
    data = requests_by_id[key]
    opts = dict(do_remote_decode=True, do_remote_prefill=False)
    kv = send(19710, dict(data, max_tokens=1, kv_transfer_params=opts), key)["kv_transfer_params"]
    assert any(kv["remote_block_ids"])
    assert fingerprint(send(19711, dict(data, kv_transfer_params=kv), key)) == refs[key]
    return kv["remote_request_id"]

before = hits()
with ThreadPoolExecutor(3) as pool:
    ids = list(pool.map(compare, refs))
assert len(set(ids)) == len(refs)
tokens = hits() - before
print(ids, tokens)
assert tokens == sum(ref[-1]["prompt_tokens"] for ref in refs.values()) > 0
PY
BASH
```

## Standalone MRV2 text control

Set the interpreter paths for the baseline and candidate Ascend plugins. Use identical pinned vLLM,
batch-invariant operators and Qwen3-0.6B weights. Run outside both checkouts with `requests` installed,
port 19651 free and one idle NPU. The launch order is baseline, candidate, candidate, baseline.

This compact replay uses the first baseline responses as its reference and omits host sampling.
Each start warms up with eight prompts repeated twice in JSON and again in streaming mode, then
runs four rounds of 64 streams at concurrency four. TTFT ends at the first nonempty content delta.

```bash
export ASCEND_RT_VISIBLE_DEVICES=0 VLLM_BATCH_INVARIANT=1 OMP_NUM_THREADS=4 PYTHONHASHSEED=0
export NO_PROXY=127.0.0.1,localhost no_proxy=127.0.0.1,localhost
python - .venv-base/bin/python .venv-candidate/bin/python <<'PY'
import json, subprocess, sys, time
from concurrent.futures import ThreadPoolExecutor
from contextlib import suppress
from statistics import median
import requests

prompts = [
    "What is the capital of France? Answer with the city name only.", "Calculate 7 times 8. Answer with the number only.",
    "用一句话描述蓝色的大海。", "Write a Python function that adds two integers.",
    "Name three primary colors, separated by commas.", "Explain why a cache helps model inference in one sentence.",
    "Translate into English: 今天阳光很好。",
    "Summarize in one sentence: " + "The tokenizer splits each sentence into smaller tokens. " * 30,
]
url = "http://127.0.0.1:19651"
args = """serve Qwen/Qwen3-0.6B --served-model-name t3-vl --host 127.0.0.1 --port 19651
--enforce-eager --shutdown-timeout 30 --dtype bfloat16 --max-model-len 4096 --max-num-batched-tokens 4096
--max-num-seqs 4 --gpu-memory-utilization 0.45 --enable-request-id-headers --no-enable-prefix-caching
--no-async-scheduling --additional-config {"ascend_compilation_config":{"fuse_norm_quant":false}}""".split()

def request(i, phase):
    start, stream = time.perf_counter(), phase != "accuracy"
    ident = f"text-{trial}-{phase}-{i}"
    body = dict(model="t3-vl", temperature=0, seed=42, max_tokens=32, stream=stream,
                chat_template_kwargs=dict(enable_thinking=False), messages=[dict(role="user", content=prompts[i % 8])])
    body.update({"stream_options": {"include_usage": True}} if stream else {"return_token_ids": True})
    text, done, first, finish, ids, usage = "", False, None, None, None, None
    with requests.post(url + "/v1/chat/completions", json=body, stream=stream,
                       headers={"x-request-id": ident}, timeout=(5, 75)) as r:
        r.raise_for_status()
        events = (s[6:] for s in r.iter_lines(chunk_size=1) if s.startswith(b"data: ")) if stream else [r.content]
        for line in events:
            assert not done
            if line == b"[DONE]":
                done = True
                continue
            event = json.loads(line)
            assert event["id"] == "chatcmpl-" + ident
            usage = event.get("usage") or usage
            for c in event["choices"]:
                part = c["delta" if stream else "message"].get("content") or ""
                if part and first is None:
                    first = time.perf_counter() - start
                text += part
                finish = c.get("finish_reason") or finish
                ids = c.get("token_ids")
    assert first and finish and usage and (done if stream else ids)
    return (text, finish, usage["prompt_tokens"], usage["completion_tokens"]), ids, first, time.perf_counter() - start

rounds, reference = [[], []], None
for trial, side in enumerate([0, 1, 1, 0]):
    server = subprocess.Popen([sys.argv[1 + side], "-m", "vllm.entrypoints.cli.main", *args])
    try:
        for _ in range(600):
            assert server.poll() is None, f"Server exited during start {trial}"
            with suppress(requests.RequestException):
                if requests.get(url + "/health", timeout=1).status_code == 200:
                    break
            time.sleep(2)
        else:
            raise TimeoutError("Server did not become healthy")
        for phase in ["accuracy", "warmup", 0, 1, 2, 3]:
            start = time.perf_counter()
            with ThreadPoolExecutor(max_workers=4) as pool:
                rows = list(pool.map(lambda i: request(i, phase), range(16 if isinstance(phase, str) else 64)))
            wall = time.perf_counter() - start
            reference = reference or rows
            fields = 2 if phase == "accuracy" else 1
            assert all(r[:fields] == reference[i % 16][:fields] for i, r in enumerate(rows)), (trial, phase)
            if isinstance(phase, int):
                rounds[side].append([64 / wall, sum(r[0][3] for r in rows) / wall,
                                     1000 * median(r[2] for r in rows), 1000 * median(r[3] for r in rows)])
    finally:
        server.terminate()
        server.wait(timeout=120)

print("Metric | baseline median | candidate median | change")
for key, a, b in zip(["req/s", "output tok/s", "TTFT p50 ms", "latency p50 ms"],
                     *[map(median, zip(*group)) for group in rounds]):
    print(f"{key} | {a:.4f} | {b:.4f} | {100 * (b / a - 1):+.2f}%")
PY
```
