# Check D2RH on two A2 devices

Use two idle 910B3 devices on one host, a local Qwen3-0.6B checkpoint,
CANN 9.2.1 and the Ascend build of Mooncake 0.3.13. Activate the same
vLLM and vLLM Ascend environment for both services. Install the
batch-invariant operators and Python `requests` package. The optional
image check also requires Pillow. Run the Bash block below from the
repository root with `MODEL` set to the checkpoint path.

Reserve ports 19720, 19721, 33720
and 34720, plus D's control ports 38100 and 38200. Change device IDs
6 and 7 if needed. For a second deployment on the same host, choose
distinct HTTP and KV ports and set `d2rh_zmq_port` and
`d2rh_scheduler_ready_port` in D's `kv_connector_extra_config` to unused
ports such as 39100 and 39200. A binding failure can cause local prefill
even when the HTTP response is correct.

```bash
(
set -eo pipefail
test -d "$MODEL"
out=$(mktemp -d)
echo "D2RH logs in $out"
export ASCEND_LOCAL_COMM_RES='{"version":"1.2"}' ASCEND_BUFFER_POOL=4:8 ASCEND_AUTO_CONNECT=0
unset ASCEND_USE_ASYNC_TRANSFER HCCL_INTRA_ROCE_ENABLE
export VLLM_BATCH_INVARIANT=1 VLLM_MOONCAKE_ABORT_REQUEST_TIMEOUT=12
export TORCH_DEVICE_BACKEND_AUTOLOAD=0 PYTHONHASHSEED=0 OMP_NUM_THREADS=4 NO_PROXY=127.0.0.1
pids=()
stop() {
    local rc=$? pid code
    trap - EXIT
    for pid in "${pids[@]}"; do
        kill -TERM "$pid" 2>/dev/null || true
        code=0
        wait "$pid" || code=$?
        if (( code != 0 && code != 143 )); then rc=1; fi
    done
    exit "$rc"
}
trap stop EXIT
launch() {
    local cfg
    cfg=$(printf '{"kv_connector":"MooncakeD2RHConnectorV1","kv_role":"%s","kv_port":"%s","engine_id":"%s",
        "kv_connector_extra_config":{"use_ascend_direct":true,"prefill":{"tp_size":1,"dp_size":1},
        "decode":{"tp_size":1,"dp_size":1}}}' "$3" "$4" "$5")
    ASCEND_RT_VISIBLE_DEVICES="$1" vllm serve "$MODEL" --host 127.0.0.1 --port "$2" --served-model-name d2rh \
        --enable-request-id-headers --enforce-eager --no-enable-prefix-caching --shutdown-timeout 65 \
        --num-gpu-blocks-override 64 --max-model-len 2048 --max-num-batched-tokens 2048 --max-num-seqs 8 \
        --gpu-memory-utilization 0.3 --additional-config '{"ascend_compilation_config":{"fuse_norm_quant":false}}' \
        --kv-transfer-config "$cfg" >"$out/$2.log" 2>&1 &
    pids=("$!" "${pids[@]}")
}
launch 6 19720 kv_producer 33720 prefill
launch 7 19721 kv_consumer 34720 decode
for port in 19720 19721; do
    curl -fsS --retry 120 --retry-delay 2 --retry-connrefused "http://127.0.0.1:$port/health"
done
python - <<'PY'
import time
from concurrent.futures import ThreadPoolExecutor

import requests


def payload(content):
    return {
        "model": "d2rh",
        "temperature": 0,
        "seed": 42,
        "max_tokens": 12,
        "return_token_ids": True,
        "messages": [{"role": "user", "content": content}],
    }


def send(port, key, data):
    with requests.post(
        f"http://127.0.0.1:{port}/v1/chat/completions",
        json=data,
        headers={"x-request-id": key},
        timeout=(5, 75),
    ) as response:
        response.raise_for_status()
        return response.json()


def decode(key, data):
    reply = send(19721, key, data)
    choice = reply["choices"][0]
    assert choice["token_ids"] and choice["finish_reason"] in ("stop", "length")
    return choice["message"]["content"], choice["token_ids"], choice["finish_reason"], reply["usage"]["prompt_tokens"]


def prefill(key):
    data = prompts[key]
    params = dict(do_remote_decode=True, do_remote_prefill=False)
    result = send(19720, key, dict(data, max_tokens=1, kv_transfer_params=params))
    kv = result["kv_transfer_params"]
    assert any(kv["remote_block_ids"])
    print(key, kv["remote_request_id"], kv["remote_block_ids"])
    return dict(data, kv_transfer_params=kv)


prompts = {}
for key in ("China", "France", "Germany", "Japan"):
    question = f"Name the capital of {key}. Only give the city name."
    prompts[key] = dict(payload(question), chat_template_kwargs={"enable_thinking": False})
refs = {k: decode("local-" + k, v) for k, v in prompts.items()}
assert decode("China", prefill("China")) == refs["China"]
late = prefill("France")
time.sleep(14)
fresh = prefill("Germany")
with ThreadPoolExecutor(2) as pool:
    results = pool.map(decode, ["France", "Germany"], [late, fresh])
    assert list(results) == [refs["France"], refs["Germany"]]
assert decode("Japan", prefill("Japan")) == refs["Japan"]
PY
grep -E 'D2RH_HOST_CACHE|KV cache transfer for request|EXPIRED|prefilling locally' "$out/19721.log"
)
```

Check D's log against the printed P request IDs. For China, Germany and
Japan, look for a `D2RH_HOST_CACHE` record with the local request ID and
a `KV cache transfer` record with the matching P ID and positive `bytes`.
Only France should log `EXPIRED` and local prefill. Matching output alone
cannot distinguish a copy from local recomputation.

To check short images, set `MODEL` to Qwen2.5-VL-3B-Instruct. In `launch`,
use `--dtype bfloat16 --gpu-memory-utilization 0.45 --limit-mm-per-prompt '{"image":2,"video":0}'`.
Replace the Python block from `prompts = {}` through the Japan assertion with
the following sequential and concurrent checks.

```python
import base64
import io

from PIL import Image


def color_prompt(color):
    buf = io.BytesIO()
    Image.new("RGB", (224, 224), color).save(buf, format="PNG")
    url = "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()
    return payload([
        {"type": "image_url", "image_url": {"url": url}},
        {"type": "text", "text": "Name the solid color of this image. Answer with one word."},
    ])


colors = ("red", "blue", "green", "yellow")
prompts = {f"color-{i}": color_prompt(color) for i, color in enumerate(colors * 2)}


def compare(i):
    key = f"color-{i}"
    ref = decode("local-" + key, prompts[key])
    assert 0 < ref[-1] < 128 and decode(key, prefill(key)) == ref
    return ref


refs = [compare(i) for i in range(4)]
assert len({row[0] for row in refs}) == 4
with ThreadPoolExecutor(4) as pool:
    assert list(pool.map(compare, range(4, 8))) == refs
```

Expect eight D2RH host cache records with `hits=0 misses=1`. Each image fits
in a partial block whose token IDs alone cannot distinguish its color.
