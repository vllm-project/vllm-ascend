# EPD disaggregated deployment Guide

## Prerequisites

The EPD disaggregated technology accelerates model inference by decoupling the visual encoding computation and LLM computation stages. The EPD separation feature transfers encoder cache (EC) entries between E and P/PD nodes through the connector configured in `--ec-transfer-config`; vllm-ascend supports `ECExampleConnector`, `ECMooncakeConnector`, `ECCPUConnector`, and `ECMemcacheConnector`. For the connector matrix and the deployment overview, see the [Disaggregated Encoder user guide](../../docs/source/user_guide/feature_guide/epd_disaggregation.md).

Run the commands from this directory in a separate terminal per service.
Choose one topology and export the same paths in every terminal. Use an empty,
dedicated EC directory for each deployment. Wait for each service's health
check before starting the next stage.

For layerwise E+P+D, drain existing requests and deploy the same revision
on P, D and the proxy. The proxy must preserve the per-allocation
`layerwise_transfer_id` in the callback to P. Keep `../epd_layerwise_protocol.py`
alongside the example directories when copying the scripts.
With separate P and D, send inline media such as the `data:` URL below,
or use an immutable `file://` URL shared by all instances. Supply the data
even when reusing a UUID. A new P instance can have an empty processor cache.
HTTP(S) media URLs return 400 in this topology because independent downloads
can differ. Combined PD accepts stable HTTP(S) URLs.

- `MODEL_PATH`: local Qwen3-VL-8B-Instruct directory, identical on every E/P/D node.
- `EC_SHARED_STORAGE_PATH`: directory that the E node and the P/PD nodes can read and write; with `ECExampleConnector` it must be the same absolute path on all nodes.

```bash
export MODEL_PATH=/path/to/Qwen3-VL-8B-Instruct
export EC_SHARED_STORAGE_PATH=/path/visible/to/all/nodes/ec_cache
```

### Optional shared image files

The commands below use inline `data:` URLs and leave local file access
disabled in vLLM. To use `file://` images in a trusted deployment, place
`deployment.png` in a dedicated shared directory. Mount that directory
read-only at the same absolute path on the proxy and every model server.
These steps assume the mount point is `/srv/epd-images`.

1. Add `--allowed-local-media-path /srv/epd-images` to each `vllm serve`
   command for E, P and D, or for E and combined PD.
2. Add `--local-image-root /srv/epd-images` to the proxy command. The proxy
   reads image dimensions and forwards the URL unchanged.
3. In the inference example, skip the base64 step and use
   `"url": "file:///srv/epd-images/deployment.png"` in the image part.

## Model Runner support

EPD runs on Model Runner V2, the only model runner; Model Runner V1 has been removed, so `VLLM_USE_V2_MODEL_RUNNER=0` fails at startup. The VL encoder graph (`--compilation-config '{"cudagraph_mm_encoder": true}'`) is supported on Model Runner V2 (encoder ACL graph); there is no V1 fallback.

### ECexample-connector deployment guide

Using the Qwen3-VL-8B model inference as an example.

#### 1. run 1e1pd case

##### 1.1 run e node

```shell
unset ftp_proxy
unset https_proxy
unset http_proxy

mkdir -p -- "${EC_SHARED_STORAGE_PATH:?set EC_SHARED_STORAGE_PATH}"

export ASCEND_RT_VISIBLE_DEVICES=0

vllm serve "${MODEL_PATH}" \
    --shutdown-timeout 30 \
    --mm-encoder-only \
    --gpu-memory-utilization 0.35 \
    --port "23001" \
    --enforce-eager \
    --enable-request-id-headers \
    --served-model-name qwenvl \
    --max-model-len 10000 \
    --max-num-batched-tokens 10000 \
    --limit-mm-per-prompt '{"image":2,"video":0}' \
    --no-enable-prefix-caching \
    --max-num-seqs 1 \
    --ec-transfer-config '{
        "ec_connector": "ECExampleConnector",
        "ec_role": "ec_producer",
        "ec_connector_extra_config": {
            "shared_storage_path": "'"$EC_SHARED_STORAGE_PATH"'"
        }
    }'
```

The encoder-only worker loads the vision tower and has no decoder KV cache. Allow enough HBM for the weights and activations.
`--ec-transfer-config`:Specify ec-transfer connector settings.For ECExampleConnector, you need to specify the role played by the current node(For e node, set it to 'ec_producer') and the local memory address for data transfer between nodes.<br>

##### 1.2 run pd node

```shell
unset ftp_proxy
unset https_proxy
unset http_proxy


export ASCEND_RT_VISIBLE_DEVICES=1

vllm serve "${MODEL_PATH}" \
    --shutdown-timeout 30 \
    --gpu-memory-utilization 0.7 \
    --port "33005" \
    --enforce-eager \
    --enable-request-id-headers \
    --served-model-name qwenvl \
    --max-model-len 10000 \
    --max-num-batched-tokens 10000 \
    --limit-mm-per-prompt '{"image":2,"video":0}' \
    --max-num-seqs 128 \
    --ec-transfer-config '{
        "ec_connector": "ECExampleConnector",
        "ec_role": "ec_consumer",
        "ec_connector_extra_config": {
            "shared_storage_path": "'"$EC_SHARED_STORAGE_PATH"'"
        }
    }'
```

`--ec-transfer-config`:Same as e node,but ec_role is set to 'ec_consumer'.<br>

##### 1.3 run proxy node

```bash
python3 epd_load_balance_proxy_layerwise_server_example.py \
    --encoder-hosts 127.0.0.1 \
    --encoder-ports 23001 \
    --pd-hosts 127.0.0.1 \
    --pd-ports 33005 \
    --host 127.0.0.1 \
    --port 8001
```

The parameters are explained as follows:<br>
`--encoder-hosts`: E node IP address.<br>
`--encoder-ports`: The E node port number. It needs to be consistent with the --port in the E node's startup script.<br>
`--pd-hosts`: PD node IP address.<br>
`--pd-ports`: The PD node port number. It needs to be consistent with the --port in the PD node's startup script.<br>
`--host`: Proxy node IP address.<br>
`--port`: Proxy node port number.<br>
`--local-image-root`: Root directory that request-supplied local `file://` image URLs must resolve inside. Defaults to the directory the proxy was started from; requests naming files outside it are rejected.<br>

##### 1.4 run inference

Use the repository's deployment diagram as input. The request embeds the
image so that the services can run offline.

```bash
image=$(base64 -w 0 ../../docs/source/assets/deployment.png)
curl -fsS http://127.0.0.1:8001/v1/chat/completions \
    -H "Content-Type: application/json" --data-binary @- <<JSON
{
  "model": "qwenvl",
  "messages": [{"role": "user", "content": [
    {"type": "image_url", "image_url": {"url": "data:image/png;base64,${image}"}},
    {"type": "text", "text": "Describe this diagram briefly."}
  ]}],
  "max_tokens": 32,
  "temperature": 0
}
JSON
```

#### 2. run 1e1p1d case

##### 2.1 run e node

```shell
unset ftp_proxy
unset https_proxy
unset http_proxy

mkdir -p -- "${EC_SHARED_STORAGE_PATH:?set EC_SHARED_STORAGE_PATH}"

export ASCEND_RT_VISIBLE_DEVICES=0

vllm serve "${MODEL_PATH}" \
    --shutdown-timeout 30 \
    --mm-encoder-only \
    --gpu-memory-utilization 0.35 \
    --port "23001" \
    --enforce-eager \
    --enable-request-id-headers \
    --served-model-name qwenvl \
    --max-model-len 10000 \
    --max-num-batched-tokens 10000 \
    --limit-mm-per-prompt '{"image":2,"video":0}' \
    --no-enable-prefix-caching \
    --max-num-seqs 1 \
    --ec-transfer-config '{
        "ec_connector": "ECExampleConnector",
        "ec_role": "ec_producer",
        "ec_connector_extra_config": {
            "shared_storage_path": "'"$EC_SHARED_STORAGE_PATH"'"
        }
    }'
```

##### 2.2 run p node

```shell
unset ftp_proxy
unset https_proxy
unset http_proxy


export ASCEND_RT_VISIBLE_DEVICES=1

vllm serve "${MODEL_PATH}" \
    --shutdown-timeout 30 \
    --gpu-memory-utilization 0.7 \
    --port "33003" \
    --enforce-eager \
    --enable-request-id-headers \
    --served-model-name qwenvl \
    --max-model-len 10000 \
    --max-num-batched-tokens 10000 \
    --limit-mm-per-prompt '{"image":2,"video":0}' \
    --max-num-seqs 128 \
    --ec-transfer-config '{
        "ec_connector": "ECExampleConnector",
        "ec_role": "ec_consumer",
        "ec_connector_extra_config": {
            "shared_storage_path": "'"$EC_SHARED_STORAGE_PATH"'"
        }
    }' \
    --kv-transfer-config  \
      '{"kv_connector": "MooncakeLayerwiseConnector",
      "kv_role": "kv_producer",
      "kv_port": "50001",
      "kv_connector_extra_config": {
                "use_ascend_direct": true,
                "prefill": {
                        "dp_size": 1,
                        "tp_size": 1
                 },
                 "decode": {
                        "dp_size": 1,
                        "tp_size": 1
                 }
          }
      }'
```

##### 2.3 run d node

```shell
unset ftp_proxy
unset https_proxy
unset http_proxy

export ASCEND_RT_VISIBLE_DEVICES=4

vllm serve "${MODEL_PATH}" \
    --shutdown-timeout 30 \
    --gpu-memory-utilization 0.7 \
    --port "33006" \
    --enforce-eager \
    --enable-request-id-headers \
    --served-model-name qwenvl \
    --max-model-len 10000 \
    --max-num-batched-tokens 10000 \
    --limit-mm-per-prompt '{"image":2,"video":0}' \
    --max-num-seqs 128 \
    --kv-transfer-config  \
      '{"kv_connector": "MooncakeLayerwiseConnector",
        "kv_role": "kv_consumer",
        "kv_port": "50001",
        "kv_connector_extra_config": {
                  "use_ascend_direct": true,
                  "prefill": {
                          "dp_size": 1,
                          "tp_size": 1
                   },
                   "decode": {
                          "dp_size": 1,
                          "tp_size": 1
                    }
                }
        }'
```

##### 2.4 run proxy node

```shell
python3 epd_load_balance_proxy_layerwise_server_example.py \
    --encoder-hosts 127.0.0.1 \
    --encoder-ports 23001 \
    --prefiller-hosts 127.0.0.1 \
    --prefiller-ports 33003 \
    --decoder-hosts 127.0.0.1 \
    --decoder-ports 33006 \
    --host 127.0.0.1 \
    --port 8001
```

`--prefiller-hosts`: Prefill node IP address.<br>
`--prefiller-ports`: The Prefill node port number. It needs to be consistent with the --port in the Prefill node's startup script.<br>
`--decoder-hosts`: Decode node IP address.<br>
`--decoder-ports`: The Decode node port number. It needs to be consistent with the --port in the Decode node's startup script.<br>

##### 2.5 run inference

Send one prompt per request with `n=1` and beam search disabled. Separate P
and D support concurrent requests. The proxy rejects multiple prompts or
parallel samples in one request with HTTP 400 before allocating any KV blocks.

```bash
image=$(base64 -w 0 ../../docs/source/assets/deployment.png)
curl -fsS http://127.0.0.1:8001/v1/chat/completions \
    -H "Content-Type: application/json" --data-binary @- <<JSON
{
  "model": "qwenvl",
  "messages": [{"role": "user", "content": [
    {"type": "image_url", "image_url": {"url": "data:image/png;base64,${image}"}},
    {"type": "text", "text": "Describe this diagram briefly."}
  ]}],
  "max_tokens": 32,
  "temperature": 0
}
JSON
```

## Health checks and graceful shutdown

Every instance exposes `GET /health`, which returns HTTP 200 once the engine
is ready. Wait for the instance health endpoint before starting the next stage;
start E, then P and D (or combined PD), then the proxy. Check only the
ports for your topology. Continue after each command prints 200.

```bash
curl -fsS -o /dev/null -w '%{http_code}\n' http://127.0.0.1:23001/health   # encoder (E)
curl -fsS -o /dev/null -w '%{http_code}\n' http://127.0.0.1:33003/health   # prefill (P, 1E1P1D)
curl -fsS -o /dev/null -w '%{http_code}\n' http://127.0.0.1:33006/health   # decode (D, 1E1P1D)
curl -fsS -o /dev/null -w '%{http_code}\n' http://127.0.0.1:33005/health   # prefill+decode (PD, 1E1PD)
curl -fsS -o /dev/null -w '%{http_code}\n' http://127.0.0.1:8001/healthcheck   # proxy
```

`GET /healthcheck` returns HTTP 200 with the configured encoder, prefill,
decode, and PD instance counts while the layerwise proxy accepts requests.
During shutdown drain it returns HTTP 503. Check each model server's own
`/health` endpoint for backend readiness.

During an active decode, repeated callbacks with the same request ID and KV
allocation share a single prefill dispatch. A changed allocation returns
HTTP 409. For cache handoffs, the proxy retries connections that fail
before sending the POST. A single P operation can also retry when vLLM 0.34
explicitly refuses admission because of engine recovery, queue size or queued
tokens. Other HTTP 503 responses do not trigger a second prefill.
If the connection to D breaks after dispatch,
the client receives the error immediately. D may already have allocated
KV, so the proxy accepts a pending callback for up to
`--prefill-timeout-seconds`. Once the route expires, callbacks return 404.

The layerwise proxy uses `--upstream-timeout-seconds` (default `600`) for
HTTP inactivity, including waits for E, D and gaps between streamed chunks.
It also bounds each prefill dispatch with
`--prefill-timeout-seconds` (default `300`, positive finite seconds). A prefill
failure also interrupts the original decode HTTP request. Before the first
complete SSE event, the proxy can still send an HTTP error. If a failure
interrupts an active stream, the proxy discards any incomplete event and
sends an SSE `error` object without `[DONE]`. A closed HTTP connection
does not prove that remote KV writes have stopped.

On D, `--additional-config '{"kv_transfer_timeout_seconds":360}'` bounds
metaserver calls and pending receives, including a transfer that never starts.
A failed callback, producer failure notification or expired receive stops the D engine instead of returning
possibly writable KV blocks to its allocator. This interrupts concurrent
requests on that D instance; restart it and wait for `/health` before retrying.
Use a D deadline above the proxy prefill deadline and allow for queueing and
the longest supported prompt. This is bounded failure with instance recovery,
not transparent per-request recovery from an ambiguous remote write.

Stop the proxy first with `kill -TERM <proxy-pid>`. During the 30-second
drain period new inference requests and health probes receive HTTP 503.
The listener stays open for D callbacks on `/v1/metaserver` until active
requests and pending handoffs finish or the deadline expires. A callback
still pending after the deadline can cause D to stop.
Wait for the proxy to exit, then send SIGTERM to D,
P and E in that order, waiting for each to exit. For E+PD, stop PD before E.
The server commands use `--shutdown-timeout 30` to allow engine cleanup.
Check the logs for forced termination as well as the API exit code.
`ECExampleConnector` retains cache files after shutdown. Remove the dedicated
cache directory only after all its users have stopped.

## Relationship to the E+PD quick start

This guide is the complete 1E1P1D example: it uses three vLLM instances with
`ECExampleConnector` encoder-cache transfer, `MooncakeLayerwiseConnector` KV
transfer between P and D, and the layerwise proxy. The two-instance E+PD quick
start uses `examples/disaggregated_encoder/disagg_1e1pd_example.sh` with
`examples/disaggregated_encoder/disagg_epd_proxy.py` (E+PD topology,
ExampleConnector only). The two examples are complementary and do not
duplicate each other.
