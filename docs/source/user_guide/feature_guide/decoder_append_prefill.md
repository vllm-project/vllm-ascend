# Decoder Append-Prefill

## Feature Introduction

Agentic workloads typically have long inputs and short outputs, making them prefill-heavy (P-heavy). In conventional Prefill/Decode (P/D) disaggregated serving, deployments often use multiple Prefillers per Decoder to balance the load. A fixed P/D ratio can struggle to accommodate changes in traffic. During bursts, requests can queue up at Prefillers, limiting system throughput and increasing time to first token (TTFT) even when Decoders have spare compute capacity.

Decoder Append-Prefill can use spare Decoder capacity to offload prefill work in multi-turn interactions. The first turn follows the conventional P/D workflow. For eligible follow-up turns, the proxy first tries the Decoder that served the previous turn. If the Decoder can reuse a local KV cache prefix from previous inputs and generated tokens, it performs prefill only for the uncached suffix and continues decoding locally. This bypasses the Prefiller, reducing redundant computation and P/D KV transfer overhead.

When Prefillers are the bottleneck, Decoder Append-Prefill can reduce queueing, improve overall throughput, and lower TTFT for follow-up turns. Actual gains depend on the Decoder-local KV cache hit rate, the length of the uncached suffix, and the load distribution between Prefillers and Decoders. Mixing prefill and decode work on Decoders may increase time per output token (TPOT). We are actively exploring and validating new techniques to mitigate this impact on TPOT.

Decoder Append-Prefill is supported starting from vLLM Ascend v0.35.0rc1.

### Working Principle

The proxy uses **session affinity** to select a Decoder for a follow-up request. The Decoder scheduler uses **local KV cache admission** to check whether it can still reuse the prefix. A session binding does not reserve KV blocks or guarantee a cache hit.

```mermaid
flowchart TD
    Client["Client"] -->|"X-Session-ID and full history"| Proxy{"Proxy<br/>Valid session binding?"}
    Proxy -->|"No"| PD["Standard P/D<br/>Prefiller → KV transfer → Decoder"]
    Proxy -->|"Yes · Same Decoder and DP rank"| Check{"Decoder scheduler<br/>Usable local KV prefix?"}
    Check -->|"Hit"| Local["Reuse cached prefix<br/>Prefill uncached suffix → Decode"]
    Check -->|"Miss before output"| Retry["Proxy retries the full request"]
    Retry --> PD
```

1. **Initial request and session binding**

    Send the same `X-Session-ID` HTTP header and the complete conversation history on every turn. On the first turn, the Prefiller processes the prompt and transfers the KV cache to the selected Decoder. Once the Decoder response stream opens, the proxy binds the session ID to that Decoder endpoint and its data parallel (DP) rank. Each attention DP rank maintains its own local KV cache.

2. **Session-aware request routing**

    For a valid binding, the proxy bypasses the Prefiller and sends the request to the bound Decoder. It sets the `X-data-parallel-rank` header to select the rank and adds `vllm_xargs.require_decoder_cache_hit=1` to the request body. If the session ID is missing or the binding has expired, the proxy uses the conventional P/D workflow.

3. **Decoder-local KV cache admission**

    Before scheduling prefill, the Decoder scheduler checks for a reusable prefix in local high-bandwidth memory (HBM). A partial hit is sufficient if it saves prefill work after any required prefix replay. The Decoder reuses the cached blocks and computes the remaining suffix before decoding. If no usable prefix remains, for example after cache eviction, the scheduler rejects the request before scheduling prefill.

4. **Cache-miss fallback**

    On a miss before any output tokens are generated, the Decoder returns `choices[0].stop_reason=-1`. The proxy removes `require_decoder_cache_hit` and retries through P/D with the complete history and original generation budget. The client does not need to retry. The proxy updates the session binding when the new Decoder response stream opens.

### Usage Scenarios

#### Recommended Scenarios

- Multi-turn agent and tool-use workloads with growing conversation histories and relatively short outputs per turn.
- P-heavy deployments where requests queue at Prefillers during traffic bursts while Decoders have spare compute capacity.
- Deployments with enough Decoder HBM to retain reusable prefixes across turns.

#### Not Recommended Scenarios

- Single-turn workloads or requests without `X-Session-ID`.
- Long pauses between turns that allow cached prefixes to be evicted before the next request.
- Decode-bound deployments or workloads with stringent TPOT requirements.

### Constraints and Limitations

| Category | Description |
| --- | --- |
| Hardware | Decoder Append-Prefill is a framework-level feature and introduces no additional hardware requirements beyond those of the underlying P/D deployment. End-to-end validation has been performed on the Atlas A3 series. |
| Deployment Scenario | Enable the feature only on Decoder nodes (`kv_role="kv_consumer"`) in P/D disaggregated deployments with `--enable-prefix-caching`. A typical MoE deployment uses data parallelism (DP) for attention layers and expert parallelism (EP) for MoE layers. Set `--decoder-data-parallel-size` on the proxy to match the attention DP size of every Decoder instance. |
| Scheduling and API Support | Both synchronous and asynchronous scheduling are supported. The proxy supports `/v1/chat/completions` and `/v1/completions`. |
| Request Constraints | Decoder Append-Prefill supports one prompt and one output (`n=1`). Batched prompts and requests with multiple outputs follow the conventional P/D workflow. If a request with the same `X-Session-ID` is already in progress, the proxy rejects the new request with HTTP `409` (`session_busy`). |
| Model | Decoder Append-Prefill has been validated on `Qwen3-30B-A3B-Instruct-2507` and `DeepSeek-V4.1`. For hybrid models with linear attention, such as Qwen3.5 and Qwen3.8, the Decoder needs a linear attention state checkpoint at a prefix boundary that all cache groups can reuse. If these checkpoints are unavailable after P/D transfer, follow-up requests may repeatedly fall back to P/D. |
| Feature Mutual Exclusion | On Decoder nodes, disable DyntraLB (`dyntra_lb_config.enabled`), Balance Scheduling (`enable_balance_scheduling`), Short Request First (`short_request_first_config.enabled`), and Batch Job Aware Scheduling (`batch_job_sched_config.enabled`) under `scheduler_config`. Prefillers can still use Short Request First independently. |
| Software Dependencies | P/D disaggregation requires a compatible KV connector, such as `MooncakeConnectorV1` or `MooncakeConnectorV2`. The proxy requires the Python packages `httpx`, `fastapi`, `anyio`, and `uvicorn`. |
| Other Limitations | Restart the proxy after restarting Decoder instances to clear stale session bindings. Decoder Append-Prefill imposes no additional limit on the uncached suffix length. Long suffixes can increase Decoder load and TPOT. |

## Feature Usage

### Environment Preparation

Before enabling Decoder Append-Prefill, verify that your standard P/D deployment works. For setup instructions, see [Prefill-Decode Disaggregation (Single Node)](../../tutorials/features/pd_disaggregation_mooncake_single_node.md) or [Prefill-Decode Disaggregation (Multi-Node)](../../tutorials/features/pd_disaggregation_mooncake_multi_node.md).

When Prefillers and Decoders share a host, assign them separate NPUs and non-overlapping HTTP and KV transfer ports. Follow the [Mooncake port selection guidelines](../../tutorials/features/pd_disaggregation_mooncake_multi_node.md#choosing-kv_port) to avoid conflicts with RDMA ports.

Install the proxy dependencies on the proxy host.

```bash
pip install httpx fastapi anyio uvicorn
```

### Usage Example

This example runs `Qwen3-30B-A3B-Instruct-2507` on three NPUs on a single host. The Prefiller uses one NPU. The Decoder uses two NPUs with attention DP2 and MoE EP2 and exposes a single HTTP endpoint.

| Service | NPU IDs | Tensor parallel size | Attention DP size | MoE EP size | HTTP port | KV base port |
| --- | --- | --- | --- | --- | --- | --- |
| Prefiller | `0` | 1 | 1 | — | `8100` | `36000` |
| Decoder | `1,2` | 1 | 2 | 2 | `8200` | `37000` |
| Proxy | — | — | — | — | `9000` | — |

Run each service in a separate terminal. Replace the model path in both server commands with your local path. Keep the network, model length, and memory settings from your working P/D deployment. In particular, make sure the Prefiller can serve the model on one NPU.

#### Step 1. Start the Prefiller

Use the standard P/D producer configuration (`kv_role="kv_producer"`). Decoder Append-Prefill requires no additional settings on the Prefiller.

```bash
export ASCEND_RT_VISIBLE_DEVICES=0

vllm serve /path/to/Qwen3-30B-A3B-Instruct-2507 \
    --host 127.0.0.1 \
    --port 8100 \
    --tensor-parallel-size 1 \
    --data-parallel-size 1 \
    --enable-prefix-caching \
    --kv-transfer-config '{
        "kv_connector": "MooncakeConnectorV2",
        "kv_role": "kv_producer",
        "kv_port": 36000
    }'
```

#### Step 2. Configure and Start the Decoder

On every Decoder, enable prefix caching and set `scheduler_config.decoder_append_prefill_enable` to `true` in `--additional-config`. Keep the Decoder in the `kv_consumer` role.

```bash
export ASCEND_RT_VISIBLE_DEVICES=1,2

vllm serve /path/to/Qwen3-30B-A3B-Instruct-2507 \
    --host 127.0.0.1 \
    --port 8200 \
    --tensor-parallel-size 1 \
    --data-parallel-size 2 \
    --enable-expert-parallel \
    --enable-prefix-caching \
    --async-scheduling \
    --additional-config '{
        "scheduler_config": {
            "decoder_append_prefill_enable": true
        }
    }' \
    --kv-transfer-config '{
        "kv_connector": "MooncakeConnectorV2",
        "kv_role": "kv_consumer",
        "kv_port": 37000
    }'
```

This example uses asynchronous scheduling. To use synchronous scheduling, replace `--async-scheduling` with `--no-async-scheduling`.

| Parameter | Description |
| --- | --- |
| `decoder_append_prefill_enable` | Enables local KV cache admission for Decoder Append-Prefill. |
| `--enable-prefix-caching` | Allows the Decoder to reuse locally cached KV prefixes. |
| `--data-parallel-size` | Sets the Decoder's attention DP size. Use the same value on the proxy in Step 3. |
| `--enable-expert-parallel` | Enables expert parallelism for the MoE layers in this example. |

**Recompute and CPU KV Offload (Optional)**

Decoder Append-Prefill can be combined with Decode-side recompute scheduling and CPU KV offload. To enable this combination, set `recompute_scheduler_enable` to `true` alongside `decoder_append_prefill_enable` under `scheduler_config`, and configure `PreemptOffloadConnector` through `MultiConnector` as described in the [Preempt Offload Guide](preempt_offload_connector.md).

A preempted request can resume after its KV cache is restored from CPU memory. A new follow-up request still requires a reusable KV prefix in Decoder-local HBM.

If KV recovery fails before any output is generated, the proxy can fall back to P/D. If KV is lost after output begins, the proxy returns `decoder_cache_lost_after_output` to avoid duplicate generation. A legacy `stop_reason="recomputed"` signal on a Decoder-local route results in `decoder_offload_failed`.

#### Step 3. Start the Proxy

Run the proxy from the vLLM Ascend repository root with `--enable-decoder-append-prefill`. The Decoder exposes one endpoint on port `8200` with two internal DP ranks, so specify one Decoder port and set `--decoder-data-parallel-size 2`.

```bash
cd /path/to/vllm-ascend

python examples/disaggregated_prefill_v1/decoder_append_prefill_proxy_server.py \
    --host 127.0.0.1 \
    --port 9000 \
    --prefiller-hosts 127.0.0.1 \
    --prefiller-ports 8100 \
    --decoder-hosts 127.0.0.1 \
    --decoder-ports 8200 \
    --decoder-data-parallel-size 2 \
    --session-affinity-ttl 3600 \
    --enable-decoder-append-prefill \
    --enable-prefill-affinity
```

The proxy expires a session binding after `--session-affinity-ttl` seconds of inactivity. The next request then follows the conventional P/D workflow. This timeout controls routing only. The Decoder can evict KV blocks earlier.

For deployments with multiple Prefillers, we recommend `--enable-prefill-affinity` to improve prefix reuse when requests from the same session take the P/D path. With one Prefiller, all P/D requests already go to the same endpoint.

The expected startup log includes the following line.

```text
Initialized 1 prefill clients and 1 decode clients in worker <pid>.
```

### Verifying the Feature

#### Step 1. Check Proxy Readiness

Check that the proxy reports one Prefiller, one Decoder, and two attention DP ranks per Decoder.

```bash
curl -sS http://127.0.0.1:9000/healthcheck
```

A newly started proxy with no previous requests should report the following fields.

```json
{
    "status": "ok",
    "prefill_instances": 1,
    "decode_instances": 1,
    "decoder_data_parallel_size": 2,
    "active_sessions": 0
}
```

#### Step 2. Send Two Consecutive Requests

Run the following Python example on the proxy host. Set `model` to the served model name, which defaults to the model path in the launch commands. The script creates a fresh session, uses a long first prompt to provide a reusable prefix, and includes the actual assistant reply in the second request.

```python
import json
import uuid

import httpx

url = "http://127.0.0.1:9000/v1/chat/completions"
model = "/path/to/Qwen3-30B-A3B-Instruct-2507"
headers = {"X-Session-ID": str(uuid.uuid4())}

messages = [
    {
        "role": "user",
        "content": (
            "Service A recorded 15 errors. Service B recorded 3.\n" * 64
            + "Which service recorded more errors?"
        ),
    }
]

for turn in range(1, 3):
    response = httpx.post(
        url,
        headers=headers,
        json={
            "model": model,
            "messages": messages,
            "max_tokens": 32,
            "temperature": 0,
            "stream": False,
        },
        timeout=120,
    )
    response.raise_for_status()
    result = response.json()
    print(f"Turn {turn}")
    print(json.dumps(result["proxy_metrics"], indent=2))

    if turn == 1:
        messages.append(result["choices"][0]["message"])
        messages.append({"role": "user", "content": "How many more?"})
```

#### Step 3. Verify Routing Results

Compare `initial_route` and `final_route` in `proxy_metrics`. The first turn should use P/D. A successful local follow-up has `decoder_local` for both routes and the same `decoder_owner` and `decoder_dp_rank` as the first turn.

| `initial_route` | `final_route` | `admission_fallback` | `cached_tokens_source` | Interpretation |
| --- | --- | --- | --- | --- |
| `pd` | `pd` | `false` | `prefiller` | Standard P/D. Expected on the first turn. |
| `decoder_local` | `decoder_local` | `false` | `decoder` | The Decoder reused a local prefix and completed the request locally. |
| `decoder_local` | `pd` | `true` | `prefiller` | The Decoder had no usable local prefix. The proxy retried through P/D with `fallback_reason="decoder_cache_miss"`. |

If the second turn also shows `pd` for both routes, check that the proxy has `--enable-decoder-append-prefill` enabled, both requests use the same `X-Session-ID`, and the binding is still valid. A missing or expired binding skips the local attempt entirely.

For streaming requests, the `X-Proxy-Route` header describes only the initial route. Inspect `proxy_metrics` in the streamed chunks to identify the final route.

## Configuration Parameters

`Required` indicates whether a parameter must be supplied explicitly at startup. Decoder Append-Prefill is disabled by default. To enable it, turn on prefix caching and `decoder_append_prefill_enable` on every Decoder and pass `--enable-decoder-append-prefill` to the proxy.

### Decode Service Parameters

Configure the following parameter under `scheduler_config` in `--additional-config`. See [Additional Configuration](../configuration/additional_config.md) for the full set of scheduler options.

| Parameter | Type | Default Value | Required | Value Range | Description |
| --- | --- | --- | --- | --- | --- |
| `decoder_append_prefill_enable` | bool | `false` | No | `true`, `false` | Enables Decoder Append-Prefill and local KV cache admission. Requires `--enable-prefix-caching` on the Decoder and `--enable-decoder-append-prefill` on the proxy. |

The following example shows the configuration in the Decoder launch command.

```bash
--additional-config '{
    "scheduler_config": {
        "decoder_append_prefill_enable": true
    }
}'
```

### Proxy Server Parameters

The following parameters apply to `decoder_append_prefill_proxy_server.py`. Include a boolean flag to enable it or omit it to leave it disabled.

#### Decoder Append-Prefill Parameters

| Parameter | Type | Default Value | Required | Value Range | Description |
| --- | --- | --- | --- | --- | --- |
| `--enable-decoder-append-prefill` | bool | `false` | No | `true`, `false` | Enables session-based Decoder routing and cache-miss fallback. Requires `scheduler_config.decoder_append_prefill_enable=true` on every Decoder. |
| `--decoder-data-parallel-size` | int | `1` | No | ≥ `1` | Attention DP size of each Decoder endpoint. Must match `--data-parallel-size` on every Decoder. |
| `--session-affinity-ttl` | float | `3600` | No | > `0` | Maximum idle time of a session binding in seconds. The next request after expiration uses P/D. |
| `--decoder-engine-epoch` | str | `None` | No | Non-empty string | Deployment label for logs and responses. The proxy generates a UUID if omitted. This label does not track backend restarts. |

#### General Proxy Parameters

| Parameter | Type | Default Value | Required | Value Range | Description |
| --- | --- | --- | --- | --- | --- |
| `--enable-prefill-affinity` | bool | `false` | No | `true`, `false` | Routes requests from the same session to a stable Prefiller endpoint to improve prefix reuse. When `X-Session-ID` is non-empty, it replaces the forwarded `user` field. |
| `--host` | str | `"localhost"` | No | Hostname or IP address | Proxy bind address. |
| `--port` | int | `8000` | No | `0`–`65535` | Proxy listening port. Set to `0` for an OS-assigned port. |
| `--prefiller-hosts` | list[str] | `["localhost"]` | No | One or more hosts | Space-separated Prefiller host addresses. |
| `--prefiller-ports` | list[int] | `[8001]` | No | `1`–`65535` | One port per Prefiller host, in the same order. |
| `--decoder-hosts` | list[str] | `["localhost"]` | No | One or more hosts | Space-separated Decoder host addresses. |
| `--decoder-ports` | list[int] | `[8002]` | No | `1`–`65535` | One port per Decoder host, in the same order. |
| `--workers` | int | `1` | No | ≥ `1` | Number of Uvicorn worker processes. Single-worker deployment has been validated. |
| `--max-retries` | int | `3` | No | ≥ `1` | Maximum number of attempts per backend HTTP request, including the initial attempt. |
| `--retry-delay` | float | `0.001` | No | ≥ `0` | Base delay in seconds for exponential backoff between retries. |
| `--max-waiting-retries` | int | `3` | No | ≥ `1` | Maximum number of health checks for a newly added instance waiting to become ready. |
| `--waiting-retry-interval` | float | `10` | No | > `0` | Interval in seconds between health checks for waiting instances. |
| `--log-level` | str | `"INFO"` | No | `DEBUG`, `INFO`, `WARNING`, `ERROR`, `CRITICAL` | Proxy logging level. |
