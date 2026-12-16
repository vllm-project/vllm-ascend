# Load balance proxy session affinity

Both example proxies default to four request-handling workers sharing the proxy port. Use `--workers N` to change the worker count, or `--workers 1` for single-worker mode.

Both proxies default to port `9000`. The layerwise proxy additionally listens on
one metaserver TCP port per worker:
`--port + 1` through `--port + --workers`. For `--port 9000 --workers 4`, clients use
`9000` and D nodes must reach `9001`–`9004` on the proxy host. Reserve the full port
range without overlapping backend services and open the callback ports in the
firewall. With `--workers 1`, D callbacks use `--port` instead. The non-layerwise
proxy does not need these additional callback ports.

After recompute, the layerwise proxy can resume single-choice Chat or a single
text Completion prompt without stop strings and with zero frequency and
presence penalties. For Chat, both proxies append generated text to the first
message, which may be a system message. When the layerwise proxy cannot resume,
it returns HTTP `503` for non-streaming requests or an error event followed by
`[DONE]` for streaming requests. The error code is `stop_recompute_unsupported`
for stop strings or `recompute_unsupported` for other unsupported requests.
Resend the complete request. Previously streamed content belongs to the
interrupted response.

The `load_balance_proxy_server_example.py` proxy can keep a multi-turn
conversation on the same prefill endpoint to reuse its prefix cache. Enable
this optional policy with `--enable-prefill-affinity`:

```bash
python load_balance_proxy_server_example.py \
  --host 0.0.0.0 --port 9000 --workers 2 \
  --prefiller-hosts 127.0.0.1 127.0.0.1 \
  --prefiller-ports 8100 8101 \
  --decoder-hosts 127.0.0.1 127.0.0.1 \
  --decoder-ports 8200 8201 \
  --enable-prefill-affinity
```

Without the flag, the existing load-based scheduling policy remains unchanged.
Decode scheduling remains load based with either policy.

## Conversation identity

When affinity is enabled, the proxy identifies the conversation in this order:

1. The `X-Session-Id` HTTP header, if nonempty. It overrides the forwarded
   request body's `user` field.
2. A nonempty string in the OpenAI-compatible `user` field.
3. The first `user` message and any preceding `system` or `developer` messages.

The model name is included in every identity. The fallback uses canonical JSON,
including structured message content; later messages and sampling parameters
do not affect it. Requests without an identity use load-based scheduling.
For `/v1/completions`, provide an explicit session ID to enable affinity.

Agent clients should send a stable ID for each task, agent branch and sample:

```bash
curl http://localhost:9000/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -H 'X-Session-Id: run-123:task-456:agent-0:sample-0' \
  -d '{"model":"your-model","messages":[{"role":"user","content":"Fix this bug"}]}'
```

Keep the ID unchanged across tool calls, subsequent turns and request retries.
Use a different ID for independent tasks, branches or samples. Prefer explicit
IDs if the agent compacts history or rewrites its initial instructions. Do not
use one shared `user` value for every conversation: it would pin them all to
one endpoint. Without explicit IDs, identical initial messages and instructions
share an affinity key.

## Routing behavior and limits

The proxy uses SHA256 rendezvous hashing over the conversation key and each
registered prefill `host:port`, selecting the highest score. Register individual
DP rank endpoints to obtain rank-level affinity; a load balancer hiding multiple
ranks behind one endpoint cannot provide this guarantee. Selection is stable
across proxy workers and restarts while the endpoint set is unchanged. Removing
an endpoint remaps only its conversations; adding one may attract conversations
from existing endpoints. Endpoints marked for removal are excluded immediately.
If no eligible prefill endpoints remain, assignment fails.

Affinity does not move a conversation away from a busy prefill endpoint, so it
can trade load balance for cache reuse. It does not reserve cache space or
guarantee hits after eviction, service restart or prompt-prefix changes. Decode
requests still use the existing KV-transfer flow and load-based scheduler.

## Prometheus metrics

`load_balance_proxy_server_example.py` exposes Prometheus text format on
`GET /metrics`, and it is the only target Prometheus needs for the PD pool: the
response carries the proxy's own signals plus the merged `vllm:*` metrics of
every registered prefiller and decoder.

```bash
curl -s http://localhost:9000/metrics | grep '^pd_proxy_'
```

The values live in the shared scheduler, so `--workers N` reports one
consistent set of series and no `PROMETHEUS_MULTIPROC_DIR` setup is needed.

`pd_proxy_requests_total` counts every request the proxy admits exactly once,
including one that fails before its decode stream starts, so
`sum by (result) (rate(pd_proxy_requests_total[5m]))` is the real request rate
and `result="error"` gives the failure ratio. Failures also report the pipeline
stage they stopped in via `pd_proxy_requests_failed_total{stage}`: `prefill`,
`decode_pick`, `decode_status`, `decode_connect`, `decode_stream`,
`decode_incomplete`, and `proxy_error` for an unexpected proxy-side error. A
client disconnect is reported as `result="cancelled"` and is not a stage
failure.

`pd_proxy_request_seconds` measures every admitted request, failures included,
so use `pd_proxy_requests_total` for the outcome split; the histogram is left
unlabeled on purpose to keep its series count low.

### Backend `vllm:*` metrics through the proxy

Prometheus does not have to know how many prefiller/decoder instances exist or
where they are. A background job in the process owning the scheduler scrapes
`/metrics` from every registered prefiller and decoder every
`--metrics-scrape-interval` seconds (default `5`), merges the series and appends
them to the same `/metrics` response with two labels attached:

- `role="prefill"` or `role="decode"`;
- `instance="<host>:<port>"`.

Instances added or removed at runtime join or leave the merged output on the
next round. Series are not summed by the proxy: `sum by (role, model_name)
(vllm:num_requests_running)` or any other PromQL aggregation works as usual and
per-instance attribution stays intact. HELP/TYPE are preserved, so histograms
such as `vllm:e2e_request_latency_seconds` still work with
`histogram_quantile`. If a backend already emits `role` or `instance`, its value
is kept as `exported_role` / `exported_instance`.

Hardware and runtime namespaces are dropped before merging (default prefixes:
`npu_`, `node_`, `dcgm_`, `dcmi_`, `container_`, `machine_`, `process_`,
`python_`, `pd_proxy_`). Override them with
`--metrics-exclude-prefix PREFIX [PREFIX ...]`, or pass the flag with no value to
keep every backend metric. `*_created` samples and duplicate series within one
backend are dropped. NPU, RoCE and optical-module metrics still come from
`npu-exporter` (port `8082`) on each node.

Scrape health is exported alongside the merged series:
`pd_proxy_backend_up{role,instance}` is `1` when the last scrape of that backend
succeeded and `0` otherwise (including a malformed exposition),
`pd_proxy_backend_scrape_timestamp_seconds` is when the last round finished, and
`pd_proxy_backend_scrape_seconds` is how long it took. One failing backend only
marks itself down: proxy series and the remaining backends are still served. The
backend section is one atomic snapshot of the last round, so an instance added
or removed at runtime joins or leaves it (including its `pd_proxy_backend_up`
point) on the next round, at most `--metrics-scrape-interval` seconds later.

```promql
sum by (role) (vllm:num_requests_running)     # load per pool across all instances
pd_proxy_backend_up == 0                      # backends whose /metrics is failing
time() - pd_proxy_backend_scrape_timestamp_seconds   # staleness of the merge
```

Set `--metrics-scrape-interval 0` to disable backend aggregation and expose only
the proxy's own `pd_proxy_*` series; `--metrics-scrape-timeout` (default `3`)
bounds each backend request. Backend `/metrics` requests carry
`Authorization: Bearer $OPENAI_API_KEY`, like the inference calls.
