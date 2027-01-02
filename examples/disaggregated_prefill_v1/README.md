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

## Reserve decode blocks during prefill

For one MooncakeConnectorV2 Pull pair on a trusted private network, the
`timed_pull` example can reserve decode blocks before prefill completes.
`prefill_start` starts allocation on the first scheduled prefill chunk.
`just_in_time` uses recent chunk intervals and allocation latency to start
closer to completion. It starts immediately on the first notice when history
is missing. A missed notice can defer allocation until prefill completes.
In that case the proxy returns HTTP 502 before decode if the lease is
invalid or at least half its duration has elapsed. Without producer timing,
the proxy counts the entire prefill round trip against the lease.

Use matching engines, models and tokenizers. Set `pull_timing_endpoint` in
`kv_connector_extra_config` on both engines to the same private proxy URL
(e.g. `http://127.0.0.1:9000` on one host). Leave `use_layerwise` false.
On decode, pass `--no-enable-prefix-caching` and set `kv_load_failure_policy`
to `"fail"` in `--kv-transfer-config`. The regular proxies need no changes.
Keep the callback endpoints private. They accept unauthenticated messages.

Run from the repository root with a single proxy process.

```bash
python -m examples.disaggregated_prefill_v1.timed_pull \
  --prefill http://127.0.0.1:8100 --decode http://127.0.0.1:8200 \
  --decode-allocation-policy just_in_time --port 9000
```

Send one text prompt per non-streaming `/v1/completions` request. Do not
request prompt scores. A failed handoff aborts the request. Retry the entire
request so that a delayed reply cannot claim the new reservation.
