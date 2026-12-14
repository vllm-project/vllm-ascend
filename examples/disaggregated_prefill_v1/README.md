# Load balance proxy session affinity

Both example proxies default to four request-handling workers sharing the proxy port. Use `--workers N` to change the worker count, or `--workers 1` for single-worker mode.

The layerwise proxy defaults to port `9000` (the non-layerwise proxy uses `8000`),
leaving the default P/D ports `8001`/`8002` available. It additionally listens on
one metaserver TCP port per worker:
`--port + 1` through `--port + --workers`. For `--port 9000 --workers 4`, clients use
`9000` and D nodes must reach `9001`–`9004` on the proxy host. Reserve the full port
range without overlapping backend services and open the callback ports in the
firewall. With `--workers 1`, D callbacks use `--port` instead. The non-layerwise
proxy does not need these additional callback ports.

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

## Output-token policy

The standalone non-layerwise proxy can apply a default output budget and an
administrator-defined upper limit before reserving Prefill or Decode load:

```bash
python load_balance_proxy_server_example.py \
  --prefiller-ports 8100 --decoder-ports 8200 \
  --default-max-tokens 256 --max-output-tokens 2048
```

Both options are disabled by default. They apply to `/v1/completions` and
`/v1/chat/completions`, for streaming and non-streaming requests. They configure
the HTTP proxy, which runs independently of the engine's `--additional-config`.
The layerwise proxy does not implement these options.

When either option is enabled:

- Limits must be positive integers. A configured default cannot exceed the
  configured maximum. Invalid startup limits cause a CLI error.
- Omitted or null client budgets use the configured default. If only
  `--max-output-tokens` is set, its value also supplies the default.
- `max_completion_tokens` takes precedence over the deprecated `max_tokens`.
  Every supplied non-null value must be a positive JSON integer. Booleans,
  strings, fractional values and non-positive integers are rejected.
- The effective budget is forwarded as `max_tokens`; the alias is removed so
  it cannot override the remaining budget during reassignment.
- An effective budget above the configured maximum returns OpenAI-shaped
  HTTP 400 before scheduling or contacting either backend. Values are not
  silently clamped. A default without a maximum does not impose an upper bound.
- Logs report only whether the budget was supplied or defaulted and its
  effective value, without prompt content.

The internal one-token Prefill request remains separate from the Decode budget.
Transport retries retain the effective budget. After a `recomputed` response,
continuation requires an explicit, non-negative `usage.completion_tokens` count
for that backend attempt. It is subtracted from the remaining budget; exhaustion
ends the response with `finish_reason="length"` rather than scheduling another
attempt. Missing or inconsistent usage terminates with a proxy error payload
instead of guessing from streamed chunk counts. Since response headers may
already have been sent, this is an error in the HTTP 200 response body, or an SSE
error followed by `[DONE]` for streaming, rather than a new HTTP status code.

With the policy enabled, SSE data is forwarded only after a complete frame has
been parsed. This prevents fragmented recompute responses from leaking partial
internal frames, and forwards coalesced frames once each. Content in a recompute
frame is preserved while its internal stop marker is removed. The final stream
has one `[DONE]` sentinel after the last attempt.

This policy bounds requested generation budgets. It does not change the
existing chat-history reconstruction, validate NPU KV transfer, or guarantee
that a backend honors the budget it receives. With both options omitted,
existing request and recompute behavior is unchanged.
