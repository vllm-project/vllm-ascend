# MRV2 encoder-only serving and EPD on Ascend

## Tested topologies

The encoder (E) produces embeddings in a directory shared with the prefill
worker (P). Decode (D) either shares the P worker or pulls its KV cache.
The reference setup uses one 910B3 per worker, TP=DP=1, eager BF16 on a
single host, CANN 9.2.1 and vLLM `9d86a6a39254`.

| Topology | Transfer | Hardware coverage |
| --- | --- | --- |
| E alone | ECExampleConnector producer | Qwen2.5-VL-7B, text, image and rejected input |
| E + PD | ECExampleConnector | Qwen2.5-VL-3B single, 7B single and fanout |
| E + P + D | ECExampleConnector and MooncakeConnectorV1 Pull | Qwen2.5-VL-3B and Qwen3-VL-8B |
| P + D | MooncakeConnectorV1 without EC | Qwen3-0.6B text control |

Here fanout splits images across encoder calls. All images still belong to
one completion. Multi-reader KV, cross-host deployments, graphs, video and
other hardware are outside this matrix. See the [Mooncake EC guide](../../user_guide/feature_guide/epd_disaggregation.md)
for the separate staging and Store configurations.

## Standalone encoder

Start the following command from the repository root. Use a fresh shared
directory and keep it until all consumers have exited.

```bash
export MODEL=/path/to/Qwen2.5-VL-7B-Instruct
ec=$(mktemp -d)
ASCEND_RT_VISIBLE_DEVICES=0 vllm serve "$MODEL" --host 127.0.0.1 --port 19231 \
  --mm-encoder-only --enforce-eager --dtype bfloat16 --shutdown-timeout 30 \
  --gpu-memory-utilization 0.35 --max-model-len 4096 --max-num-batched-tokens 4096 --max-num-seqs 1 --enable-request-id-headers \
  --no-enable-prefix-caching --limit-mm-per-prompt '{"image":2,"video":0}' \
  --ec-transfer-config "{\"ec_connector\":\"ECExampleConnector\",\"ec_role\":\"ec_producer\",\"ec_connector_extra_config\":{\"shared_storage_path\":\"$ec\"}}" &
pid=$!
trap 'kill -TERM "$pid" 2>/dev/null || true; wait "$pid"' EXIT
until curl -fs http://127.0.0.1:19231/health; do kill -0 "$pid" || exit 1; sleep 2; done
python - <<'PY'
import os
from examples.disaggregated_encoder.replay_pull import payload, post
with post(19231, dict(payload(0), model=os.environ["MODEL"], max_tokens=1), "image-1") as response:
    response.raise_for_status()
    result = response.json()
    assert result["usage"]["completion_tokens"] == 0
    assert len(result["ec_transfer_params"]) == 1
PY
kill -TERM "$pid"
wait "$pid"
trap - EXIT
```

## Request and shutdown protocol

1. Send `POST /v1/chat/completions` with a unique `X-Request-Id`. The proxy
   guards in-flight IDs within one process. Text bypasses E. For images,
   use inline data or identical shared files on all workers. When both
   local caches are disabled, content hashes replace process-local counters
   for EC items without explicit identifiers.
2. E returns `ec_transfer_params` and no generated tokens. The proxy checks
   each stage's ID and forwards the original messages. P or PD uses the
   image hashes to load EC files. In E + PD the PD worker owns
   generation. For separate P and D, use `n=1`. P returns one allocation
   with the full internal request ID and remote block IDs.
3. D reads the blocks, then asks P to confirm the reservation. With EC on P
   and one reader, an expired or already consumed reservation returns
   `EXPIRED`. D discards that result before generation. Keep request ID
   randomization enabled. Set `VLLM_MOONCAKE_ABORT_REQUEST_TIMEOUT` above
   the expected D queue and transfer time.
4. Retry transient encoder failures up to three total attempts. Fanout
   retries only failed children. The proxy avoids replaying a potentially
   consumed handoff and checks SSE IDs and finish events. The replay
   also requires a final `[DONE]`.
5. Check `GET /health` on every service and the proxy. Stop ingress first,
   then send SIGTERM to the proxy and workers in reverse startup order.
   Wait for in-flight transfers before releasing EC and KV memory. Check
   exit codes and worker logs before removing the shared directory.

## Reproduce the tests

Use the commands in `examples/disaggregated_encoder/replay_pull.md` to
launch five services plus three proxies, exercise all four routes and
collect results. See `examples/disaggregated_prefill_v1/replay_text.md`
for the text controls. Run each hardware test separately on idle devices.

```bash
TORCH_DEVICE_BACKEND_AUTOLOAD=0 python -m pytest -q tests/ut/distributed/{ec_transfer,kv_transfer} \
  tests/ut/examples/disaggregated_encoder tests/ut/tools/test_epd_bench.py \
  tests/ut/patch/platform/test_{patch_ec_renderer,hbm_connector_recovery}.py
ASCEND_RT_VISIBLE_DEVICES=0,1 python -m pytest -sv tests/e2e/pull_request/two_card/epd
ASCEND_RT_VISIBLE_DEVICES=0,1,2 python -m pytest -sv tests/e2e/pull_request/four_card/epd
ASCEND_RT_VISIBLE_DEVICES=0 python -m pytest -sv \
  tests/e2e/nightly/single_node/ops/singlecard_ops/triton/test_batch_invariant_ops.py -k bf16_projection
```

## Regression results

The December 14, 2026 single-host replay used Qwen2.5-VL-3B-Instruct,
concurrency four, seed 42, greedy sampling and batch invariance. Each row
covers 16 warm streams with 27–166 input and 2–12 output tokens. TTFT
measures time to the first nonempty delta. The small sample makes P99
the maximum. These are functional replay timings with other jobs on
separate devices.

| Route | req/s | output tok/s | TTFT P50 / P99 (ms) | Mean E / P / D (ms) | HTTP body bytes | Process HBM by stage (MiB) |
| --- | ---: | ---: | ---: | --- | ---: | --- |
| Colocated | 7.678 | 26.874 | 254 / 280 | — | 42,854 | 26,182 |
| E + PD | 6.947 | 24.313 | 289 / 376 | 25.7 / — / 472.3 | 117,161 | 4,594 / 26,200 |
| E + P + D | 4.641 | 16.244 | 600 / 760 | 20.7 / 144.2 / 632.6 | 169,822 | 4,594 / 25,863 / 25,719 |
| E + P + D fanout | 4.715 | 16.503 | 561 / 643 | 23.6 / 149.9 / 587.6 | 171,517 | 4,594 / 25,865 / 25,719 |

Stage means include full responses per proxy attempt. HTTP totals count
both directions once per hop, excluding headers, EC files and KV data.
HBM is sampled after each round with `npu-smi info` and includes reserved
memory. It does not measure peak usage.

All 128 JSON and streaming responses matched the colocated text, finish
reason and token counts. JSON completion token IDs also matched. All 64
three-stage handoffs had a unique matching P reservation and D transfer
(72 blocks, 339,738,624 submitted bytes, mean 5.08 ms). Each three-stage
streaming run recorded 1,562 external KV hits in tokens. The three fresh
image runs matched 48/48, each with 16 corresponding EC writes and reads
and 4,195,712 bytes of EC files. Expired and duplicate pulls failed as
expected, then a fresh request succeeded.

### Text regression controls

Three concurrent non-EC P + D requests matched local decode on text,
completion token IDs, finish reason and usage. D recorded 72 external
KV hits for 72 prompt tokens.

For Qwen3-0.6B, alternate the base (`a1ca508ba`) and candidate on the
same 910B3 in A/B/B/A order. Use concurrency four, eight prompts repeated
across the runs, 19–290 input and 2–32 output tokens. Across 1,152
responses including warmup, outputs matched the reference. Medians over
eight timed rounds per revision changed from 3.402 to 3.435 requests/s,
47.63 to 48.09 output tokens/s and 171.45 to 170.79 ms TTFT P50.
A second card with one start per revision matched 576/576 responses.
Throughput went from 3.272 to 3.383 requests/s and P50 TTFT from 172.40
to 171.84 ms. Both comparisons used the ordinary text path. The final
five-device replay above also includes the Pull cancellation fix.

Current main no longer runs MRV1. A separate historical control (Ascend
`17f07e31`, vLLM `4ba787ec`) matched its recorded outputs on 224 requests.
One of eight prompts differs between the historical and current stacks
on both base and candidate. The historical server exited successfully
with a semaphore tracker warning. This control cannot establish MRV1
compatibility on the current branch.

### Additional controls outside the matrix

Two additional eager Qwen3-0.6B runs failed on both the unmodified base
and this change. With MooncakeLayerwiseConnector, one of five prompts
matched local generation and both workers reported allocator errors on
shutdown. With MooncakeD2RHConnectorV1 the first remote decode failed
because the connector lacked `_kv_cache_config`. Neither configuration
is included in the successful Pull results above.
