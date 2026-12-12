# Disaggregated Encoder (EPD)

## Why disaggregated encoder?

EPD separates the multimodal encoder stage from the language prefill and decode
stages of a vision-language model. Each stage has a different compute profile,
so running them in independent vLLM instances gives:

1. **Independent scaling of E, P, and D.** Encoders are small compared with the
   language model; the language model can be parallelized (TP/DP/EP) without
   changing the encoder fleet, and encoder instances can be added or removed on
   their own.
2. **Better TTFT control.** Vision encoding is removed from the critical path of
   prompt prefill, and text-only requests never enter the encoder stage. The
   P/D split can still be tuned separately, as in ordinary disaggregated
   prefill.
3. **Cross-process encoder-cache reuse.** An encoder-cache entry produced by any
   E instance can be loaded by any consumer instance, so repeated images do not
   pay for vision encoding again. In an in-process encoder this reuse is
   confined to a single scheduler/worker.

## Usage

For step-by-step deployment (E+PD and E+P+D, connector choice, health checks,
startup order, and graceful shutdown), see the
[Disaggregated Encoder user guide](../../user_guide/feature_guide/epd_disaggregation.md).
The reference examples are
`examples/disaggregated_encoder/disagg_1e1pd_example.sh` (E+PD) and
`examples/epd_disaggregated/epd_disaggregated_guide.md` (E+P+D).

## How It Works

### 1. Design approach

A load-balancing proxy owns the client-facing OpenAI-compatible API. For a
multimodal request, it waits for E to finish writing the encoder cache. The
instance running prefill consumes those embeddings:

- In E+PD, PD loads the embeddings, runs prefill and generates the response.
- In E+P+D, P loads the embeddings and computes the prompt KV. D uses that
  KV to generate the response. The reference proxy uses a pull-based KV
  connector. The layerwise example uses a decoder-initiated callback.

Text-only requests skip E and follow the same prefill and decode route.

The proxy is a reference implementation, not part of the vLLM Ascend runtime.
The runtime contract that makes EPD work is the encoder-cache connector
interface and the model-runner integration described below.

### 2. Roles and configuration

| Topology | Instance | `--ec-transfer-config` | Other key parameters |
| --- | --- | --- | --- |
| E+PD | E | connector name, `ec_role: ec_producer`, connector extra config | `--mm-encoder-only --gpu-memory-utilization 0.35 --enforce-eager --no-enable-prefix-caching` |
| E+PD | PD | connector name, `ec_role: ec_consumer`, connector extra config | `--gpu-memory-utilization 0.9` |
| E+P+D | E | same as the E+PD E instance | same as the E+PD E instance |
| E+P+D | P | `ec_role: ec_consumer` plus `--kv-transfer-config` with `MooncakeLayerwiseConnector` in the `kv_producer` role | `--gpu-memory-utilization 0.7` |
| E+P+D | D | no EC configuration | `--kv-transfer-config` with `MooncakeLayerwiseConnector` in the `kv_consumer` role |

A dedicated EC producer selects multimodal encoder-only mode in vLLM 0.34.
The example also passes `--mm-encoder-only` explicitly. The E worker
loads the vision tower, computes embeddings, and returns cache handles in
`ec_transfer_params` with zero completion tokens. It has no decoder KV cache.
PD or P reads the cached embeddings during prefill.

### 3. Data plane

**Cache key.** The connector looks up each item's multimodal feature
identifier (`request.mm_features[i].identifier`). With content hashing
enabled, matching media and preprocessing options allow reuse across requests
and instances. A caller-supplied UUID can identify the item. Use a distinct
UUID for different content and forward the same UUID and processing options
to E and the prefill instance.

**E side.** The E (producer) instance runs the multimodal encoder. The model
runner saves each encoded result with
`ECConnector.save_caches(encoder_cache, mm_hash)`; the connector serializes it
to its backend (a safetensors file for `ECExampleConnector`, a Mooncake buffer
for `ECMooncakeConnector`, a pinned `/dev/shm` mmap for `ECCPUConnector`, a
MemCache cluster for `ECMemcacheConnector`).

**Prefill side (P or PD).** On the encoder-cache consumer the schedule proceeds as follows:

1. the scheduler's `update_state_after_alloc` records the `mm_hash` values that
   must be loaded for newly allocated requests;
2. `build_connector_meta()` collects them into the connector metadata;
3. the metadata is attached to `SchedulerOutput.ec_connector_metadata` and sent
   to the workers;
4. on the worker, `start_load_caches(encoder_cache)` loads the entries into the
   encoder cache used by the model forward pass (on Model Runner V2 this is the
   upstream `EncoderCache`);
5. the model reads the embeddings during prefill.

The Ascend integration supplies the connector implementations and the model
runner lifecycle; it does not change the upstream scheduler/worker contract.

### 4. Control plane

The reference proxy routes an image request as follows. The three-stage
branch shows the Mooncake pull protocol.

```mermaid
sequenceDiagram
    participant C as Client
    participant PX as EPD Proxy
    participant E as Encoder (ec_producer)
    participant P as Prefill (optional)
    participant D as Decode/PD
    C->>PX: POST /v1/chat/completions (with image)
    PX->>E: POST /v1/chat/completions (max_tokens=1)
    E->>E: vision encode, save_caches(mm_hash)
    E-->>PX: 200
    alt E+P+D
        PX->>P: POST (max_tokens=1, kv_transfer_params)
        P->>P: load encoder cache and compute prompt KV
        P-->>PX: 200 with kv_transfer_params
        PX->>D: POST with returned kv_transfer_params
        D->>P: Fetch prompt KV through the KV connector
    else E+PD
        PX->>D: POST to the combined PD instance
        D->>D: load encoder cache and run prefill
    end
    D-->>PX: generated response (stream or non-stream)
    PX-->>C: forwarded response
```

### 5. Model runner selection

Model Runner V1 has been removed from vllm-ascend, so Model Runner V2 is the
only runner and the encoder-cache integration has a single implementation: the
runner delegates the encoder-cache contract to the upstream V2 interfaces.
Ascend pieces live in
`vllm_ascend/worker/worker.py`: instances started with `--mm-encoder-only`
use the upstream `MMEncoderModelRunner`; `ensure_ec_transfer_initialized`
registers the connector during worker distributed initialization;
`start_worker_services()` starts connector services after model load, and
`ensure_ec_transfer_shutdown()` stops them during worker shutdown.

The upstream platform's `validate_environ` rejects
`VLLM_USE_V2_MODEL_RUNNER=0` because Model Runner V1 has been removed.
`NPUWorker._make_model_runner` selects the encoder-only runner or the Ascend
V2 runner for the resolved model configuration. The hardware results below
use eager execution.

Encoder-only **pooling** models (BERT/BGE/SigLIP2 with `--runner pooling`) are
a separate feature: they are served as pure embedding models and have no EPD
topology. See the [SigLIP2 guide](../../tutorials/models/SigLIP2.md).

## Interface Design

### CLI: `--ec-transfer-config`

```json
{
  "ec_connector": "<connector name>",
  "ec_role": "ec_producer | ec_consumer | ec_both",
  "ec_connector_extra_config": {"<key>": "<value>"},
  "ec_connector_module_path": "<python module path, optional>"
}
```

- `ec_connector`: registered connector name. Ascend registers its
  implementations in `vllm_ascend/distributed/ec_transfer/__init__.py`.
- `ec_role`: producer (E), consumer (P/PD), or both (single-instance cache).
- `ec_connector_extra_config`: connector-specific keys, listed below.
- `ec_connector_module_path`: when the connector class is not found by name in
  the upstream factory (used by `ECMemcacheConnector`).

Instances that must share cache entries use the same connector and extra configuration.

### Connector extra configuration

| Connector | Keys | Notes |
| --- | --- | --- |
| `ECExampleConnector` | `shared_storage_path` | Directory on a shared filesystem; one safetensors file per `mm_hash` |
| `ECMooncakeConnector` | `mooncake_protocol`, `ascend_mooncake_bounce_arena_size` | `mooncake_protocol` must be `ascend` when set (it defaults to `ascend`); the bounce arena size is optional and is rounded to the direct-memory alignment |
| `ECCPUConnector` | `ec_cpu_bytes` | Pinned `/dev/shm` mmap size; must fit at least one encoder-cache block; single host only |
| `ECMemcacheConnector` | `ec_connector_module_path`, `recv_buffer_tokens` | `ec_connector_module_path` must point to `vllm_ascend.distributed.ec_transfer.ec_memcache_connector`; `recv_buffer_tokens` defaults to 8192 and must be between 2048 and `max_num_batched_tokens`; needs the `memcache_hybrid` package and `MMC_LOCAL_CONFIG_PATH` |

The Ascend ExampleConnector adaptation (`vllm_ascend/patch/platform/patch_example_connector.py`) pins the load device on TP>1 consumers; other paths keep upstream behavior.

### Runner selection

| Environment variable | Effect |
| --- | --- |
| unset | Model Runner V2 |
| `VLLM_USE_V2_MODEL_RUNNER=1` | Model Runner V2 (explicit) |
| `VLLM_USE_V2_MODEL_RUNNER=0` | Not supported: startup error, because Model Runner V1 has been removed |

### Reference proxy options

The reference proxy (`examples/disaggregated_encoder/disagg_epd_proxy.py`)
accepts these opt-in options; the defaults keep the previous behavior:

| Option | Default | Meaning |
| --- | --- | --- |
| `--encode-timeout-seconds` | `0` | Per-request encode timeout; `0` omits the per-request timeout so the shared 100000-second client timeout applies |
| `--prefill-timeout-seconds` | `0` | Per-request prefill timeout |
| `--decode-timeout-seconds` | `0` | Per-request decode timeout, including streaming decode |
| `--encoder-failure-cooldown-seconds` | `0` | Window in which a failed encoder URL is deprioritized when several encoders are configured; `0` or negative disables health-aware ordering |
| `--probe-encoders-on-startup` | off | Probe each encoder `/health` on startup (3 s per probe) and fail fast when unreachable |
| `--shutdown-drain-seconds` | `0` | Positive values bound Uvicorn request draining on SIGTERM (rounded up to whole seconds) |

## Specifications Design

### Idempotency

- A retried encode with the same identifier addresses the same cache entry.
  For `ECExampleConnector` this is one safetensors file under
  `shared_storage_path`.
- Fanout dispatch sends one child request per media occurrence. Repeated
  items can resolve to the same cache entry, including when different E
  instances receive the requests.

### Retry semantics

- The reference proxy makes up to three attempts per stage request: the
  initial attempt plus up to two retries.
- Encoder requests and text-only requests to a combined PD can retry a timeout,
  connection error or upstream 5xx. For P and for D/PD consuming a cache
  handoff, only failures while acquiring or establishing the connection are
  safe to retry. A lost response or upstream 5xx can follow a successful
  handoff, so the proxy reports the error and preserves the original attempt.
- Downstream 4xx responses keep their status and are not retried.
- When several encoder URLs are configured, connection/timeout/5xx failures
  remove the encoder URL from selection for
  `--encoder-failure-cooldown-seconds`; single dispatch and fanout rotation
  then use only the healthy subset, and the proxy falls back to the full list
  only when every encoder is inside the cooldown window. 4xx responses are
  request-side errors and never mark an encoder unhealthy.
- Sending the first streamed chunk also ends the retry window.
- Before the first streamed byte, clients receive the final stage error:
  HTTP 502 for connection failures, 504 for proxy timeouts,
  or the downstream 4xx/5xx unchanged, including 503 for worker unavailability.
  After bytes have been sent, a failure closes the
  stream. Each streaming decode attempt records one outcome and one duration.

### Timeouts

Each stage can get its own per-request timeout through
`--encode-timeout-seconds`, `--prefill-timeout-seconds`, and
`--decode-timeout-seconds` (the last one also covers streaming decode). A
value greater than zero bounds that stage request. The default `0` omits the
per-request timeout so the shared overall client timeout
(`_LEGACY_TOTAL_TIMEOUT_SECONDS = 100_000`) configured on the sessions applies.
Omitting the keyword matters: passing `timeout=None` to aiohttp would replace
the session timeout with `ClientTimeout(total=None)` and disable it.

### Concurrency and crosstalk

- In the layerwise proxy, concurrent or repeated callbacks for the same
  active decode request and KV allocation share the outcome of one prefill
  dispatch. Conflicting allocation parameters receive HTTP 409. After the
  decode request ends, late callbacks receive HTTP 404. If a client leaves
  before the first byte, the proxy keeps the route available until P finishes,
  D replies or the dispatch budget expires. An accepted P dispatch retains
  its own deadline and survives client disconnection.
- In `fanout` mode each encoder request gets a child request ID and retains
  the item's UUID, media options and processor options. P and D share the
  parent request ID. Equal content with the same processing options may
  reuse one encoder-cache entry across requests.
- With the filesystem connector, the scheduler checks for the completed
  cache file before assigning an external load. On a miss, a consumer
  receiving the raw image can encode it locally. Removing a file between
  that check and the worker's load can fail the request. Keep the shared
  directory available until all workers have stopped.

## DFX Analysis

### Configuration validation

- The connector name must be registered; the upstream factory raises a clear
  error for unknown names.
- Connector-specific values are validated when the connector is created, for
  example `ec_cpu_bytes` must be a positive integer, `mooncake_protocol` must
  be `ascend`, and `recv_buffer_tokens` must be within its range.
- `ec_role` must be a role accepted by the connector; `ECCPUConnector`
  currently requires `ec_both`.

### Port conflicts

The E, P, D, and proxy services each bind their own port. The examples use
distinct, overridable ports for every instance; colliding with an already bound
port makes the instance fail at startup, so check the port list before
launching.

### Health checks

- Each vLLM instance exposes `GET /health` and returns 200 only when the engine
  is ready.
- The reference proxy (`examples/disaggregated_encoder/disagg_epd_proxy.py`)
  probes configured peers concurrently with a three-second HTTP timeout.
  An omitted P cluster reports `empty`. E and D are required. With encoder
  cooldown enabled, one responsive E can serve the cluster while a failed E
  is excluded (`degraded`, HTTP 200). Other unreachable routable peers make
  readiness return HTTP 503.
- The layerwise proxy used by the E+P+D guide only exposes `GET /healthcheck`,
  which reports the proxy status and connected instance counts without
  aggregating instance health.
- With `--probe-encoders-on-startup`, the proxy probes every encoder
  `GET /health` once during startup (3 s per request) and raises before
  serving when any instance is unreachable; the default is off.
- Startup order is E, then P/D, then the proxy, waiting for `/health` first.

### Observability

The reference proxy exposes Prometheus text metrics at `GET /metrics`
(implemented without extra dependencies):

| Metric | Type | Meaning |
| --- | --- | --- |
| `epd_requests_total{stage,status}` | counter | stage requests by stage and outcome (`ok`, `http_4xx`, `http_5xx`, `timeout`, `connection`, `cancelled`, `error`) |
| `epd_stage_seconds_bucket/sum/count{stage}` | histogram | stage request latency |
| `epd_retries_total{stage}` | counter | retries performed per stage |
| `epd_encoder_requests_total` | counter | encoder requests sent |
| `epd_mm_items_total` | counter | multimodal items forwarded to encoders |
| `epd_requests_inflight` | gauge | client requests currently being processed |

`/health` keeps its existing contract; the metrics endpoint is additive.

### Shutdown drain

A positive `--shutdown-drain-seconds` value sets Uvicorn's graceful request
deadline, rounded up to whole seconds. On SIGTERM, Uvicorn drains active
requests before the lifespan hook closes the outbound sessions. It cancels
remaining tasks when the deadline expires. Zero preserves Uvicorn's default
graceful shutdown. The ASGI response releases the in-flight gauge on
completion or disconnect.

The EPD test infrastructure records the complete discovered process tree,
exit codes where available, forced kills, and surviving processes. The
graceful-shutdown test rejects a worker that required SIGKILL even if its API
server returned zero, including force-kill diagnostics from the API's own
process manager. Set vLLM `--shutdown-timeout 30` to give its engine process
time to finish; the upstream default of zero can immediately escalate to a
kill. An unavailable descendant exit code is recorded as
unknown, rather than treated as proof of a graceful exit.

### Layerwise failure containment

With separate P and D, one HTTP request maps to one KV allocation. Send
one prompt with `n=1` and beam search disabled. Send independent prompts
as concurrent requests. The proxy rejects batches or parallel sampling
with HTTP 400 before contacting E or D because child requests use different
callback IDs. A list of token IDs still represents one prompt. This limit
does not apply to a combined PD server.

Layerwise E, P and D handoffs retry only connection establishment failures.
`--upstream-timeout-seconds` limits inactivity during each HTTP operation
(default 600 seconds), including the wait for the next stream chunk. A
timeout before the first byte returns HTTP 504. The layerwise proxy gives
in-flight requests 30 seconds to drain on shutdown.

P overlaps layer transfers with the forward pass. Before its scheduler can
reuse source blocks, the worker waits for the last queued layer read to
finish. Metadata queries use a separate socket per peer exchange so that a
delayed reply cannot wake an unrelated receive. On shutdown D cancels
outstanding callbacks and joins the callback thread.

The layerwise proxy has a separate `--prefill-timeout-seconds` option with a
positive finite default of 300 seconds. Its original D response watches the P
dispatch, so a failed or timed-out callback terminates the client request and
releases proxy routing state. It waits for the first backend response byte
before sending HTTP 200, for both streaming and non-streaming requests.

`MooncakeLayerwiseConnector` checks metaserver HTTP status and retries only
connection-establishment failures. Its typed additional configuration
`kv_transfer_timeout_seconds` defaults to 360 seconds and bounds pending D
receives as well as metaserver calls. The existing one-second side-channel
timeout only bounds individual messages; it cannot cover a transfer that
never starts, which is why the separate receive deadline is needed.

An HTTP failure does not establish that remote writes have drained. On a
callback failure, producer failure notification or receive deadline, the D engine stops and must be restarted;
it does not mark the allocation complete or reuse its blocks. Other requests
on that instance are interrupted. This deliberately requires instance recovery
until the protocol can acknowledge cancellation and fence late remote writes.
A failure notification from one P rank does not prove that other P ranks have
stopped writing. It therefore follows the same instance-recovery path instead
of asking D to recompute into the possibly active allocation.
Choose a receive deadline above the proxy deadline and the maximum expected
queue plus prefill time. The failure tests must verify engine termination and
resource cleanup, not merely an HTTP error.

During worker shutdown, layerwise send/receive threads stop before memory is
unregistered. The worker waits for both KV and EC connector shutdown before
releasing layerwise KV registrations and staging buffers, because those
connectors can share the transfer engine. Model cache release follows this
step. A failed thread join or memory unregistration prevents model memory
release; the shared transfer engine is not independently destroyed by KV.

### Logging

The proxy logs a request ID for every client request and each stage transition,
retry, and failure. Each vLLM instance keeps its own log; the E+PD example
script (`disagg_1e1pd_example.sh`) redirects them to files under `LOG_PATH`.

### Benchmark harness

`tools/epd_bench.py` turns one benchmark run into a repeatable markdown + JSON
report. Install `regex` to parse a saved run or use `--help` on a CPU-only machine.

- **Inputs**: run `vllm bench serve` and parse its stdout, or parse a saved
  stdout file with `--bench-output` without running anything. Stage metrics
  come from the reference proxy `/metrics` (`--proxy-metrics-url`) or from a
  JSON list of `{stage, seconds}` rows (`--stage-metrics-json`).
- **Time window**: live stage histograms are sampled before and after the
  benchmark command. Counts, sums and cumulative buckets are subtracted before
  calculating latency. The interval includes benchmark readiness/warmup and
  requires a dedicated proxy. Missing, decreasing or inconsistent counters
  suppress the affected measurement with an explanatory note. A restart whose
  new counters already exceed the old snapshot cannot be detected without an
  instance identifier. Saved stdout and dry-run do not scrape live stage
  metrics; provide matching saved samples with `--stage-metrics-json` instead.
- **Reporting rules**: a value that was not measured renders as `未采集`. A
  missing histogram, a missing `+Inf` bucket or an unparsable field is never
  replaced by a mean. P50/P99 read from `/metrics` are Prometheus histogram
  bucket upper bounds because the endpoint does not expose individual
  durations; the report says so. `ec_transfer_bytes` from
  `--ec-shared-storage-path` is the sum of `*.safetensors` file sizes at report
  time (the ExampleConnector does not clean up), not the bytes moved by this
  run.
- **Provenance**: `benchmark_outcome` records how the numbers were obtained:
  `completed`, `failed`, `timeout`, `dry_run` (command recorded, nothing ran),
  or `parsed_output` (a saved `--bench-output` stdout file; no command is
  recorded). A failed or timed-out run still writes the report with empty
  numbers and a note, so read this field instead of inferring from the command.
- **Exit codes**: `0` report written; `1` a regression exceeded `--tolerance`
  with `--fail-on-regression`; `2` the harness could not produce a trustworthy
  report. Invalid input and report-write failures return `2` without a report;
  a benchmark failure or timeout returns `2` with the report and a note, and `2`
  takes precedence over `1`. A baseline reporting failed requests or zero
  successes cannot establish a performance improvement. Non-finite values
  are excluded. With no comparable metric, `--fail-on-regression` returns `2`.

## Limitations

- **VL encoder graph**: `compilation_config.cudagraph_mm_encoder=True` is
  supported by Model Runner V2; Model Runner V1 has been removed, so there is
  no V1 fallback. The EPD examples do not enable the encoder graph.
- **EC + Pipeline Parallel** is unverified (marked unknown in the feature
  matrix).
- **ECCPUConnector** supports a single host only; it is not a cross-node EPD
  connector.
- **ECMooncakeConnector** needs a Mooncake deployment and shared storage.
- **ECExampleConnector** needs a shared filesystem with identical absolute paths
  on E and the prefill instance (P or PD).
- The two-card E+PD suite covers standalone encoding, concurrent requests,
  disconnect/restart and shutdown. The four-card suite exercises E+P+D with
  MooncakeLayerwise KV. Both use `ECExampleConnector`. The other EC
  connectors and EC + Pipeline Parallel require separate hardware validation.

## Hardware validation

On single-node Ascend 910B3, vLLM 0.34 with CANN 9.2.1 served the
Qwen2.5-VL-3B vision tower independently. It skipped the LM-only checkpoint
shard, returned zero completion tokens and produced a BF16 encoder cache.
In E+P+D, the prefill worker opened the two files identified by the encoder
response. The decode worker recorded remote KV hits.

Sixteen short prompts ran at concurrency four in each of four topologies,
once streaming and once non-streaming. All 128 results matched on text,
finish reason and token counts. The non-streaming checks also matched
completion token IDs. E+P+D used `ECExampleConnector` for embeddings and
`MooncakeConnectorV1` for KV pull, with one card per stage.

Use the [four-topology replay guide](https://github.com/vllm-project/vllm-ascend/blob/main/examples/disaggregated_encoder/replay_pull.md)
for the exact prompt generator, launch commands, accuracy checks and
measurement procedure. The table below uses that 16-request workload.
The separate 12-request CLI run later in this section uses random images.

| Warm eager BF16 topology | Requests/s | P50 TTFT (ms) | Mean E / P / D (ms) | HTTP TCP payload (bytes) |
| --- | ---: | ---: | --- | ---: |
| Single instance | 8.68 | 225.2 | — | 50,272 |
| E+PD | 8.00 | 246.4 | 21.3 / — / 410.9 (PD) | 136,497 |
| E+P+D | 5.10 | 546.9 | 19.3 / 128.7 / 578.3 | 190,831 |
| E+P+D fanout | 5.24 | 529.7 | 22.1 / 137.5 / 531.4 | 194,307 |

These streaming measurements include stage queuing and HTTP round trips.
Payload is the sum on the service and proxy loopback ports, counted once per
packet. Sampled process HBM was 26,182 MB for the single instance, 4,594 MB
for E, 26,202 MB for PD, 25,865 MB for P and 26,339 MB for D. Both three-stage
runs recorded 1,562 remote KV token hits. A separate Qwen3-0.6B plain P+D
regression matched single-instance tokens on all five inputs and logged
143,360 KiB of layerwise KV transfers.

The Qwen3-VL-8B layerwise E2E checks both an exact caption against a standalone
instance and an increase in the decode worker's external KV hits. Interleaved
K/V layouts require physical per-block strides on both peers. Run the same
connector revision on P and D.

Qwen2.5-VL-7B also matched standalone captions on the first request after an
encoder restart and with four different images submitted concurrently. On A2,
BF16 batch-invariant serving with the AscendC batch-invariant package uses the
native fused bias projection to preserve these cold-cache captions. Test the
first request on a newly started consumer before warming its prefix cache.

Run the repository suites on a configured single host with the model weights
and vLLM test images available:

```bash
ASCEND_RT_VISIBLE_DEVICES=0,1 python -m pytest -sv tests/e2e/pull_request/two_card/epd
ASCEND_RT_VISIBLE_DEVICES=0,1,2 python -m pytest -sv tests/e2e/pull_request/four_card/epd
```

For a separate CLI throughput check, start the single-instance and E+P+D
endpoints with the same model and served name. Repeat this command for each
port. With the settings below each run completed all 12 requests. Single-instance
throughput was 5.18 requests/s and E+P+D throughput was 3.17 requests/s.

```bash
MODEL=Qwen/Qwen2.5-VL-3B-Instruct
PORT=8000
vllm bench serve --backend openai-chat --endpoint /v1/chat/completions \
  --model "$MODEL" --served-model-name "$MODEL" --port "$PORT" \
  --dataset-name random-mm --input-len 64 --output-len 8 \
  --num-prompts 12 --max-concurrency 4 --seed 42 --random-mm-base-items-per-request 1 \
  --random-mm-limit-mm-per-prompt '{"image":1,"video":0}' \
  --random-mm-bucket-config '{"224,224,1":1.0}'
```

## Regression follow-up: 2026-12-11

The seven runtime/proxy/test fixes were replayed onto PR #22877 at
`dc6eecdd3`, followed by preservation of backend HTTP statuses and a CPU test
fixture correction. The integrated revision tested below is `31f8a634a`.
Earlier full EPD hardware validation used local revision `9ab43782c`: ten
repository E2E cases passed, including Qwen2.5-VL-7B encoder/fault/concurrency
cases and Qwen3-VL-8B layerwise handoff. Those results are not a rerun of EPD
on the newer integration base.

### Full unit suite

Both revisions used vLLM 0.34.0 (`62d4bc3c7`), torch 2.10.0,
torch-npu 2.10.0.post7, pytest 8.4.2, and six workers with file-level
distribution. No failure cutoff, deselection, or assertion relaxation was used.

| Ascend revision | Passed | Skipped | Failed |
| --- | ---: | ---: | ---: |
| Previous PR head `dc6eecdd3` | 27,190 | 155 | 9 |
| Integrated fixes `31f8a634a` | 27,260 | 155 | 5 |

All five failures also occur on the previous PR head:

- Four `test_packed_dequant_preserves_signed_codes_and_scales` cases detect
  the host's `/dev/davinci_manager` despite CPU mocks and attempt NPU access.
- `test_dispatch_cap_matches_installed_kernel` detects an installed
  `fla_npu` kernel with an eight-token window, whereas the repository expects
  the newer window-loop kernel. This dependency mismatch remains unresolved.

The previous PR also had four failures in GDN dispatch, environment parsing
and 310P attention masks; their absence is not attributed to these fixes. One newly added BF16
registration test originally lacked optional Triton mocks on CPU; it was
corrected and the complete suite was rerun. The final suite is not fully green.

```bash
TORCH_DEVICE_BACKEND_AUTOLOAD=0 python -m pytest -q \
  -n 6 --dist loadfile --maxfail=0 tests/ut --junitxml=full-unit.xml
```

On this NPU host, a test-process-only `PATH` shim made `npu-smi` return 1 so
the existing `tests/ut/conftest.py` selected its CPU mocks. `TMPDIR` pointed
to the workspace volume. The system tools and device files were unchanged.
The earlier attempt with device access aborted after worker crashes and a
full container temporary filesystem; it is excluded from the completed totals.

### Same-card text comparison

Historical MRV1 used Ascend `17f07e31f` and vLLM v0.33.0 `4ba787ec9`;
integrated MRV2 used Ascend `31f8a634a` and vLLM 0.34.0 `62d4bc3c7`.
Both ran Qwen3-0.6B on physical 910B3 NPU 0, sequentially in
MRV1 → MRV2 → MRV2 → MRV1 order. Each fresh server received 16 non-streaming
and 16 streaming warmup/check requests, followed by three rounds of 64
streaming requests at concurrency four. Each mode therefore has 896 responses
and six timed rounds per runner. Reported values are medians of those rounds.

The shared settings were BF16, TP=1, eager, 4096-token context and batching
limits, four sequences, memory utilization 0.45, no prefix caching or async
scheduling, temperature 0, seed 42, thinking disabled, and at most 32 output
tokens. Eight repeated prompts cover facts, arithmetic, Chinese, Python,
colors, caching, translation and a longer summary. Input lengths were
`26,25,19,21,21,24,21,290`; output lengths were `2,15,15,32,7,24,8,10`.

| Default mode (`VLLM_BATCH_INVARIANT=0`) | Requests/s | Output tokens/s | P50 TTFT (ms) | P50 latency (ms) |
| --- | ---: | ---: | ---: | ---: |
| Historical MRV1 | 4.718 | 66.643 | 107.01 | 723.54 |
| Integrated MRV2 | 5.036 | 71.129 | 102.30 | 685.47 |

MRV2 throughput was 6.73% higher and TTFT 4.40% lower in this experiment;
the earlier 2.34% throughput decrease measured on different cards was not
reproduced. This is a comparison of complete software stacks, not an isolated
runner optimization: their Transformers/tokenizers versions were
5.14.1/0.22.2 and 5.19.0/0.23.1 respectively. No general speedup is claimed.

Default-mode exact output checks passed for 895/896 responses. One streaming
translation in the second MRV2 process changed from "Today the sun was
shining well." to "Today the sun was very bright." Both used eight output
tokens, so the timed workload lengths were unchanged. Request IDs, completion
markers, usage and finish reasons matched. This run is not an all-exact
accuracy pass and its failed comparison result is retained.

Both versions used CANN 9.2.1, torch 2.10.0 and torch-npu 2.10.0.post7.
Sampled process memory was 28,280 MB for MRV1 and 28,272 MB for MRV2, including
the reserved KV cache, not just weights. All four model servers exited with
code 0 and released their NPU processes and listening port.

#### Deterministic-mode follow-up

The same 896-request ABBA experiment with `VLLM_BATCH_INVARIANT=1` produced
stable outputs within each runner, but one of the eight prompts consistently
used different wording across versions: the MRV1 cache explanation had 24
tokens and MRV2 had 23. Thus 840/896 responses matched the MRV1 reference
exactly; deterministic execution does not establish cross-version equality.
Measured MRV1/MRV2 throughput was 3.676/3.782 requests/s and TTFT was
163.05/162.50 ms. Output lengths differ here, so these request rates are not
used to claim a runner speedup.

A separate control ran the previous PR head `dc6eecdd3` with the same
vLLM 0.34 environment, deterministic mode, physical card and 224-request
workload. All 224 outputs matched integrated MRV2, including the cache
explanation and non-streaming token IDs. The stable wording difference
therefore predates these fixes. This control measured 3.787 requests/s and
162.81 ms TTFT; it is one control startup, not another ABBA experiment.

The default-mode isolated translation difference remains recorded; neither
experiment establishes universal token-for-token equality between historical
MRV1 and current MRV2. The EPD-versus-colocated checks described above are
separate, same-version comparisons.

### Reproduction settings and remaining validation

Use independent historical/current Python environments and source checkouts.
Select `VLLM_USE_V2_MODEL_RUNNER=0` only for historical MRV1, and `1` for
MRV2. Keep the existing CANN paths when prepending the selected Ascend/vLLM
checkouts to `PYTHONPATH`. The complete common server command is:

```bash
ASCEND_RT_VISIBLE_DEVICES=0 VLLM_USE_V2_MODEL_RUNNER=1 \
VLLM_BATCH_INVARIANT=0 OMP_NUM_THREADS=4 PYTHONHASHSEED=0 \
TORCH_DEVICE_BACKEND_AUTOLOAD=0 \
python -m vllm.entrypoints.cli.main serve /path/to/Qwen3-0.6B \
  --served-model-name t3-vl --host 127.0.0.1 --port 19600 \
  --enforce-eager --dtype bfloat16 --max-model-len 4096 \
  --max-num-batched-tokens 4096 --max-num-seqs 4 \
  --gpu-memory-utilization 0.45 --enable-request-id-headers \
  --no-enable-prefix-caching --no-async-scheduling \
  --additional-config '{"ascend_compilation_config":{"fuse_norm_quant":false}}'
```

The installed `custom_transformer` vendor directory must be present in
`ASCEND_CUSTOM_OPP_PATH` and its `op_api/lib` in `LD_LIBRARY_PATH`. Wait for
`/health`, replay the fixed prompts with the request settings above, then
send SIGTERM and wait for exit before starting the next runner on that card.
Preserve per-request responses and per-round measurements, including failed
comparisons; do not substitute an HTTP 200 for output validation.

The exact repeated inputs and common chat request body are:

```python
prompts = [
    "What is the capital of France? Answer with the city name only.",
    "Calculate 7 times 8. Answer with the number only.",
    "用一句话描述蓝色的大海。",
    "Write a Python function that adds two integers.",
    "Name three primary colors, separated by commas.",
    "Explain why a cache helps model inference in one sentence.",
    "Translate into English: 今天阳光很好。",
    "Summarize in one sentence: " + "The tokenizer splits each sentence into smaller tokens. " * 30,
]
body = {
    "model": "t3-vl", "temperature": 0, "seed": 42, "max_tokens": 32,
    "chat_template_kwargs": {"enable_thinking": False},
    "messages": [{"role": "user", "content": prompts[index % len(prompts)]}],
    "stream": streaming,
}
if streaming:
    body["stream_options"] = {"include_usage": True}
else:
    body["return_token_ids"] = True
```

Use one unique `x-request-id` per request and check the returned chat ID and
single SSE completion marker. The reference client used `requests.post`,
`iter_lines(chunk_size=1)` and `ThreadPoolExecutor(max_workers=4)`. Start the
round timer before constructing the pool; divide 64 by its completion time
for requests/s. TTFT is measured to the first nonempty content delta.

This validation does not clear the five baseline UT failures. It also does
not establish compatibility with fetched main `d4083dcc1`, which requires
torch/torch-npu 2.13 rather than this host's 2.10 stack. Main-branch merge/CI
and EPD hardware validation on the newly integrated base remain outstanding.
