# Disaggregated-prefill

This document introduces the disaggregated-prefill feature, which forwards prefill to P nodes and decode to D nodes and exchanges KV cache between them through the Mooncake connector modes, to optimize TTFT and TPOT for disaggregated-prefill deployment on A2 and A3 hardware.

## Why disaggregated-prefill?

This feature addresses the need to optimize the **Time Per Output Token (TPOT)** and **Time To First Token (TTFT)** in large-scale inference tasks. The motivation is two-fold:

1. **Adjusting Parallel Strategy and Instance Count for P and D Nodes**
   Using the disaggregated-prefill strategy, this feature allows the system to flexibly adjust the parallelization strategy (e.g., data parallelism (DP), tensor parallelism (TP), and expert parallelism (EP)) and the instance count for both P (Prefiller) and D (Decoder) nodes. This leads to better system performance tuning, particularly for **TTFT** and **TPOT**.

2. **Optimizing TPOT**
   Without the disaggregated-prefill strategy, prefill tasks are inserted during decoding, which results in inefficiencies and delays. Disaggregated-prefill solves this by allowing for better control over the system's **TPOT**. By managing chunked prefill tasks effectively, the system avoids the challenge of determining the optimal chunk size and provides more reliable control over the time taken for generating output tokens.

---

## Usage

vLLM Ascend supports the following KV cache transfer modes:

- **MooncakeConnectorV1** loads the Ascend `MooncakeConnector` class. D nodes pull KV cache from P nodes.
- **MooncakeLayerwiseConnector**: P nodes push KV cache to D nodes in a layered manner.
- **MooncakeD2RHConnectorV1**: D nodes pull KV cache into local host memory before loading it into device memory.

For step-by-step deployment and configuration, refer to the following guide:
[PD disaggregation multi-node deployment guide](https://docs.vllm.ai/projects/ascend/en/latest/tutorials/features/pd_disaggregation_mooncake_multi_node.html)

---

## How It Works

### 1. Design Approach

Under the disaggregated-prefill, a global proxy receives external requests, forwarding prefill to P nodes and decode to D nodes; the KV cache (key-value cache) is exchanged between P and D nodes via peer-to-peer (P2P) communication.

### 2. Implementation Design

Our design diagram is shown below, illustrating the pull and push schemes respectively.
![Disaggregated prefill pull](../../assets/disaggregated_prefill_pull.png)
![Disaggregated prefill push](../../assets/disaggregated_prefill_push.png)

#### Mooncake Connector

1. The request is sent to the proxy's `_handle_completions` endpoint.
2. The proxy calls `select_prefiller` to choose a P node and forwards the request, configuring `kv_transfer_params` with `do_remote_decode=True`, `max_completion_tokens=1`, and `min_tokens=1`.
3. After the P node's scheduler finishes prefill, `update_from_output` invokes the schedule connector's `request_finished` to defer KV cache release, constructs `kv_transfer_params` with `do_remote_prefill=True`, and returns to the proxy.
4. The proxy calls `select_decoder` to choose a D node and forwards the request.
5. On the D node, the scheduler marks the request as `RequestStatus.WAITING_FOR_REMOTE_KVS`, pre-allocates KV cache, calls `kv_connector_no_forward` to pull the remote KV cache, then notifies the P node to release KV cache and proceeds with decoding to return the result.

#### Mooncake Layerwise Connector

1. The request is sent to the proxy's `_handle_completions` endpoint.
2. The proxy calls `select_decoder` to choose a D node and forwards the request, configuring `kv_transfer_params` with `do_remote_prefill=True` and setting the `metaserver` endpoint.
3. On the D node, the scheduler uses `kv_transfer_params` to mark the request as `RequestStatus.WAITING_FOR_REMOTE_KVS`, pre-allocates KV cache, then calls `kv_connector_no_forward` to send a request to the metaserver and waits for the KV cache transfer to complete.
4. The proxy's `metaserver` endpoint receives the request, calls `select_prefiller` to choose a P node, and forwards it with `kv_transfer_params` set to `do_remote_decode=True`, `max_completion_tokens=1`, and `min_tokens=1`.
5. During processing, the P node's scheduler pushes KV cache layer-wise; once all layers pushing is complete, it releases the request and notifies the D node to begin decoding.
6. The D node performs decoding and returns the result.

##### Sparse SFA C8 cache transfer

For SFA models, `MooncakeLayerwiseConnector` can transfer the contiguous packed C8 main cache directly. Attention writes the quantized NoPE data, BF16 RoPE data and dynamic scales before recording the cache-write event. The connector waits for that event and copies the bytes without applying the legacy K/V INT8 quantization again. Indexer K and its scale tensor are transferred as separate components of the same physical layer.

For FP8 main and indexer caches, configure both P and D with `--kv-cache-dtype fp8 --attention_config.indexer_kv_dtype fp8`. Both ends must use matching cache layouts. This path requires main and indexer components to share one KV cache group with the same block-size scale. Noncontiguous packed main caches, TurboQuant, and DCP-replicated indexer layouts with different component block-size scales remain unsupported.

This transfer path still requires end-to-end validation on Ascend hardware, including configurations that combine it with `AscendStoreConnector` through `MultiConnector`.

#### Mooncake V2 Layerwise Push Connector

Set `kv_connector` to `MooncakeConnectorV2` and
`kv_connector_extra_config.use_layerwise` to `true` on both P and D, with
`kv_role` set to `kv_producer` and `kv_consumer`, respectively. For example, on P:

```json
{
  "kv_connector": "MooncakeConnectorV2",
  "kv_role": "kv_producer",
  "kv_connector_extra_config": {"use_layerwise": true}
}
```

`use_layerwise` defaults to `false`, which keeps the pull-based behavior.
Explicit `MooncakePushConnector` and `MooncakePullConnector` names remain
supported and always select their respective modes. When using `MultiConnector`,
set `use_layerwise` in the Mooncake child's `kv_connector_extra_config`.

Set `kv_connector_extra_config.kv_transform` to `c8_to_tq4`, `bf16_to_tq4` or
`bf16_to_c8` on both sides to convert SFA packed pages between the producer and
decoder cache formats. It applies to both V2 modes: pull converts on the
decoder and push converts on the producer. The selected mode is exchanged per
layer; a layer whose layout does not match the selected mode fails instead of
falling back to a same-format copy, and indexer or same-format layers keep
their normal transfer path. With `MultiConnector`, set the key in the Mooncake
child's `kv_connector_extra_config`; a value on the parent is ignored.

Use
`examples/disaggregated_prefill_v1/load_balance_proxy_layerwise_server_example.py`
as the proxy. This experimental path supports PCP/TP routing and PP layer
lookup. KVPP can be enabled on P for supported MLA/SFA models with DCP=1 on P.
Each target layer's persistent owner supplies the layer to every D worker that
holds it. With DCP on D, the Push transfer selects the destination's token
stripes for sequence-sharded caches. Replicated draft caches use the usual
replica selection.

The proxy sends the request to D first. After allocating blocks, D's scheduler
submits an immutable destination snapshot to a background HTTP event loop,
which posts to the proxy's `/v1/metaserver`. The scheduler continues scheduling
without waiting for HTTP. The proxy forwards the destination parameters to P.
No Mooncake bootstrap server or worker Ready handshake is used.

While P has outstanding transfers, its scheduler sets `has_sync_kv_loads=True`
so that `start_load_kv()` prepares request state before forward and layer hooks.
P queries D's scheduler metadata service for cache layouts. Its transfer
pool writes each layer and sends completion to D workers. D waits for all P
ranks, including ranks with no data to send, before reporting receive completion.
Completions that arrive before D's worker allocation metadata are buffered.
Push uses 64 transfer threads per P worker by default. Set
`kv_connector_extra_config.transfer_max_workers` to override this limit; setting
it to `32` restores the previous limit. Pull retains its default of 32 threads.
Requests targeting the same D worker and sharing the same pending WRITE
dependencies send one batched DONE and receive one ACK. No timer waits to fill
a batch, and each request retains its own success or failure status. Deploy
P and D with versions that both support batched completion messages; a new D
also accepts the original single-request DONE format.
P waits for this step's metadata queries and WRITEs before returning worker
results. DONE/ACK continues in the background, and request bookkeeping is retired
after every destination's notification finishes. Normal prefill completion
releases KV without delay-free; asynchronous scheduling remains enabled. This
path currently assumes
successful transfer; request-level transfer failure reporting is TODO. Early
cancellation still retains the existing delayed-release protection.

P follows this lifecycle:

1. `update_state_after_alloc()` records source blocks. `build_connector_meta()`
   appends new chunk blocks and snapshots the scheduled prompt token range.
2. `start_load_kv()` installs the chunk metadata and starts or reuses the D
   metadata query. Destination topology is checked once per request after the
   query completes. The previous step's sends have already been drained.
3. `save_kv_layer()` records a device event for the layer's caches and submits
   available ranges to the transfer pool. SWA, circular and Mamba caches wait
   for the final chunk; non-owner ranks send DONE without a WRITE.
4. The runner calls `wait_for_save()` to publish remaining cache ranges and
   drain this step's transfers. With speculative decoding, this happens during
   finalization after draft execution. `get_transfer_results()` polls results
   without invoking this barrier or marking unfinished caches ready.
5. `request_finished()` releases normally completed requests immediately and
   sends a worker bookkeeping cleanup notice on the next step. Published
   requests cancelled before completion keep their blocks until workers report
   `finished_sending`; only those cancellations are forwarded to core for
   delayed release. P preemption remains unsupported and is a TODO.

Layer cache grouping uses the name prefix before the first numeric component
and the extracted layer index. For example, `model.layers.0.attn` and
`mtp.layer.0.self_attn` belong to separate namespaces even though both have index
zero. Names must still contain the numeric layer index expected by
`extract_layer_index()`. With multiple namespaces, layer hooks publish only
their own group's caches; final flushing and DONE submission happen in
`wait_for_save()` after draft execution rather than at the largest layer index.

The existing metaserver responds after P finishes. Consequently, outstanding
HTTP requests occupy pool threads for that duration. A multi-prompt request
must fit within both D's concurrent allocation capacity and the HTTP pool.
Otherwise waiting sibling notifications can exhaust the pool. Connection
establishment failures are retried up to three attempts; response failures are
not replayed because P may already have been dispatched. Background HTTP
failures are collected in a later scheduling step and sent to D workers. A
connection-establishment failure finishes that receive as failed. Invalid
metaserver URLs and rejected pool submissions also fail new receives before
publishing their addresses. When P may
already have been dispatched, D marks the receive failed but retains its blocks
until all P ranks report drained writes. Late HTTP errors do not reopen completed
receives. Each request is assumed to use one P engine with a fixed topology.
On D, missing terminal completions and unconfirmed WRITE drain mark only the
affected receive as failed; they do not stop the worker. Failure is reported together with receive completion
once all source WRITEs are confirmed drained. Until then, the request and its
blocks remain pending (client cancellation can end the request but does not
release its blocks). A late drained DONE can complete the receive.
Cancellation/drain recovery for a permanently lost P is not yet
implemented, so repeated failures can exhaust D's available KV blocks. A failure
of the shared DONE listener remains fatal.

#### Mooncake D2RH Connector

D2RH (device-to-remote-host) splits KV cache transfer into two stages:
**P HBM → D DRAM → D HBM**. Once the first stage completes, P can release the
transferred KV cache without waiting for D's host-to-device (H2D) copy or decoding.

![D2RH KV cache transfer workflow](../../assets/disaggregated_prefill_d2rh.png)

The pull arrows in the diagram represent requests, not the direction of KV data.

1. **Route the request (1–3):** The proxy selects P, waits for prefill to finish,
   and forwards the request and KV transfer metadata to D.
2. **Stage KV cache (4–6):** D's scheduler asks its workers to pull the required
   KV cache from P HBM into D DRAM. The workers notify P when the first-hop reads
   complete, allowing P to release the corresponding cache.
3. **Load and decode (7–10):** The workers notify D's scheduler that staging is
   ready. D allocates the required device blocks and loads the staged KV cache
   into HBM. Decoding starts only after the required H2D transfers complete.

Valid host-cache hits avoid repeated P-to-D transfers. Valid D-local HBM prefix
hits can also reduce H2D copies; a host-cache hit alone is not an HBM hit. Host
blocks remain pinned until all H2D reads using them finish.

To enable this mode, set `"kv_connector": "MooncakeD2RHConnectorV1"` in
`--kv-transfer-config` on both nodes, with `"kv_role": "kv_producer"` on P and
`"kv_role": "kv_consumer"` on D. Keep the `prefill` and `decode` parallelism
settings consistent with the deployment and reserve enough host memory on D
for staging.

For startup scripts and a proxy example, see
[D2RH Deployment on Atlas 850E SuperPoD (Air-Cooled) (UBoE)](../../tutorials/features/pd_disaggregation_mooncake_multi_node.md#d2rh-deployment-on-atlas-850e-superpod-air-cooled-uboe).

#### DSA Host KV offload with MooncakeConnectorV2

Mooncake V2 Pull can transfer sparse-attention KV from Prefill into the Decode
node's existing `SparseKVOffloadManager` Host pool. Main KV lands through a
bounded HBM staging window; indexer and hot/tail KV use direct HBM reads.
Receive completion drains all pending Host copies before Decode uses the KV.

- Use ModelRunner V2 and a direct `MooncakeConnectorV2` on both nodes.
- Enable `sparse_kv_offload_config` only on Decode and keep `use_fused_overlap=false`.
- Use Atlas A3; **950DT&950PR products are not supported**.
- Route the same original prompt to both nodes and discard Prefill's first output token.

See [Mooncake V2 with SFA KV Offload](../../user_guide/feature_guide/mooncake_sfa_v2.md)
for Prefill/Decode configuration, parameter defaults, staging options and constraints.
The existing `SfaRemoteD2HConnector` retains its separate MemFabric transfer protocol.

### 3. Interface Design

Taking MooncakeConnector as an example, the system is organized into three primary classes:

- **MooncakeConnector**: Base class that provides core interfaces.
- **MooncakeConnectorScheduler**: Interface for scheduling the connectors within the engine core, responsible for managing KV cache transfer requirements and completion.
- **MooncakeConnectorWorker**: Interface for managing KV cache registration and transfer in worker processes.

#### V1 Mooncake internal layering

The V1 Mooncake connectors keep their registration names and user-facing configuration, but their internals are split into a shared `mooncake_v1` package so that the wire protocol, transport helpers and pure-computation helpers no longer live inside the two engine-facing modules and can be unit-tested on their own.

| Module | Responsibility |
|---|---|
| `kv_p2p/mooncake_v1/common/protocol.py` | Wire message constants (`GET_META_MSG`, `DONE_RECVING_MSG`, `DONE_SENDING_MSG`, `FAILED_SENDING_MSG`) and the shared metadata structures `PullAgentMetadata`, `LayerwiseAgentMetadata`, `LayerMetadata`, `RemotePortInfo`. Existing fields and defaults are preserved; layerwise metadata adds an optional physical block stride. |
| `kv_p2p/mooncake_v1/common/tracker.py` | `KVCacheTaskTracker`: finished-request set consumed by the scheduler plus the delayed-free queue that bounds how long the prefill node keeps KV blocks alive after an aborted request. |
| `kv_p2p/mooncake_v1/common/transport.py` | V1 socket lifetimes, DEALER support and polling. |
| `kv_p2p/mooncake_v1/common/endpoints.py` | Handshake base/handshake port formulas for both connector families. The two historical pull and layerwise formula sets are kept independent; they are not merged. |
| `kv_p2p/mooncake_v1/common/block_selection.py` | `GroupTransferInfo` and pure helpers for scheduler block selection/truncation and worker planning of the Mamba state-bearing block. |
| `kv_p2p/mooncake_v1/pull/metadata.py` | Pull request metadata types `ReqMeta`, `GroupPull` and `MooncakeConnectorMetadata`. |
| `kv_p2p/mooncake_v1/pull/transfer_plan.py` | Pure transfer-plan helpers of the pull family: KV-head grouping, CP parameter validation/group metadata, port mapping and HMA shared-port balancing, remote host/port resolution, CP block-size parameters, kernel block parameters and explicit Mamba state blocks. |
| `kv_p2p/mooncake_v1/layerwise/metaserver.py` | `MetaserverClient`: the TLS/plain `httpx.Client` construction, retry loop and idempotent `close()` used by the layerwise scheduler. |
| `kv_p2p/mooncake_v1/layerwise/step.py` | Per-forward transfer planning and layer/event progress. Producer callbacks reuse one controller per prepared forward; consumer and empty steps bypass send planning. |

**Module boundary.** In `mooncake_v1`, `base/` contains the shared connector interface and worker lifecycle. Pull and Layerwise each own their scheduler, worker, transfer threads and request metadata. The original `kv_p2p/mooncake_connector.py` and `kv_p2p/mooncake_layerwise_connector.py` modules re-export the existing names for callers and `KVConnectorFactory`.

**Dependency direction.** The shared V1 code never imports the registered entry modules. V1 Layerwise, V2 Push and SFA PD use `kv_p2p/layerwise_params.py` to resolve each proxy prompt's transfer flags and destination before using its KV state.

**Transfer planning.** Workers select local and remote Mamba state blocks before enqueueing transfers. In layerwise align mode, the last committed token selects the state on each side, excluding speculative slots. Layerwise plans use request copies and leave scheduler metadata unchanged. Pull retains full block tables for reformatting and D2RH. The Pull planner counts reads for each prefill port across all decoder ranks after replica selection and Mamba routing. The [DCP support matrix](../../user_guide/feature_guide/context_parallel.md) still applies.

Rejected Pull plans pass through the receive queue for completion and prefill cleanup. Rejected Layerwise plans keep their routing metadata so the sender can notify the decoder.

**Receive results.** Layerwise waits for terminal notifications from all expected, distinct senders before reporting a receive as complete. For mixed Mamba and attention models, all Mamba writers report completion after draining their queues, including those with no blocks in the final attention layer. A failed sender marks the request failed while the remaining senders drain. Conflicting sender counts leave the receive pending.

`get_transfer_results()` reports explicit peer failures through request IDs in both `failed_recving` and `finished_recving`. It keeps group-local block IDs out of `invalid_block_ids`. The default `kv_load_failure_policy` is `fail`. Supported non-hybrid deployments can opt into `recompute`. Ascend rejects that setting for hybrid models. The legacy `get_finished()` pair retains block-error reporting for single-group callers. Both polling APIs consume the same results once.

**Request identity.** Upgraded D schedulers send the internal request ID as `remote_request_id`. When vLLM disables request ID randomization, D generates a fresh identifier for each receive. P echoes it in terminal notifications so a retry with the same external ID cannot complete a different receive. Early generation-bearing results are retained until worker registration, including when a poll occurs first. Pending unmatched results and recent completed IDs each have a bounded 65,536-entry budget; exceeding the unmatched budget raises instead of silently losing a completion. Legacy notifications without a generation retain their previous external-ID matching behavior.

**Dispatch.** The layerwise example proxy registers a fresh request ID and a snapshot of the current prompt for each decoder retry or recomputation. Retries of the same registration share a single prefill dispatch. The proxy retries a prefill POST only when connection establishment or pool acquisition fails.

**Metaserver errors.** A registration may publish D block addresses only after the scheduler executor accepts it. D retries connection and pool establishment failures up to three attempts. An undispatched request can finish as failed immediately. If dispatch is uncertain, D keeps the blocks until all expected senders finish. Their actual transfer results determine success or failure, even if P takes longer than the 30-second HTTP read timeout. Late HTTP errors cannot reopen a completed receive. The write timeout is 30 seconds and connect and pool timeouts are 5 seconds each.

**Completion prompt lists.** The example proxy sends one transfer entry per prompt on both endpoints. Only uncached prompts go into the single prefill request. A local hit registers without publishing a destination. Each remaining prompt retains its own D block table and request IDs even when its index in the shorter P list changes. An all-local batch needs no prefill request. Use one sample per prompt and send each prompt embedding separately. The proxy rejects inputs that cannot be mapped to distinct KV destinations.

**Prefix hits.** D records the aligned hit count during cache lookup, before allocation updates the request's computed token count. P skips the shared prefix in every chunk. When the two endpoints use different kernel block sizes, P computes the destination from D's page stride and the offset within that page. For hybrid models, P removes the final prompt token before its own cache lookup so a warm prefix still leaves a token to compute.

**Source cache lifetime.** Layerwise sends overlap computation within a forward. The runner's final `wait_for_save()` drains its send queue before the next forward can overwrite source blocks, including after cancellation. This wait checks sender health and raises on fatal failure or shutdown. Full-queue publication also checks health while waiting. Cancelled producer requests are removed from scheduler bookkeeping even when their final prefill chunk was never scheduled.

**Sleep and wake.** Pull and Layerwise unregister shared KV regions before the allocator releases device memory. Waking the KV cache restores each region once, including Layerwise staging buffers. Normal shutdown removes staging buffers from future restores and keeps their storage alive until the next safe unregister or engine release.

**Lifecycle.** Both V1 connectors implement idempotent `shutdown()`. Workers reject new registrations once shutdown starts. Pull joins its transfer threads and drains the receive executor before closing sockets. Layerwise closes each outgoing handshake socket and its ZMQ context after the metadata exchange and waits for active handshakes before releasing cache storage. Its scheduler closes the HTTP client and cancels queued futures before joining the executor.

If a thread or the receive executor times out, the worker retains resources in use and retries cleanup when the timed-out work exits. Calling `shutdown()` again also retries incomplete cleanup. Only a failed startup rolls back the worker's own native registrations. Later attempts retry only the regions that failed to unregister.

A worker rejects a ready signal if the thread has exited or reported a fatal error. Fatal thread errors propagate during result polling and, for layerwise, at step entry and while draining saves. This prevents a receive from being reported complete while writes may still be in flight. Decode and protocol errors remain recoverable and are logged.

### 4. Specifications Design

This feature is flexible and supports various configurations, including setups with MLA and GQA models. It is compatible with A2 and A3 hardware configurations and facilitates scenarios involving equal TP setups and certain unequal TP setups across multiple P and D nodes.

| Feature                       |      Status    |
|-------------------------------|----------------|
| A2                            | 🟢 Functional  |
| A3                            | 🟢 Functional  |
| equal TP configuration        | 🟢 Functional  |
| unequal TP configuration      | 🟢 Functional  |
| MLA                           | 🟢 Functional  |
| GQA                           | 🟢 Functional  |

- 🟢 Functional: Fully operational, with ongoing optimizations.
- 🔵 Experimental: Experimental support, interfaces and functions may change.
- 🚧 WIP: Under active development, will be supported soon.
- 🟡 Planned: Scheduled for future implementation (some may have open PRs/RFCs).
- 🔴 NO plan/Deprecated: No plan or deprecated by vLLM.

### 5. Compatibility, rollback and known limitations

#### Compatibility

- **Configuration**: `--kv-transfer-config` keeps the same fields, semantics and defaults. No new required configuration key or environment variable is introduced.
- **Registration.** Set `kv_connector` to `MooncakeConnectorV1` for the Ascend pull connector, whose Python class is `MooncakeConnector`. The bare `MooncakeConnector` configuration name selects the upstream implementation. The plugin's `MooncakeLayerwiseConnector`, `MooncakeD2RHConnectorV1` and `MooncakeHybridConnector` registrations are unchanged.
- **Imports**: the pre-refactor Python import paths keep working. The V1 entry modules re-export the symbols that moved to `mooncake_v1` (for example the wire message constants and the metadata types; the pull module additionally keeps `KVCacheTaskTracker` and `RemotePortInfo` importable), so downstream code that imports them from `mooncake_connector` / `mooncake_layerwise_connector` does not need to change.
- **Test instrumentation**: patches that rebind internal module symbols must target their implementation module under `mooncake_v1/pull/` or `mooncake_v1/layerwise/`. Patching methods on re-exported classes still affects the same class object.
- **Wire format**: message constants and existing metadata fields are preserved. `LayerMetadata.block_stride` adds each tensor's physical block spacing in bytes for attention and Mamba state. Missing strides default to the legacy contiguous layout; older decoders ignore the optional field. A producer receiving `remote_request_id` appends it as the fifth terminal-notification field; otherwise it sends the original four fields. Older receivers use the first four fields.
- **D2RH compatibility.** Pull's `add_request` queues the dictionary that D2RH consumes in `_transfer_kv_cache_all_groups`. The keys, order and defaults are unchanged for successful plans. Only rejected plans include `planning_error`.
- **Scope.** V2 Push and SFA PD share the example proxy's per-prompt routing. Their transfer implementations and the Hybrid connector are unchanged.

#### Migration

Connector names and startup options are unchanged. Upgrade both P and D for layerwise transfers with interleaved/non-contiguous KV blocks, including Mamba pages: an older producer cannot interpret a strided destination. Upgrade both endpoints for protection against stale completion notifications after request retries. Mixed-version peers retain legacy external-ID matching and cannot provide that protection. Contiguous caches retain legacy-peer compatibility.

#### Rollback

Drain active requests before rolling back the example proxy and both endpoints together. Revert the connector changes as a unit. No feature flag or configuration conversion is required.

#### Known limitations

1. **Layerwise startup wait.** The worker polls every 3 seconds and raises after 5 minutes. Native registration rollback waits for transfer work to stop. If a transfer never exits, its resources remain held until process exit.
2. **Fatal thread recovery**: recorded fatal thread errors now raise at worker polling boundaries. Automatic recovery of individual requests after an unrecoverable thread failure is not implemented; the engine must restart. This avoids releasing buffers while remote writes remain unconfirmed.
3. **D2RH cleanup is partial**: the D2RH connector inherits the shared idempotent `shutdown()` for the base threads, executor and socket pool, but its overridden `register_kv_caches` does not use the shared startup rollback yet, and its CPU-staging thread and staging resources are not stopped by the inherited shutdown.
4. **Structural splits completed**: the reformat subsystem (`pull/reformat.py`), the transfer-plan pure helpers (`pull/transfer_plan.py`) and the layerwise step controller (`layerwise/step.py`) are extracted, and the entry modules carry no implementation. Request-level recovery after fatal thread errors (item 2) and D2RH cleanup (item 3) remain follow-ups.
5. **Transport helpers.** V1 connectors use `mooncake/utils.py` for bounded metadata caches, block grouping, request hashing and ordinary ZMQ sends and receives. V1 owns its DEALER socket handling, polling receiver and socket pool. Importing the V1 transport module alone does not load V2.
6. **Layerwise shutdown is terminal.** Shutdown prevents new remote sockets. Once the sender stops, it rejects new submissions, including producers waiting for queue space. It discards queued tasks with a warning, balances queue accounting and sends no completion for those tasks. `wait_for_save()` raises on shutdown. A missing sender, conflicting sender counts, or an ambiguous metaserver failure without a subsequent sender notification can leave a receive pending. Cancellation recovery for permanently lost senders is not implemented. Legacy peers cannot distinguish reused external request IDs.
7. **V1 layerwise prompt lists.** For mixed prefix hits, upgrade the example proxy and both endpoints together. A batch can complete only when all its prompts register. Keep the batch size within the decoder’s `--max-num-inflight-kv-loads` limit. A missing registration or a rejection before P starts can leave D waiting for a sender notification.

---

## DFX Analysis

### 1. Config Parameter Validation

Validate KV transfer config by checking whether the kv_connector type is supported. On transfer failures, emit clear error logs for diagnostics.

### 2. Port Conflict Detection

Before startup, perform a port-usage check on configured ports (e.g., `rpc_port`, `metrics_port`, `http_port`/`metaserver`) by attempting to bind. If a port is already in use, fail fast and log an error.

### 3. PD Ratio Validation

Under non-symmetric PD scenarios, validate the P-to-D TP ratio against expected and scheduling constraints to ensure correct and reliable operation.

---

## Limitations

- Heterogeneous P and D nodes are not supported, for example, running P nodes on A2 and D nodes on A3.

- In unequal TP configurations, only cases where the P nodes have a higher TP degree than the D nodes and the P TP count is an integer multiple of the D TP count are supported (i.e., P_tp > D_tp and P_tp % D_tp = 0).
