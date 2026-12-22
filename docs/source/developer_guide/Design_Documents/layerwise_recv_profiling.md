# Layerwise receive queue profiling

The optional receive timeline records FIFO tasks and their dependencies without
changing dispatch order. It instruments both `LayerwiseKVPoolWorker`
(`layerwise/kv_transfer.py`) and `SharedPoolTransfer` (`shared_transfer.py`)
receive threads. Configure it in `kv_connector_extra_config`:

```json
{
  "use_layerwise": true,
  "layerwise_trace_path": "/data/traces/recv",
  "layerwise_trace_capacity": 100000,
  "layerwise_trace_interval_ms": 1
}
```

The parent directory is created when profiling starts. Each receive worker writes
`<path>.<channel>.dp<dp>.pp<pp>.pcp<pcp>.dcp<dcp>.tp<tp>.pid<pid>.<session-id>.json`
(omitting unset rank dimensions) every five seconds and during connector or
shared-pool shutdown. The snapshot header records `rank_info` (`channel`, `pid`,
`dp_rank`, `pp_rank`/`pp_size`, `pcp_rank`/`pcp_size`, `dcp_rank`/`dcp_size`,
`tp_rank`/`tp_size`, `local_rank`, and `kv_role`). A random session ID separates
workers sharing a directory, including containers with identical PIDs. Snapshots
replace the previous file atomically. Use a distinct prefix for each independent
run. After the measured interval, allow a snapshot to complete before stopping
the server; some engine exit paths do not call connector shutdown. Omitting
`layerwise_trace_path` disables collection and the observer thread with no
hot-path instrumentation overhead.

| Option | Default | Meaning |
| --- | --- | --- |
| `layerwise_trace_path` | unset | Output prefix; unset disables profiling. |
| `layerwise_trace_capacity` | 100000 | Positive integer bounding stored events and retained task probes. |
| `layerwise_trace_interval_ms` | 1 | Dependency query interval, from 1 to 1000 ms. |

## Fields and stages

Each task has a monotonically increasing ID within its worker trace. Enqueue
records include `task_type` (`layer_load` or `store_layer_load`), `layer`,
`path`, and task-specific coordinates (`groups`, `requests`, `save_owners`, and
optional `merged_layers` for `LayerLoadTask`; `owners` and `sessions` for
`StoreLayerLoadTask`). Timestamps use `monotonic_ns`; `clock_anchor` relates
them to wall-clock time for correlation with separately collected NPU traces.

- `enqueue` / `dequeue`: host queue residence.
- `save_cpu_wait_begin/end`: save-finished host event wait.
- `save_npu_wait_begin/end`: existing save-event device synchronization.
- `compute_boundary_wait_begin/end`: existing shared-KV compute-boundary synchronization.
- Save and external-slot wait events include `source` for each reuse owner;
  readiness records `save_cpu:<layer>` and `save_npu:<layer>` independently.
  Enqueue metadata lists all dependencies in `save_owners`.
- `gate_record_wait_begin/end/timeout`: attention gate condition wait.
- `gate_npu_wait_begin/end`: existing attention-event device synchronization.
- `external_slot_wait_begin/end`: external buffer release callback.
- `pd_ready_wait_begin/end`: `StoreLayerLoadTask.ready` event synchronization
  before shared-store / PD handoff reads.
- `copy_lock_wait_begin/end`: `StoreLayerLoadTask.copy_lock` host lock wait
  shared with demand loads in `SharedPoolTransfer`.
- `metadata_begin/end`: address and metadata construction (including merged
  range-load layers).
- `backend_submit/complete`: synchronous backend call boundaries. This interval
  includes native submission and completion; it is not device-only transfer time.
- `complete/error`: receive task outcome.
- `metrics_error`: resource collection failed; dependency sampling continues.
  The analyzer reports the error so partial resource data can be identified.
- `resources`: 100 ms samples of process peak RSS, NPU allocator usage and peak,
  reserved bytes, active step lease-key count, and host `send_queue_depth` /
  `recv_queue_depth`. RSS is the process lifetime peak. Native Store allocations
  are outside the PyTorch allocator; collect device-level memory statistics
  alongside these fields. Unavailable native backend queue depth is `null`.

Collect an NPU profiler trace alongside the host trace to separate native API
submission from device transfer, and to correlate transfer with attention.
Use the server's `--profiler-config.profiler=torch` and
`--profiler-config.torch_profiler_dir=/data/traces/npu` options, then bracket a
short capture with `/start_profile` and `/stop_profile`. Collect benchmark
latencies separately with the NPU profiler inactive.

## Readiness evidence

A diagnostic thread queries already-recorded events; it does not synchronize
NPU work, acquire locks, or consume CPU events. Samples contain each observed
task's dependency values, a recheck of the blocked head, IDs of ready followers,
and optional host `send_queue_depth` at the sample instant. A dispatch change
invalidates an in-progress sample. Tasks not yet published to the FIFO are
excluded. For `StoreLayerLoadTask`, `pd_ready` uses nonblocking `event.query()`
and `copy_lock` uses nonblocking `lock.locked()`; a lock or external callback
without a nonblocking readiness contract is recorded as `null` (unknown), and
unknown dependencies never establish follower readiness.

These observations identify possible HOL opportunities. They do not establish
that reordering preserves buffer ownership, lease lifetime, or request ordering.
Those constraints require separate analysis before changing scheduling.

The trace is bounded. `dropped > 0` means the capture is incomplete: shorten the
capture or increase capacity before drawing a negative conclusion. Readiness is
sampled; no positive samples does not exclude an opportunity shorter than the
sampling interval. Sampling overhead must be measured with profiling on/off.

## Analysis

Analyze a single worker snapshot (including its session ID in the filename):

```bash
python tools/kv_pool/analyze_recv_trace.py \
  /data/traces/recv.layerwise.dp0.pp0.pcp0.dcp0.tp0.pid123.6a47e8c5b4824c13b8c3195b9c8b35ae.json \
  --output /data/traces/summary.json
```

Or pass multiple files or a trace directory to produce a per-rank summary across
TP/DP/PP/PCP/DCP workers:

```bash
python tools/kv_pool/analyze_recv_trace.py \
  /data/traces/ --output /data/traces/per_rank_summary.json
```

The single-trace report includes `rank_info`, per-task stage p50/p95/p99
(including `pd_ready_wait` and `copy_lock_wait`), positive HOL observations,
affected head tasks, breakdowns by blocked wait stage (`hol_by_head_stage`) and
head task type (`hol_by_head_task_type`), `send_queue_depth_at_hol`, unknown
dependencies, incomplete spans, and the original HOL evidence. The multi-rank
report aggregates per-rank HOL counts, observed spans, stage distributions, and
cross-rank peaks so rank-skewed clustering is directly visible. Repeated waits
and batched backend calls are summed per task before calculating stage
quantiles; individual span distributions are also retained. Consecutive positive
samples define an observed span, not proof of continuous readiness between
samples. Keep raw traces alongside the summary.

For each backend, vary shared-buffer count and prefetch depth independently,
include dedicated/independent layers, and use single and concurrent requests.
Run each configuration at least three times. Report TTFT, throughput, host/NPU
peak memory, in-flight metadata and backend/lease metrics separately from the
receive-stage distributions. A final scheduling recommendation requires these
end-to-end measurements; the timeline alone is not a performance benchmark.

`tools/kv_pool/bench_recv_serving.py` primes prompts, clears the local prefix
cache outside the measured interval, and records streaming TTFT and throughput.
Use `--prime-base-url` to prime through a separate writer sharing the Store.
The reader must expose the local development `/reset_prefix_cache` endpoint.
The script requires a positive external-prefix-cache hit delta before accepting
the run as a receive benchmark.

## Native backend queue depth

Connector in-flight calls and native queued work are separate quantities.
For backend diagnostics, instrument the native thread pool immediately after
push/pop while its existing queue mutex is held. Record current depth, lifetime
peak and balanced enqueue/dequeue counts, with bounded storage and an explicit
overflow indicator. Keep the diagnostic backend build separate from the normal
installation and measure its enabled/disabled overhead.

For Memcache, distinguish the read/write data pools from client/metadata pools.
Small GVA batches can bypass the read pool entirely. Use a separate chunked-copy
positive control to verify that the data-queue probe is active. For Mooncake's
synchronous Ascend transport, measure the dispatch thread pool; asynchronous
query queues and device command queues are different scopes.

An externally sampled depth can miss short occupancy. A peak updated at every
native queue mutation preserves the process-lifetime maximum, including warmup;
do not label that value as a per-trial sampled maximum. Missing native probes
remain unknown, rather than becoming zero in the connector's resource events.
