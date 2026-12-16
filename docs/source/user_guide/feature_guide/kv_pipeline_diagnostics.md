# Scheduler admission and KV pipeline diagnostics

Use this opt-in diagnostic to distinguish an exhausted prefill token budget from
requests blocked on admission, external KV, or a previous Store save. It records
CPU observations, not NPU utilization or a performance improvement.

## Enable

Merge this into the existing `--additional-config` on every participating service:

```json
{
  "kv_pipeline_diagnostics": {
    "output_dir": "/tmp/p-kv-diag",
    "max_events": 20000,
    "scheduler_admission": true,
    "scheduler_interval_ms": 1000
  }
}
```

The default configuration has no output directory and creates no diagnostic
writer. With an output directory configured, scheduler observations share the
Store scheduler sink when available. MRV2 worker observations use the existing
whole-block AscendStore sink when available, or an independent runner sink when
there is no Store. Both paths record execution, sampling, existing CPU DP
coordination and instrumented metadata/replay phases. Keep deployment settings
unchanged for the initial diagnostic run.

### PD mixed deployment, with or without Store

| Deployment | Configuration | Available observations |
| --- | --- | --- |
| Local HBM KV only | Keep `--kv-transfer-config` absent; add the diagnostic config above. | Scheduler admission, Worker execution, sampling, DP padding and instrumented metadata/replay phases. |
| Whole-block AscendStore | Keep the diagnostic config; configure the actual Store service and connector. | The above, plus Store lookup/load/save/fence and backend GET/PUT. |

For a PD mixed instance using Mooncake Store, the connector can use `kv_both`:

```json
{
  "kv_connector": "AscendStoreConnector",
  "kv_role": "kv_both",
  "kv_connector_extra_config": {
    "backend": "mooncake",
    "lookup_rpc_port": "10001",
    "use_layerwise": false
  }
}
```

Pass this JSON through `--kv-transfer-config` only for the Store experiment.
It requires a working Mooncake backend/master and the corresponding runtime
configuration; it does not enable an in-process local-cache diagnostic mode.
Use separate output directories for Store and local-only runs.

The Worker sink is initialized after connector initialization and before cache
registration/warmup, even when `ENABLE` is absent. Store reuses its transfer sink
rather than creating a duplicate execution sink. Source changes require one
service restart; subsequent `ENABLE` changes do not.

For DP4 x TP4 without PCP/PP, a normally initialized service should have 16
Worker session files, covering every `(dp, tp)` pair, plus scheduler files.
Startup sessions alone are insufficient: run traffic with `ENABLE` present and
check `execution_rows`, `active_worker_dp` and each `worker_coverage` entry.
`trace_source=runner` / `store_io_coverage=not_attached` is expected without
Store; zero backend GET/PUT does not mean local KV was unused. Store-enabled
runs can also have zero GET: local hits take precedence, or no backend load
occurred during the capture. These traces do not record KV tensor contents or
per-layer HBM cache reads.

### Core branch coverage

Ordinary and async scheduling delegate to the separate vLLM core package. The
Ascend constructor hook records snapshots and helper outcomes, but direct
waiting-path reasons additionally require the bundled core probes. Stop the
service, then check and apply them in the actual runtime source directory:

```bash
python3 tools/diagnostics/apply_scheduler_admission_core_patch.py \
  --vllm-root /vllm-workspace/vllm --check
python3 tools/diagnostics/apply_scheduler_admission_core_patch.py \
  --vllm-root /vllm-workspace/vllm --apply
```

The installer accepts the `Scheduler.schedule` AST checked against core commit
`62d4bc3c7e33b1b6c906e233e6af2d3506c482ca`. Other file-level changes are allowed
only when the method and patch contexts match. An unknown method is rejected
without editing it. The original file is backed up; restoration refuses to
overwrite subsequent edits. These Python changes require a service restart,
not custom-operator recompilation.

Missing core probes produce a startup warning and a `branch_coverage` record.
Do not interpret absent branch records as evidence that admission was unblocked.
Ascend balance, DyntraLB and recompute implementations have their own direct
probes in this PR; the actual entered implementation is recorded.

### Capture

After each service is ready, arm every participating container before sending
requests:

```bash
mkdir -p /tmp/p-kv-diag
touch /tmp/p-kv-diag/ENABLE
```

Capture 20–30 seconds initially. Remove `ENABLE` to stop starting new scopes,
leave the service alive, and allow the writer to flush before packaging JSONL.
Use a fresh directory for each run. Windows may cut through save batches; the
summary reports incomplete records so complete middle batches can be selected.

## Summarize

Collect all relevant scheduler and worker JSONL files, plus the effective
startup configuration and both repository SHAs. No prompts or token IDs are
needed. Run the standard-library-only summarizer without an NPU:

```bash
python3 tools/diagnostics/summarize_kv_pipeline.py \
  /path/to/unpacked-p10 /path/to/unpacked-p11 \
  --output /tmp/pipeline-summary
```

| Output | Meaning |
| --- | --- |
| `admission_steps.csv` | Per-schedule running/waiting counts, actual scheduled tokens/requests, limits, direct stop reasons and schedule timing. Ordinary, KV-holding and async-KV queues are separate. |
| `admission_windows.json` | Rate-limited helper outcomes/timings, branch counts, entered implementations and bounded samples. |
| `executions.csv` | Worker host phases, joined to admission through a diagnostic ID carried on the scheduler output, with Store metadata as a compatibility fallback. Unmatched executions remain unmatched. |
| `jobs.csv`, `batches.csv` | Save queue delay, existing readiness-event wait, grouped PUT bytes/time and completion/fence timing. |
| `transfers.csv`, `loads.csv`, `lookups.csv` | Actual backend GET/PUT calls/results, worker load plans and scheduler external matches. |
| `padding_status.json` | Bounded CPU all-reduce input/results and timestamps; separate from replay coordination. |
| `summary.json` | DP coverage and per-Worker DP/TP/PCP/PP, sink source, Store instrumentation coverage, execution/padding counts, joined executions and malformed/incomplete/dropped records. Old files without sink markers retain `unknown` coverage. |

The dispatch ID links one scheduler output to its Worker invocation. It does
not align collective rounds across different DP ranks. Cross-host wall times
require clock alignment; monotonic timestamps cannot be compared across hosts.
The normal executor pickle transport preserves the diagnostic output attribute.
Custom outputs/transports that discard it may leave local-only executions
unmatched; the summarizer does not infer joins from counters or timestamps.

## Interpret an unfilled request batch

`max-num-seqs=16` limits requests per DP, whereas a 12K token budget is shared
by that DP's entire scheduled step. One chunk of a 128K request can consume the
budget. Running below 16 is therefore insufficient evidence of underfeeding.
Use actual scheduled counts, not kernel shapes that may include padding/replay.

| Evidence | Next investigation |
| --- | --- |
| `token_budget_exhausted` with a full token budget | Analyze step duration and exposed submission gaps; do not use Running=16 as the acceptance criterion. |
| Remaining budget and `kv_allocation_failed` | Physical cache-group allocation/admission; a free-block snapshot alone does not establish allocatability. |
| `cache_lookup_pending`, `request_state_not_ready`, `remote_kv_load_in_progress` | Correlate request state with external lookup/load/GET results. |
| `active_request_limit`, `inflight_kv_load_limit` | The specific slot or in-flight-load gate. Simultaneous active/token limits are recorded as `active_and_token_limit`. |
| Short schedule calls with long gaps between calls | Correlate Worker progress and EngineCore backpressure; the gap alone does not identify a CPU or Device bottleneck. |

Direct branch counts are break/continue events, not unique requests denied.
Return-time resource constraints and helper outcomes are separate evidence;
neither is silently attributed to an unexamined request. No waiting queue is
scanned for diagnostics. Internal request IDs are hashed consistently across
scheduler and worker records.

`wait_for_previous_save` includes time overlapping previously submitted NPU
computation. Host wait duration is not Device idle time or recoverable benefit.
Use Device task attribution to measure the exposed part, then distinguish save
queue delay, readiness waits, PUT volume/time, completion and CPU wakeup.

## Limits and removal

No device tensor values are read, and no device synchronization or collective
is added. Existing calls and exceptions are forwarded. Bounded nonblocking
queues move JSON/file writes off the execution path; event limits or queue
pressure can drop records and are reported. Enabled diagnostics still have CPU
and thread-scheduling overhead. Compare with a disabled control before using
traced timing as a performance baseline.

To disable, remove the additional config and restart. To remove the core probes
after stopping the service:

```bash
python3 tools/diagnostics/apply_scheduler_admission_core_patch.py \
  --vllm-root /vllm-workspace/vllm --restore
```

The constructor/core hooks are temporary until supported upstream scheduler
observer hooks can replace them. Remaining validation includes actual NPU
correctness and enabled/disabled overhead on the intended deployment; CPU mocks
and source checks do not establish those results.
