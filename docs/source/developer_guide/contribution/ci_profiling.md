# Profile from a PR comment

This page describes the `--profile` option of the `/nightly` PR comment command.
The full `/nightly` flag reference lives in
[Slash Commands](../../community/slash-commands.md); for the command syntax and
trigger permissions see [Nightly and weekly CI tests](./nightly_ci_test.md).

## Overview

Add `--profile` to `/nightly <tests>` to capture Ascend PyTorch Profiler data
during selected YAML-driven AISBench performance benchmarks. Raw traces are
uploaded to OBS; offline CPU jobs can parse them and publish per-rank results.
A GitHub Artifact contains manifests, confirmed download links, and a download
script.

This page describes the PR comment interface. Profiling is supported by the
`/nightly` command for YAML-driven AISBench performance benchmarks; it does not
add capture to arbitrary pytest tests or accuracy benchmarks. `/weekly --profile`
is not supported.

## Important Notes

!!! warning "Profiling affects benchmark performance"

    Active profiling consumes resources, and stopping the profiler can take
    additional time. Throughput can decrease and latency can increase enough to
    fail the existing performance baseline. Baseline checks remain enabled.
    Use results from a comparable run without profiling for performance comparisons. Check the
    benchmark verdict and the profiling manifest independently: a baseline failure
    can still leave useful profiling artifacts.

- Capture covers all serving instances recorded for the selected benchmark.
  There is no node or rank selection option. With internal DP, one API endpoint
  controls its backend engines, including engines on headless nodes. In P/D
  deployments, the separate serving groups are controlled through their own endpoints.
- Start with a short capture and leave stack collection disabled unless it is
  needed. Trace size and memory use depend on the model, worker count, workload,
  and capture duration. The workflow does not impose a fixed disk-space budget;
  resource exhaustion is reported as a failure.
- Failures that prevent an enabled profiling capture, upload, or parse from
  completing are reported as errors.
- `--profile-duration` is the requested capture interval. It does not include all
  start/stop, compression, transfer, or offline parsing time.

## Quick Start

Inspect a previous successful scheduled nightly or PR-triggered run with comparable
hardware, deployment, and workload settings. Use its AISBench timings or a
steady-state report, when available, to choose a capture window. If no suitable
reference exists, trigger a run without profiling:

```text
/nightly DeepSeek-V4-Flash-W8A8-A3 --a3-560t
```

Choose `--profile-start-after` and `--profile-duration` from the report. The
following example collects the `perf` benchmark with a 60-second offset and an
eight-second capture. Adjust both values to fit the desired window; the start
can be earlier or later than the 60-second default:

```text
/nightly DeepSeek-V4-Flash-W8A8-A3 --a3-560t --profile --profile-benchmark-names perf --profile-start-after 60 --profile-duration 8
```

The test name and `perf` key in this example come from the nightly matrix and its
[model YAML](https://github.com/vllm-project/vllm-ascend/blob/main/tests/SIT/cases/models/configs/DeepSeek/DeepSeek-V4-Flash-W8A8-A3.yaml).
Choose the corresponding names from your PR when testing another configuration.

Wait for the capture job and its `Plan`, `Parse / node-N`, and `Finalize` jobs.
In the workflow run's **Artifacts** section, download `profile-artifact-<key>`
and extract it into `./profile_artifact`. Download the parsed archives with:

```bash
bash ./profile_artifact/download.sh parsed
```

The **Profiling summary** step in `Finalize` also contains grouped links and
download commands. For raw-only collection, add `--profile-output raw`; no offline
parse jobs are needed, and the summary is printed in the capture job.

## Select Tests and Benchmarks

There are three distinct names:

| Name | Source | Example |
|------|--------|---------|
| Nightly test name | `name` in `.github/workflows/configs/nightly_config.yaml` | `DeepSeek-V4-Flash-W8A8-A3` |
| Benchmark name | Key under `benchmarks:` in the model YAML | `perf` |
| Benchmark artifact name | Generated from the YAML test configuration name and benchmark name | `DeepSeek-V4-Flash-W8A8-A3__perf` |

For example, the relevant part of a model YAML can look like this:

```yaml
test_cases:
  - name: DeepSeek-V4-Flash-W8A8-A3
    # Model and server configuration omitted.
    benchmarks:
      acc-gpqa:
        case_type: accuracy
        # Accuracy settings omitted.
      perf:
        case_type: performance
        # Performance settings omitted.
```

`--profile-benchmark-names perf` selects `perf` for capture. It does not change
which benchmarks the YAML test executes: accuracy checks and other configured
benchmarks still run. Selection uses exact benchmark keys; use a comma-separated
list without spaces to select several, such as `perf_TPOT20,perf_TPOT50`.
These names must exist in the selected model configurations.

AISBench's internal warmup is excluded from capture timing. A separate
YAML benchmark named `warmup` is still an ordinary benchmark: if its `case_type`
is `performance`, the default selection includes it. Select the intended benchmark
keys explicitly when such a setup benchmark should run without capture.

## Profiling Options

| Parameter | Default | Meaning |
|-----------|---------|---------|
| `--profile` | Disabled | Enable collection for selected performance benchmarks. Other profiling options alone do not enable it. |
| `--profile-start-after <seconds>` | `60` when neither trigger is specified | Delay from the first formal AISBench request, excluding internal warmup. Accepts a non-negative integer. |
| `--profile-start-after-requests <count>` | Disabled | Start after this many successful formal requests complete, summed across AISBench workers. Excludes warmup and failed requests. Accepts a positive integer. Mutually exclusive with `--profile-start-after`. |
| `--profile-duration <seconds>` | `8` | Requested capture duration after the start calls return. Accepts a positive integer. |
| `--profile-output <mode>` | `parsed` | `parsed` uploads raw traces and runs offline parsing; `raw` uploads only raw traces and skips offline parsing. |
| `--profile-with-stack` | Disabled | Enable the profiler's stack/module attribution option. This can increase overhead and artifact size. |
| `--profile-benchmark-names <names>` | All performance benchmarks | Comma-separated YAML benchmark keys to capture. Does not filter which benchmarks execute. |

Triggers apply independently to each selected benchmark. Omitting both start
options uses 60 seconds from that benchmark's first formal request. Request-count
mode does not also wait for the default 60-second offset. Capture duration always
uses seconds.

For a capture after 100 successful formal requests:

```text
/nightly DeepSeek-V4-Flash-W8A8-A3 --a3-560t --profile --profile-benchmark-names perf --profile-start-after-requests 100 --profile-duration 8
```

Workers periodically publish AISBench's existing success counters outside the
request path, and the controller polls their sum. Both intervals are one second,
so capture can start roughly two seconds after the threshold is reached, plus
scheduling and API overhead; the observed count may exceed the threshold. The
manifest records `completed_requests` at the trigger and `actual_start_after`,
the time of the start calls relative to the first formal request marker. Request-count mode
is useful for workload progress, but long requests may produce no completions
during a useful capture window; use the time trigger in that case.

For a raw-only capture with a different offset and duration:

```text
/nightly DeepSeek-V4-Flash-W8A8-A3 --a3-560t --profile --profile-benchmark-names perf --profile-start-after 80 --profile-duration 5 --profile-output raw
```

## Choose a Capture Window

Use a successful reference run with complete request timings. Compare hardware,
model, deployment, concurrency, request count, and prompt/output lengths. Existing
scheduled nightly runs are suitable references; a fresh run is only needed when
those settings have changed or no comparable result exists.

Choose a time or successful-request count after ramp-up and leave enough work for
the full capture before drain. The default 60-second delay is adjustable. Long
requests may have no completions during useful decode activity, so use a time
trigger when a completion threshold would be too late.

The controller uses a marker written before the first formal request and does
not depend on plotting. If a steady-state report is available, its result-based
request timestamps provide a reference, not an exact synchronization guarantee.
Profiling itself can change workload timing; inspect the actual trace and capture
status after the run.

## Follow the Workflow

```text
1. PR comment -> Deploy services and record topology
2. AISBench warmup -> First formal request (t = 0)
3. Wait for time or completed-request threshold -> Start -> Wait duration -> Stop
4. Archive raw traces -> Upload to OBS
5. raw:    Publish final index and summary
   parsed: Plan -> Parse per node -> Finalize (index and summary)
```

Each unique serving endpoint receives start and stop requests. Internal DP
workers sharing an endpoint are controlled together. The benchmark's deployment
snapshot records the endpoint, node index, and trace directory for each target.

Offline parsing runs after raw upload, on separate CPU jobs. Nodes can parse in
parallel. Within each node, rank parsing overlaps with compression/upload of the
previous rank, with at most one completed rank waiting for publication. The
`Parse / node-N` job name refers to the source node, not to one particular DP rank.

The workflow attempts artifact publication and finalization even after a test or
parse failure. Cancellation, runner loss, or a failure before any artifact exists
can still prevent publication. Check the final manifest for completeness.

The capture job groups raw upload and index preparation under **Publish profiling
data**. **Upload profiling index** and **Profiling summary** remain separate so
index upload and download-link reporting can still run after publication errors.
Finalize similarly groups result merging and index preparation under **Finalize
profiling data**.

## Find and Download Artifacts

Open the dispatched `Nightly-*` workflow run, then its **Artifacts** section:

| Artifact | Use |
|----------|-----|
| `profile-artifact-<key>` | Final index with manifests, confirmed download links, and a download script. Start here. |
| `profile-capture-<key>` | Intermediate raw index for parsed-mode runs. Useful while parsing is pending or if finalization cannot finish. |
| `profile-shard-<key>-node-N` | Per-node parse status used by Finalize; useful for diagnosing a missing or failed shard. |

The key includes repository, run ID, run attempt, deployment scene, branch, and
job identity. Match it to the test and run attempt being investigated. The
index artifacts currently have a 90-day GitHub retention period. OBS data retention
depends on the bucket's lifecycle policy and is separate from GitHub retention.

Extract the final index into `profile_artifact/`:

```text
profile_artifact/
├── profile_manifest.json
├── benchmarks/
│   └── <benchmark_artifact_name>/
│       └── serve_manifest.json
├── raw/
│   └── downloads.md
├── parsed/
│   └── downloads.md
├── summary.txt
└── download.sh
```

`raw/` and `parsed/` contain download documents, not the large trace archives.
The archives live in OBS. Raw-only runs omit `parsed/`.
`profile_manifest.json` records requested settings, benchmark/target/rank status,
errors, and archive locations. Each benchmark has its own `serve_manifest.json`
snapshot so later deployments do not overwrite the topology associated with
earlier captures. `summary.txt` is a readable overview of the same index.

With Bash and curl available, download all confirmed archives, or select a stage:

```bash
bash ./profile_artifact/download.sh all
bash ./profile_artifact/download.sh raw
bash ./profile_artifact/download.sh parsed ./profile-download
```

The optional second argument is the destination; its default is
`./profile-download`. The script preserves the `raw/` and `parsed/` archive paths,
retries failed transfers, and downloads sequentially. It stops on an unsuccessful
download; incomplete files keep a `.part` suffix. It does not extract archives.
For an individual target or rank, use the link in its `downloads.md` entry.

The **Profiling summary** step prints an overview, quick-download commands, and
separate expandable **RAW download links** / **PARSED download links** groups.
In parsed mode, look in `Finalize`; raw-only runs and capture publication failures
also print a summary in the capture job when an index could be prepared. This log
provides a second access path if the GitHub index upload fails.

The printed `obsutil cp ... -r -j=4` commands download a whole run's data with up
to four concurrent files. They require OBS list/download permissions. The script
and individual HTTPS links use the objects' existing read permissions; possession
of an index does not grant additional access.

## Inspect Profiling Results

Raw archives group traces by benchmark and serving target. Parsed archives are
published per rank, so you can download just the ranks needed for analysis.
Unpack an archive into a chosen directory:

```bash
mkdir -p ./profile-view
tar -xzf <archive.tar.gz> -C ./profile-view
```

A parsed archive contains the rank's `ASCEND_PROFILER_OUTPUT/` directory and
available profiler metadata. Typical contents include:

| File | Purpose |
|------|---------|
| `trace_view.json` | Timeline of CPU/NPU activity for inspection in MindStudio Insight. |
| `kernel_details.csv` | Detailed kernel execution records. |
| `operator_details.csv` / `op_statistic.csv` | Operator details and aggregate statistics. |
| `communication.json` / `communication_matrix.json` | Communication analysis, when produced by the profiler. |
| `profiler_info*.json` / `profiler_metadata.json` | Capture metadata, when available. |

Open `trace_view.json` with MindStudio Insight and select the relevant rank and
time region. For the viewer and file descriptions, see
[View Results](../performance_and_debug/service_profiling_guide.md#5-view-results).
Available files depend on the profiler version and captured activity.

If you downloaded raw data, or need to repeat analysis, unpack the raw archive
and locate a `*_ascend_pt` directory. In an environment with a compatible
Ascend PyTorch Profiler installation, analyze that directory:

```python
from torch_npu.profiler.profiler import analyse

analyse("./profile-view/<target>/<path-to-rank>_ascend_pt")
```

Use a compatible environment, preferably the capture job's image/software
versions. Repeat for the required rank directories. The offline CI workflow uses
this analysis API with its default process setting. See
[Analyze Data](../performance_and_debug/service_profiling_guide.md#4-analyze-data)
for the underlying service profiling workflow.

## Profiling Troubleshooting

| Symptom | What to check or change |
|---------|-------------------------|
| Throughput drops or the baseline check fails | Compare against a separate run without profiling. Check profiling status independently; successful traces can still be useful. Shorten capture and leave stack collection off when possible. |
| No benchmarks were captured | Confirm `--profile` is present, the test uses the YAML/AISBench performance path, and selected names exactly match performance benchmark keys. |
| `benchmark_ended_before_start` | The benchmark finished before its offset elapsed. Reduce `--profile-start-after` or increase the workload duration. |
| `benchmark_ended_before_request_threshold` | Too few successful formal requests completed before the benchmark ended. Lower `--profile-start-after-requests`, increase the workload, or use a time trigger. This is an incomplete capture and fails profiling. |
| Capture ends with `benchmark_ended` | The benchmark ended before the requested interval completed. Choose an earlier/shorter window or run more requests. This is an incomplete capture. |
| Raw exists but parsed data is missing | In `raw` mode this is expected. Otherwise inspect Plan/Parse/Finalize and the manifest's per-target/per-rank errors; raw data can be downloaded for another analysis attempt. |
| Manifest status is `partial` | Inspect benchmark, target, and rank errors. Download links include confirmed uploads only and do not imply that all requested data was produced. |
| One internal DP API port produces many rank traces | The endpoint controls multiple backend engines. Collection covers the recorded deployment, including headless nodes. |
| Storage or memory is exhausted | Shorten subsequent captures, leave stack collection off, and choose fewer benchmarks. Download only needed ranks; use a destination with enough space for archives and extracted data. |
| Download returns an access error | Check object read permissions; `obsutil` recursive download also needs list permission. GitHub Artifact access alone does not grant OBS access. |
