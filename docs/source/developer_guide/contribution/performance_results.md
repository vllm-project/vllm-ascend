# Collect performance results

The nightly and weekly SIT workflows write a standardized JSON summary for each model under `benchmark_results/` and upload it as a GitHub Actions artifact. The `tools/performance_results.py` tool reads those artifacts and produces a compact Markdown snapshot plus a machine-readable JSON document.

The tool is read-only with respect to the repository. It does not start a model server, consume NPU time, or read raw model logs.

## Prerequisites

- A Python environment with the repository dependencies installed.
- A GitHub token with read access to Actions artifacts. For a fine-grained token, grant `Actions: read` and `Contents: read` on `vllm-project/vllm-ascend`.

Set the token through an environment variable instead of passing it on the command line:

```bash
export GITHUB_TOKEN="<read-only-token>"
```

## Collect the latest workflow runs

By default the tool checks the current nightly and weekly workflow files and selects the most recent completed run from each workflow:

```bash
python3 -m tools.performance_results --output-dir perf-report
```

Use `--runs-per-workflow` to inspect more than one run per workflow, or select one workflow explicitly:

```bash
python3 -m tools.performance_results \
  --workflow schedule_nightly_test_a2.yaml \
  --runs-per-workflow 3 \
  --output-dir perf-report
```

To collect a known run without relying on workflow ordering:

```bash
python3 -m tools.performance_results \
  --run-id 52374251396 \
  --output-dir perf-report
```

The collector prefers merged `nightly-*` and `weekly-*` artifacts. If they are unavailable, it falls back to the individual `nightly-test-benchmark-results-*` artifacts.

By default, workflow scans skip runs whose display name contains `(PR)` so the snapshot reflects scheduled and daily runs. Use `--include-pr-runs` when investigating a specific PR-triggered run.

## Automatic community reports

The `Performance Report` workflow runs on the repository schedule and can also be started manually. It runs on a CPU runner, downloads the latest merged benchmark artifacts plus small raw `aisbench-outputs-*` artifacts, and publishes:

- a `performance-report` workflow artifact containing `latest.json` and `latest.md`;
- the Markdown table in the workflow job summary.

The scheduled job does not run a model, consume NPU time, or modify repository branches. It defaults to collecting the three most recent artifact-bearing scheduled runs per workflow so intermittent A5 runs do not hide older cases. Raw artifacts larger than 20 MB are skipped to keep the CPU job bounded.

## Optional raw AISBench enrichment

The standardized summary omits latency distributions and actual token lengths. For a temporary detailed snapshot, enable raw AISBench parsing:

```bash
python3 -m tools.performance_results \
  --include-raw-aisbench \
  --max-raw-artifact-mb 20 \
  --output-dir perf-report
```

This optionally downloads `aisbench-outputs-*` artifacts and joins them by model and task to add:

- max and average concurrency;
- success/total/failed request counts;
- average input and output token lengths, plus their available percentiles;
- TTFT, TPOT, ITL, and E2EL distributions, including median and P99.

Raw AISBench artifacts currently have a 7-day retention and may be large, especially for multi-node runs. The collector skips artifacts above `--max-raw-artifact-mb` and caps the number downloaded per run. This path is temporary until the `benchmark_results` producer includes these fields directly.

## Collect a downloaded artifact offline

Artifacts downloaded from the GitHub UI can be passed directly as a zip, an extracted directory, or a single JSON file:

```bash
python3 -m tools.performance_results \
  --input nightly-a2.zip \
  --input weekly-a3.zip \
  --output-dir perf-report
```

This mode does not call the GitHub API and is useful when reviewing a single run or writing tests.

## Output

The tool writes two files:

- `latest.json`: normalized observations with source provenance and a workload signature.
- `latest.md`: a compact table containing the latest performance observation for each model, hardware, task, and workload signature. Accuracy and spec-decode tasks remain in `latest.json`.

Each observation records:

- model, hardware, dtype, enabled features, and vLLM/vLLM Ascend versions;
- the task name, metrics, test input, baseline/threshold, and pass/fail state;
- the source run, attempt, artifact, and file name;
- a `workload_signature` derived from the model, hardware, dtype, features, task input, and serve command.

The standardized summary does not contain every measurement. In particular, TTFT/TPOT distributions, actual token lengths, NPU count, and peak memory may require the raw AISBench output or workflow metadata. Treat missing values as missing rather than zero.

## Compare results safely

Use the following rules when interpreting a snapshot:

1. Compare only rows with the same `workload_signature`.
2. Keep A2, A3, A5, and 310P results separate. The `hardware` field in the current summary is coarse and may omit card count and node topology.
3. Do not use `pass_fail` as a cross-model ranking. In many cases it only checks whether a result meets a configured threshold relative to a baseline.
4. Prefer several runs or a tracked trend before treating a difference as a regression. Shared self-hosted runners can introduce run-to-run variance.
5. Keep generated reports out of code branches. Publish them as workflow artifacts, on a dedicated data/preview branch, or through a reporting service so feature PRs remain reviewable.

## Current limitations

The existing `benchmark_results` writer merges several AISBench fields and drops the raw latency CSV. This collector intentionally preserves the current schema rather than guessing missing measurements. Future improvements should extend the producer to record exact token lengths, runner details, TTFT/TPOT percentiles, and memory metrics before adding them to this report.
