# MS Service Metric

## Feature Introduction

MS Service Metric collects vLLM Ascend runtime metrics through function hooks and exposes them in Prometheus format. Supported since vLLM Ascend v0.27.1.

Instrumenting the Ascend-specific code paths normally means editing each call site and maintaining the plumbing by hand. This feature binds a metric to a Python function through a YAML file, so a new point costs one config entry instead of a code change, and the samples of every process of a deployment - API server, EngineCore, and workers - are aggregated into a single `/metrics` scrape.

| Core Function | Description |
|----------|------|
| Hook-based collection | A YAML entry binds a `symbol` (the wrapped function) to a `handler` (the hook), so no metric code is added to the wrapped function |
| Cross-process aggregation | Samples written by the API server, EngineCore, and worker processes are merged into one `/metrics` endpoint |
| Metric levels | `basic` (default, low overhead) and `detail` (per-step and other expensive metrics), switchable without a restart |
| Runtime switch | `ms-service-metric on` / `off` / `status` toggle collection on a running service |

Install `ms_service_metric` separately before using this integration; vLLM Ascend itself does not require it to run inference.

For installation, configuration syntax, and complete usage, see the [MS Service Metric documentation](https://gitcode.com/Ascend/msserviceprofiler/blob/master/ms_service_metric/README.md).

### Working Principle

The hooks run in several processes, so the samples have to be written to a directory that the API server can read when it serves `/metrics`. That directory is named by `PROMETHEUS_MULTIPROC_DIR`, and `prometheus_client` decides whether to use it when the module is imported - which is why the variable has to exist before the process starts.

```output
┌───────────┐  1. ms-service-metric on  ┌────────────────────────────┐
│ Operator  │ ────────────────────────► │ API server process         │
│ (shell)   │                           │  - loads the msm plugin    │
└───────────┘                           │  - serves /metrics         │
      │ 2. vllm serve                   └─────────────┬──────────────┘
      ▼                                                 │ reads
┌──────────────────────────────┐                       ▼
│ EngineCore / worker processes│  writes   ┌───────────────────────┐
│  - hooks record samples      │ ────────► │ PROMETHEUS_MULTIPROC  │
└──────────────────────────────┘           │ _DIR                  │
                                           └───────────────────────┘
```

1. **Operator**: installs `ms_service_metric`, exports `PROMETHEUS_MULTIPROC_DIR`, and turns collection on.
2. **API server process**: loads the `ms_service_metric` plugin, installs the hooks of its own process, and serves `/metrics` by reading the shared directory.
3. **EngineCore and worker processes**: inherit the environment, install the same hooks, and write their samples into the shared directory.
4. **Prometheus**: scrapes `/metrics`; Grafana visualizes the result.

### Usage Scenarios

| Scenario | Sub-mode/Strategy | Applicable Conditions |
|------|-------------|----------|
| Single API server (default) | Export `PROMETHEUS_MULTIPROC_DIR` manually | The process that serves `/metrics` is the process that was started, so the variable must already exist when it starts |
| Multiple API servers (`--api-server-count > 1`) | No manual export needed | vLLM sets the variable itself before spawning the API server subprocesses |

### Constraints and Limitations

| Category | Description |
|------|------|
| Hardware | No additional hardware restriction beyond the vLLM Ascend requirements; the hooks are Python-level and do not depend on an NPU capability. |
| Deployment Scenario | Single API server and multi-API-server deployments are both supported. With a single API server, `PROMETHEUS_MULTIPROC_DIR` must be exported by the operator. |
| Engine | Only applicable to vLLM-Ascend. |
| Model | No model restriction. A hook wraps a Python function, so it does not depend on the model architecture. |
| Software Dependencies | `ms_service_metric`. The PyPI release `ms-service-metric==26.0.0` predates provider discovery, so the vLLM Ascend provider is silently ignored: the framework's own `vllm_profiling_*` series and the native `vllm:*` ones still work, but the series configured under `vllm_ascend/observability/ms_metrics/config/` are missing with no error and no log line - `executor:model_runner_execute_model:duration`, for example. Until a release that contains discovery is published, install from the GitCode master source. Note that master still declares version `26.0.0`, so pip cannot tell the two apart, and neither can `ms-service-metric status`: it reports the same process count for both builds. Check `/metrics` for an Ascend-configured series instead. |
| Feature Mutual Exclusion | None known. |
| Other Limitations | `PROMETHEUS_MULTIPROC_DIR` must exist before the vLLM process starts. Setting it after `prometheus_client` has been imported leaves the metrics of that process invisible on `/metrics`. |

## Feature Usage

### Environment Preparation

- vLLM Ascend is installed and the inference service can be started. Refer to [Quick Start](../../getting_started/quick_start.md).
- `ms_service_metric` is installed. Install it from the GitCode master source, which is the only build that includes provider discovery and therefore the Ascend-configured series:

  ```bash
  git clone https://gitcode.com/Ascend/msserviceprofiler.git
  pip install ./msserviceprofiler/ms_service_metric
  ```

  The PyPI release `ms-service-metric==26.0.0` also works, but it predates provider discovery, so only the framework's `vllm_profiling_*` series and the native `vllm:*` ones are recorded. Fall back to it only when the Ascend-configured series are not needed:

  ```bash
  pip install ms-service-metric==26.0.0
  ```

- `PROMETHEUS_MULTIPROC_DIR` points to an empty, writable directory. Use a separate directory for each service instance.

### Usage Example

**Scenario 1: Single API server**

1. Create the multiprocess directory and export it. This step has to happen before the service starts:

   ```bash
   export PROMETHEUS_MULTIPROC_DIR=/dev/shm/vllm_metrics
   mkdir -p "$PROMETHEUS_MULTIPROC_DIR"
   ```

2. Turn collection on:

   ```bash
   ms-service-metric on
   ```

3. Start the service:

   ```bash
   vllm serve <model-path>
   ```

   Expected output: the startup log shows the `ms_service_metric` plugin being loaded in both the API server and the EngineCore process.

**Scenario 2: Multiple API servers**

Start the service with `--api-server-count > 1`. vLLM sets `PROMETHEUS_MULTIPROC_DIR` itself before spawning the API server subprocesses, so step 1 of Scenario 1 is not needed; collection still has to be turned on with `ms-service-metric on`.

### Verifying the Feature

1. Check that the plugin registered in every expected process:

   ```bash
   python3 -m ms_service_metric status
   ```

   The command prints the shared-memory state of the control plane, one field per line. An idle host reports:

   ```output
   INFO Shared Memory Status:
   INFO   State:            OFF
   INFO   Process Count:    0
   INFO   Note:             No shared memory found, no processes running
   ```

   A running single-API-server deployment reports two processes, the API server and the EngineCore:

   ```output
   INFO Shared Memory Status:
   INFO   State:            ON
   INFO   Process Count:    2
   INFO   Processes:        42396, 42342
   ```

   `Process Count` of `0` means the plugin was not loaded - see [Issue 1](#issue-1-process-count-is-0-and-no-ms-metrics-are-recorded).

2. Send an inference request, then read the metrics endpoint:

   ```bash
   curl -X POST http://127.0.0.1:8000/v1/completions \
       -H "Content-Type: application/json" \
       -d '{"model": "<model-path>", "prompt": "The future of AI is", "max_tokens": 16}'

   curl http://127.0.0.1:8000/metrics
   ```

   Expected result: the response contains the native `vllm:*` series, the framework's `vllm_profiling_*` ones, and the Ascend-configured ones such as `executor:model_runner_execute_model:duration`.

3. Turn collection off:

   ```bash
   ms-service-metric off
   ```

   Series already created in the Prometheus registry remain until the process exits.

## Configuration Parameters

| Parameter | Type | Default Value | Required | Value Range | Description |
|------|------|--------|------|----------|------|
| `PROMETHEUS_MULTIPROC_DIR` | environment variable (str) | unset | Yes with a single API server | Absolute path of a writable directory | Directory holding the multiprocess metric files. Must be exported before the process starts. vLLM sets it itself when `--api-server-count > 1`. |
| `MS_SERVICE_METRIC_CONFIG_PATH` | environment variable (str) | unset | No | One YAML file, or a directory of `.yaml` / `.yml` files | Custom metric configuration. Read by `ms_service_metric`, not by vLLM Ascend. See [Custom Metric Configuration](#custom-metric-configuration). |
| `metrics.level` | str in `runtime_config.json` | `"basic"` | No | `basic`, `detail`, `0`, `1` | Highest metric level that handlers record. See [Metric Level](#metric-level). |
| `runtime_config_hot_reload` | bool in `additional_config` | `false` | No | `true` / `false` | Enables the config file poll, so `metrics.level` applies without a restart. Startup-only. |
| `POST /set_metrics_level` | HTTP endpoint | - | No | `level=basic`, `level=detail`, or `level=0` through `level=1` | Sets the level in memory only; does not write `metrics.level` back to the config file. |

`PROMETHEUS_MULTIPROC_DIR` stores the Prometheus multiprocess metric files. Use a separate directory for each service instance. Before restarting a service for validation, remove stale files only after confirming that no running service is using the directory.

## Metric Level

Ascend-owned handlers record a `MetricSpec` only when its `level` is less than or equal to the active level. Hooks stay installed for the life of the process, so when the level changes, the next sample in that process uses the new level.

| Value | Name | Recorded metrics |
| --- | --- | --- |
| `0` | `basic` | Default. Low-overhead, frequently consulted metrics |
| `1` | `detail` | `basic`, plus specs declared at detail (per-step durations and other more expensive metrics) |

**How to pick a level for a new metric** (read this before adding a point): the level is decided by weighing the metric's collection overhead against how often it is consulted. Metrics that are cheap to collect or commonly watched on dashboards belong at `basic`. Metrics with per-step sampling, high cardinality, or host-side computation cost belong at `detail`, so they stay dark in the default deployment and are only turned on while debugging. When in doubt, start at `detail`.

Set it in `runtime_config.json`, the same file as `ascend_log`:

```json
"metrics": {
  "level": "basic"
}
```

`basic`, `detail`, and `0` through `1` are accepted. The stored value is the name. With `runtime_config_hot_reload=true`, the next apply writes that name into the process-local level: startup, the API / EngineCore file poll, and the worker wave-head cascade. Each process keeps its own integer. An invalid level rejects that load and leaves the previous level in place.

Change the level on a running server:

```bash
curl -X POST "http://127.0.0.1:8000/set_metrics_level?level=detail"
```

The API server sends a utility RPC to every EngineCore, the same path as `POST /sleep`. Each EngineCore sets its own level (scheduler metrics run there) and broadcasts `set_metrics_level` to its workers, including pipeline stages that do not run the wave-head reload. The response is `{"status": "ok", "level": "detail"}`. An unknown level returns HTTP 400.

> **Do not mix the two channels.** The endpoint sets the level **in memory only**; it does not write `metrics.level` back to `runtime_config.json`. The file and the endpoint are separate channels — pick one per deployment. If you use the endpoint and then edit `runtime_config.json` afterwards (even an unrelated key), the file edit changes the digest, the next poll re-applies the whole file, and `metrics.level` silently resets to the file's stale value with no trace in the changes log. To make a level survive a restart or a file edit, put it in `runtime_config.json` (or `additional_config.runtime_config`) instead of calling the endpoint.

This level applies to handlers that record through `vllm_ascend.observability.ms_metrics.handlers.common`. Metrics emitted by the framework — the provider handlers in `ms_service_metric.provider_handlers` (scheduler, model-runner phase, memory) and the framework's default handler — follow the `ms-service-metric` on/off switch. Lowering the level stops new samples. Series already created in the Prometheus registry remain until the process exits.

Declare `level` on a new expensive metric. The default is `basic`:

```python
from vllm_ascend.observability.ms_metrics.handlers.common import METRIC_LEVEL_DETAIL

MetricSpec(
    "example:per_layer:value",
    MetricType.GAUGE,
    ("rank", "layer"),
    level=METRIC_LEVEL_DETAIL,
)
```

## Custom Metric Configuration

Set `MS_SERVICE_METRIC_CONFIG_PATH` before starting vLLM. It can point to either one YAML file or a directory containing multiple YAML files:

```bash
# Load one YAML file.
export MS_SERVICE_METRIC_CONFIG_PATH=/data/custom_metrics/custom.yaml

# Or load all first-level .yaml and .yml files in one directory.
export MS_SERVICE_METRIC_CONFIG_PATH=/data/custom_metrics

ms-service-metric on
vllm serve <model-path>
```

Directory mode loads first-level `.yaml` and `.yml` files in filename order and does not scan subdirectories recursively. The configured directory is also the root for external Handler modules referenced by `module:function` in these YAML files. Users are responsible for maintaining their custom YAML files and Handler implementations.

Run `ms-service-metric restart` after changing YAML configuration. Restart the vLLM service after changing Handler Python code because imported Python modules are not reloaded dynamically.

## Adding a Metric Point

vLLM Ascend-owned metric configurations are stored as YAML files in `vllm_ascend/observability/ms_metrics/config/`, one YAML file per feature. All YAML files in this directory are loaded automatically.

1. Identify the target function and add its fully qualified `module:Class.method` name as `symbol`.
2. Reuse a stable handler from `ms_service_metric.provider_handlers` when it provides the required data processing.
3. If the point needs no processing of its own — a counter of one per call — leave the `handler` field out and declare the metric in the `metrics` block. The framework's default handler follows the factory convention, so it takes the metric from the YAML: a `counter` without an `expr` counts one per call. Do not declare a `labels` block on such an entry: a label asks the default handler for the locals of the hooked function, and the framework captures the locals by injecting bytecode into the function. The injection inserts its exit hook before `RETURN_VALUE`, and Python 3.12 — the version of the deployment images — emits `RETURN_CONST` instead, so the exit hook is never inserted and the counter stays at zero without a word in the logs.
4. If the point needs a label, use `ms_service_metric.provider_handlers:phase_all_handler` and keep the `metrics` block with the label. It counts one per call for a `counter` without an `expr` and evaluates the label expressions against the return value of the hooked function, so it stays on the wrap path and the label is recorded.
5. For Ascend-specific processing, add a handler module `vllm_ascend/observability/ms_metrics/handlers/<feature>.py`, re-export the handler in `handlers/__init__.py`, and reference it as `vllm_ascend.observability.ms_metrics.handlers:function_name`. Reuse the shared helpers in `handlers/common.py` instead of re-implementing them: declare each metric as a `MetricSpec` (name, type, label names, and optional `level`) and pass the specs to `register_metrics`. Pick the `level` by the rule in [Metric Level](#metric-level) — overhead versus how often the metric is consulted. Record samples with `record_metric`, and skip expensive collection when `metric_enabled(spec)` is false. Wrap recording code in `safe_recording` for failure isolation. `common.py` is the only module that imports `ms_service_metric`, so feature handlers take `MetricType` and the helpers from there.
6. Since we are using a custom handler, metrics cannot be configured in the YAML file. Declare the metric in code as a `MetricSpec` (step 5) — a custom handler entry must contain only `symbol` and `handler`. Then update `tests/ut/observability/test_ms_metrics_provider.py`.

A `metrics` block is valid for entries that reference a provider built-in handler (e.g. `ms_service_metric.provider_handlers:*`) and for entries without a `handler`, because both follow the framework's factory convention. A custom handler with a `metrics` block is treated as a factory, fails the factory call, and silently falls back to a pass-through hook, so the metric is never recorded.

Example of a custom handler entry:

```yaml
- symbol: vllm_ascend.worker.v2.model_runner:NPUModelRunner.sample_tokens
  handler: vllm_ascend.observability.ms_metrics.handlers:sample_tokens_handler
```

Example of a provider built-in entry, which keeps its `metrics` block:

```yaml
- symbol: vllm_ascend.worker.v2.model_runner:NPUModelRunner.execute_model
  handler: ms_service_metric.provider_handlers:model_runner_phase_handler
  metrics:
    - name: executor:model_runner_execute_model:duration
      type: histogram
```

Example of a provider built-in entry that carries a label:

```yaml
- symbol: vllm_ascend.core.recompute_scheduler:RecomputeScheduler._finish_recomputed_request
  handler: ms_service_metric.provider_handlers:phase_all_handler
  metrics:
    - name: scheduler:ascend_preempt_outcome_total
      type: counter
      labels:
        - name: reason
          expr: "'recompute'"
```

Keep configurations and handlers aligned with the vLLM Ascend implementation. A missing symbol disables only the affected metric and must not affect inference.

## FAQs

**For general installation, environment, and deployment issues, please refer to the [Public FAQ](../../faqs.md). The following only includes troubleshooting issues specific to this feature.**

### Issue 1: Process Count is 0 and no MS metrics are recorded

**Problem Description**: `python3 -m ms_service_metric status` reports `Process Count: 0`, and no MS metrics appear on `/metrics`.

**Cause Analysis**: The plugin was never loaded, so no process registered. The most common cause is installing the package by extracting a tarball into `site-packages` without its `.dist-info`, which leaves the `vllm.general_plugins` entry point invisible to `importlib.metadata`. Other candidates: a failed dependency import (`posix_ipc`, `bytecode`, ...) - `load_general_plugins` swallows plugin exceptions; `VLLM_PLUGINS` set to an allowlist that excludes `ms_service_metric`; or the CLI running in a different `/dev/shm` namespace than the server, for example in a different container.

**Solution Steps**:

1. Confirm the install is visible to `importlib.metadata`: `pip show ms-service-metric`.
2. Check the plugin-loading lines in the serve startup log.
3. Confirm `VLLM_PLUGINS` does not exclude the plugin.
4. Confirm the CLI and the server share the same `/dev/shm` namespace.

### Issue 2: `/metrics` returns 0 bytes and every metric is gone, including the native ones

**Problem Description**: `/metrics` returns an empty body, and the native `vllm:*` series disappear as well, even when MS collection is off.

**Cause Analysis**: `PROMETHEUS_MULTIPROC_DIR` was set after `prometheus_client` had already been imported. `prometheus_client` chooses its value class at import time, so the process keeps writing in-process values while `/metrics` reads the multiprocess directory, and the two never meet.

**Solution Steps**:

1. Export the variable in the shell before starting vLLM, not in a wrapper that runs afterwards:

   ```bash
   export PROMETHEUS_MULTIPROC_DIR=/dev/shm/vllm_metrics
   mkdir -p "$PROMETHEUS_MULTIPROC_DIR"
   vllm serve <model-path>
   ```

2. Remove stale files from the directory before restarting for validation, after confirming that no running service is using it.

### Issue 3: Ascend-specific metrics are missing while generic `vllm:*` series are present

**Problem Description**: `/metrics` returns the native `vllm:*` series and the framework's `vllm_profiling_*` ones, but the series configured under `vllm_ascend/observability/ms_metrics/config/` never appear - `executor:model_runner_execute_model:duration`, for example - with no error and no log line.

**Cause Analysis**: The installed `ms_service_metric` predates provider discovery, so the vLLM-Ascend provider is silently ignored. This is the case for the PyPI release `ms-service-metric==26.0.0`.

**Solution Steps**:

1. Reinstall from the GitCode master source, which includes provider discovery.
2. Do not rely on the version number to tell the two apart - master still declares `26.0.0`. Verify the install by checking that the Ascend-specific series are present.
