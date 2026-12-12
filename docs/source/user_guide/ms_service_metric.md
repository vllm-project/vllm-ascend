# MS Service Metric

MS Service Metric collects vLLM Ascend runtime metrics through function hooks and exposes them in Prometheus format. Install `ms_service_metric` separately before using this integration; vLLM Ascend itself does not require it to run inference.

For installation, configuration syntax, and complete usage, see the [MS Service Metric documentation](https://gitcode.com/Ascend/msserviceprofiler/blob/master/ms_service_metric/README.md).

## Basic Usage

Install `ms_service_metric`, then start the service:

```bash
pip install ms_service_metric
vllm serve <model-path>
```

On Ascend startup:

1. If `PROMETHEUS_MULTIPROC_DIR` is unset, vLLM Ascend auto-sets it (reuses vLLM's multiprocess helper so MS hooks in engine/worker and `/metrics` on the API server share one directory). Native vLLM only auto-sets this when `--api-server-count > 1`; MS still needs it for a single API server.
2. If `ms_service_metric` is installed, collection defaults to **ON** (same control plane as `ms-service-metric on`). Disable at runtime with `ms-service-metric off`.

Optional explicit multiprocess directory (recommended for multi-instance hosts):

```bash
export PROMETHEUS_MULTIPROC_DIR=/dev/shm/vllm_metrics
mkdir -p "$PROMETHEUS_MULTIPROC_DIR"
```

`PROMETHEUS_MULTIPROC_DIR` stores the Prometheus multiprocess metric files. Use a separate directory for each service instance. Before restarting a service for validation, remove stale files only after confirming that no running service is using the directory.

After sending inference requests, query the vLLM metrics endpoint:

```bash
curl http://127.0.0.1:8000/metrics
```

The output can be scraped by Prometheus and visualized in Grafana. Use `ms-service-metric off` to disable collection.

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

This level applies to handlers that record through `vllm_ascend.observability.ms_metrics.handlers.common`. Metrics emitted by the framework - the provider handlers in `ms_service_metric.provider_handlers` (scheduler, model-runner phase, memory) and the framework's default handler - follow the `ms-service-metric` on/off switch. Lowering the level stops new samples. Series already created in the Prometheus registry remain until the process exits.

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
3. If the point needs no processing of its own - a counter of one per call - leave the `handler` field out and declare the metric in the `metrics` block. The framework's default handler follows the factory convention, so it takes the metric from the YAML: a `counter` without an `expr` counts one per call. Do not declare a `labels` block on such an entry: a label asks the default handler for the locals of the hooked function, and the framework captures the locals by injecting bytecode into the function. The injection inserts its exit hook before `RETURN_VALUE`, and Python 3.12 - the version of the deployment images - emits `RETURN_CONST` instead, so the exit hook is never inserted and the counter stays at zero without a word in the logs.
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
