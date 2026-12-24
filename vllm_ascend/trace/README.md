# vLLM Ascend Trace

This directory provides the lightweight timeline tracing used to analyze
vLLM-Ascend disaggregated prefill/decode requests.

## Enable Trace

Trace is disabled by default. Enable it with:

```bash
export VLLM_ASCEND_TRACE=1
```

The legacy `OMNI_NPU_VLLM_PATCHES` switch is not used by vLLM-Ascend trace.
It can remain in an old launch script, but it does not enable this trace path.

## Environment Variables

Required:

```bash
export VLLM_ASCEND_TRACE=1
export ROLE=prefill        # or decode
```

Optional but recommended:

```bash
export TRACE_OUTPUT_DIRECTORY=/tmp/vllm_ascend_trace
export PROFILING_NAMELIST=/path/to/tracelogger_namelist.yml
```

If `PROFILING_NAMELIST` is not set, vLLM-Ascend uses the packaged default:

```text
vllm_ascend/trace/tracelogger_namelist.yml
```

If `PROFILING_NAMELIST` is set, the custom YAML is loaded first and the
packaged default YAML is loaded afterwards. A target that has already been
wrapped is skipped, so duplicate wrapping is avoided.

## Example: Prefill Node

```bash
export VLLM_ASCEND_TRACE=1
export ROLE=prefill
export TRACE_OUTPUT_DIRECTORY=/tmp/vllm_ascend_trace/prefill
export PROFILING_NAMELIST=/path/to/vllm_ascend/trace/tracelogger_namelist.yml

vllm serve ...
```

## Example: Decode Node

```bash
export VLLM_ASCEND_TRACE=1
export ROLE=decode
export TRACE_OUTPUT_DIRECTORY=/tmp/vllm_ascend_trace/decode
export PROFILING_NAMELIST=/path/to/vllm_ascend/trace/tracelogger_namelist.yml

vllm serve ...
```

## YAML Format

The YAML format follows the original omni trace style:

```yaml
type: marker
targets:
  - module: "vllm.v1.core.sched.scheduler:Scheduler"
    trace_scope: platform
    function_name: schedule
    entry_operation: |
      ...
    exit_operation: |
      ...
```

Supported fields:

- `type`: currently `marker` and `timer` are supported.
- `targets[].module`: module path, optionally followed by `:ClassName`.
- `targets[].function_name`: function or method to wrap.
- `targets[].entry_operation`: Python snippet executed before the function.
- `targets[].exit_operation`: Python snippet executed after the function.
- `targets[].trace_scope`: optional `platform` or `worker`.

If `trace_scope` is missing, vLLM-Ascend falls back to module-prefix filtering
for compatibility with old YAML files.

## Patch Scope

`platform` trace targets cover API server, OpenAI serving, engine core,
scheduler, KV cache manager, and request status.

`worker` trace targets cover NPU model runner and MooncakeHybrid KV transfer.

If a target module, class, or function is not available in the current runtime,
the target is skipped with a warning and service startup continues.

## Output

Trace logs are written under `TRACE_OUTPUT_DIRECTORY`, one log file per
process (every thread of the process appends through the same handler):

```text
log_pid_<pid>.log
```

Action records keep the original report format:

```text
<<<Action: <action>; Timestamp:<seconds>; RequestID:<request_id>; Role:<role>_<ip>
```

An unset `ROLE` is reported as `unknown`; a role may not contain `_` (it is
the separator before the IP).

Engine-step records use:

```text
profile: ...
profile_mainmodel: ...
profile_mtpmodel: ...
```

## vLLM 0.35.0 notes

- The chat entry point is `OpenAIServingChat.render_chat_request`; the
  scheduler hook is installed on vLLM's own `Scheduler` base class (exposed as
  `vllm_ascend.patch.platform.patch_trace:UpstreamScheduler`), so the async
  schedulers that do not override `schedule()` are covered and a subclass
  that calls `super().schedule()` records a step exactly once.
- Step-level records are joined across the EngineCore -> worker IPC by a
  key derived from the `SchedulerOutput` content (`vllm_ascend/trace/step_key.py`):
  msgspec drops runtime attributes, and an attribute attached to the output
  never reaches the worker. Synthetic steps (dummy runs, `is_profile` and the
  V2 `warmup_kernels` requests) are filtered on both sides so they do not
  shift the step counter.

## Parse Logs

The parser is located at:

```text
tools/trace/parse_logs.py
```

It is an optional log-analysis tool. `pandas` and `openpyxl` are imported
only when the `.xlsx` reports are written, so the log scanning also works
without them. Run:

```bash
python tools/trace/parse_logs.py /path/to/all_pd_logs_directory
```

Reports are generated in the input log directory:

```text
time_analysis.xlsx
engine_step.xlsx
```

Single-sided and API-only requests are kept in the report with
a `STATUS` column (`complete` / `prefill_only` / `decode_only` / `api_only` /
`unknown`); an engine id gets its `-<8 hex>` suffix removed only when the id
in front of it appears as an API-level id in the same logs. After parsing,
run `tools/trace/process_trace_model.py` from a directory holding
`engine_step.xlsx` and `time_analysis.xlsx` to build `trace_model.xlsx`.
