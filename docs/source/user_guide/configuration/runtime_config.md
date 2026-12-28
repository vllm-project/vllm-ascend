# Runtime Configuration

JSON schema for Runtime Guard. Default path: `<cwd>/runtime/config/runtime_config.json`.

Defaults are defined in code (`runtime_config._defaults`); JSONC comments are supported if you hand-edit the live file.

**Startup overwrite:** on worker start the JSON writer materializes defaults ← `additional_config.runtime_config` overlay and **overwrites** any pre-existing file. Hand-edits made *before* start are lost unless they are in the overlay. Prefer: start with `runtime_config_hot_reload=true`, then edit the live file (or set the watermark via overlay).

Startup keys (`runtime_config_path`, `runtime_config_hot_reload`, overlay dict) are documented in [Additional Configuration](./additional_config.md#runtime_guard).

## Top-level keys

| Key | Type | Default | Description |
|-----|------|---------|-------------|
| `actions` | object | see below | Default incident actions |
| `dump` | object | see below | Auto dump quota and manual dump controls |
| `ascend_log` | object | see below | Ascend logger level overrides |
| `metrics` | object | see below | Ascend-owned MS Service Metric level |
| `report` | object | see below | Report content and truncation |
| `detector` | object | see below | Detector sections + shared flags |

Hot-reload is **startup-only** (`additional_config.runtime_config_hot_reload`); it is not a JSON field. Sync transport is fixed: **last-PP × all TP** use the merged due bus; other processes poll this JSON file. Finally, restoring a valid configuration with different contents takes effect on the next reload, even if the replacement preserves an older modification time.

## actions

| Key | Type | Default | Description |
|-----|------|---------|-------------|
| `defaults.on_trigger` | list[str] | `["report"]` | Actions when a detector section omits `on_trigger` |

Valid action names: `report`, `dump_kv`. ActionQueue capacity is a fixed internal constant (not exposed in JSON).

## dump

| Key | Type | Default | Description |
|-----|------|---------|-------------|
| `auto_max_times` | int | `0` | Max auto `dump_kv` captures **per EngineCore / DP replica process** lifetime (not cluster-global). `0` disables auto dump. Allows exactly N successful consumes (`total_count` reaches N; the N+1-st is `quota_exceeded`). An arm that produces **no** KV snapshots (`no_tensors` / `empty_block_ids`) **refunds** the unit and clears cooldown. Partial D2H (at least one `.pt` queued) keeps the unit. Multi-DP sharing one `dump_dir`: expect up to about `auto_max_times × DP` req trees. Count dumps by `request_info.json` (or `.pt`), not by `dp*_tp*` shard folders. |
| `auto_cooldown_seconds` | float | `300` | Minimum seconds between auto dumps after a kept consume. Arm skips use `cooldown_active` (distinct from `quota_exceeded`). Refunding an empty arm clears cooldown. |
| `manual_dump` | bool \| int | `false` | Manual dump watermark: `false`, positive int N (catch-up: dump once per armed wave while process `done < N`; **prefer bump 1→2→3**), or `true` (continuous; **not recommended**). Never rewritten by the process. If disk value ≤ `done`, skip. Setting N=5 with `done=0` fires about five dumps across subsequent waves. Reports / `.pt` carry `manual_dump_count` (1-based seq). Multi-DP: each replica tracks its own `done`. **Ops:** start the server first, then raise N in the live JSON (hot-reload required). |
| `dump_dir` | str \| null | derived | KV dump root (default `<report_dir>/kv_cache`). Layout: `<dump_root>/<incident_type>/<req_id>/dp*_tp*_pp*_pcp*_dcp*/*.pt`. Coverage is last PP × all TP (not other PP). |

Free-space headroom for `dump_kv` (`estimated payload + headroom`) is a fixed internal constant (5GB), not a JSON field.

Manual dump skips the auto quota and cooldown. Requires `runtime_config_hot_reload=true`.

## report

| Key | Type | Default | Description |
|-----|------|---------|-------------|
| `save_sensitive_info` | bool | `false` | Persist prompt/output token ids **and** decode them to text |
| `max_prompt_token_ids` | int | `100000` | Truncate persisted prompt ids (`0` = unlimited) |
| `max_output_token_ids` | int | `100000` | Truncate persisted output ids |
| `max_per_req` | int | `1` | Max report files per `(incident_type, req_id)`; at cap, stop detecting that request. Wave backoff (64×2ⁿ) between writes when cap &gt; 1 |

NPU `block_ids` are always included in report detail. Decoding token ids to text follows `save_sensitive_info` (no separate toggle).

`[SamplingMeta]` is emitted at DEBUG on the after-sample path (TP0 + last PP). Enable with `ascend_log` / logger level for `vllm_ascend.observability.runtime_guard` — there is no JSON toggle.

## ascend_log

| Key | Type | Default | Description |
|-----|------|---------|-------------|
| `level` | str | `"INFO"` | Base Ascend log level |
| `debug` | list[str] | `[]` | Module path prefixes forced to DEBUG under `vllm_ascend` |
| `modules` | object | `{}` | Per-logger overrides, e.g. `{"vllm.worker": "WARNING"}` |

## metrics

| Key | Type | Default | Description |
|-----|------|---------|-------------|
| `level` | str \| int | `"basic"` | Active level for Ascend-owned MS Service Metric handlers: `basic` or `detail` (also `0`–`1`). `basic` keeps only low-overhead metrics on; `detail` additionally enables per-step and other more expensive metrics. Applied in this process on startup and on each accepted hot-reload, same moments as `ascend_log`. See [ms_service_metric.md](../ms_service_metric.md) for the level-picking rule and the file/endpoint channel warning. |

Handlers record a metric when its declared level is less than or equal to this value. Metrics emitted by `ms_service_metric.provider_handlers` are not gated here.

## detector (shared)

Stop-detect is controlled by `report.max_per_req` (write-full), not a shared detector flag.
Default `actions.defaults.on_trigger` includes `report`.
Detector thresholds are heuristics: see [Runtime Guard — Missed detections and false alerts](../feature_guide/runtime_guard.md#missed-detections-and-false-alerts) for known cases where an incident can be missed or an alert misattributed.

Detector JSON sections are declared on each detector class (`schema`) and
registered in `runtime_config.detector_catalog` — add/remove a detector there
to refresh defaults, validation, and control-panel field lists.

Each nested detector section supports:

| Key | Type | Description |
|-----|------|-------------|
| `enabled` | bool | Master switch (default `false`) |
| `on_trigger` | list[str] | Override actions for this incident type |
| `dump_kv` | object | Per-type dump options: `scope` (`request` \| `all_requests`). Finish-wave arms are marked `request_finished_at_dump`. A copy whose request/block mapping can no longer be verified produces a skip marker. Dump dirs use `dp*_tp*_pp*_pcp*_dcp*` (PCP and DCP ranks). Per-layer block tables follow `kv_cache_groups` (hybrid / draft). See [Runtime Guard — Feature compatibility](../feature_guide/runtime_guard.md#feature-compatibility). |

### spec_acceptance

| Key | Type | Default | Description |
|-----|------|---------|-------------|
| `window` | int | `10` | Rolling window size |
| `low_threshold` | float | `0.3` | Low acceptance rate threshold |
| `len_low_threshold` | float | `1.4` | Length ratio at low rate |
| `high_threshold` | float | `0.96` | High acceptance rate threshold |
| `len_high_threshold` | float | `2.8` | Length ratio at high rate |

Hard constraints: `low_threshold < high_threshold` and
`len_low_threshold < len_high_threshold`. A config update that violates
either is **rejected as a whole** at load / reload (previous values are
kept, an error is logged, and the update is not half-applied).

Per-req INFO short-log throttle is a fixed internal interval (2s), not a JSON field.

### token_repeat

| Key | Type | Default | Description |
|-----|------|---------|-------------|
| `window` | int | `32` | Sliding content window |
| `repeat_sum_threshold` | int | `64` | Alert when sum of repeat scores exceeds this |
| `min_tokens` | int | `32` | Minimum content tokens before alerting |
| `consecutive_hits` | int | `1` | Required consecutive over-threshold steps |
| `ignore_token_ids` | list[int] | `[]` | Token ids excluded from window scoring |

### logits_finite

| Key | Type | Default | Description |
|-----|------|---------|-------------|
| `enabled` | bool | `false` | Alert on NaN/Inf logits before sampling |
| `item_sync` | bool | `false` | `false`: async `.item()` — non-blocking D2H of the all-finite gate at pre-sample; wait in after-sample / `get_output`. **Logits may be mutated afterward** (e.g. grammar bitmask writes `-inf`); the gate still uses precomputed `row_finite`, but hit-time `finite_kind` may reflect post-mutation values. `true`: blocking `.item()` (+ hit resolve) at pre-sample so gate and kind match **pre-grammar** logits. |

Deferred alert-batch queue cap is a fixed internal constant, not a JSON field.

### rare_chars

| Key | Type | Default | Description |
|-----|------|---------|-------------|
| `enabled` | bool | `false` | Alert on visible garbled / foreign-script / illegal UTF-8 |

Algorithm knobs live in packaged ``detector/rare/rare.json`` (not runtime_config):
``think_end`` (default ``auto``, resolved from the served tokenizer),
``alert_monitor`` (default ``false`` = strict-tier alerts only), and
``feed_interval`` (default ``1`` = per-step feed; larger N batches N waves into
one feed job, trading up to N−1 waves of detection latency for less feed-thread
CPU contention; read at engine bind, not hot-reloadable). The
per-tokenizer rare table is always built at model warmup from the served
tokenizer; the shared GB model (`rare_gb.npz`) ships with the package.

Guard collects `(top1, sampled)` natural-log logprobs from a pre-sample logits
stash via Ascend Triton ``_narrow_collect_partials`` / ``_narrow_collect_finish`` (no API
``SamplingParams.logprobs``). Sampled ids stay on device and the kernels read
logits by stride. Each step's ``RareLogprobBatch`` is attached to that step's
``AscendAsyncOutput`` (no shared runner slot). ``get_output`` only submits to
``RareLogprobFeedQueue``; that worker waits for collect, issues the D2H, then
pack+feeds. Request finish flushes look-ahead at reap after ``rare_feed_jobs``
drain. Prefer shadow/`report` first — strict-tier holdout false-positive
rate can exceed 0.1% on some corpora.

If warmup/native bind fails, a process-local ``RareCharsSession.warmup_failed`` latch
skips further stash/collect until ``enabled`` is set false then true again (hot-reload).
Feature / GB-input numeric ids are owned by ``rare_feed_native.c`` and loaded through
``rare_enums`` (CI asserts agreement). Pipeline and state details:
[Runtime Guard feature guide — rare_chars pipeline](../feature_guide/runtime_guard.md#rare_chars-pipeline).

### manual_trigger

Not a detector — control-plane for `dump.manual_dump`. Always runs `dump_kv` over the live batch (`scope=all_requests`; configured `dump_kv.scope` is ignored). `on_trigger` may still list `report` / other actions; if omitted, `actions.defaults` apply and `dump_kv` is injected.

**Prefer `dump.manual_dump: 1` then bump to `2`, `3`, … for another capture** (after the server is already running with hot-reload). Continuous `true` / large jumps add little for debugging and can flood the action queue and disk (`N=5` with `done=0` catch-up-dumps across ~5 waves).

`N` is a **watermark**, not a remaining counter. The process keeps an in-memory `done` count (never written back to JSON). While `done < N`, each armed wave with scheduled tokens fires one dump and bumps `done` (even if `dump_kv` fails to queue — skip marker still written). If the value on disk is ≤ `done`, no dump. To dump again after finishing, raise `N` above `done`. Reports and dump payloads include `manual_dump_count` (1-based seq for that wave) and `manual_dump_target`. Multi-DP sharing one file: each replica tracks its own `done`.

```json
"manual_trigger": {
  "on_trigger": ["report", "dump_kv"]
}
```

## Example (detection and dump on repeat)

```json
{
  "dump": {
    "auto_max_times": 5,
    "auto_cooldown_seconds": 300
  },
  "detector": {
    "token_repeat": {
      "enabled": true,
      "window": 32,
      "repeat_sum_threshold": 64,
      "on_trigger": ["report", "dump_kv"],
      "dump_kv": { "scope": "request" }
    }
  },
  "report": {
    "save_sensitive_info": true,
    "max_output_token_ids": 500
  }
}
```

## Related docs

- [Runtime Guard feature guide](../feature_guide/runtime_guard.md)
- Design / ops (analysis branch): `docs/source/developer_guide/Design_Documents/runtime_guard_{design,ops}.md`
