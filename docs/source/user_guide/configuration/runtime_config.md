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

Hot-reload is **startup-only** (`additional_config.runtime_config_hot_reload`); it is not a JSON field. Sync transport is fixed: **last-PP × all TP** use the merged due bus; other processes poll this JSON file.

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
Default `actions.defaults.on_trigger` includes ``report``.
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

Per-req INFO short-log throttle is a fixed internal interval (2s), not a JSON field.

### token_repeat

| Key | Type | Default | Description |
|-----|------|---------|-------------|
| `enabled` | bool | `false` | Master switch |
| `think_end` | int | `-1` | `-1` chat mode, or explicit `</think>` token id for reasoning |

`token_repeat` uses a fixed pattern-based rule set with 64 raw-token check
boundaries and a final partial-block flush. The native CPU extension lives
in-tree at `vllm_ascend/.../native_pattern/` and ships in normal compiled
installs. Source installs with `COMPILE_CUSTOM_KERNELS=0` skip this extension.

On startup or hot reload, a token_repeat section containing `window`,
`repeat_sum_threshold`, `min_tokens`, `consecutive_hits`, `ignore_token_ids`,
or the former `algorithm` selector disables this detector and logs a migration
warning. Other valid settings still apply. Remove those keys and explicitly
enable token_repeat to select pattern detection.

Alert thresholds, short on-call titles, and long rule ids live in packaged
`native_pattern/resources/pattern.json` (loaded once at detector init; not a
`runtime_config` hot-reload field). Feature share windows and the feature-rule
list are also JSON-driven. Hot-reload still applies when
`runtime_config_hot_reload` is on (enable/disable and `think_end`).

```json
"token_repeat": {
  "enabled": true,
  "think_end": -1
}
```

Use `-1` for chat mode, or the model's explicit `</think>` token ID for
reasoning. The boundary limits previous n-gram matches to the answer region
once seen. A boundary token with a normalized content ID occupies the first
position in that region. Checks run during thinking too, and rolling feature
windows for n-grams can include tokens from both sides. At the boundary, word-repeat,
marker, and sentence-duplicate history and their rule streaks restart.
Enable-time warmup builds tables
from the served model's `tokenizer.json`. ByteLevel BPE is supported; remote model IDs require
tokenizer.json in the local HF cache. The table stays in memory and is
released when the detector is disabled. Warmup logs vocabulary size and
elapsed time, with a warning above the 5-second target.

Warmup failure is logged once for that enable attempt and latches detection
off (no CPU enqueue) until disable/re-enable; inference continues. Fix the
tokenizer/resources and disable/re-enable to retry. Rebinding to a different
model rebuilds the tables.

Detection uses the existing CPU ActionQueue and Incident actions. If the
queue is full or stopping, that step's detect job may be dropped (warning
logged). Terminal tails are checked before Store cleanup after CPU jobs
drain. Forced cleanup at the deferred-wave limit can skip the terminal check
for outstanding jobs; this is explicitly logged.

Incident `detail` carries a short on-call `reason` (JSON `title`) and a long
`rule` id (JSON `reason`), in native evaluation order:

| reason (title) | rule (long id) | meaning (short) |
|----------------|----------------|-----------------|
| `exact_x5` / `exact_x3` | `vllm[32,500]x5` / `vllm[32,2000]x3` | exact raw-token period copies |
| `run_char` | `run>=500` | long same-char run |
| `a3_dense` / `a5_*` / `p_n8` | `A3_*` / `A5_*` / `P_*` | n-gram density features |
| `wrep_*` | `wrep_*` | word-repeat share |
| `sdup_*` | `sdup_*` | sentence-duplicate share |

Focused regression tests:
`tests/ut/runtime_guard/test_token_repeat_pattern.py`. Native cases and
Python-gold parity need the `_pattern_native` extension from a normal
vllm-ascend build/install and skip when that extension is absent.

### logits_finite

| Key | Type | Default | Description |
|-----|------|---------|-------------|
| `enabled` | bool | `false` | Alert on NaN/Inf logits before sampling |
| `item_sync` | bool | `false` | `false`: async `.item()` — non-blocking D2H of the all-finite gate at pre-sample; wait in after-sample / `get_output`. **Logits may be mutated afterward** (e.g. grammar bitmask writes `-inf`); the gate still uses precomputed `row_finite`, but hit-time `finite_kind` may reflect post-mutation values. `true`: blocking `.item()` (+ hit resolve) at pre-sample so gate and kind match **pre-grammar** logits. |

Deferred alert-batch queue cap is a fixed internal constant, not a JSON field.

Each step runs a device `isfinite` reduction and one all-finite gate. Default
path launches a non-blocking host copy of that gate and waits in
`check_deferred`. On a hit only, bad rows / `logits_indices` / `finite_kind`
are resolved (indices are snapshotted at pre-sample when needed). Set
`item_sync: true` when you need kind/attribution against pristine pre-sample
logits. Retired: `check_every_tokens` (multi-step window) — ignored if present.

### manual_trigger

Not a detector — control-plane for `dump.manual_dump`. Always runs `dump_kv` over the live batch (`scope=all_requests`; configured `dump_kv.scope` is ignored). `on_trigger` may still list `report` / other actions; if omitted, `actions.defaults` apply and `dump_kv` is injected.

**Prefer `dump.manual_dump: 1` then bump to `2`, `3`, … for another capture** (after the server is already running with hot-reload). Continuous `true` / large jumps add little for debugging and can flood the action queue and disk (`N=5` with `done=0` catch-up-dumps across ~5 waves).

`N` is a **watermark**, not a remaining counter. The process keeps an in-memory `done` count (never written back to JSON). While `done < N`, each armed wave with scheduled tokens fires one dump and bumps `done` (even if `dump_kv` fails to queue — skip marker still written). If the value on disk is ≤ `done`, no dump. To dump again after finishing, raise `N` above `done`. Reports and dump payloads include `manual_dump_count` (1-based seq for that wave) and `manual_dump_target`. Multi-DP sharing one file: each replica tracks its own `done`.

```json
"manual_trigger": {
  "on_trigger": ["report", "dump_kv"]
}
```

## Example (detection + dump on repeat)

```json
{
  "dump": {
    "auto_max_times": 5,
    "auto_cooldown_seconds": 300
  },
  "detector": {
    "token_repeat": {
      "enabled": true,
      "think_end": -1,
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
