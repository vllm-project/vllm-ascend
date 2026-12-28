# Runtime Guard

Runtime Guard is vLLM Ascend's online anomaly detection and incident response layer. Runtime Guard watches decode-time signals (token repetition, garbled output, non-finite logits, speculative acceptance drift, and more), writes structured reports under `runtime/report/`, and optionally captures per-request KV cache blocks via native device-to-host dump (`dump_kv`).

## When to use

- Intermittent quality bugs: repetition, gibberish, sudden NaN/Inf
- Need on-call artifacts (JSON report + optional `.pt` KV slices) without patching the model
- Suspected KV issues: capture with `dump_kv` for offline inspection

Default deployment: **detectors off, hot-reload off** — negligible overhead until you enable features in `runtime_config.json`.

## Quick start

**Detect + report only**

```bash
vllm serve Qwen/Qwen3-8B --additional-config '{
  "runtime_config_hot_reload": true,
  "runtime_config": {
    "detector": {
      "token_repeat": { "enabled": true },
      "logits_finite": { "enabled": true }
    }
  }
}'
```

**Detect + report + KV dump on hit**

```bash
vllm serve Qwen/Qwen3-8B --additional-config '{
  "runtime_config_path": "/data/runtime/config/runtime_config.json",
  "runtime_config_hot_reload": true
}'
```

Edit the live `runtime_config.json` (JSONC comments/trailing commas OK) and set:

- `detector.<name>.enabled`: `true`
- `detector.<name>.on_trigger`: `["report", "dump_kv"]`
- `dump.auto_max_times`: e.g. `3` (required for auto dump quota; **per DP process**, allows exactly 3 kept dumps)
- To include the request’s prompt and generated token IDs in `request_info.json`, set `report.save_sensitive_info` to `true`. Each rank’s layer files carry the same `req_id` and record the wave when KV was copied.
- With `dump_kv.scope=all_requests`, each request’s JSON contains its own token counts and optional token IDs. For a peer request, `detail.trigger_req_id` identifies the request that raised the alert. A `token_repeat` report’s output ends at the sample that triggered it, even if later samples arrived while detection was queued.

An alert from wave 32 can reach the dump action after the request's blocks change. If the action reads the new block table in wave 33 and copies those pages in wave 34, the files stay in `wave_32/`. Both `request_info.json` and the tensor shards record `dump_arm_wave=32` and `dump_block_table_wave=33`. Each shard also records `dump_copy_wave=34`.

The table wave is recorded per request. If the read spans a wave boundary, `dump_block_table_end_wave` gives the last wave of the read. A retained row with unknown read time has `dump_block_table_wave: null`. If a manual dump finds no pages at first, the request metadata describes that empty lookup and each shard records the wave when its rank found pages.

**Manual one-shot dump (watermark):** start the server with `runtime_config_hot_reload=true` first (startup overwrites the JSON from defaults/overlay). Then edit the live file: set `dump.manual_dump` to `1`. After it fires, raise to `2`, `3`, … for another capture. Setting a large `N` while `done` is still `0` catch-up-dumps across that many later waves — prefer bumping by 1. See [runtime_config.md](../configuration/runtime_config.md#dump).

## Startup options

Configure through `--additional-config` (or `LLM(..., additional_config=...)`):

| Key | Type | Description |
|-----|------|-------------|
| `runtime_config_path` | str | Path to `runtime_config.json`. Default: `<cwd>/runtime/config/runtime_config.json` |
| `runtime_config_hot_reload` | bool | Enable hot-reload (startup-only; not a JSON field). `false` = static after startup (default) |
| `runtime_config` | dict | Startup overlay merged into JSON defaults |
| `runtime_report_dir` | str | Override report root (default `<cwd>/runtime/report`) |
| `runtime_dump_dir` | str | Seed KV dump root `dump.dump_dir` (default derived from report root). Hot-reload of `dump.dump_dir` in JSON wins after startup |

**Bootstrap overwrite:** At process start the effective config is built from **built-in defaults + `additional_config.runtime_config` overlay** (and dump-dir seed). Any pre-existing file at `runtime_config_path` is **ignored for that first load** and then **rewritten** when the worker leader persists (`(overwrote)` in the startup log). Put detectors / dump quotas you need at boot into the `runtime_config` overlay (or edit the JSON **after** start with hot-reload). Pre-seeding only the on-disk JSON without an overlay will look like “my file was wiped” — that is expected.

See [Additional Configuration](../configuration/additional_config.md#runtime_guard) and the full [runtime_config.md](../configuration/runtime_config.md).

## Architecture (summary)

```text
RuntimeGuardProcessor.bind(runner)
  → begin_wave()        # config + wave + manual triggers
  → detector hooks         # before/after sample (and after spec)
  → ActionExecutor         # report | dump_kv (async queue)
```

Design / ops runbooks live on the analysis branch (`docs/source/developer_guide/Design_Documents/runtime_guard_{design,ops}.md`), not in this product tree.

## On-disk layout

```text
runtime/
  config/runtime_config.json
  report/
    <incident_type>/report_<ms>[_<req_id>]_pid*.json   # last-PP TP0 only
    kv_cache/<incident_type>/<req_id>/wave_*/dp*_tp*_pp*_pcp*_dcp*/*.pt
    kv_cache/<incident_type>/<req_id>/wave_*/request_info.json
```

Report JSON top-level includes `dump_attempted` (whether `dump_kv` was in `on_trigger`, not whether D2H finished), `dump_count` (process-local units **after** `dump_kv` prepare), `dump_max_times`, optional `dump_skip_reason` (`quota_exceeded` / `cooldown_active` / other pre-arm skips — these do **not** create dump directories), `dump_arm_wave`, `dump_dir`, and optionally `request_finished_at_dump` (finish-wave arm — KV may be freed/reused). Same `(type, req_id)` is capped by `report.max_per_req` (default 1); reaching the cap stops detection for that request. Wave backoff (64, then doubles) spaces further writes when the cap is higher. Default `on_trigger` includes `report`.

**Counting dumps on disk:** prefer directories that contain `request_info.json` or `*.pt`. Pre-arm rejects no longer mkdir under `{dump_root}/{type}/{req_id}/`. TP shard dirs (`dp*_tp*`) are coverage shards for one arm, not extra quota units. Process restart resets in-memory quota; a shared `/data` tree can accumulate across restarts.

## Detectors

| Type | Stage | Typical use |
|------|-------|-------------|
| `token_repeat` | after sample | Stutter / repetition |
| `logits_finite` | before sample | NaN/Inf logits (`isfinite` + gate; default **async** `.item()` wait at after-sample — logits may be mutated by grammar before wait; set `item_sync: true` for sync pre-sample gate/kind). Hit resolves indices/kind then enqueues; after-sample drains. Unattributable rows: warning only (no guessed / null-req report). |
| `rare_chars` | after sample (Guard logits stash) | Visible garbled / foreign-script / illegal UTF-8. Per-tokenizer table built at warmup from the served tokenizer; `think_end` / `alert_monitor` come from packaged `rare.json`. Sampler-side narrow collect: Ascend Triton `_narrow_collect_partials`/`_narrow_collect_finish` on a **cloned** pre-grammar logits snapshot (survives structured-output bitmask; also hooks batch-sharded `all_to_all_logits`) → `(top1, sampled)` only — **does not require** API ``logprobs``. Per-step `RareLogprobBatch` rides on `AscendAsyncOutput`; collect-wait + D2H + feed run on `RareLogprobFeedQueue`; finish flushes look-ahead at reap after `rare_feed_jobs` drain. Shadow/report oriented. See [rare_chars pipeline](#rare_chars-pipeline) below. |
| `spec_acceptance` | after spec | Spec-decode acceptance drift (via `run_sample_phase` → `check_after_spec`; v2 stashes accept stats in `postprocess_sampled`) |

All detectors default to **disabled**. Enable individually under `detector.<name>.enabled`.

### rare_chars pipeline

Multi-stage on purpose so D2H + CPU feed can overlap with the next forward / AsyncOutput path — do not collapse onto the inference thread by default.

```text
pre-sample: stash logits clone
    → after sample: Triton collect (top1, chosen) → RareLogprobBatch + ready_event
    → AscendAsyncOutput.get_output submits RareLogprobFeedQueue job
    → FeedQueue: sync collect → D2H → native pack/feed (GIL released)
    → finish/reap waits rare_feed_jobs then flushes look-ahead
```

**Guard state (process-local):**

| Latch / map | Meaning |
|-------------|---------|
| `_warmup_failed` | Warmup/native bind failed → skip stash/collect until `detector.rare_chars.enabled` is toggled off then on |
| `_warmed` / `NativeFeed` | Served-tokenizer table + C extension bound |
| `RareRowBatch` + `row_by_req` | Native row arena and `req_id → row` map |
| `_lock` | Serializes feed / finish / clear across FeedQueue and ActionQueue |

**Enum single source:** numeric `FT_*` / `IN_*` live in `detector/rare/rare_feed_native.c`; Python loads them via `rare_enums.py`. Unit test `tests/ut/observability/runtime_guard/test_rare_enums.py` fails CI on drift.

Online KV / position meta detectors are **not** in this release; use `dump_kv` for KV capture (offline compare tooling ships later).

> **Wiring (v2 only):** `@runtime_guard_sample_tokens` covers post-pre-sample hooks (`mark_finished` / `check_after_spec` / waves / `check_after_sample` when host ids are ready). Pre-sample `check_before_sample` is on the compute_logits wrap inside the sample decorator (before grammar; `logits_finite` only — default async gate D2H there, wait in after-sample; `item_sync: true` for blocking `.item()`); the same wrap also stashes the pre-grammar logits snapshot for `rare_chars`. Right after `sample_fn`, ``rare_chars`` pops the stash and runs Ascend Triton narrow collect (``detector/rare/narrow_collect.compute_top1_and_chosen_logprobs``) into a per-step ``RareLogprobBatch`` (no API `logprobs` required); ``get_output`` submits that batch to ``RareLogprobFeedQueue`` for D2H + detector feed. After-sample for async scheduling **and** for v2 `AsyncOutput` (even under sync scheduling) runs in `AscendAsyncOutput.get_output()` after D2H + `num_sampled` trim — do not append padded `AsyncOutput.sampled_token_ids` in the sync hook (W2-3 / D-11). Then drain `logits_finite` incidents and enqueue CPU detector (`token_repeat`) on `ActionQueue` (finish does not wait). `dump_kv` may still arm after `mark_finished` (finish can precede after-sample); reports / `request_info` / `.pt` set `request_finished_at_dump: true` in that case. At copy time, because the saved block table may already have changed, the pages must still occupy the saved logical positions for the request. Reaped ids are refused at arm.

## Missed detections and false alerts

Runtime Guard detectors are heuristics, not guarantees: an incident can be missed (false negative), and an alert can fire on healthy traffic or carry a wrong attribution (false positive). The cases below are known limitations. Treat alerts as triage leads rather than verdicts, and a quiet report as absence of evidence, not evidence of health.

Detectors that judge from output tokens alone are **intent-blind**: a prompt that legitimately asks the model to repeat a string or emit gibberish produces the same output-side signature as a fault — there is no logprob, entropy, or prompt-context signal to separate the two. Speculative acceptance rate is likewise workload-dependent (draft/model fit, task difficulty, sampling settings), so a low or high rate is not by itself proof of a fault, nor is an in-band rate proof of health.

Applies to all detectors:

| Case | Effect |
|------|--------|
| Detectors default to **disabled**; wiring is Model Runner v2 only | Nothing is detected until `detector.<name>.enabled` is set; v1 runners have no guard |
| `report.max_per_req` reached (default `1`) | Detection **stops for that request** — later anomalies of *any* incident type are missed by design. Raise the cap when more reports per request are needed |
| Online KV / position meta detectors are **not** in this release | KV-side anomalies raise no online incident; use `dump_kv` for offline inspection |
| Detector scan raises (`isfinite` / `.item()` / D2H failure) | A warning is logged and the step yields no incident — check `ascend_log` warnings before trusting a quiet report |
| `token_repeat` alerts once per request | After the first alert, the same request is not re-alerted until it finishes or `window` is hot-reloaded (detector-side gate, independent of `report.max_per_req`) |

`logits_finite`:

| Case | Effect |
|------|--------|
| Default async gate (`item_sync: false`) | The trigger uses the precomputed pre-sample `row_finite`, so grammar cannot create a false hit; but hit-time `finite_kind` reads the logits tensor at resolve time — grammar bitmask writes (`-inf`) or a later in-place mutation / buffer reuse can make the reported **kind** wrong (e.g. `nan` reported as `neg_inf`). Set `item_sync: true` for a kind that matches pre-grammar logits |
| Unattributable rows (spec / misaligned batches without usable `logits_indices` + `query_start_loc`) | **Warning only, no incident** — the detector refuses to guess the `req_id` (a wrong attribution is treated as worse than a dropped alert) |
| Async-gate / deferred-alert queue overflow (fixed capacity, 256 batches) | The oldest batch is dropped with a one-time warning; alerts can be lost under sustained backlog |
| Scope | Only the target-model sampling logits handed to the pre-sample hook are scanned; draft-model logits are not covered |

`token_repeat`:

| Case | Effect |
|------|--------|
| Warmup (`min_tokens`, default `32`) | Repetition within the first 32 content tokens of a request is not alerted |
| Intent blindness | The detector scores output token ids only (no logprobs, no prompt context): a prompt that legitimately requests repeated text (`print 'ha' 200 times`, lists, lyrics) is indistinguishable from fault-induced stutter — expect **false alerts** on such workloads |
| Garbled output | Only local token re-reading is scored — garbled output that is not locally repetitive (random / mojibake tokens) raises no alert; there is no logprob / entropy detector in this release |
| Heuristic thresholds (`window`, `repeat_sum_threshold`, `consecutive_hits`) | Slow or subtle drift can stay under the threshold and never alert — tune per workload; lowering the threshold to catch it increases false alerts on benign repetitive content |
| `ignore_token_ids` | Excluded token ids are invisible to the detector |
| Report truncation | A `token_repeat` report's output ends at the triggering sample, even if later samples arrived while detection was queued (see [Quick start](#quick-start)) |

`spec_acceptance`:

| Case | Effect |
|------|--------|
| No speculative decoding | Batches are skipped when `speculative_config` is unset |
| Warmup (`window`, default `10` steps) | No alert until the rolling window fills |
| Missing draft-length metadata (incl. adaptive splits without host logits offsets) | The step is skipped — a warning for missing draft lengths, silent when the adaptive no-host-copy path lacks `cu_num_logits` |
| Threshold band | Acceptance rate is workload-dependent (draft/model fit, task difficulty, sampling): a low rate is not proof of a fault, and a rate inside the band is not proof of health. Static low / high thresholds therefore carry **high false-positive and false-negative rates** on skewed workloads — expect both missed drift (inside the band) and false alerts (legitimately low / high acceptance); tune per workload |

Partial / Caveat rows in [Feature compatibility](#feature-compatibility) — PCP ([#22026](https://github.com/vllm-project/vllm-ascend/issues/22026)), prefix-cache / APC dump verification, offload-backed dump, and others — additionally limit what a detector can see or capture on those paths.

## Actions

| Action | Effect |
|--------|--------|
| `report` | Write JSON incident report (+ metric counter) |
| `dump_kv` | D2H paged KV for the request. **Last PP × all TP** (not other PP stages): TP0 records dump jobs this step and writes `request_info.json` (report-like metadata); the next wave-head delivers the list on the merged due-bus dump lane (`config_due` may be false when hot-reload is off; `tp_size<=1` stashes locally with no TP collective), then each last-PP TP rank (including TP0) does local D2H in `end_of_wave`. Same arm wave: each `req_id` at most once (`queue_kv_dump` dedupes by `(wave, req_id)`; duplicate enqueue logs INFO). Files: `{dump_root}/{type}/{req_id}/wave_<N>/request_info.json` and `{dump_root}/{type}/{req_id}/wave_<N>/dp*_tp*_pp*_pcp*_dcp*/*.pt` |

Default `on_trigger` is `["report"]`. Per-detector overrides:

```json
"token_repeat": {
  "enabled": true,
  "on_trigger": ["report", "dump_kv"],
  "dump_kv": { "scope": "request" }
}
```

**KV dump rank coverage:** detection and reports stay on last-PP TP0. `dump_kv` captures **last PP × every TP rank**. **Only last-PP × all TP** join the merged due bus (config + dump); other processes poll the config JSON. Wave head **submits** one TP0-sourced `broadcast([wave_idx, config_due, dump_due])` (+ due-lane `broadcast_object`) to `DueBitsBusWorker`; **end-of-wave drains** (due-bcast ideally finished during forward). Detector dumps are delivered the **next** wave (+1); config apply lands at that wave's end-of-wave drain. Assemble shards from the `tp*` directories under the same `req_id`.

## Performance

- **No additional-config / defaults**: bind-only path; intended to be noise-free.
- **Hot-reload only** (`runtime_config_hot_reload=true`, all detectors off, dump off): on last-PP TP, the TP0 due-broadcast runs on the bus worker so the inference thread can overlap it with forward (C2); end-of-wave rate-limits a warning if the collective was not hidden. Other processes poll the config file.
- **Detectors on**: cost depends on enabled checks (light: `token_repeat`; heavier: `logits_finite` — default async gate overlaps sample; `item_sync: true` pays sync `.item()` each step).
- **dump_kv on hit**: detector arms queue for the **next** wave-head dump lane, then D2H at that wave's `end_of_wave` (after bus drain / prepare). Manual dump D2H's locally at end-of-wave (no dump-job bcast). Idle/broadcast steps submit a cheap due-vector broadcast at wave-head; per-lane `broadcast_object` runs only when that lane is due. Finish-wave hits set `request_finished_at_dump` on the artifacts.

Throughput A/B (with vs without Runtime Guard) should be measured on Ascend hardware; it is not gated by default CI.

## Feature compatibility

Runtime Guard is wired on **Model Runner v2** only (v1 is not wired). Tracking epic: [vllm-ascend#21976](https://github.com/vllm-project/vllm-ascend/issues/21976).

Status meanings:

- **Supported** — code path analyzed and exercised (unit tests and/or live NPU).
- **Partial** — works with documented limits or follow-up fixes; see Notes / linked issues.
- **Caveat** — usable only with the listed operational constraints.

Code-path analysis and live verification are tracked separately; Status below reflects both.

| Area | Status | Notes |
|------|--------|-------|
| TP / PP | Supported | Detect last-PP TP0; `dump_kv` last PP × all TP. Exercised in functional runs. |
| DP | Supported | Per-replica report/dump; watch multi-DP `manual_dump` quota. |
| SP (MoE) | Supported | Sample-time rows are post all-gather; no Guard-specific SP handling needed. |
| PCP | Partial | Detection must use the post-`restore_for_sampling` batch (see [#22026](https://github.com/vllm-project/vllm-ascend/issues/22026)). Dump path tags need `pcp_manager.pcp_rank` ([#22028](https://github.com/vllm-project/vllm-ascend/issues/22028)). |
| DCP / CP interleave | Partial | Each rank dumps its **local dense shard**; no CP stitch in-tree. Treat `.pt` as per-rank shards. |
| Spec / MTP / adaptive | Partial | `spec_acceptance` needs real draft lengths, not padded row width ([#22027](https://github.com/vllm-project/vllm-ascend/issues/22027)). |
| Hybrid / multi KV group / draft KV | Partial | The dump includes draft layers registered by name on the runner, using each layer's own group's blocks. `request_info.json` records scheduler block IDs in `manager_block_ids_by_group`. Each layer shard lists the physical pages copied in `block_ids`. KV contents reflect `dump_copy_wave`. |
| C8 (INT8 KV cache) / TQ4 (quantized sparse flash-attention KV) / kernel pages | Partial | Prefer forward-context tuple KV; expand manager→kernel ids when `blocks_per_kv_block > 1` ([#22025](https://github.com/vllm-project/vllm-ascend/issues/22025)). |
| Prefix cache / APC | Caveat | Before D2H, each rank checks the saved block rows against the request’s current rows. Released or remapped rows produce `dump_skipped.json` with reason `request_blocks_unverified`. An automatic dump keeps its `dump.auto_max_times` unit only when the drain produces at least one KV snapshot; a drain that writes only the skip marker refunds the unit and clears the cooldown. Shared pages can still contain writes from another request. |
| KV Pool / Offload / PD disagg | Caveat | Dump reads **device** `kv_caches` only; not a first-class offload/remote source. |
| Grammar / structured output | Supported | `logits_finite` default async gate may observe post-grammar logits; use `item_sync: true` for sync kind. |

Residual risks (PD cross-machine, DCP full-sequence stitch, offload-backed dump) stay documentation-only until product requires them.

## Related docs

- [runtime_config.md](../configuration/runtime_config.md) — JSON field reference
- Compatibility epic: [vllm-ascend#21976](https://github.com/vllm-project/vllm-ascend/issues/21976)
- Design / ops (analysis branch): `docs/source/developer_guide/Design_Documents/runtime_guard_{design,ops}.md`
