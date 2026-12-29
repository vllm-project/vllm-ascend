# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project Overview

**Veriflow** — a verification-flow framework for LLM serving. It runs a series of preset test cases for one or more customer projects: each case serves a model with vLLM (locally or across nodes via SSH), runs an accuracy / performance / long-stability test tool (vllm bench, lm-eval, evalscope), and checks the result against YAML-defined acceptance criteria. The final report summarizes which test cases passed/failed and why — designed so an AI agent (Claude Code) can auto-execute the flow, read failures, fix model code, and re-test.

## Commands

```bash
# One config file per project under config/; pick the project by name or path.
./run_veriflow.sh                            # default: config/project1.yaml
./run_veriflow.sh project2                    # by project name -> config/project2.yaml
./run_veriflow.sh config/customerA.yaml      # by full path
./run_veriflow.sh project1 --test-case perf-specbench-baseline --limit 8 -v

python3 run_veriflow.py --list-configs                 # list available project configs
python3 run_veriflow.py -c project1 --list             # list a project's models/datasets/test cases
python3 run_veriflow.py -c project1 --test-case perf-specbench-baseline --limit 8 -v
python3 run_veriflow.py -c multi_node_example --dry-run   # preview per-node serve+bench commands, no launch
python3 run_veriflow.py --download-dataset gsm8k       # pre-fetch raw datasets into datasets/<task>/
python3 run_veriflow.py -c evalscope_benchmarks --download-dataset all [--force]  # whole project, replace existing stores

# Exit code: 0 if all test cases pass, non-zero if any fail (useful for CI / agent loops).
```

## Architecture

```
run_veriflow.py → veriflow.cli → VeriflowOrchestrator (orchestrator.py)
                        │
   per case:  serve model (VLLMServerManager → NodeManager: local | SSH)
              → run test tool (runners/*) → collect metrics (metrics.py)
              → evaluate criteria (criteria.py) → pass/fail
                        │
                        └→ ReportGenerator (report.py): veriflow_report.md
                                                    + veriflow_report.json
                                                    + veriflow_summary.json (agent-readable)
```

**Module layout** (`veriflow/`):
- `config.py` — dataclasses (`NodeConfig`, `ModelConfig`, `DatasetConfig`, `SpecMethod`, `Criterion`, `TestCase`, `Project`, `VeriflowConfig`, `MooncakeMaster`), `TestTool`/`Operator` enums, `SPEC_METHOD_MAP`, YAML loader (`load_config`). One config file = one project.
- `env_utils.py` — `source_ascend_env()`, `build_node_env()` (ensure vllm on PATH).
- `nodes.py` — `NodeManager`: local subprocess lifecycle AND cross-node SSH lifecycle (start/stop/health). The single transport interface. Also the startup-hygiene helpers: `kill_stale_serve_processes()` (stale `vllm serve` / `VLLM::*` / sglang) and `clear_torch_aot_compile_cache()` (torch AOT compile cache contents), local or over SSH, plus `detect_stale_serve_processes()` — the pgrep-only DETECTION counterpart (no kill, returns the stale process lines) used by the startup guard when `--cleanup` is not passed. Also `redact_env()` (secret-looking values → `<redacted>`) — used by the serve-startup env log lines and the report's env-config section/JSON.
- `vllm_server.py` — `VLLMServerManager`: builds `vllm serve` command (flags + model + spec method), delegates to `NodeManager`.
- `runners/` — `base.py` (`TestRunner` ABC, `CaseResult`, and `_run_tool()` — runs a tool subprocess with ALL stdout+stderr teed in real time to `<case_dir>/<tool>/<tool>.log`, header = timestamp + full command line, append mode; survives timeouts/kills, `ToolRun.returncode is None` = timed out; `CaseResult.commands` captures the tool's command line(s) as (label, argv) pairs — one per phase for multi-phase tools (prefix_repeat warmup/main, long_stability round 1) — set BEFORE the tool runs so failed runs still show what was executed, and flows into the report's 测试命令 section), `vllm_bench.py`, `lm_eval.py`, `evalscope.py` (accuracy), `evalscope_perf.py` (performance), `long_stability.py` (delegates to `VLLMBenchRunner` per iteration → one `iter_NNN/vllm_bench.log` per round; each iteration's bench runs with an incrementing `--seed` — base + i − 1, base = the case's explicit `seed` bench arg, 0 when unset — so the sampled load varies per round; without it vllm bench's fixed default seed would send byte-identical requests every iteration),`prefix_repeat.py` (`PrefixRepeatRunner`: two-phase prefix-cache perf test — warmup + main bench, /metrics hit-rate deltas; delegates each phase to `VLLMBenchRunner` into `<case>/prefix_repeat/{warmup,main}/`). On any tool failure/timeout the runner's `error` string ends with `Full log: <path>`; the path is also recorded as `raw["_tool_log"]` in `case_result.json`.
- `dataset_store.py` — tool-agnostic raw-dataset store (`datasets/<task>/` original files, auto-downloaded) + out-of-repo caches (`~/.cache/veriflow/`: evalscope arrow/image caches, derived perf corpora, temp downloads) — also `~/.cache/veriflow/prefix_repeat/` for the generated prefix-repeat warmup/main jsonl pair (see `prefix_dataset.py`).
- `metrics.py` — `MetricSet`, `extract_metrics()` (normalizes vllm bench / lm_eval / evalscope / long_stability output), `PrometheusCollector` (spec-decode + prefix-cache counters, `collect_prefix_cache()` snapshots + `prefix_cache_hit_info()` before/after deltas, and the cache-hierarchy counters: `collect_cache_hierarchy()` snapshots + `cache_hit_info()` before/after deltas for the four per-case 命中率 — HBM = `prefix_cache_hits / prefix_cache_queries`, 外部 = `external_prefix_cache_hits / prefix_cache_queries` (the SAME shared denominator, a core vLLM counter present whether or not a KV connector is attached, so HBM/外部 are computable on every server); DRAM/SSD depend on which tier is active — PRIORITY order: a configured Mooncake master > UCM > Memcache > embedded Mooncake (detected per case by which tier's counters showed a nonzero delta): a configured `mooncake_master` (the project-level block — `collect_mooncake_master_cache(host, port)` fetches the MASTER service's OWN `/metrics`, nested by the orchestrator under the snapshot's `mooncake_master` key; same bare counters, but the master often exposes no `total_get_nums_` → then the two hit counters' SUM is the denominator, the UCM/Memcache shape, so DRAM+SSD exactly partition 外部) → DRAM = `mem_cache_hit_nums_ / total_get_nums_` (or `/ (mem + file)`) `× 外部`, SSD likewise with `file_cache_hit_nums_`; a UCM connector → DRAM = `cache_lookup_hit_blocks / (cache_lookup_hit_blocks + posix_lookup_hit_blocks) × 外部`, SSD = `posix_lookup_hit_blocks / (cache_lookup_hit_blocks + posix_lookup_hit_blocks) × 外部` (the two `ucm:*_lookup_hit_blocks_total` counters summed across engine labels, their sum the shared denominator); a Mooncake connector (the same bare counters on the server's OWN `/metrics` — only some vLLM builds expose them) → DRAM = `mem_cache_hit_nums_ / total_get_nums_ × 外部`, SSD = `file_cache_hit_nums_ / total_get_nums_ × 外部`; a Memcache connector → DRAM = `memcache_get_hits_dram_total / (memcache_get_hits_dram_total + memcache_get_hits_ssd_total) × 外部`, SSD = `memcache_get_hits_ssd_total / (memcache_get_hits_dram_total + memcache_get_hits_ssd_total) × 外部` (the two `memcache_get_hits_*_total` counters summed across engine labels, their sum the shared denominator — same shape as the UCM tier); no connector (or no tier activity this case) → DRAM/SSD stay `-`. A rate is `-` whenever its denominator delta is 0 (counter absent, or this case had no activity of that kind) — a genuinely unmeasurable case, never a misleading 0%. `CACHE_HIERARCHY_COUNTERS` carries all four families: the vLLM prefix counters, the `ucm:cache_lookup_hit_blocks_total` + `ucm:posix_lookup_hit_blocks_total` UCM counters (each summed across engines, sharing their sum as the denominator), the bare Mooncake counters (`total_get_nums_` / `mem_cache_hit_nums_` / `file_cache_hit_nums_`, trailing underscore, no prefix), and the `memcache_get_hits_dram_total` + `memcache_get_hits_ssd_total` Memcache counters (each summed across engines, sharing their sum as the denominator)), `wait_for_quiescence()` (drain-wait between back-to-back bench runs: polls `/metrics` `vllm:num_requests_{running,waiting}` until 0, timeout fallback). The `_many` siblings (`collect_cache_hierarchy_many`, `wait_for_quiescence_many`) sum across a LIST of `(host, port)` endpoints — for a PD-disaggregation EXTERNAL server whose prefill engines are separate processes on separate ports (see `prefillers`). `collect_mooncake_master_cache(host, port)` (`MOONCAKE_MASTER_COUNTERS`) snapshots the Mooncake MASTER service's own `/metrics` — a separate metrics source the orchestrator plugs in when the project configures `mooncake_master:` (see Configuration): it lands nested under the snapshot's `mooncake_master` key (NOT summed into the per-server counters — the master's counters are global across every engine connected to it), and `cache_hit_info` gives that tier PRIORITY for DRAM/SSD when it shows activity; a failed/unreachable master → `{}` → tier inactive → falls back to the server-side detection.
- `criteria.py` — `Criterion.evaluate()`, `evaluate_criteria()` → `Verdict` (pass/fail + per-criterion breakdown). Two automatic-FAIL shortcuts guard against vacuous passes: a tool error (`case_error`) fails every criterion, and so does an **all-zero result** — when every criterion's metric is present and exactly 0, the test produced no valid output (under overload all requests fail and vllm bench reports `np.mean([] or 0) == 0.0` for every latency metric), so `<=` criteria cannot pass on the zeros. This covers both rate-tune probes and the case's final evaluation. Log-level policy: a FAIL verdict, however caused (criteria miss / all-zero / tool-error echo), logs at **WARNING**, never ERROR — a fail is a normal reportable outcome; ERROR is reserved for root-cause failures logged where they happen (tool subprocess crash in `runners/base.py`, server failures, orchestrator crashes). The rate-tuner's "found NO rate" outcomes follow the same rule (`request_rate_tuner.py` carries no ERROR logs at all).
- `request_rate_tuner.py` — `request_rate: tune_max` auto-tuning in three phases (`RequestRateTuner`): bracket + coarse bisect with small `vllm bench` probes (halve on fail / double on pass), then — when the case's real prompt count exceeds `PROBE_NUM_PROMPTS` — a **full-scale confirm** at the real count (failure backfills into the bracket, search continues downward at full scale) and a fine bisect to the max rate satisfying ALL criteria, so `best_rate` passed at the final test's own scale; **adaptive probe sizing** (`PROBE_DURATION_FACTOR`, default 3) — each "small" probe's prompt count is sized to sustain the load for ~`PROBE_DURATION_FACTOR`× the workload's steady-state service time (`_adaptive_probe_count`: `FACTOR × rate × service_time_s`, Little's law — steady-state in-flight ≈ rate × service_time), floored at `PROBE_NUM_PROMPTS` (statistical min + the first probe, which has no prior E2EL) and capped at `PROBE_MAX_NUM_PROMPTS` (an absolute cost guard, NOT the case's real count — capping at the real count would re-introduce the short-probe bug at rates high enough that `FACTOR×rate×E2EL` exceeds it); a fixed-`PROBE_NUM_PROMPTS` probe passes trivially at ANY rate on a high-capacity server (the same N requests front-load in a shrinking window, the queue never sustains, the bracket doubles past the real saturation point), so the adaptive count grows with rate to actually expose the failing rate; falls back to `PROBE_NUM_PROMPTS` when E2EL is unavailable (add `e2el` to `percentile_metrics`); **the service time is the MINIMUM `mean_e2e_latency_ms` observed across probes so far** (the least-queued sample — the no-queue service time, which is a property of the input/output lengths and roughly constant across rates), NOT the most-recent E2EL: a FAILING probe's E2EL is queue-delay-inflated under overload (latency explodes under saturation), and feeding that forward would inflate the next (downward-bisect) probe's count to `PROBE_MAX_NUM_PROMPTS` for no reason — the queue delay is a symptom of the rate being too high, not a property of the workload. Anchoring to the min keeps each probe ~`FACTOR`×service_time long regardless of where the bracket is, so the queue builds naturally inside the probe when rate exceeds capacity (and E2EL rises and FAILs the criterion); the full-scale confirm + fine-bisect phases keep using the real count (the confirmation discipline is orthogonal — the probe finds the saturation rate, the confirm validates it at the real count); `final_num_prompts()` maps the final test's prompt count (prefix_repeat delegates to `runners/prefix_repeat.effective_main_count` via a deferred import — the module imports `PROBE_NUM_PROMPTS` from the tuner, so a top-level import would be circular; an unpinned count maps to the mirrored vllm bench default of 1000, so a prefix case always has a known scale); `tune_cache_key` for result reuse — keyed on tool + dataset + case-level prefix overrides + workload + criteria + confirmation scale (`max(final count, PROBE_NUM_PROMPTS)` — counts at/below probe scale bucket together, bigger counts key on their own value so a big-scale case never reuses a probe-scale-confirmed rate) (knobs `DEFAULT_REQUEST_RATE`/`MIN_REQUEST_RATE`/`MAX_PROBES`/`RATE_INTERVAL_THRESHOLD`/`FULL_SCALE_INTERVAL_THRESHOLD`/`PROBE_NUM_PROMPTS`/`PROBE_DURATION_FACTOR`/`PROBE_MAX_NUM_PROMPTS`); every probe quiesces the server first (`wait_for_quiescence`); prefix_repeat cases get a workload-faithful probe setup (`prepare_rate_tune_setup` in `runners/prefix_repeat.py`: generated prefix corpus + one warmup pass + phase protocol).
- `prefix_dataset.py` — prefix-repeat corpus generation (ported from the benchmarks project): every request input = shared prefix + 3 unique tokens + private suffix, so the cache-hit token share is exactly `repeat_rate`; fixed (`prefix_input_len`), variable (`prefix_length_*` gaussian/uniform) and `random_range_ratio` band (vllm-bench parity) length modes; deterministic + cached under `~/.cache/veriflow/prefix_repeat/` (filename encodes every knob; `derived_prefix_len` replays the seeded sampling so `--dry-run` previews the exact names).
- `report.py` — `ReportGenerator` + `TestCaseRecord`: markdown report (chapter 1 用例验收总览 = per-case result table (incl. the 测试数据量 column — items the tool actually processed vs the configured count, rendered `实际/配置` when a run completed less than configured; from `TestCaseRecord.data_count`/`data_count_planned`/`data_count_note`, filled by the orchestrator's `_data_counts`) + 指标与验收准则汇总 rollup with the configured criterion vs measured value per criterion; chapter 2 测试环境配置 = the servers behind the cases — every `vllm serve` command veriflow launched, deduped so consecutive cases reusing a warm server count as ONE launch (`_serve_groups`; reuse merges past interleaved external-server cases, a repeated deploy after a different one is its own launch; multinode/PD list every instance + proxy with node/rank/port labels) plus the external pre-started servers (address + ready probe + cases served) plus a `Mooncake master（DRAM/SSD 命中率采集源）` section when the project configures `mooncake_master:` (derived from the per-case serve stamps — rendered once per run) plus the configured `env:` block — export-equivalent shared vars, `ascend_scripts`, per-node `nodes.<name>.env` overrides (secrets redacted via `redact_env`, skipped entirely when nothing was configured; `VeriflowConfig.env`, filled by `load_config`, is the source); chapter 3 用例详情 = per-case detail with the same 准则 vs 实测 table, the 测试数据量 line (actual count, `（实际/配置）` annotation on partial completion, long_stability's `M 轮 × P 条/轮` note), the tool's 测试命令 (collapsible, from `TestCaseRecord.tool_commands`) right before 实测指标, and the metrics (the 实测指标 table leads with the four per-case cache-hierarchy 命中率 rows — HBM / 外部 / DRAM / SSD, from `TestCaseRecord.cache_hierarchy`, rendered as percentages or `-` when the server exposes no `/metrics`, no prefix-cache queries this case, or no UCM/Memcache/Mooncake connector tier was active; then the tool's own metrics); numbers compactly rendered, full precision only in the JSON), full JSON (per-case `serve` + `tool_commands` + the `data_count*` fields + `cache_hierarchy`, a top-level `environment` rollup mirroring chapter 2, a top-level `mooncake_master` rollup (`{host, port}` — plus `serve.metrics_mooncake_master` stamps per case) when any case ran with one configured, and a top-level `env_config` with the redacted env block), and the tiny `veriflow_summary.json` an agent reads to decide fixes. The three artifacts are regenerated after every completed case (orchestrator `_write_interim_report`); `planned_total` marks an unfinished run (⚠️ progress line in the md, `planned_total`/`complete` in the JSONs).
- `orchestrator.py` — `VeriflowOrchestrator`: at project startup branches on `project.engine` for the protective checks (`_startup_cleanup`): a `vllm`-managed project DETECTS stale serve processes via `detect_stale_serve_processes` and, without `--cleanup` (the default), aborts with `VeriflowStartupError` if any are found (telling the user to rerun with `--cleanup`); with `--cleanup` it kills them + clears the torch AOT compile cache on the served node(s) (the legacy behavior). An `external_server` project does NOT kill or clean (it manages no serve processes) — instead it probes every external endpoint for connectivity (`_probe_external_servers`, short ~30s timeout, reuses `_wait_external_ready`) and aborts with `VeriflowStartupError` if any is unreachable. `VeriflowStartupError` escapes `run_project` to the CLI, which logs and exits 2 WITHOUT running any case or writing a report. Mixed vllm/external projects are rejected at config load (see **Configuration** — engines are mutually exclusive). Then per test case serve→test→check→stop (external-server cases: wait for the pre-started server → test → stop nothing); around each case's real tool run it snapshots the cache-hierarchy counters (vLLM prefix-cache + UCM shard + Memcache tier + Mooncake tier) BEFORE and AFTER (`_snapshot_cache_hierarchy` + `_attach_cache_hierarchy` in `_run_case_tool_with_tuning` — the before-snapshot IS the per-case "reset", since vLLM counters can't be reset over the API; a PD-disaggregation EXTERNAL server (`external_server.prefillers` set) snapshots by SUMMING each prefiller engine's `/metrics` (`collect_cache_hierarchy_many` — the bench target is a proxy with no vLLM counters); online services expose no `/metrics` so both snapshots are empty and the report renders `-`; when the project configures `mooncake_master:` the same `_snapshot_cache_hierarchy` ALSO fetches the master service's own `/metrics` — `collect_mooncake_master_cache`, nested under the `mooncake_master` snapshot key, never summed into the per-server counters — and `cache_hit_info` gives that tier priority for DRAM/SSD when it shows activity); each case's record carries how its server was provided (`serve_info`: the exact `vllm serve` command(s) — single-node from the reuse signature, multinode/PD from the deploy managers incl. the proxy — or the external server's address; plus `metrics_mooncake_master` (`[host, port]`, stamped by `_record_case` when the project configures a Mooncake master); feeds report chapter 2) and its 测试数据量 (module-level `_data_counts(case, ds, raw)`: actual-completed vs configured item counts per tool — bench-family requests, accuracy-tool evaluated samples, long_stability's per-round sums with an `M 轮 × P 条/轮` note, prefix_repeat main-phase only; post-run `raw` is authoritative, config values are only the fallback for runs that never produced raw — config errors, crashes); captures all failures (never raises) so a full report is always produced, and rewrites the report artifacts after every completed case (`_write_interim_report` — an interrupted run still leaves a progress snapshot on disk; the constructor's `planned_total` powers the marker).
- `cli.py` — argparse CLI (`--config`, `--project`, `--test-case`, `--results-dir`, `--limit`, `--list`, `--list-configs`, `--dry-run`, `--download-dataset`, `--force`, `-v`).

## Configuration

Each config file = **one customer project**. The top-level YAML dict (minus `results_dir`/`env`) is the project: it defines `models`, `datasets`, `nodes`, `vllm` (default serve flags), `spec_methods`, and an ordered `test_cases` list. Each test case has `name`, `model`, `test_tool`, `dataset`, optional `node` (default `local`), `spec_method` (default `baseline`), `limit`, and the tool's own parameter block:

- **Tool parameters live in the tool's args block, not case-level fields.** `vllm_bench`/`long_stability`/`prefix_repeat` cases carry `vllm_bench_args` (incl. `max_concurrency`, `num_prompts`, `request_rate`); `evalscope_perf` cases carry `evalscope_perf_args` (incl. `parallel`, `number`); `evalscope` cases carry `evalscope_args`; `lm_eval` takes its knobs inside the dataset's `lm_eval_model_args` (e.g. `num_concurrent=`).
- **`limit` is the sole unified mapped field** (the CLI `--limit` fills it) — a request-count fallback when the tool's args block doesn't say one: evalscope/lm_eval → `--limit`, vllm_bench/long_stability → `--num-prompts`, evalscope_perf → `--number`, prefix_repeat main phase count (and generated main-file row count). An explicit count in the args block always wins; for prefix_repeat, when NOTHING pins a count the main phase omits `--num-prompts` (vllm bench's own default of 1000 applies, corpus mirrored at that size — see the prefix_repeat section).
- **`request_rate: tune_max`** is the only case-level load knob (auto-tune the max rate satisfying all criteria — see below). A fixed open-loop rate is just a bench arg: `vllm_bench_args.request_rate`.
- `vllm_flags`/`criteria` (list of `{metric, op, value}`) and `tool_timeout` (per-invocation subprocess timeout in seconds; **default 0 = unbounded** — set a positive value to cap a run) as before.

### Shared vllm bench args

A project may define a top-level `vllm_bench:` block (a dict of common `vllm bench serve` flags shared by every test case — e.g. `max_concurrency: 1`, `num_prompts: 8`, `ignore_eos: true`, `percentile_metrics: "ttft,tpot,itl,e2el"`). It is positioned in YAML after the `vllm:` engine block and before `models:`. At load time these args are merged into each **bench-family** case's `vllm_bench_args` (vllm_bench / long_stability / prefix_repeat; a `vllm_bench_args` block on any other tool warns and is dropped), case-level values winning. Keys are vllm bench flag names, passed through verbatim (underscores or dashes both work; `true` → bare flag) — any flag the tool accepts may go here. When two spellings of the same flag end up merged (common block `max_concurrency` + case `max-concurrency`), both are emitted and argparse's last occurrence wins — the case value. The case's `limit` field (the CLI `--limit` fallback) only emits `--num-prompts` when the merged args carry no `num_prompts` of their own — and the prefix_repeat main phase takes its request count (and generated main-file row count) from an explicit `num_prompts` arg the same way.

### Request-rate auto-tuning (`request_rate: tune_max`)

A vllm_bench / long_stability / prefix_repeat case may leave the load to an **open-loop request rate** instead of a concurrency cap: a fixed rate is a plain bench arg (`vllm_bench_args.request_rate`, passed verbatim as `--request_rate`), while `request_rate: tune_max` on the case has veriflow **auto-tune the maximum rate whose run still satisfies ALL of the case's criteria**, then run the case's real test (its effective prompt count — explicit bench `num_prompts` or the `limit` fallback) at the tuned rate. Tuning (`veriflow/request_rate_tuner.py`) runs after the server is up and before the case's real test, in **three phases** — the scale discipline is the point: the final rate must have been CONFIRMED at the final test's own prompt count (a rate that passes with 64-prompt probes can still fail the real 100-prompt test, because a longer open-loop run accumulates a deeper queue):

1. **Bracket (small probes)** — probe at `DEFAULT_REQUEST_RATE` (8/s); a probe is a full `vllm bench serve` at the candidate rate, open loop (no `--max-concurrency`), criteria evaluated against the probe's metrics (a tool error/timeout counts as a FAIL at that rate, and so does an all-zero result — every criterion metric 0 means the server produced nothing under this load, e.g. all requests failed; see `criteria.py`). **The probe's prompt count is sized adaptively** (`PROBE_DURATION_FACTOR`, default 3): `PROBE_DURATION_FACTOR × rate × service_time_s` where `service_time` = the MINIMUM `mean_e2el_ms` seen across probes so far (Little's law — steady-state in-flight ≈ rate × service_time), so each probe sustains the load for ~3×service_time and the queue actually builds; a fixed-64 probe passes trivially at ANY rate on a high-capacity server (the same N requests front-load in a shrinking window, the queue never sustains, the bracket doubles past the real saturation point), so the count grows with rate to expose a real failing rate. The MIN (not most-recent) E2EL is the anchor because a FAILING probe's E2EL is queue-delay-inflated under overload — feeding it forward would explode the next probe's count to `PROBE_MAX_NUM_PROMPTS`; the min is the no-queue service time (a workload property, ~constant across rates). Floored at `PROBE_NUM_PROMPTS` (64, the first probe's count — no prior E2EL yet) and capped at `PROBE_MAX_NUM_PROMPTS` (2000, an absolute cost guard — NOT the case's real count, which would re-introduce the short-probe bug at rates high enough that 3×rate×E2EL exceeds it). Falls back to `PROBE_NUM_PROMPTS` when E2EL is unavailable (add `e2el` to `percentile_metrics`). Fail → halve; pass → double — until a pass/fail bracket exists (`MAX_PROBES` caps the search; `MIN_REQUEST_RATE` is the give-up floor → if nothing passes down to it, the case FAILs without a final test). Then bisect COARSELY while the bracket gap is still ≥ `FULL_SCALE_INTERVAL_THRESHOLD` (2/s). For a **prefix_repeat** case, `prepare_rate_tune_setup` (`runners/prefix_repeat.py`) first generates (or reuses the cached) prefix corpora with the case's exact knobs at `max(PROBE_NUM_PROMPTS, the case's real count)` rows — a full-scale-confirm probe must not oversample the file either — runs the warmup phase once (probes must see the same warm prefix cache as the real main phase — a cold first probe would fail the bracket's start rate and cap the search below it), and swaps the probe case/dataset to the prefix workload + phase protocol; a setup failure fails the case cleanly, a warmup failure only warns (probes then run cold → conservative rate).
2. **Full-scale confirm** (only when the case's real prompt count > `PROBE_NUM_PROMPTS`) — re-probe at the bracket's best rate with the REAL prompt count. A pass confirms it at the final test's scale; a FAIL is fed back into the bracket (`hi = lo`) and the search continues downward at full scale until a full-scale passing rate exists.
3. **Fine bisect** — bisect the bracket (at the real prompt count when full-scale confirmation is active) until the gap < `RATE_INTERVAL_THRESHOLD` (0.2); the result is the highest CONFIRMED-passing rate at its scale. All six knobs are module-level variables in `request_rate_tuner.py`, easy to hand-edit.

**Run-to-run residue (`wait_for_quiescence`)**: before every probe — and before the case's final test in any open-loop case (`request_rate` tuned or fixed) — veriflow waits for the server to drain: `veriflow/metrics.py:wait_for_quiescence` polls `/metrics` until `vllm:num_requests_running` and `vllm:num_requests_waiting` (summed across engine labels) are both 0. A timed-out or failed run (e.g. a probe killed by `tool_timeout` mid-overload) leaves its requests queued server-side; the next run would inherit that queue and its latency numbers measure the residue, not the server. Best-effort with a timeout fallback (`QUIESCE_TIMEOUT_S`, 900s): still-busy servers proceed after a loud warning; servers that don't expose the gauges proceed immediately; never blocks or raises. A PD-disaggregation EXTERNAL server (`external_server.prefillers` set) drains via `wait_for_quiescence_many` — summed across every prefiller engine's `/metrics` (the bench target is a proxy with no vLLM gauges); the request-rate tuner threads the same endpoints into its between-probe quiesce.

Each probe lands in `<case_dir>/rate_tune/probe_NNN/` (bench log + result JSON; the prefix warmup lands in `rate_tune/warmup/`); the full history — each probe's `rate`, `num_prompts` (probe vs real count), verdict, and key metrics — is kept in `raw.request_rate_history` of `case_result.json`. **Reuse**: a later case with the same serve signature + workload shape (test tool + dataset + case-level `prefix:` overrides + bench args, minus the knobs the tuner controls: `request_rate`/`num_prompts`/`max_concurrency`) + criteria + **confirmation scale** (`max(final count, PROBE_NUM_PROMPTS)` — counts at or below probe scale reuse freely; a bigger final count is its own key, so a 1000-prompt case never reuses a rate confirmed only at 64) reuses the earlier tuned rate without re-probing. The report shows the rate per case (总览表 请求速率 column + case detail; `reused from an earlier identical case` vs `auto-tuned (N probes[, confirmed at the real prompt count])`). A fixed rate in the bench args is reported the same way (`fixed (vllm_bench_args.request_rate)`); the tuner drops a co-configured `max_concurrency` for probes/final tests with a warning (a cap would clamp an open-loop rate). `--dry-run` previews the post-tuning command shape (start rate as placeholder). See `config/request_rate_tune_example.yaml` (tune + reuse + fixed-rate cases on the CPU smoke model).

### External (pre-started) server cases

A test case with `external_server: {host, port}` targets a model server that was already started OUTSIDE veriflow (manually or by another system). Veriflow skips the serve phase entirely: no `vllm serve` is launched, nothing is stopped afterwards, and the case takes no part in server reuse. Before testing, veriflow waits for the server to answer HTTP (`GET /health`; any HTTP response counts as ready; `wait_timeout` seconds, default 600 — the server may still be loading when veriflow starts). `host` may be a remote machine; the test tool runs locally and speaks HTTP. On such a case `node` / `vllm_flags` / `spec_method` are ignored (they only configure servers veriflow starts itself). The model entry needs `served_model_name` to match what the server actually serves; `path` is optional and only used as a local tokenizer (vllm_bench / evalscope_perf tokenize locally — pass `vllm_bench_args.tokenizer` / a model `path` pointing at a local copy) and as the fallback model name. A top-level (project-level) `external_server:` block — sibling of `vllm:`/`evalscope:` — declares the project's engine: once present, the project is an `external_server` project and EVERY case defaults to external (a case with no case-level `external_server` key inherits the project block, equivalent to the empty marker `external_server: {}`); a case-level key (incl. `{}`) is the per-case override, keys merging per key with the case block winning (a case key explicitly null wins as null and falls back to the built-in default, not the project value). The block itself may be partial (e.g. host only — port is validated per case after the merge). `vllm:` / `external_server:` / `sglang:` are MUTUALLY EXCLUSIVE per project (configuring more than one is a `ValueError` at load); a case configuring vllm-managed serving (`vllm_flags` / `deploy` / non-baseline `spec_method`) in an external project, or a case-level `external_server` key in a vllm project, is a `ValueError` (no mixed projects — the old mixed-project collision-warning code is gone). A pure `sglang:` project is rejected (sglang serving is not implemented — use `external_server` to target a pre-started sglang server). Unknown keys in the block are a config `ValueError`. At startup an `external_server` project runs NO stale-process kill and prints NO "Startup cleanup" log — it only probes endpoint connectivity (unreachable → `VeriflowStartupError`, exit 2, no cases run); `--cleanup` has no effect on such a project. `run_veriflow.sh`'s exit-trap serve-process kill is skipped automatically for such runs (marker file `VF_EXTERNAL_MARKER`), so the wrapper never kills the manual server either. See `config/external_server_example.yaml` (evalscope accuracy + evalscope perf + vllm bench against one manually started server).

**Online model services (`base_url` flavor)** — the same block can instead target an OpenAI-compatible ONLINE service (vendor API or internal gateway): set `base_url` (the API root, OpenAI-SDK convention incl. the version path, e.g. `https://api.siliconflow.cn/v1`), optional `api_key` (Bearer) and `model` (the service's model id, e.g. `deepseek-chat` — overrides the model entry's `served_model_name`; with it set the entry needs neither `path` nor `served_model_name`, though `path` still helps as a local tokenizer for evalscope_perf/vllm bench). `base_url` wins over host/port (host/port are parsed from the URL for display only; a port also present in the merged block warns and is ignored). Readiness = `GET {base_url}/models` with the Bearer token — any HTTP response counts as ready, but a 401/403 fails the case FAST with "API_KEY rejected" instead of running a doomed benchmark. Token delivery is per tool: evalscope/evalscope_perf carry `--api-key <token>`; vllm bench gets `--base-url <root minus one trailing /v1>` (bench appends its `--endpoint` itself) with the token in the tool env as `OPENAI_API_KEY` (bench builds `Authorization: Bearer` from it — `veriflow/runners/base.py`); lm_eval gets it the same env way (or embed it verbatim in `lm_eval_model_args`). The token is masked (`***`) in every recorded artifact — tool log headers, the report's 测试命令 section, both report JSONs; `serve_info` records only THAT auth is configured, never the value. Online services expose no `/metrics`, so quiesce waits are skipped for them (orchestrator + rate-tuner), and prefix-cache hit-rate metrics are absent (a prefix_repeat case against a vendor API can't measure them). All four tools work; the request-rate tuner threads the endpoint info into its probes. See `config/external_online_example.yaml` (a standalone, active online-service project: accuracy / perf / bench cases + a per-case switch to a different vendor).

**PD-disaggregation metrics source (`prefillers`)** — for a host:port external server whose bench target is a PD proxy (a custom load-balance script that exposes no vLLM counters), the same `external_server:` block carries a `prefillers:` list of `{host, ports}` entries naming every prefiller engine process: the prefill role is fanned across several vLLM processes, each on its own port, and each port's `/metrics` exposes ONLY that engine's prefix-cache counters (port 7100 → engine="0", 7101 → engine="1", …). Veriflow collects the per-case 命中率 by fetching `/metrics` from every `(host, port)` (`metrics.collect_cache_hierarchy_many` sums the counters by name into one equivalent snapshot — the same sum the in-process-DP collector already does across engine labels, here spread across ports), then taking the before/after delta across the case's real tool run (`orchestrator._snapshot_cache_hierarchy` + `_attach_cache_hierarchy`). Decode engines are NOT listed (their prefix-cache counters are irrelevant to the prefill hit rate). The bench still targets `host`/`port` (the proxy) — `prefillers` is a METRICS source only, never a routing target. `ports` accepts a YAML int list (`[7100, 7101]`) or a space-separated string (`"7100 7101"`); each port validated positive-int. An empty/absent `prefillers` falls back to the single `base_url` (the pre-PD behavior — fine when the bench target itself is a vLLM server with `/metrics`). The online-service (`base_url`) flavor ignores `prefillers` with a warning (a vendor API exposes no `/metrics`). `wait_for_quiescence` likewise drains across all prefiller endpoints when set (`metrics.wait_for_quiescence_many`, summed gauges — the proxy's `/metrics` has none), and the request-rate tuner threads the endpoints into its between-probe quiesce. The report's chapter-2 external-server section renders a 命中率采集源 line (`host:port, …`) and the JSON carries `serve_info.metrics_prefillers` as `[[host, port], …]` (rolled up into `environment[].metrics_prefillers` too). A case-level `prefillers:` whole-key replaces the project-level list (`null` clears it to the empty default, same null-wins semantics as the rest of the block). See `config/project_zh.yaml` (an external-server project whose prefix_repeat cases measure the hit rates against a Mooncake-wired external server — its commented-out prefillers block shows the PD flavor, its live `mooncake_master:` block shows the master flavor).

### Mooncake master metrics source (`mooncake_master`)

A project whose vLLM servers are Mooncake-wired (the Mooncake KV connector) may declare the Mooncake MASTER service with a top-level `mooncake_master:` block — sibling of `vllm:`/`external_server:` (engine-agnostic: it applies to veriflow-managed AND external servers alike), `host` (default 127.0.0.1) + `port` (required, positive int; unknown keys / non-mapping → `ValueError` at load, present-but-null counts as absent):

```yaml
mooncake_master:
  host: 10.246.63.49             # Mooncake master 服务 IP
  port: 9003                     # Mooncake master 服务端口
```

When configured, the per-case DRAM/SSD 命中率 are collected PREFERENTIALLY from the master's OWN `/metrics` (`metrics.collect_mooncake_master_cache`): many vLLM builds expose no Mooncake tier counters on their own `/metrics` (the bare `total_get_nums_`/`mem_cache_hit_nums_`/`file_cache_hit_nums_`), so without the master DRAM/SSD render `-` even though the server is Mooncake-wired. The master exposes the GetReplicaList hit counters `mem_cache_hit_nums_` (DRAM pool) / `file_cache_hit_nums_` (SSD cache); when it also exposes `total_get_nums_` that delta is the denominator, else the two hit counters' sum is (the UCM/Memcache shape — DRAM+SSD then exactly partition 外部). The master is a METRICS source only, never a routing target (the test tool still talks to the case's own server), and it is a GLOBAL service: the per-case before/after delta covers every engine connected to it during the case window (another workload hammering the same master mid-case pollutes the delta). A failed/unreachable master → the tier shows no activity → DRAM/SSD fall back to the server-side detection. Report: chapter 2 renders a `Mooncake master（DRAM/SSD 命中率采集源）` section, the JSON carries `mooncake_master` top-level + `serve.metrics_mooncake_master` per case, and `cache_hierarchy.cache_tier` reads `mooncake_master` when that tier won. HBM/外部 still come from the vLLM prefix-cache counters (the master has none of those). See `config/project_zh.yaml`.

### Server reuse across test cases

When consecutive **single-node** cases share the same *serve signature* — same node + identical `vllm serve` command (model, merged vllm flags, spec method) — the orchestrator keeps the running server warm and reuses it for the next case instead of stopping and re-starting (which reloads the model). The server is stopped only when the signature changes, a multinode/PD case runs, or the run ends. This avoids the slow model-load warmup on every case; e.g. a 3-case sweep over input/output lengths on one model starts the server once. (Multinode/PD cases manage their own servers and don't participate in reuse.)


### Accuracy tool: evalscope

For `test_tool: evalscope`, veriflow serves the model with vLLM then runs
`evalscope eval --eval-type openai_api --model <served-name> --api-url <url>
--api-key EMPTY --datasets <task>` against it (the same CLI the
`/mnt/d/projects/benchmarks` project drives via its Python API). The dataset
carries evalscope-specific fields:

- `dataset_name` — the tool-agnostic dataset identity; for evalscope it is
  the `--datasets` value (e.g. `gsm8k`). Defaults to the dataset key, so a
  dataset named after its task needs no extra field (`hmmt_nov_2025` sets
  `dataset_name: hmmt25`).
  vllm_bench reuses the same field for its `--dataset-name` value.
- `modelscope_dataset_id` — optional explicit dataset source: an existing
  filesystem path is used as-is; anything else is treated as a remote repo
  id whose original files are fetched into the raw store. This is a
  dataset-level FIELD, never a block key (it feeds the raw store +
  `--download-dataset`, not the evalscope command line).
- `evalscope_args` — the unified evalscope parameter block (see below).

**The `evalscope_args:` block (one schema, CLI-mirror semantics)** — every
key is a parameter of the `evalscope eval` command. The same block schema
appears at three levels, deep-merged per key with the deeper level winning:

```yaml
evalscope:                       # top-level common block (after `vllm:`)
  eval_batch_size: 10            # ← plain CLI flag
  limit: 100
  generation_config: {retries: 5, stream: true, timeout: 600}
datasets:
  race_high:
    dataset_name: race
    evalscope_args:              # dataset level
      dataset_args: {subset_list: [high]}
      generation_config: {max_tokens: 2048}
test_cases:
  - name: acc-race-high
    evalscope_args:              # case level (wins over everything)
      limit: 2
```

Precedence chain: top-level `evalscope:` common block < dataset
`evalscope_args:` < case `evalscope_args:`. Key classes:

- `generation_config` / `dataset_args` — **dict** = structured payload,
  deep-merged across levels. `dataset_args` is the INNER payload
  (`{subset_list: [high]}`): veriflow wraps it with the task key and
  injects the resolved `dataset_id` into `--dataset-args`, so the raw store
  stays the authoritative data source (a payload-borne `dataset_id` is
  overwritten with a warning). **string** = verbatim CLI value —
  whole-key replace, no merge, no task wrapping, no injection (escape
  hatch; the string must carry its own dataset_id or the store is
  bypassed). Keep `generation_config.max_tokens` + prompt ≤ the vllm
  `max_model_len` — vllm rejects requests beyond context.
- `dataset_dir` — plain key; defaults to the out-of-repo veriflow cache.
- every other key — a plain evalscope CLI flag (`limit`,
  `eval_batch_size`, `judge_strategy`, `sandbox`, ...), emitted by the
  generic tail loop (underscores → dashes, `true` → bare flag,
  `false`/`null` → skipped).

Guards (one parser for all three levels): an in-block
`modelscope_dataset_id` is a hard **ValueError** (a dataset-level field,
never a block key);
veriflow-managed flags (`model`/`api-url`/...) and other `evalscope_`-prefixed
keys warn and are dropped; payload-only keys
(`subset_list`/`eval_split`/`prompt_template`/`extra_params`) written flat
at block top level warn but are kept (a late argparse error beats silently
evaluating the wrong subset). When the merged config carries `limit`, the
case/dataset `limit` FIELDS are suppressed with a warning (single
`--limit`). A case-level `evalscope_args:` block on a non-evalscope tool
warns and is dropped (evalscope_perf uses `evalscope_perf_args`). Note the
common block does NOT flow into
evalscope_perf cases (a different command). See
`config/evalscope_benchmarks.yaml`, where the 27 datasets carry only
per-dataset deviations from the common block.

**Raw dataset store (`veriflow/dataset_store.py`)** — datasets are
tool-agnostic: the ORIGINAL repo files (parquet, ...) live once, in-repo,
under `datasets/<task>/` (e.g. `datasets/gsm8k/main/test-*.parquet`),
auto-downloaded on first use. Resolution order: explicit existing path →
explicit repo id (fetch into the store) → pre-seeded `datasets/<task>/` →
the benchmark registry's default repo id (auto-download) → evalscope's
built-in remote default. A raw store dir is passed as a LOCAL
`dataset_id` — HF datasets maps the hub layout (`<subset>/<split>-*.parquet`)
to subset/split, and evalscope never re-caches local paths. All PROCESSED
artifacts live OUTSIDE the repo under `~/.cache/veriflow/`
(`$VERIFLOW_CACHE_DIR` overrides): `evalscope/` holds evalscope's arrow /
multimodal-image caches (`--dataset-dir`; per-dataset override = the
`dataset_dir` key in the dataset's `evalscope_args:` block), `perf/` holds
derived perf corpora,
`downloads/` the temp snapshot area. `datasets/` is gitignored (data
doesn't belong in git; tracked files like `datasets/spec_bench/` are
unaffected).

Pre-fetch datasets for offline (air-gapped) machines with
`--download-dataset` — it accepts comma-separated evalscope task names or
config dataset names, or `all` for every dataset the project references
(evalscope accuracy tasks **and** the raw-store corpus sources of
evalscope_perf / prefix_repeat cases — a `dataset_path: datasets/<task>`
reference whose dir would otherwise be auto-downloaded at run time), then
exits (`--force` replaces an existing store). Afterwards copy the
whole project dir (including `datasets/`) to the target machine: the
run-time resolution picks a pre-seeded store up as-is with zero network,
and perf corpora are derived locally from the raw files (no cache to
copy). lm_eval datasets (HF-managed cache) are not covered by this
command.

`--model` is set to the model's `served_model_name` (it must match the vLLM
served name); `--model-id` is a sanitized copy so reports stay inside the
work dir. Results come from the report JSON evalscope writes under
`<output>/reports/**/<task>.json` (schema v2; stdout-table parsing is the
fallback), exposed as metrics: `<task>.score` (overall), `<task>.num`,
`<task>.<MetricName>` (legacy CamelCase and snake_case both work, e.g.
`gsm8k.accuracy`), `<task>.<MetricName>.<subset>`, plus flattened eval-time
perf (`<task>.latency_mean`, `<task>.n_samples`, ...; ttft/tpot only for
streaming runs). `--limit` comes from the case/dataset `limit` field,
suppressed with a warning when the merged `evalscope_args` carry a `limit`
key of their own.
See `config/evalscope_benchmarks.yaml` (**24 benchmark datasets ported
from the benchmarks project** plus piqa / race-high / mbpp_plus, and the
gsm8k accuracy+perf smoke pair — gsm8k, aime25/26, hmmt25, math_500,
math_vista, ceval, mmlu_pro, gpqa_diamond, super_gpqa, piqa, race-high,
ifeval, ifbench, humaneval, mbpp_plus, livecodebench v6,
longbench_v2, bfcl_v3/v4, real_world_qa, mmmu, mmmu_pro, ocr_bench,
simplevqa, hle, tau2_bench; race-high = task `race` subset `high`;
mbpp_plus executes generated code during scoring — sandbox via the case's
`evalscope_args.sandbox` flag, needs Docker + `ms_enclave`, otherwise runs locally). `--dry-run` prints the actual
`evalscope eval` command (side-effect free — a missing raw store is only
reported, never fetched):
```
python3 run_veriflow.py -c evalscope_benchmarks --dry-run
python3 run_veriflow.py -c evalscope_benchmarks --dry-run --test-case acc-gsm8k
```

### Performance tool: evalscope_perf

For `test_tool: evalscope_perf`, veriflow serves the model then runs
`evalscope perf --model <served-name> --api openai --url http://host:port/v1
--api-key EMPTY --dataset <plugin> --dataset-path <corpus> --number N
--parallel C --tokenizer-path <model-path>` — a load/latency benchmark with
TTFT/TPOT/ITL statistics. The dataset carries `evalscope_perf_dataset` (the
prompt-source plugin: `openqa` reads `{"question": ...}` JSONL lines;
`custom` reads raw text lines), `dataset_path`, and `evalscope_perf_args`
(passthrough: max_tokens, stream, seed, ...). The load knobs
`parallel`/`number` live in the `evalscope_perf_args` blocks — a case-level
block merged over the dataset-level one (case wins per key; veriflow-managed
flags like `model`/`url`/`tokenizer_path` in a block warn and are dropped).
`--number` falls back to the case's `limit` field (the CLI `--limit`) when
no block says one. The project's `evalscope:` common block does NOT flow
into perf cases (a different command). `dataset_path` is tool-agnostic: a
plain `.jsonl/.json/.txt/.csv` corpus file is used as-is; a `.parquet`
file or a
raw-store directory (`datasets/gsm8k` + `dataset_subset: main` +
`dataset_split: test`) is derived into a JSONL in the out-of-repo cache
(`~/.cache/veriflow/perf/`, regenerated when the source changes) — the SAME
original files the accuracy run loads. Each run writes
`<outputs_dir>/<name>/parallel_<c>_number_<n>/benchmark_summary.json`, which
veriflow normalizes into flat canonical metrics — `output_throughput`,
`total_throughput`, `request_throughput`, `mean_ttft_ms`, `mean_tpot_ms`,
`mean_itl_ms`, `avg_latency_s`, `completed`, `failed_requests`,
`avg_input/output_tokens`, `duration_s` — also addressable as
`<dataset>.<metric>`. Streaming (default) yields ttft/tpot/itl. See the
`perf-gsm8k` case in `config/evalscope_benchmarks.yaml`:
```
python3 run_veriflow.py -c evalscope_benchmarks --test-case perf-gsm8k
```

### Prefix-repeat performance tool (prefix_repeat)

For `test_tool: prefix_repeat`, veriflow measures prefix-cache benefit under a
controlled shared-prefix load (ported from the benchmarks project's
prefix_repeat_rate; client = `vllm bench serve`). The dataset carries the
`prefix_*` knob fields:

- `repeat_rate` — token share of the shared prefix in each request's input
  (e.g. `0.9`, or `"90%"`). Each row = `shared prefix + 3 unique tokens +
  private suffix`; the unique tokens force every request to fork away from the
  cached blocks at exactly `prefix_len = int(input_len × repeat_rate)`, so the
  measured prefix-cache hit rate tracks `repeat_rate`.
- `prefix_input_len` (fixed-length mode) or `prefix_length_mean/std`
  (gaussian) / `prefix_length_min/max` (uniform) — per-request input token
  length.
- `random_range_ratio` — expand `prefix_input_len` into a uniform
  per-request length band `[len − int(len×ratio), len + int(len×ratio)]`
  (vllm bench `--random-range-ratio` parity). Needs `prefix_input_len` as
  the base (ValueError without it); an explicit `prefix_length_*` knob wins
  over it with a warning; 0/null = fixed mode. NB: same NAME as the
  `vllm_bench_args.random_range_ratio` bench flag but a different channel —
  this one shapes veriflow's generated prefix corpus. Output length stays
  fixed (the protocol pins it); the report's 前缀缓存 line renders
  `input_len=base（lo~hi）` in this mode.
- `prefix_output_len` — output tokens for the main phase (default 16).
- `prefix_num` — number of distinct shared prefixes (row `i` uses prefix
  `i % prefix_num`); `prefix_dp` — each prefix is repeated `dp` times in the
  warmup file; `prefix_seed` — deterministic generation seed (defaults
  1/1/1024).
- `prefix_apply_chat_template: true` — opt back into the chat template
  (default the runner passes `--skip-chat-template` so raw prompt text keeps
  the hit rate exactly `repeat_rate`).
- `dataset_path` (+ `dataset_subset`/`dataset_split`) — the prompt corpus the
  prefixes/suffixes are drawn from: any jsonl/txt file, or a raw-store dir
  like `datasets/gsm8k` (derived via `resolve_perf_corpus`, same as
  evalscope_perf).

**Case-level overrides (`prefix:` block)** — any of the knobs above (except
the corpus-source `dataset_path`/`subset`/`split`) may instead be set per
test case, winning over the referenced dataset's fields; absent keys inherit
the dataset value (values coerced identically — `repeat_rate: "80%"` works
here too). This lets several cases share ONE dataset entry and differ only
in e.g. sequence length: a dataset without a length mode + two cases with
`prefix: {prefix_input_len: 21500}` / `{prefix_input_len: 131000}`, or
`prefix: {prefix_input_len: 21500, random_range_ratio: 0.2}` for a
variable-length band. A
present key always overrides — `null`/`0` CLEAR to the tool default
(`repeat_rate: null` → 0.9, not the dataset's value) and
`prefix_input_len: 0` + `prefix_length_*` switches a fixed-length dataset to
variable mode. Unknown keys warn and are dropped (they feed
`dataclasses.replace`, unlike the evalscope case block which keeps them);
a `prefix:` block on a non-prefix_repeat tool warns and is dropped. The
merge happens at dataset-resolution time (`apply_prefix_overrides` in
`config.py` via the orchestrator's `effective_dataset` — every consumer
path: run, dry-run, tune probes), so runners are override-unaware. The
tune-reuse key includes the overrides (two length-differing cases on one
dataset never share a tuned rate), and the report's 前缀缓存 line shows the
effective `input_len`/`output_len` (`input_len=base（lo~hi）` when
`random_range_ratio` derived the band).

Execution is two-phase (`veriflow/runners/prefix_repeat.py`, both phases
delegated to `VLLMBenchRunner` into `<case>/prefix_repeat/{warmup,main}/`):

1. **Warmup** — bench over the warmup file (`dp × prefix_num` rows, one
   shared prefix each) with `--output-len 1` and `max_concurrency dp`
   (closed loop — any `request_rate` arg is dropped for this phase):
   fills the server's prefix cache at minimal cost.
2. **Main** — the real bench over the main file (`num_prompts` rows, the
   case's bench-args `max_concurrency` / output len, `temperature 0` +
   `ignore_eos` forced by the protocol). The request count comes from an
   explicit `num_prompts` in the merged bench args (e.g. the `vllm_bench:`
   block), else the case's `limit` field — and when NOTHING pins a count
   the main phase **omits `--num-prompts` entirely**, so vllm bench's own
   default applies (`VLLM_BENCH_DEFAULT_NUM_PROMPTS`, 1000 — mirrored from
   vllm's `DEFAULT_NUM_PROMPTS`, keep in sync). The effective count
   (`effective_main_count`: pinned or the mirrored default) also fixes the
   generated main file's row count, so the two can never disagree — a
   SHORTER file would be oversampled by vllm bench's CustomDataset
   (deep-copied random rows), and a duplicate row re-sends an identical
   request whose whole input is already cached, exploding the hit rate far
   above `repeat_rate`. The rate tuner's `final_num_prompts` maps to the
   same effective count, so an unpinned case gets its full-scale
   confirmation at 1000 prompts. The case may set `request_rate: tune_max`
   (or a fixed rate as a bench arg) for an open-loop main phase — see the
   request-rate section above for how tuning probes over the generated
   prefix corpus with a pre-warmed cache.

Hit rates come from the server's `/metrics` counters
(`vllm:prefix_cache_{queries,hits}_total`, + `external_*`), snapshotted
before/after each phase and summed across engine labels — tool-agnostic,
works for any vLLM server (veriflow-served, external, PD proxy). Exposed
metrics: `prefix_cache_hit_rate`, `warmup_prefix_cache_hit_rate`,
`prefix_cache_hit_tokens`, `prefix_cache_queries_tokens`, `repeat_rate`
(plus all the usual vllm bench latency/throughput metrics from the main
phase). Expected values when writing criteria:

- main-phase hit rate ≈ `repeat_rate` (tokenizer round-trip drift ± a few
  points; vLLM caches at block granularity — align `prefix_len` to a
  multiple of the server's `block_size` to avoid losing up to one block,
  e.g. block_size 16 + input_len 160 + repeat_rate 0.9 → 144 = 9×16). In
  variable-length mode (`random_range_ratio` / `prefix_length_*`) the
  per-request `prefix_len = round(sampled_len × repeat_rate)` varies, so
  exact per-request block alignment is impossible — at most one block lost
  per request; aligning the nominal length only aligns the average.
- warmup-phase hit rate = `(dp-1)/dp` — each prefix's first copy is cold
  (dp=1 → 0% by definition; use dp>1 for a warmup criterion).

The generated warmup/main jsonl pair is cached under
`~/.cache/veriflow/prefix_repeat/` (filename encodes every knob, generation
seeded/deterministic → identical knobs reuse the cache as-is). The server
must run with prefix caching enabled (`vllm.enable_prefix_caching`, default
on in 0.19.x). `--dry-run` prints BOTH phase commands. See
`config/prefix_repeat_example.yaml` (two cases on the CPU smoke model:
single-prefix dp=1, and prefix_num=4/dp=4 with a warmup-hit criterion):
```
python3 run_veriflow.py -c prefix_repeat_example --dry-run
python3 run_veriflow.py -c prefix_repeat_example --test-case prefix-rr90-dp1
```

## Model/Dataset paths

- Smoke-test model: `Qwen/Qwen3-0.6B` (online pull; local CPU smoke alternative `/mnt/d/models/Qwen3-0.6B`)
- spec_bench dataset: `datasets/spec_bench/question.jsonl` (480 prompts, JSONL with `question_id/category/turns`).
- Raw dataset store: `datasets/<task>/` (original repo files, auto-downloaded on first use; gitignored).

