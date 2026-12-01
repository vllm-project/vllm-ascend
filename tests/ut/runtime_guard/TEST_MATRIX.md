# SPDX-License-Identifier: Apache-2.0

"""runtime_guard / runtime_config test matrix (native dump_kv).

Priorities: **P0** every PR / smoke; **P1** full suite; **P2** env-dependent.

## P0 — correctness & isolation (must not affect inference)

| ID | Area | What | Expect |
|----|------|------|--------|
| I1 | Isolation | Code present but **no** `--additional-config` / default reload=0, detectors off | Same tokens as baseline (temp=0); TPS within noise |
| I2 | Isolation | Feature wired, detectors off, dump off, reload=0 | Same as I1 (noop hot path) |
| I3 | Isolation | reload>0, all detectors off, dump off | TPS ≈ I1 (≤~1–2% typical); no report spam |
| I4 | Soft-fail | Malformed JSON on hot-reload | Keep old config; service alive |
| I5 | Soft-fail | Unknown / wrong-type fields | Validate raises; hot-reload keeps previous config; service alive (V10/V10b / F-07) |
| I6 | dump_kv | Empty `block_ids` | **No** full-cache D2H; skip / no dump |
| I7 | Output | Report must not mutate sampler outputs | HTTP body unchanged vs I1 |

## P0 — function smoke (UT + short e2e)

| ID | What | Expect |
|----|------|--------|
| S1 | Config load defaults | `dump_enabled` false; detectors off |
| S2 | Hot-reload mtime/content | `sync_runtime_config` / `reload` picks detector enable |
| S3 | manual_dump / manual_trigger | Report + optional dump_kv files under `kv_cache/` |
| S4 | token_repeat detector (unit) | Hits on synthetic repeats; miss on unique ids |
| S5 | Wave + quota | wave stamp / consume / cooldown |
| S6 | ActionQueue | Async commit; full→inline fallback |
| S7 | *(deferred)* Offline KV compare tooling | Follow-up PR |

## P1 — detectors / report / dump_kv

| ID | What | Expect |
|----|------|--------|
| T1–T3 | token_repeat / logits_finite | Hit/miss; max_per_req stop-detect |
| S4 | token_repeat hit/miss/disabled | `test_token_repeat_detector_hit_and_miss` |
| T4 | spec_acceptance normal high accept (len below high) | no alert — `test_v17d_*` |
| T4b | spec_acceptance low accept rate | alert — `test_v17e_*` |
| R1–R6 | block_ids / sensitive ids / truncate | `test_report_sanitize.py` (+ dump request_info) |
| D1–D5 | dump_kv scope=request, quota, cooldown | Files only for armed req; quota respected |
| C1–C4 | v1 vs v2 runner hook parity | Same report fields / detector hits |
| M1 | `iter_local_request_rows` fallbacks | `test_manual_rows.py` |
| U1 | io token helpers + Store prompt + snapshot cache | `test_io.py` |
| SamplingMeta DEBUG | log-level dump | **No UT** (manual DEBUG smoke) |

## P2 — stress / DP / MTP

| ID | What |
|----|------|
| X* | DP>1 sync, long prefill dump size |
| O2+ | MTP output integrity (known risk area) |

## P0 — isolation (what product UT proves)

| Experiment | In this repo UT? | How |
|------------|------------------|-----|
| **A2** Empty `block_ids` never full-cache D2H | **Yes** | `test_detectors_and_kv.py` |
| **A3** Soft-fail bad JSON | **Yes** | `tests/ut/runtime_config/test_runtime_config_core.py` |
| Hot-path gate / idle sync correctness | **Yes** | `test_hot_path_overhead.py` (no wall-clock) |
| Guard decorator wiring (v1/v2 step sync, v2 sample-phase hooks, worker idle sync, inference-mode inner placement) | **Yes** | `test_hooks.py` |
| Merged due-bus async (`DueBitsBusWorker`: TP0 `broadcast_due_bits_from_src` on **cpu_group**/Gloo submit@wave-head, drain@end-of-wave, depth-1, rate-limited warn-if-wait, bounded shutdown drain, submit-fail/timeout refund, `wave_idx` misalignment, no HCCL fallback) | **Yes** | `test_bus_worker.py`; `test_dist.py` (`broadcast_due_bits_from_src`, requires `cpu_group`); V18f/g + V28d in `test_review_regressions.py` |
| Live NPU TPS / wall-clock microbench | **No** | Out of this product tree (manual Ascend runs) |

CI proves **functional isolation** and detector/report/dump contracts.  
Throughput / µs budgets need Ascend hardware and are not gated here.

## P0 — review regression suite (2026-09-01 white-box review; `test_review_regressions.py`)

| ID | Finding | What | Expect |
|----|---------|------|--------|
| V2 | P0-5 | `dumps_report_json` | np.int64 / torch scalar / NaN never lose the report |
| V3a–d | P0-1 | soft-fail contract | Detector/hook exceptions never reach engine loop / async copy thread / sampler |
| V4 | P0-2 | Defaults bootstrap | Validates `_DEFAULTS` and bootstraps with detectors/dump off |
| V5 | P0-3 | Bootstrap invalid content | Falls back to defaults; service starts |
| V8a/b | B2 | Wave stamps lifecycle | discard on reap; no unbounded `_sample_waves` growth |
| V9a/b | B3 | ActionQueue full/stop | Heavy (dump) jobs dropped, never inline; stop works with full queue (drain + sentinel) |
| V9d | — | ActionQueue `dedupe_key` | Same key while queued/running → skip + INFO; different wave key still enqueues |
| V10 | C5 | Unknown detector sub-key | Reload rejected loudly (typo like `windw` no longer silently defaults) |
| V10b | W2-1/F-07 | Unknown top-level key | Typo like `{"windw":10}` rejected on validate/reload; old config kept; ERROR log |
| V12/12b | A1 | logits_finite attribution | Unattributable rows → warning only (no guess, no null-req report); decode rows still per-request |
| V12c2–c5 | — | logits_finite item_sync | Sync resolve-before-rewrite; async gate survives logits rewrite; `item_sync` bool validated; late stop-detect skip merges at resolve |
| V13 | P0-2 | JSONC parsing | `//`, `/* */` comments + trailing commas accepted (string-aware) |
| V14/14b | B'4 | DumpQuota | Atomic `try_consume` (cap + cooldown); blocked consume doesn't burn; `refund` |
| V15/15b | B'2 | ReportWriter dedupe | `max_per_req` (default 1) + write-detect at cap; wave backoff (64,×2) between writes |
| V16/16b | — | detector `clear_finished` | Per-req state (buf/history) fully dropped, no cross-request leaks |
| V17 | B9 | spec_acceptance short batch | accepted shorter than req_ids: no IndexError |
| V17b/c | — | spec_acceptance v2 req_ids | `input_batch=None` + explicit `req_ids`; manager forwards to `check_all` |
| V18 | B'6 | dump payload | Carries `tp_rank` / `num_kv_heads` for cross-TP comparison |
| V18f | — | Merged bus idle | Submit+drain: one TP0 due `broadcast`, zero `broadcast_object` (`DueBitsBusWorker`) |
| V18g | — | Merged bus both due | Submit+drain: due `broadcast` + config bcast + dump bcast; dump stashed deferred |
| V28d | — | Merged bus collective fail | Submit+drain: due-bcast/payload error refunds handed-off dump jobs; no apply |
| — | — | Due-broadcast `wave_idx` / cpu_group | Receiver mismatch → `RuntimeError`; wraparound mod 2^24 matches; missing `cpu_group` raises (`test_dist.py`) |
| V21* | — | default-path merge | Missing JSON keys fall back to `_DEFAULTS` |
| V23* | — | dump_root / ReportWriter dump_dir | JSON / startup seed / provider |
| V25* | — | rank gate TP0-only | last PP + TP0 detect; leftover exec_scope / detector_placement ignored |

Related behavior contracts changed by the review fixes (mirrored in old UTs):
`_slice_blocks` returns `(tensor, used_ids)` (payload metadata matches blocks actually copied); ActionQueue
`submit(job, heavy=)` replaces `sync_fallback=` (light → inline fallback, heavy → drop);
Store-side `sample_waves` FIFO removed — drain gating via `WaveTracker.pending` probe.

## P0 — logging (UCM bypass, 2026-09-12)

Ascend containers may unconditionally replace `vllm.logger.init_logger` (see
analysis-branch `runtime_guard_design.md` §2.5).
`init_logger_ascend` uses `logging.getLogger` + `_METHODS_TO_PATCH` so Ascend /
runtime_guard loggers stay on the stdlib tree.

| ID | What | How (UT) | Expect |
|----|------|----------|--------|
| L1 | Logger type | `import vllm_ascend.observability.runtime_guard.detector.logits_finite as m; type(m.logger)` | `logging.Logger`, registered in `Logger.manager.loggerDict` (not `ucm.logger.Logger`) |
| L2 | Once helpers | `hasattr(logger, "info_once"/"debug_once"/"warning_once")` | All True; repeated calls dedupe |
| L3 | Level control | `logging.getLogger("vllm_ascend.x").setLevel(WARNING)` then `info` | INFO suppressed (UCM previously locked INFO) |
| L4 | caplog | `test_v12_logits_finite_unattributable_row_warns_not_misattributes` | caplog / leaf handler captures warning |
| L5 | Per-module levels | `apply_ascend_log_level(module_levels=...)` | Override applies (was a silent no-op under UCM) |

UT command: `pytest tests/ut/runtime_guard/ tests/ut/runtime_config/ -q`.
Live-NPU log-level smoke (`ascend_log` → DEBUG / SamplingMeta) is manual when needed.

## Verification status matrix (白盒 / 验证 / 验证者 / 证据链接)

> **This section is additive.** It records the current state of the Runtime Guard
> compatibility matrix; it does not change any conclusion above. The 白盒 column
> follows the tracking epic
> [vllm-ascend#21976](https://github.com/vllm-project/vllm-ascend/issues/21976)
> (@djh95) and is refreshed here when a fix lands; the 验证 column is the live
> state (UT / live NPU) that this file tracks.
>
> | Column | Values |
> |--------|--------|
> | 白盒 | `未做` / `已做无问题` / `已做需改代码` / `已做有残留风险` (epic wording) |
> | 验证 | `未测` / `部分通过` / `通过` / `不支持` (epic wording) |
> | 验证者 | who actually ran this row (`@handle`); `—` when nobody has |
> | 证据链接 | PR / issue comment or e2e log link; `—` when there is none |
>
> **How to fill a row**
>
> 1. One row is one (topology × feature) pair, and it is only filled after the
>    run. "It ran" is not "it passed": the expected outcome has to be checked —
>    isolation rows against the baseline tokens, attribution rows against the
>    `req_id`, dump rows against the page numbers and the tensor content.
> 2. When the 白盒 column changes, update the epic or explain it in a comment.
>    This file is not the single source of truth for the conclusions.
> 3. After a fix merges, 白盒 becomes `已修 (PR #xxxx)` but 验证 stays `未测`
>    until the row is re-checked on the new code.
> 4. 验证者 lists everyone who ran the row; 证据链接 points at the run.

| Topology | Feature | 白盒 | 验证 | 验证者 | 证据链接 |
|----------|---------|------|------|--------|----------|
| TP1 | 默认关闭部署 (detectors off) | 已做无问题 | 通过 | @djh95 | epic #21976 |
| TP1 | Model Runner v2 接线 | 已做无问题 | 通过 | @djh95 | epic #21976 |
| TP1 | Model Runner v1 | 已做无问题 (明确未接线) | 不支持 | — | epic #21976 |
| TP1 | 在线 KV / position 检测器 | 已做无问题 (本版无) | 不支持 | — | epic #21976 |
| TP2 / TP8 | dump 全 TP 分片 | 已做无问题 | 通过 | @djh95 | epic #21976 (`p0_04` PASS) |
| PP2 | 只 dump last PP | 已做无问题 | 通过 | @djh95 | epic #21976 (PP=2 live) |
| DP2 | report / dump 分副本, quota | 已做有残留风险 | 部分通过 | @djh95 | epic #21976 |
| DP2 | `manual_dump` quota 竞态 | 已做有残留风险 | 未测 | — | — |
| TP1 | MTP 真端到端 (detect → report) | 部分 | 通过 | @djh95 | epic #21976 (2026-11-17 轮) |
| TP1 | Spec (eagle3) `spec_acceptance` | 已做无问题 (主路径) | 部分通过 | @djh95 | epic #21976 (S22 PASS) |
| TP1 | adaptive / padded `draft_len` | 已做需改代码 (#22033 未合) | 未测 | — | #22027 / #22033 |
| TP1 | hybrid / 多 KV cache group 归组 | 已修 (#22031 已合) | 未测 | — | #22025 / #22031 |
| TP1 | spec draft 常驻 KV | 已修 (#22031 已合) | 未测 | — | #22025 / #22031 |
| TP1 | C8 / TQ4 (tuple parts, manager→kernel id) | 已修 (#22031 已合) | 未测 | — | #22025 / #22031 |
| TP1 | kernel_block R>1 / 压缩页语义 | 已做需改代码 | 未测 | — | #22025 |
| TP1 | PCP 归因 (post-`restore_for_sampling` batch) | 已修 (#22032 已合) | 未测 | — | #22026 / #22032 |
| TP1 | dump 请求归属 / draft KV 缺失 | 已做需改代码 (#23802 待合) | 未测 | — | #23802 |
| TP8×PCP2 | dump 路径 tag (`pcp*` / `dcp*` 分离) | 已修 (#22034 已合) | 通过 | @djh95 | epic #21976 (2026-11-17 轮) |
| DCP2 | dump 分片 (无 stitch) / path tag | 已做有残留风险 | 未测 | — | — |
| SP (MoE) | Guard + SP 行序 | 已做无问题 | 未测 | — | — |
| TP1 | Prefix cache / APC 复用 | 已做有残留风险 | 部分通过 | @djh95 | epic #21976 |
| TP1 | KV Pool / Offload 作 dump 源 | 已做有残留风险 | 未测 | — | — |
| TP1 | Grammar + `item_sync` | 已做无问题 | 通过 | @djh95 | epic #21976 |
| TP1 | `logits_finite` | 已做无问题 | 通过 | @djh95 | epic #21976 |
| TP1 | dump 多 group 错页 (原 P0 #1) | 已修 (#22031 已合) | 通过 | @djh95 | epic #21976 (2026-11-17 轮: 303/303 finite, 0 zero pages) |

### 第一批待跑 (A2 单机)

Order taken from the epic (@djh95): C8/TQ4/scale → DCP/CP interleave →
KV pool/offload → SP. The commands below are the **run plan**, not results:
each row stays `未测` until the run is checked and the evidence link is filled
in the table above.

| # | Row (topology × feature) | Command outline | Expected | State |
|---|--------------------------|------------------|----------|-------|
| V1 | TP1 × C8/TQ4/scale | `--kv-cache-dtype fp8`, `runtime_config` with `dump_kv` armed, one `manual_dump` | per-layer `kv_cache_group` and block ids match the engine block tables; no all-zero and no NaN page in the dumped tensors | 未跑 |
| V2 | TP2 × PCP=2 dump path tags | `--tensor-parallel-size 2 --prefill-context-parallel-size 2` + `manual_dump` | one directory per PCP rank (`..._cp0`, `..._cp1`), no collision | 未跑 |
| V3 | TP2 × DCP dump shards | `--tensor-parallel-size 2 --decode-context-parallel-size 2` + `manual_dump` | one shard directory per rank; the payload states the shard semantics | 未跑 |
| V4 | TP2 × SP row order | `--additional-config '{"enable_flashcomm1": true}'` + `logits_finite` enabled | the `req_id` in the report is the request that produced the row (no misattribution) | 未跑 |
