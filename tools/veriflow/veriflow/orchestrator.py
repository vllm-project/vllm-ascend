"""Veriflow orchestrator.

Runs the test cases of a customer project. For each test case it:
  1. resolves the model / dataset / node / spec-method configs,
  2. starts a vLLM server on the case's node (local or cross-node),
  3. runs the case's test tool against it,
  4. collects metrics and evaluates the acceptance criteria → pass/fail,
  5. stops the server — unless the next case reuses the same serve config,
     in which case the server is kept warm across cases,
  6. records everything for the report — which is REWRITTEN after every
     completed case, so a run interrupted mid-flight still leaves a report
     of the progress on disk (see ``_write_interim_report``).

Failures (server won't start, tool errors, criteria violated) are
captured, not raised, so a run always produces a full report — which
is what an auto-fixing agent needs to reason about what to repair.
"""

from __future__ import annotations

import logging
import os
import time

import requests
import dataclasses
from dataclasses import dataclass
from datetime import datetime
from typing import Optional

from veriflow.config import (
    Project,
    SpecMethod,
    TestCase,
    TestTool,
    PDDeploy,
    NodeConfig,
    ModelConfig,
    apply_prefix_overrides,
)
from veriflow.criteria import evaluate_criteria
from veriflow.metrics import (
    MetricSet,
    PrometheusCollector,
    collect_mooncake_master_cache,
    collect_cache_hierarchy_many,
    extract_metrics,
    merge_metric_sets,
    cache_hit_info,
    wait_for_quiescence,
    wait_for_quiescence_many,
)
from veriflow.nodes import (
    clear_torch_aot_compile_cache,
    detect_stale_serve_processes,
    kill_stale_serve_processes,
)
from veriflow.report import ReportGenerator, TestCaseRecord
from veriflow.request_rate_tuner import (
    DEFAULT_REQUEST_RATE,
    RequestRateTuner,
    TuneResult,
    final_num_prompts,
    tune_cache_key,
)
from veriflow.runners import (
    BadCaseRunner,
    EvalScopeRunner,
    EvalScopePerfRunner,
    LMEvalRunner,
    LongStabilityRunner,
    VLLMBenchRunner,
)
from veriflow.runners.base import bench_arg
from veriflow.runners.prefix_repeat import PrefixRepeatRunner, prepare_rate_tune_setup
from veriflow.runners.base import CaseResult
from veriflow.vllm_server import (
    VLLMServerManager,
    MultiNodeVLLMServerManager,
    PDDeploymentManager,
    build_serve_command,
    _normalize_keys,
)

logger = logging.getLogger(__name__)


# Startup-probe timeout for external_server projects (req 4): shorter than
# the per-case readiness wait (external_server.wait_timeout, default 600s) —
# the server is supposed to be ALREADY up (pre-started / online service), so
# a startup connectivity gate must not block for minutes on a misconfigured
# host. _wait_external_ready polls every 5s with 10s request timeouts, so 30s
# gives ~2-3 probes — enough for a genuinely up server; a down host fails
# fast (connection refused) well within the window.
_STARTUP_EXTERNAL_PROBE_TIMEOUT = 30


class VeriflowStartupError(Exception):
    """A pre-launch protective check failed — abort the whole run.

    Raised by ``_startup_cleanup`` (stale serve processes detected without
    ``--cleanup``, or an external server unreachable at startup) and caught
    by the CLI, which logs and exits non-zero WITHOUT running any test case
    (a startup abort produces no case records, so no report is written).
    """


def effective_dataset(project: Project, case: TestCase):
    """Resolve a case's dataset WITH its case-level ``prefix:`` overrides.

    The single resolution path for every consumer (run paths, dry-run
    previews, rate-tune probes): a prefix_repeat case may override prefix
    knobs (e.g. ``prefix_input_len``) per case on top of the shared dataset
    entry, so the dataset the runners/tuner see is this effective copy.
    Any other tool (or no overrides) gets the shared dataset object as-is.
    """
    return apply_prefix_overrides(
        project.datasets.get(case.dataset), case.prefix, case.name
    )


def _to_int(v) -> Optional[int]:
    """Defensive ``int()`` — tool output is third-party-generated JSON; a
    value of the wrong shape means "unknown", never a crash."""
    try:
        return int(v)
    except (TypeError, ValueError):
        return None


def _sum_ints(items, key: str) -> Optional[int]:
    """Sum ``key`` over a list of dicts; None when no item carries a valid
    int (a container with no usable counts is "unknown", not 0)."""
    total: Optional[int] = None
    for it in items or []:
        if isinstance(it, dict):
            v = _to_int(it.get(key))
            if v is not None:
                total = (total or 0) + v
    return total


def _data_counts(case: TestCase, ds, raw) -> tuple:
    """The case's 测试数据量 as ``(actual, planned, note)``.

    ``actual`` = items the tool really processed (bench family: completed
    requests; accuracy tools: evaluated samples), ``planned`` = the
    configured count, ``note`` = chapter-3 context (long_stability's
    rounds breakdown). None = unknown (renders as "-" / omitted).

    Post-run ``raw`` is authoritative for both numbers — the bench result
    JSON carries ``num_prompts``/``total_requests`` as the tool actually
    ran it (tool defaults included); config values are only the fallback
    for runs that never produced raw (config errors, crashes, serve
    failures — see ``final_num_prompts`` / the evalscope limit chain).
    """
    raw = raw if isinstance(raw, dict) else {}
    tool = case.test_tool
    actual = planned = None
    note = ""

    if tool in ("vllm_bench", "prefix_repeat"):
        actual = _to_int(raw.get("completed"))
        planned = _to_int(raw.get("num_prompts"))
        if tool == "prefix_repeat" and planned is None:
            pfx = raw.get("_prefix")
            if isinstance(pfx, dict):
                planned = _to_int(pfx.get("number"))
        if planned is None:
            # explicit bench arg > case limit; 0 = nothing pins a count and
            # the tool's own default applies. For prefix_repeat that default
            # IS known (mirrored vllm bench default), for the other bench
            # tools it is not — final_num_prompts returns 0 there.
            planned = final_num_prompts(case) or None
    elif tool == "long_stability":
        # raw has no top-level counts — one bench JSON per successful
        # iteration; num_iterations counts every attempt incl. failures
        iterations = [
            it for it in (raw.get("iterations") or []) if isinstance(it, dict)
        ]
        actual = _sum_ints(iterations, "completed")
        per_round = _to_int(iterations[0].get("num_prompts")) if iterations else None
        if per_round is None:
            per_round = final_num_prompts(case) or None
        rounds = _to_int(raw.get("num_iterations"))
        if per_round is not None and rounds is not None:
            planned = per_round * rounds
            note = f"{rounds} 轮 × {per_round} 条/轮"
        else:
            planned = per_round
    elif tool == "evalscope":
        # one entry per report file; each carries the evaluated-sample num
        actual = _sum_ints((raw.get("task_results") or {}).values(), "num")
        if ds is not None:
            # merged evalscope_args limit > case limit > dataset limit;
            # None = full dataset (only the actual count is shown)
            planned = _to_int(EvalScopeRunner._effective(ds, case).get("limit"))
        if planned is None:
            planned = case.limit
        if planned is None and ds is not None:
            planned = ds.limit
    elif tool == "evalscope_perf":
        actual = _to_int(raw.get("completed"))
        planned = _to_int(raw.get("total_requests"))
        if planned is None:
            merged = {
                **((ds and ds.evalscope_perf_args) or {}),
                **(case.evalscope_perf_args or {}),
            }
            planned = _to_int(bench_arg(merged, "number"))
        if planned is None:
            planned = case.limit
    elif tool == "lm_eval":
        # n-samples: {task: {"effective": N, ...}} — the per-task evaluated
        # counts; a comma task list or a group sums across subtasks
        results_json = raw.get("results_json")
        n_samples = (
            results_json.get("n-samples") if isinstance(results_json, dict) else None
        )
        if isinstance(n_samples, dict):
            actual = _sum_ints(n_samples.values(), "effective")
        planned = case.limit
        if planned is None and ds is not None:
            planned = ds.limit
    elif tool == "badcase":
        # 测试数据量 = number of badcase files replayed. actual = the count
        # the runner processed (raw["total"]); planned = the same (the whole
        # library under cases_dir is always run, no sampling).
        bc = raw.get("badcase") if isinstance(raw.get("badcase"), dict) else {}
        actual = _to_int(bc.get("total") or raw.get("total"))
        planned = actual
    return actual, planned, note


@dataclass
class _ServerContext:
    """A running single-node vLLM server kept alive across test cases.

    When consecutive single-node cases share the same *serve signature*
    (same node + identical ``vllm serve`` command: model, flags, spec
    method), the orchestrator reuses the already-running server instead of
    stopping and re-starting it — avoiding the slow model-load warmup on
    every case. The server is stopped only when the signature changes, a
    deploy-style case (multinode/PD) runs, the run ends, or a crash makes
    the context suspect.
    """

    server: VLLMServerManager
    signature: tuple  # (node_name, serve_command_tuple)
    node: "NodeConfig"
    model_config: ModelConfig
    spec_method: SpecMethod
    server_log: str = ""


class VeriflowOrchestrator:
    """Drive the verification flow for a project."""

    def __init__(
        self,
        config,
        results_root: str,
        planned_total: Optional[int] = None,
        cleanup: bool = False,
    ):
        self.config = config
        self.results_root = results_root
        os.makedirs(results_root, exist_ok=True)
        self.run_id = datetime.now().strftime("%Y%m%d_%H%M%S")
        self.run_dir = os.path.join(results_root, f"run_{self.run_id}")
        os.makedirs(self.run_dir, exist_ok=True)
        self.records: list[TestCaseRecord] = []
        # Total test cases this run plans to execute (all projects, after
        # --test-case filtering) — powers the progress marker on the interim
        # reports. None = unknown (no marker; interim reports still written).
        self.planned_total = planned_total
        # request-rate tuning results, keyed by tune_cache_key — cases with
        # an identical serve config + workload + criteria reuse the tuned
        # rate instead of re-running the probe loop.
        self._rate_tune_cache: dict = {}
        # The current project's Mooncake master (top-level
        # `mooncake_master:` block), set per run_project. When configured,
        # _snapshot_cache_hierarchy additionally fetches the master's own
        # /metrics and nests it under the "mooncake_master" key — the
        # per-case DRAM/SSD prefix-cache hit rates then come
        # PREFERENTIALLY from the master's before/after delta (many vLLM
        # builds expose no Mooncake tier counters on their own /metrics).
        # A metrics source only — never a routing target.
        self._mooncake_master = None
        # Startup stale-process handling for vllm-managed projects: with
        # --cleanup, kill stale vllm/sglang serve processes + clear the AOT
        # cache (the legacy behavior); without --cleanup (default), only
        # DETECT them and abort if any are found (protective — never
        # silently pkill a manually-started server). No effect on
        # external_server projects (they manage no serve processes).
        self.cleanup = cleanup

    # ------------------------------------------------------------------ #
    def run_project(self, project: Project) -> list[TestCaseRecord]:
        logger.info("=" * 70)
        logger.info(
            "Project '%s': %d test case(s)", project.name, len(project.test_cases)
        )
        logger.info("=" * 70)
        # Pre-launch protective checks (see _startup_cleanup): for a
        # vllm-managed project, detect stale serve processes (kill + clear
        # AOT cache only with --cleanup; abort without --cleanup if any are
        # found); for an external_server project, probe endpoint connectivity
        # (abort if unreachable). A VeriflowStartupError escapes run_project
        # to the CLI, which aborts the run before any case executes.
        self._startup_cleanup(project)
        # The project's Mooncake master (top-level `mooncake_master:` block),
        # if any: the preferred /metrics source for the per-case DRAM/SSD
        # prefix-cache hit rates (see _snapshot_cache_hierarchy). Stamped on serve
        # info per case for the report's chapter 2.
        self._mooncake_master = project.mooncake_master
        if self._mooncake_master is not None:
            logger.info(
                "Mooncake master %s: DRAM/SSD prefix-cache hit "
                "rates will be collected preferentially from its "
                "/metrics",
                self._mooncake_master,
            )
        # Persistent single-node server context, reused across consecutive
        # cases that share the same serve signature (model + vllm flags +
        # spec method + node). Multinode/PD cases manage their own servers
        # and don't participate in reuse.
        ctx: Optional[_ServerContext] = None
        for idx, case in enumerate(project.test_cases, 1):
            logger.info(
                "\n===== [%s] test case %d/%d: %s =====",
                project.name,
                idx,
                len(project.test_cases),
                case.name,
            )
            try:
                rec, ctx = self._run_case(project, case, ctx)
            except Exception as exc:
                logger.error(
                    "Test case '%s' crashed: %s", case.name, exc, exc_info=True
                )
                rec = self._record_crash(project, case, str(exc))
                # A crash makes the running server suspect — drop it.
                ctx = self._stop_ctx(ctx)
            self.records.append(rec)
            tag = "PASS" if rec.verdict.passed else "FAIL"
            logger.info(
                ">>> test case '%s' -> %s: %s", case.name, tag, rec.verdict.summary
            )
            # Interim report: rewrite the artifacts after every completed
            # case so an interrupted run (kill / power loss / Ctrl-C) still
            # leaves a report of the progress on disk.
            self._write_interim_report()
        # Stop the last warm server.
        self._stop_ctx(ctx)
        return self.records

    def _write_interim_report(self) -> None:
        """Rewrite the three report artifacts with the cases completed so far.

        Called after EVERY completed test case (pass, fail or crash): a run
        interrupted mid-flight must still leave a report of the finished
        cases on disk — the CLI's end-of-run report only supersedes it.
        Best-effort: a failure here warns and never fails the run.
        """
        try:
            ReportGenerator(
                self.records,
                output_dir=self.run_dir,
                run_id=self.run_id,
                planned_total=self.planned_total,
                # getattr: tests construct the orchestrator with
                # config=None; no env block -> no section
                env_config=getattr(self.config, "env", None),
            ).generate()
            logger.info(
                "Interim report: %d/%s case(s) recorded — reports updated",
                len(self.records),
                self.planned_total if self.planned_total is not None else "?",
            )
        except Exception as exc:
            logger.warning("Interim report generation failed: %s", exc)

    # ------------------------------------------------------------------ #
    @staticmethod
    def _startup_cleanup_nodes(project: Project) -> list:
        """Deduped NodeConfigs this project will serve on.

        For a plain test case that's its ``node``; a deploy-style case
        (multinode / PD) serves on its deploy's nodes (roles, PD group
        placements, PD proxy) — the case's own ``node`` field is unused
        there. External-server cases serve on NOTHING veriflow manages, so
        they contribute no nodes (killing "stale" processes could kill the
        user's manually started server). Nodes only *defined* (but never
        served on) are untouched.
        """
        names: list[str] = []

        def add(name: str):
            if name and name not in names:
                names.append(name)

        for case in project.test_cases:
            if case.external_server is not None:
                continue  # server owned by whoever started it — hands off
            deploy = case.deploy
            if deploy is None:
                add(case.node)
                continue
            for role in getattr(deploy, "nodes", None) or []:
                add(role.node)
            for group in getattr(deploy, "groups", None) or []:
                for placement in group.placements:
                    add(placement.node)
            proxy = getattr(deploy, "proxy", None)
            if proxy is not None and proxy.node:
                add(proxy.node)

        out = []
        for name in names:
            nc = project.nodes.get(name)
            if nc is None:
                logger.warning(
                    "Startup cleanup: node '%s' referenced but not defined — skipping",
                    name,
                )
                continue
            out.append(nc)
        return out

    def _startup_cleanup(self, project: Project) -> None:
        """Pre-launch protective checks (req 1/3/4/5), branching on the
        project's engine.

        external_server project: do NOT kill stale processes, do NOT print
        the "Startup cleanup" log (req 3); instead probe every external
        endpoint for connectivity and abort the run if any is unreachable
        (req 4).

        vllm-managed project: detect stale vllm/sglang serve processes
        (pgrep, no kill). Without ``--cleanup`` (the default) abort the run
        if any are found — tell the user to rerun with ``--cleanup`` (req
        1/5). With ``--cleanup``, kill them + clear the torch AOT compile
        cache (the legacy behavior). Best-effort: detection never raises
        (a detect error returns [] so a transient pgrep failure never
        blocks a run); only a POSITIVE stale finding aborts.
        """
        engine = getattr(project, "engine", "vllm")
        if engine == "external_server":
            if self.cleanup:
                logger.warning(
                    "--cleanup has no effect on an external_server project "
                    "(veriflow manages no serve processes here) — ignoring."
                )
            self._probe_external_servers(project)
            return

        # vllm-managed path.
        nodes = self._startup_cleanup_nodes(project)
        if not nodes:
            logger.info(
                "Startup check: no veriflow-managed serve nodes for "
                "project '%s' — nothing to clean.",
                project.name,
            )
            return
        node_names = ", ".join(n.name for n in nodes)

        if not self.cleanup:
            # Default: detect-only. No kill, no AOT-cache clear.
            stale: list[tuple[str, str]] = []  # (node_name, proc_line)
            for nc in nodes:
                for line in detect_stale_serve_processes(nc):
                    stale.append((nc.name, line))
            if stale:
                affected = {n for n, _ in stale}
                summary = "; ".join(f"[{n}] {p}" for n, p in stale[:10])
                more = "" if len(stale) <= 10 else f" (and {len(stale) - 10} more)"
                raise VeriflowStartupError(
                    f"stale vllm/sglang serve process(es) detected on startup "
                    f"— aborting to avoid a startup failure (they hold device "
                    f"memory / ports the next `vllm serve` needs). Rerun with "
                    f"--cleanup to kill them and clear the torch AOT compile "
                    f"cache. Found {len(stale)} on {len(affected)} node(s): "
                    f"{summary}{more}"
                )
            logger.info(
                "Startup check: no stale vllm/sglang serve processes "
                "on node(s): %s (pass --cleanup to also clear the torch "
                "AOT compile cache).",
                node_names,
            )
            return

        # --cleanup path: legacy behavior — kill on ALL nodes first, then
        # clear caches (a stale process that survives the kill could keep
        # writing to the cache after deletion).
        logger.info("Startup cleanup (--cleanup) on node(s): %s", node_names)
        for nc in nodes:
            kill_stale_serve_processes(nc)
        for nc in nodes:
            clear_torch_aot_compile_cache(nc)

    def _probe_external_servers(self, project: Project) -> None:
        """Req 4: at startup of an external_server project, verify every
        distinct external endpoint is reachable. Any unreachable endpoint →
        ``VeriflowStartupError`` (abort the whole run before any case runs).

        Uses a SHORT timeout (``_STARTUP_EXTERNAL_PROBE_TIMEOUT``, 30s) —
        not the per-case ``wait_timeout`` (600s) — because the server is
        supposed to be ALREADY up (pre-started / online service). A long
        startup wait would just delay an obvious misconfiguration. The
        per-case ``_wait_external_ready`` (with its full ``wait_timeout``)
        still covers a server that is reachable but still loading when the
        case actually runs.
        """
        seen: dict = {}  # probe_url -> ExternalServer
        for case in project.test_cases:
            ext = case.external_server
            if ext is None:
                continue
            seen.setdefault(ext.probe_url, ext)
        if not seen:
            logger.info(
                "Startup probe: project '%s' has no external server "
                "endpoints to probe.",
                project.name,
            )
            return
        failures: list[str] = []
        for url, ext in seen.items():
            ready, err = self._wait_external_ready(ext, _STARTUP_EXTERNAL_PROBE_TIMEOUT)
            if not ready:
                failures.append(f"{ext.base_url} (GET {url}: {err})")
        if failures:
            raise VeriflowStartupError(
                "external server unreachable at startup — aborting run (no "
                "test cases executed). Start the server(s) before running "
                "veriflow, or check host/port/base_url/api_key in the "
                "external_server: block. Failures: " + "; ".join(failures)
            )
        logger.info(
            "Startup probe: %d external server endpoint(s) reachable: %s",
            len(seen),
            ", ".join(seen.keys()),
        )

    # ------------------------------------------------------------------ #
    @staticmethod
    def _stop_ctx(ctx: Optional[_ServerContext]) -> Optional[_ServerContext]:
        """Stop a warm server context and return None."""
        if ctx is None:
            return None
        try:
            logger.info("Stopping warm server (node '%s')", ctx.node.name)
            ctx.server.stop()
        except Exception as exc:
            logger.warning("warm server.stop() failed: %s", exc)
        return None

    @staticmethod
    def _serve_signature(
        node: NodeConfig,
        model_config: ModelConfig,
        base_flags: dict,
        spec_method: SpecMethod,
    ) -> tuple:
        """Signature for server reuse: (node_name, vllm serve command).

        Two single-node cases with the same signature produce the exact same
        ``vllm serve`` command on the same node → safe to reuse the running
        server (no model reload).
        """
        spec_for_cmd = spec_method if spec_method.method != "none" else None
        vllm_bin = node.vllm_bin or "vllm"
        cmd = build_serve_command(vllm_bin, model_config, base_flags, spec_for_cmd)
        return (node.name, tuple(cmd))

    # ------------------------------------------------------------------ #
    def _run_case(
        self, project: Project, case: TestCase, ctx: Optional[_ServerContext]
    ) -> tuple[TestCaseRecord, Optional[_ServerContext]]:
        """Run one test case, reusing a warm server when possible.

        Returns (record, new_ctx). ``new_ctx`` carries the running server
        for the *next* case to reuse (None if no warm server remains).
        """
        # External server: veriflow owns nothing — test it and leave the
        # warm server (if any) untouched for the next managed case.
        if case.external_server is not None:
            return self._run_case_external(project, case), ctx
        # Multi-node / PD deploys manage their own servers and don't reuse.
        # Drop any warm single-node server first (different deployment).
        if isinstance(case.deploy, PDDeploy):
            ctx = self._stop_ctx(ctx)
            return self._run_case_pd(project, case), None
        if case.deploy and case.deploy.nodes:
            ctx = self._stop_ctx(ctx)
            return self._run_case_multinode(project, case), None
        return self._run_case_single(project, case, ctx)

    # ------------------------------------------------------------------ #
    def _maybe_tune_request_rate(
        self,
        case: TestCase,
        model_config,
        dataset_config,
        spec_method,
        node,
        base_url: str,
        port: int,
        case_dir: str,
        serve_key: tuple,
    ) -> TuneResult:
        """Auto-tune the max request rate (``request_rate: tune_max``).

        Results are cached per (serve config, workload, criteria): a later
        case with the identical setup reuses the tuned rate instead of
        re-running the probe loop. For prefix_repeat cases the probes run
        over the generated prefix corpus (not the raw dataset) with the
        phase protocol — see ``prepare_rate_tune_setup``.
        """
        # The cache key is the ORIGINAL case: its dataset name PLUS its
        # case-level `prefix:` overrides pin the prefix knobs (input/output
        # len, repeat_rate, ...), so a cache hit can skip the probe-corpus
        # generation + cache warmup entirely.
        key = tune_cache_key(case, serve_key)
        cached = self._rate_tune_cache.get(key)
        if cached is not None:
            logger.info(
                "[rate-tune] '%s': reusing tuned rate %s/s from an "
                "earlier case with identical serve config + "
                "workload + criteria — skipping the probe loop",
                case.name,
                cached.best_rate,
            )
            return dataclasses.replace(cached, reused=True)
        # prefix_repeat: a probe over the raw corpus would tune on the wrong
        # workload (short prompts vs prefix_input_len-token inputs) — swap
        # in the probe case/dataset, which also warms the prefix cache.
        tune_case, tune_dataset = case, dataset_config
        api_kw = self._runner_api_kwargs(case)
        if case.test_tool == "prefix_repeat":
            try:
                tune_case, tune_dataset = prepare_rate_tune_setup(
                    case,
                    model_config,
                    dataset_config,
                    spec_method,
                    node,
                    base_url,
                    port,
                    os.path.join(case_dir, "rate_tune"),
                    **api_kw,
                )
            except Exception as exc:
                logger.error(
                    "[rate-tune] '%s': probe setup failed: %s",
                    case.name,
                    exc,
                    exc_info=True,
                )
                return TuneResult(error=f"request-rate tuning setup failed: {exc}")
        runner = VLLMBenchRunner(node, base_url, port, **api_kw)
        # PD external server: thread the prefiller /metrics endpoints so
        # between-probe quiesce drains every engine (the bench target is a
        # proxy with no vLLM gauges).
        ext = case.external_server
        tuner = RequestRateTuner(
            runner, metrics_endpoints=(ext.metrics_endpoints if ext else None)
        )
        tune_dir = os.path.join(case_dir, "rate_tune")
        result = tuner.tune(
            tune_case, model_config, tune_dataset, spec_method, tune_dir
        )
        if result.ok:
            self._rate_tune_cache[key] = result
        return result

    @staticmethod
    def _apply_tuned_rate(case: TestCase, tune: TuneResult) -> None:
        """Pin the tuned rate onto the case's bench args for the real test.

        Open loop: any inherited ``max_concurrency`` is dropped — a
        concurrency cap would clamp the tuned rate.
        """
        args = dict(case.vllm_bench_args or {})
        for k in list(args):
            if k.lstrip("-").replace("-", "_") == "max_concurrency":
                logger.warning(
                    "[rate-tune] '%s': dropping bench arg '%s' — "
                    "a concurrency cap would clamp the tuned "
                    "request rate",
                    case.name,
                    k,
                )
                args.pop(k)
        args["request_rate"] = tune.best_rate
        case.vllm_bench_args = args
        logger.info(
            "[rate-tune] '%s': final test will run at %s/s", case.name, tune.best_rate
        )

    @staticmethod
    def _attach_rate_tune(case_result, tune: TuneResult) -> None:
        """Expose the tuning outcome on the case result — flows into
        ``case_result.json`` and (via ``_record_case``) the report's
        request-rate fields."""
        if not isinstance(case_result.raw, dict):
            case_result.raw = {}
        case_result.raw["_request_rate"] = tune.best_rate
        if tune.reused:
            note = "reused from an earlier identical case"
        else:
            note = f"auto-tuned ({tune.num_probes} probes"
            if tune.confirmed_full_scale:
                note += ", confirmed at the real prompt count"
            note += ")"
        case_result.raw["_request_rate_note"] = note
        case_result.raw["request_rate_history"] = tune.history

    @staticmethod
    def _attach_fixed_rate(case_result, rate: float) -> None:
        """Expose a fixed ``request_rate`` (a positive number in the case's
        ``vllm_bench_args``, no tuning) the same way, so the report shows
        the rate for every open-loop case."""
        if not isinstance(case_result.raw, dict):
            case_result.raw = {}
        case_result.raw["_request_rate"] = rate
        case_result.raw["_request_rate_note"] = "fixed (vllm_bench_args.request_rate)"

    def _snapshot_cache_hierarchy(self, case: TestCase, base_url: str) -> dict:
        """Snapshot the cache-hierarchy counters (the per-case
        "reset" baseline). Returns ``{}`` for online services (no
        ``/metrics``) or when the endpoint is unreachable — the hit rates
        then render '-' deliberately rather than as a misleading 0%.

        When the project configures a Mooncake master (top-level
        ``mooncake_master:`` block), the master's OWN ``/metrics`` snapshot
        is fetched too and nested under the ``"mooncake_master"`` key — the
        master's counters are GLOBAL across every engine connected to it,
        so they must not be summed into the per-server flat counters.
        :func:`cache_hit_info` gives that tier PRIORITY for the
        DRAM/SSD rates (a Mooncake-wired vLLM often exposes no Mooncake
        tier counters on its own ``/metrics`` — the very gap the block
        exists to close)."""
        ext = case.external_server
        if ext is not None and ext.api_base_url:
            logger.debug(
                "Skipping cache-hierarchy snapshot: online service %s has no /metrics",
                ext.api_base_url,
            )
            return {}
        # PD-disaggregation external server: the prefill role is fanned
        # across several engine processes on separate ports, and the bench
        # target is a proxy that exposes no vLLM counters. Sum each
        # prefiller engine's /metrics into one equivalent snapshot. An
        # empty prefiller list falls back to the single bench-target
        # base_url (the pre-PD behavior).
        if ext is not None and ext.metrics_endpoints:
            try:
                snap = collect_cache_hierarchy_many(ext.metrics_endpoints)
            except Exception as exc:
                logger.warning(
                    "Cache hierarchy snapshot failed for '%s': %s", case.name, exc
                )
                snap = {}
        else:
            try:
                snap = PrometheusCollector(base_url).collect_cache_hierarchy()
            except Exception as exc:
                logger.warning(
                    "Cache hierarchy snapshot failed for '%s': %s", case.name, exc
                )
                snap = {}
        # Mooncake master (project-level block): fetch its own /metrics
        # under its own key, alongside the per-server counters — a failed
        # fetch warns and yields {} -> the master tier stays inactive ->
        # cache_hit_info falls back to the server-side detection.
        mm = self._mooncake_master
        if mm is not None:
            try:
                snap["mooncake_master"] = collect_mooncake_master_cache(
                    mm.host, mm.port
                )
            except Exception as exc:
                logger.warning(
                    "Mooncake master %s snapshot failed for '%s': %s",
                    mm,
                    case.name,
                    exc,
                )
                snap["mooncake_master"] = {}
        return snap

    @staticmethod
    def _attach_cache_hierarchy(case_result, before: dict, after: dict) -> None:
        """Stash the per-case cache-hierarchy hit rates on the case result
        (``raw['_cache_hierarchy']``); ``_record_case`` lifts it onto
        the TestCaseRecord so the report's 实测指标 table renders the four
        命中率 rows (HBM / 外部 / DRAM / SSD) per case. Always set — an
        empty snapshot (online service / no connector tier) yields all-None
        rates, which the report renders as '-'."""
        if not isinstance(case_result.raw, dict):
            case_result.raw = {}
        case_result.raw["_cache_hierarchy"] = cache_hit_info(before, after)

    def _run_case_tool_with_tuning(
        self,
        case: TestCase,
        model_config,
        dataset_config,
        spec_method,
        node,
        base_url: str,
        port: int,
        case_dir: str,
        serve_key: tuple,
    ):
        """Run the case's test tool, auto-tuning the request rate first
        when the case asks for it (``request_rate: tune_max``).

        Returns ``(case_result, tune_result_or_None)``. When tuning finds
        no satisfying rate the final test is skipped and the case fails
        with the tuning error (the probe history is attached to the
        result). For every path: single-node, external, multinode, PD.
        """
        tune: Optional[TuneResult] = None
        # A fixed open-loop rate lives in the bench args (a numeric case
        # field is long gone); "tune_max" asks for auto-tuning.
        fixed_rate = bench_arg(case.vllm_bench_args, "request_rate")
        if case.request_rate == "tune_max":
            tune = self._maybe_tune_request_rate(
                case,
                model_config,
                dataset_config,
                spec_method,
                node,
                base_url,
                port,
                case_dir,
                serve_key,
            )
            if tune is not None and not tune.ok:
                case_result = CaseResult(
                    case_name=case.name, tool=case.test_tool, error=tune.error
                )
                self._attach_rate_tune(case_result, tune)
                return case_result, tune
            self._apply_tuned_rate(case, tune)
        # Open-loop cases (tuned, or a fixed request_rate bench arg) must
        # start from a drained server: the previous run's leftovers — e.g. a
        # timed-out probe whose requests are still draining server-side —
        # would queue ahead of this run's requests and pollute its latency.
        # This is the same quiesce the probes apply between themselves.
        # Online services (external base_url) expose no /metrics — skip,
        # the poll would just stall to its timeout.
        if case.request_rate == "tune_max" or fixed_rate is not None:
            ext = case.external_server
            if ext is not None and ext.api_base_url:
                logger.debug(
                    "Skipping quiescence: online service %s has no /metrics",
                    ext.api_base_url,
                )
            elif ext is not None and ext.metrics_endpoints:
                # PD external server: drain across ALL prefiller engines
                # (the bench target is a proxy with no vLLM gauges).
                wait_for_quiescence_many(ext.metrics_endpoints)
            else:
                wait_for_quiescence(base_url)
        # Per-case cache hierarchy: snapshot the cumulative
        # counters BEFORE this case's real test (the per-case "reset" —
        # vLLM counters can't be reset over the API, so the before-snapshot
        # IS the baseline) and again AFTER; the delta yields this case's own
        # HBM / 外部 / DRAM / SSD 命中率. Online services expose no
        # /metrics -> both snapshots empty -> the report renders '-'.
        hier_before = self._snapshot_cache_hierarchy(case, base_url)
        try:
            runner = self._make_runner_with_url(case, node, base_url, port)
            logger.info(
                "Selected runner '%s' for test case '%s'", runner.name, case.name
            )
            tool_output_dir = os.path.join(case_dir, case.test_tool)
            case_result = runner.run(
                case, model_config, dataset_config, spec_method, tool_output_dir
            )
        except Exception as exc:
            logger.error("Runner '%s' crashed: %s", case.test_tool, exc, exc_info=True)
            case_result = CaseResult(
                case_name=case.name, tool=case.test_tool, error=f"Runner crashed: {exc}"
            )
        hier_after = self._snapshot_cache_hierarchy(case, base_url)
        self._attach_cache_hierarchy(case_result, hier_before, hier_after)
        if tune is not None:
            self._attach_rate_tune(case_result, tune)
        elif fixed_rate is not None:
            try:
                self._attach_fixed_rate(case_result, float(fixed_rate))
            except (TypeError, ValueError):
                logger.warning(
                    "test case '%s': bench arg request_rate=%r is "
                    "not a number — not reported",
                    case.name,
                    fixed_rate,
                )
        return case_result, tune

    # ------------------------------------------------------------------ #
    def _run_case_single(
        self, project: Project, case: TestCase, ctx: Optional[_ServerContext]
    ) -> tuple[TestCaseRecord, Optional[_ServerContext]]:
        """Run a single-node case, reusing a warm server when the serve
        signature matches the previous case's.

        The server is *not* stopped after the bench — it's left warm for the
        next case to reuse. ``run_project`` stops it at the end (or when the
        signature changes).
        """
        # resolve configs
        if case.model not in project.models:
            return (
                self._fail_resolve(
                    project, case, f"model '{case.model}' not defined in project"
                ),
                ctx,
            )
        model_config = project.models[case.model]
        if case.dataset and case.dataset not in project.datasets:
            return (
                self._fail_resolve(
                    project, case, f"dataset '{case.dataset}' not defined in project"
                ),
                ctx,
            )
        dataset_config = effective_dataset(project, case)
        node = project.nodes.get(case.node) or project.nodes.get("local")
        if node is None:
            return (
                self._fail_resolve(project, case, f"node '{case.node}' not defined"),
                ctx,
            )
        spec_method = project.spec_methods.get(
            case.spec_method, SpecMethod(name=case.spec_method, method="none")
        )

        # per-case output dir
        case_dir = os.path.join(self.run_dir, project.name, case.name)
        log_dir = os.path.join(case_dir, "logs")
        os.makedirs(case_dir, exist_ok=True)

        logger.info(
            "Running single-node case: model=%s dataset=%s node=%s tool=%s spec=%s",
            model_config.name,
            dataset_config.name if dataset_config else "(none)",
            node.name,
            case.test_tool,
            spec_method.name,
        )

        base_flags = self._merged_vllm_flags(project, case)
        spec_for_cmd = spec_method if spec_method.method != "none" else None
        sig = self._serve_signature(node, model_config, base_flags, spec_method)
        # How this case's model server is (to be) provided — feeds the
        # report's 测试环境配置 chapter. sig[1] IS the full serve command
        # (same builder the server manager runs; the reuse decision below
        # already relies on that equivalence). reused=True marks a case
        # served by an already-warm server (no new launch).
        serve_info = {
            "kind": "vllm",
            "commands": [(node.name, list(sig[1]))],
            "reused": False,
        }

        server_log = ""
        # ----- 1. start server, or reuse a warm one with the same signature --
        if ctx is not None and ctx.signature == sig:
            logger.info(
                "Reusing warm server (node '%s') for test case '%s' "
                "(identical serve config — skipping reload)",
                node.name,
                case.name,
            )
            server = ctx.server
            server_log = ctx.server_log
            serve_info["reused"] = True
        else:
            # signature changed (or first case): stop the old warm server,
            # then start a fresh one with this case's config.
            ctx = self._stop_ctx(ctx)
            server = VLLMServerManager(node, base_flags=base_flags)
            serve_error: Optional[str] = None
            try:
                server_log = server.start(
                    model_config=model_config,
                    spec_method=spec_for_cmd,
                    case_flags=case.vllm_flags,
                    log_dir=log_dir,
                )
            except Exception as exc:
                serve_error = str(exc)
                if hasattr(server, "dump_log_tail"):
                    server.dump_log_tail(80)
                rec = self._record_case(
                    project,
                    case,
                    node,
                    model_config,
                    spec_method,
                    case_result=None,
                    metrics=MetricSet(),
                    serve_error=serve_error,
                    server_log=server_log or server.log_path or "",
                    case_dir=case_dir,
                    serve_info=serve_info,
                )
                return rec, None  # server not running
            ctx = _ServerContext(
                server=server,
                signature=sig,
                node=node,
                model_config=model_config,
                spec_method=spec_method,
                server_log=server_log,
            )

        # ----- 2. run test tool (request-rate auto-tuning first when the
        # case asks for it — request_rate: tune_max) -----
        case_result, tune = self._run_case_tool_with_tuning(
            case,
            model_config,
            dataset_config,
            spec_method,
            node,
            server.base_url,
            server.port,
            case_dir,
            sig,
        )
        # NOTE: deliberately do NOT stop the server here — leave it warm for
        # the next case to reuse if the signature matches. run_project stops
        # it at the end (or when the signature changes).

        # ----- 3/4. metrics + criteria -----
        prom_metrics = self._collect_prometheus(server, spec_method)
        tool_metrics = extract_metrics(case_result.raw)
        metrics = merge_metric_sets(tool_metrics, prom_metrics)
        if tune is not None and tune.best_rate is not None:
            metrics.set("tuned_request_rate", tune.best_rate)
        logger.info("Collected metrics for '%s': %s", case.name, metrics.as_dict())

        rec = self._record_case(
            project,
            case,
            node,
            model_config,
            spec_method,
            case_result=case_result,
            metrics=metrics,
            serve_error=None,
            server_log=server_log,
            case_dir=case_dir,
            serve_info=serve_info,
        )
        return rec, ctx

    # ------------------------------------------------------------------ #
    def _run_case_external(self, project: Project, case: TestCase) -> TestCaseRecord:
        """Run a case against a server started OUTSIDE veriflow.

        No ``vllm serve`` is launched and nothing is stopped afterwards —
        veriflow only waits for the server to answer (``/health``) and then
        runs the test tool against it. The case never touches the warm-server
        context (a managed case before/after it keeps its warm server).
        """
        if case.model not in project.models:
            return self._fail_resolve(
                project, case, f"model '{case.model}' not defined in project"
            )
        model_config = project.models[case.model]
        if case.dataset and case.dataset not in project.datasets:
            return self._fail_resolve(
                project, case, f"dataset '{case.dataset}' not defined in project"
            )
        dataset_config = effective_dataset(project, case)
        spec_method = project.spec_methods.get(
            case.spec_method, SpecMethod(name=case.spec_method, method="none")
        )

        ext = case.external_server
        # Online-service model override: requests ask for ext.model (the
        # service's own model id) instead of the model entry's name.
        if ext.model:
            model_config = dataclasses.replace(
                model_config, served_model_name=ext.model
            )
            logger.info(
                "external server model override: requests will ask for model '%s'",
                ext.model,
            )
        # Report's 测试环境配置: the case targets a server started OUTSIDE
        # veriflow — record where it lives (there is no launch command;
        # veriflow neither starts nor stops it). The API_KEY is never
        # recorded — only that one is configured.
        serve_info = {
            "kind": "external",
            "host": ext.host,
            "port": ext.port,
            "base_url": ext.base_url,
            "probe": ext.probe_url,
        }
        if ext.model:
            serve_info["model"] = ext.model
        if ext.api_key:
            serve_info["auth"] = True
        if ext.metrics_endpoints:
            # PD-disaggregation prefiller /metrics endpoints (the bench
            # target is a proxy with no vLLM counters; veriflow sums each
            # engine's counters across these for the per-case 命中率).
            serve_info["metrics_prefillers"] = [
                [h, p] for h, p in ext.metrics_endpoints
            ]
        # Synthetic node describing WHERE the tool should talk to: a local
        # host keeps the runners' 127.0.0.1 convention, a remote host makes
        # them target it (--host / --url). No process is ever managed.
        node = NodeConfig(name=f"external({ext})", host=ext.host)
        base_url = ext.base_url
        case_dir = os.path.join(self.run_dir, project.name, case.name)
        os.makedirs(case_dir, exist_ok=True)

        logger.info(
            "Running external-server case: model=%s dataset=%s server=%s "
            "tool=%s (pre-started manually — veriflow will NOT start or "
            "stop it)",
            model_config.name,
            dataset_config.name if dataset_config else "(none)",
            base_url,
            case.test_tool,
        )

        # ----- 1. wait for the pre-started server to answer -----
        ready, last_error = self._wait_external_ready(ext, ext.wait_timeout)
        if not ready:
            return self._record_case(
                project,
                case,
                node,
                model_config,
                spec_method,
                case_result=None,
                metrics=MetricSet(),
                serve_error=(
                    f"external server at {ext.base_url} not ready "
                    f"({last_error or 'no answer'}) — start it "
                    f"before running veriflow, or check "
                    f"host/port/base_url"
                ),
                server_log=f"(external server {ext.base_url} — started outside "
                f"veriflow, no server log)",
                case_dir=case_dir,
                serve_info=serve_info,
            )

        # ----- 2. run test tool (request-rate auto-tuning first when the
        # case asks for it — request_rate: tune_max) -----
        case_result, tune = self._run_case_tool_with_tuning(
            case,
            model_config,
            dataset_config,
            spec_method,
            node,
            base_url,
            ext.port,
            case_dir,
            ("external", base_url, ext.model or ""),
        )

        # ----- 3/4. metrics + criteria (no Prometheus: the spec config
        # belongs to whoever started the server, not to this case) -----
        metrics = extract_metrics(case_result.raw)
        if tune is not None and tune.best_rate is not None:
            metrics.set("tuned_request_rate", tune.best_rate)
        logger.info("Collected metrics for '%s': %s", case.name, metrics.as_dict())

        return self._record_case(
            project,
            case,
            node,
            model_config,
            spec_method,
            case_result=case_result,
            metrics=metrics,
            serve_error=None,
            server_log=f"(external server {base_url} — started outside "
            f"veriflow, no server log)",
            case_dir=case_dir,
            serve_info=serve_info,
        )

    @staticmethod
    def _wait_external_ready(ext, timeout: int) -> tuple[bool, str]:
        """Poll a pre-started server until it answers HTTP.

        host:port servers (a pre-started vLLM): ``GET /health``; connection
        refused → keep polling (the server may still be loading); any HTTP
        response (200 or not — custom servers may not implement ``/health``)
        counts as ready.

        Online services (``base_url`` set): ``GET {base_url}/models`` with
        the Bearer token — 200/other HTTP responses count as ready, but a
        401/403 fails FAST (the service is reachable yet rejects the token:
        every test request would fail identically, so say so immediately
        instead of running a doomed benchmark).

        Returns (ready, last_probe_error).
        """
        url = ext.probe_url
        headers = {"Authorization": f"Bearer {ext.api_key}"} if ext.api_key else None
        deadline = time.time() + max(timeout, 1)
        last_error = ""
        while time.time() < deadline:
            try:
                resp = requests.get(url, headers=headers, timeout=10)
                if ext.api_base_url and resp.status_code in (401, 403):
                    return False, (
                        f"GET {url} -> HTTP {resp.status_code}: API_KEY "
                        f"rejected — check external_server.api_key"
                    )
                # any HTTP response counts as ready: 200 is vLLM's healthy
                # /health (or the service's model listing), while a 404 just
                # means the server doesn't implement the endpoint — it IS
                # listening.
                return True, ""
            except requests.RequestException as exc:
                last_error = str(exc)
            time.sleep(5)
        return False, (
            f"no answer within {timeout}s (last probe: {last_error or 'n/a'})"
        )

    # ------------------------------------------------------------------ #
    def _merged_vllm_flags(self, project: Project, case: TestCase) -> dict:
        flags = dict(project.vllm.flags)
        # seed default
        flags.setdefault("seed", self.config.seed)
        flags.setdefault("port", 8000)
        flags.setdefault("host", "0.0.0.0")
        if case.vllm_flags:
            flags.update(case.vllm_flags)
        return flags

    # ------------------------------------------------------------------ #
    def _run_case_multinode(self, project: Project, case: TestCase) -> TestCaseRecord:
        """Multi-node deploy: start workers + master, bench the master."""
        if case.model not in project.models:
            return self._fail_resolve(
                project, case, f"model '{case.model}' not defined in project"
            )
        model_config = project.models[case.model]
        if case.dataset and case.dataset not in project.datasets:
            return self._fail_resolve(
                project, case, f"dataset '{case.dataset}' not defined"
            )
        dataset_config = effective_dataset(project, case)
        spec_method = project.spec_methods.get(
            case.spec_method, SpecMethod(name=case.spec_method, method="none")
        )

        # Resolve each role's NodeConfig; merge per-role env overrides.
        node_configs: list = []
        node_names: list[str] = []
        for role in case.deploy.nodes:
            nc = project.nodes.get(role.node)
            if nc is None:
                return self._fail_resolve(
                    project, case, f"node '{role.node}' (deploy) not defined"
                )
            # per-role env override (node-level wins over shared)
            if role.env:
                nc = type(nc)(**{**nc.__dict__, "env": {**(nc.env or {}), **role.env}})
            node_configs.append(nc)
            node_names.append(role.node)
        node_label = "+".join(node_names)

        case_dir = os.path.join(self.run_dir, project.name, case.name)
        log_dir = os.path.join(case_dir, "logs")
        os.makedirs(case_dir, exist_ok=True)

        base_flags = self._merged_vllm_flags(project, case)
        server = MultiNodeVLLMServerManager(
            node_configs, case.deploy.nodes, base_flags, model_config, spec_method
        )
        # Report's 测试环境配置: one serve command per node-role (the
        # first role is the API-serving master, the rest headless workers).
        serve_info = {
            "kind": "vllm",
            "reused": False,
            "commands": [
                (f"{nc.name} ({role.role or ('master' if i == 0 else 'worker')})", cmd)
                for i, (role, nc, cmd) in enumerate(server.build_commands())
            ],
        }
        server_log = ""
        serve_error: Optional[str] = None
        try:
            server_log = server.start(log_dir=log_dir)
        except Exception as exc:
            serve_error = str(exc)
            server.dump_log_tail(80)
            return self._record_case(
                project,
                case,
                node=self._fake_node(node_label),
                model_config=model_config,
                spec_method=spec_method,
                case_result=None,
                metrics=MetricSet(),
                serve_error=serve_error,
                server_log=server_log or "",
                case_dir=case_dir,
                serve_info=serve_info,
            )

        # bench the master node.
        master_node = server.master_node_config
        logger.info(
            "Running multi-node case: model=%s dataset=%s nodes=%s tool=%s spec=%s",
            model_config.name,
            dataset_config.name if dataset_config else "(none)",
            node_label,
            case.test_tool,
            spec_method.name,
        )
        try:
            case_result, tune = self._run_case_tool_with_tuning(
                case,
                model_config,
                dataset_config,
                spec_method,
                master_node,
                server.base_url,
                server.port,
                case_dir,
                (
                    "multinode",
                    node_label,
                    model_config.path or model_config.name,
                    tuple(sorted(base_flags.items())),
                    spec_method.name,
                ),
            )
        finally:
            try:
                server.stop()
            except Exception as exc:
                logger.warning("server.stop() failed: %s", exc)

        prom_metrics = self._collect_prometheus(server, spec_method)
        tool_metrics = extract_metrics(case_result.raw)
        metrics = merge_metric_sets(tool_metrics, prom_metrics)
        if tune is not None and tune.best_rate is not None:
            metrics.set("tuned_request_rate", tune.best_rate)
        logger.info("Collected metrics for '%s': %s", case.name, metrics.as_dict())

        return self._record_case(
            project,
            case,
            node=self._fake_node(node_label),
            model_config=model_config,
            spec_method=spec_method,
            case_result=case_result,
            metrics=metrics,
            serve_error=None,
            server_log=server_log,
            case_dir=case_dir,
            serve_info=serve_info,
        )

    @staticmethod
    def _fake_node(label: str):
        """A minimal stand-in NodeConfig so _record_case's node.name works."""
        from veriflow.config import NodeConfig

        return NodeConfig(name=label)

    # ------------------------------------------------------------------ #
    def dry_run_case(self, project: Project, case: TestCase) -> dict:
        """Build the per-node serve + bench commands without launching.

        Used by ``--dry-run`` to preview (and verify) the exact deploy
        commands. Returns ``{"serve": [(node_name, role, cmd)],
        "bench": [cmd], "proxy": cmd?, "env": {...}}``.
        """
        result: dict = {"serve": [], "bench": []}
        if case.request_rate == "tune_max":
            result["rate_tune"] = True
            # Preview the post-tuning command shape. The tuned rate is
            # unknown until run time, so stand in the default start rate
            # and drop any max_concurrency bench arg exactly like the real
            # run will (_apply_tuned_rate).
            case = dataclasses.replace(
                case, vllm_bench_args=dict(case.vllm_bench_args or {})
            )
            self._apply_tuned_rate(
                case,
                TuneResult(
                    best_rate=DEFAULT_REQUEST_RATE,
                    history=[],
                    num_probes=0,
                    reused=False,
                    error=None,
                ),
            )
        if case.model not in project.models:
            result["error"] = f"model '{case.model}' not defined"
            return result
        model_config = project.models[case.model]
        dataset_config = effective_dataset(project, case)
        spec_method = project.spec_methods.get(
            case.spec_method, SpecMethod(name=case.spec_method, method="none")
        )
        base_flags = self._merged_vllm_flags(project, case)

        spec_for_cmd = spec_method if spec_method.method != "none" else None

        if case.external_server is not None:
            # Nothing to launch: the server is pre-started elsewhere. Show
            # where the tool will point at, plus the tool command itself.
            ext = case.external_server
            if ext.model:
                model_config = dataclasses.replace(
                    model_config, served_model_name=ext.model
                )
            node = NodeConfig(name=f"external({ext})", host=ext.host)
            result["external"] = {
                "host": ext.host,
                "port": ext.port,
                "base_url": ext.base_url,
                "probe": ext.probe_url,
                "model": ext.model,
                "auth": bool(ext.api_key),
                "online": bool(ext.api_base_url),
            }
            runner = self._make_preview_runner(case, node, ext.base_url, ext.port)
            try:
                result["bench"] = runner.redact(
                    runner.build_command_preview(
                        case, model_config, dataset_config, spec_for_cmd
                    )
                )
            except Exception as exc:
                result["bench"] = [f"(bench preview unavailable: {exc})"]
            self._attach_prefix_warmup_preview(
                result, runner, case, model_config, dataset_config, spec_for_cmd
            )
            return result

        if isinstance(case.deploy, PDDeploy):
            # PD: many vLLM instances + a proxy; bench targets the proxy.
            mgr = PDDeploymentManager(
                project.nodes, case.deploy, base_flags, model_config, spec_for_cmd
            )
            for inst in mgr.build_instances():
                result["serve"].append(
                    (
                        inst["node"],
                        f"{inst['role']}/rank{inst['rank']}/port{inst['port']}",
                        inst["cmd"],
                    )
                )
                result.setdefault("env", {})[
                    f"{inst['node']}/{inst['role']}/rank{inst['rank']}"
                ] = inst["env_extra"]
            proxy_nc, proxy_cmd = mgr.build_proxy_command()
            if proxy_cmd:
                result["proxy"] = (proxy_nc.name if proxy_nc else "", proxy_cmd)
            bench_host = case.deploy.proxy.host if case.deploy.proxy else "127.0.0.1"
            bench_port = case.deploy.proxy.port if case.deploy.proxy else 1999
            bench_node = (
                project.nodes.get(case.deploy.proxy.node)
                if case.deploy.proxy and case.deploy.proxy.node
                else project.nodes.get("local")
            )
            runner = self._make_preview_runner(
                case, bench_node, f"http://{bench_host}:{bench_port}", bench_port
            )
            try:
                result["bench"] = runner.build_command_preview(
                    case, model_config, dataset_config, spec_for_cmd
                )
            except Exception as exc:
                result["bench"] = [f"(bench preview unavailable: {exc})"]
            self._attach_prefix_warmup_preview(
                result, runner, case, model_config, dataset_config, spec_for_cmd
            )
            return result

        if case.deploy and case.deploy.nodes:
            for role in case.deploy.nodes:
                nc = project.nodes.get(role.node) or project.nodes.get("local")
                vllm_bin = (nc.vllm_bin if nc else "vllm") or "vllm"
                cmd = build_serve_command(
                    vllm_bin,
                    model_config,
                    base_flags,
                    spec_for_cmd,
                    extra_flags=role.vllm_flags,
                )
                result["serve"].append((role.node, role.role or "", cmd))
            bench_node = project.nodes.get(
                case.deploy.nodes[0].node
            ) or project.nodes.get("local")
        else:
            nc = project.nodes.get(case.node) or project.nodes.get("local")
            vllm_bin = (nc.vllm_bin if nc else "vllm") or "vllm"
            mgr = VLLMServerManager(nc, base_flags=base_flags)
            if case.vllm_flags:
                mgr.base_flags.update(_normalize_keys(case.vllm_flags))
            cmd = mgr.build_command(model_config, spec_for_cmd)
            result["serve"].append((case.node, "", cmd))
            bench_node = nc

        host = base_flags.get("host", "0.0.0.0")
        port = int(base_flags.get("port", 8000))
        runner = self._make_preview_runner(
            case, bench_node, f"http://{host}:{port}", port
        )
        try:
            result["bench"] = runner.build_command_preview(
                case, model_config, dataset_config, spec_for_cmd
            )
        except Exception as exc:
            result["bench"] = [f"(bench preview unavailable: {exc})"]
        self._attach_prefix_warmup_preview(
            result, runner, case, model_config, dataset_config, spec_for_cmd
        )
        return result

    def _attach_prefix_warmup_preview(
        self,
        result: dict,
        runner,
        case: TestCase,
        model_config,
        dataset_config,
        spec_for_cmd,
    ) -> None:
        """For prefix_repeat cases, add the warmup-phase bench preview.

        The runner's main ``build_command_preview`` shows the main phase;
        the two-phase protocol also has a warmup bench (cache-filling) run
        before it. No-op for any other tool.
        """
        if not isinstance(runner, PrefixRepeatRunner):
            return
        result["prefix_repeat"] = True
        try:
            result["bench_warmup"] = runner.build_warmup_command_preview(
                case, model_config, dataset_config, spec_for_cmd
            )
        except Exception as exc:
            result["bench_warmup"] = [f"(warmup preview unavailable: {exc})"]

    # ------------------------------------------------------------------ #
    def _run_case_pd(self, project: Project, case: TestCase) -> TestCaseRecord:
        """PD disaggregation: spawn P/D vLLM instances + a proxy, bench it."""
        if case.model not in project.models:
            return self._fail_resolve(
                project, case, f"model '{case.model}' not defined in project"
            )
        model_config = project.models[case.model]
        if case.dataset and case.dataset not in project.datasets:
            return self._fail_resolve(
                project, case, f"dataset '{case.dataset}' not defined"
            )
        dataset_config = effective_dataset(project, case)
        spec_method = project.spec_methods.get(
            case.spec_method, SpecMethod(name=case.spec_method, method="none")
        )

        case_dir = os.path.join(self.run_dir, project.name, case.name)
        log_dir = os.path.join(case_dir, "logs")
        os.makedirs(case_dir, exist_ok=True)

        base_flags = self._merged_vllm_flags(project, case)
        server = PDDeploymentManager(
            project.nodes, case.deploy, base_flags, model_config, spec_method
        )
        # Report's 测试环境配置: one command per vLLM instance + the proxy
        # (the bench target) — labels mirror the --dry-run preview.
        serve_info = {"kind": "vllm", "reused": False, "commands": []}
        for inst in server.build_instances():
            serve_info["commands"].append(
                (
                    f"{inst['node']}/{inst['role']}/rank{inst['rank']}/"
                    f"port{inst['port']}",
                    inst["cmd"],
                )
            )
        proxy_nc, proxy_cmd = server.build_proxy_command()
        if proxy_cmd:
            serve_info["commands"].append(
                (f"proxy ({proxy_nc.name if proxy_nc else 'PD proxy'})", proxy_cmd)
            )
        # node label for the report
        labels = []
        for g in case.deploy.groups:
            labels.append(
                f"{g.role[0].upper()}:{'+'.join(p.node for p in g.placements)}"
            )
        node_label = " ".join(labels)

        server_log = ""
        serve_error: Optional[str] = None
        try:
            server_log = server.start(log_dir=log_dir)
        except Exception as exc:
            serve_error = str(exc)
            server.dump_log_tail(80)
            return self._record_case(
                project,
                case,
                node=self._fake_node(node_label),
                model_config=model_config,
                spec_method=spec_method,
                case_result=None,
                metrics=MetricSet(),
                serve_error=serve_error,
                server_log=server_log or "",
                case_dir=case_dir,
                serve_info=serve_info,
            )

        # bench the proxy
        proxy_node = server.proxy_node_config
        logger.info(
            "Running PD case: model=%s dataset=%s nodes=%s tool=%s spec=%s",
            model_config.name,
            dataset_config.name if dataset_config else "(none)",
            node_label,
            case.test_tool,
            spec_method.name,
        )
        try:
            case_result, tune = self._run_case_tool_with_tuning(
                case,
                model_config,
                dataset_config,
                spec_method,
                proxy_node,
                server.base_url,
                server.port,
                case_dir,
                (
                    "pd",
                    node_label,
                    model_config.path or model_config.name,
                    tuple(sorted(base_flags.items())),
                    spec_method.name,
                ),
            )
        finally:
            try:
                server.stop()
            except Exception as exc:
                logger.warning("server.stop() failed: %s", exc)

        prom_metrics = self._collect_prometheus(server, spec_method)
        tool_metrics = extract_metrics(case_result.raw)
        metrics = merge_metric_sets(tool_metrics, prom_metrics)
        if tune is not None and tune.best_rate is not None:
            metrics.set("tuned_request_rate", tune.best_rate)
        logger.info("Collected metrics for '%s': %s", case.name, metrics.as_dict())

        return self._record_case(
            project,
            case,
            node=self._fake_node(node_label),
            model_config=model_config,
            spec_method=spec_method,
            case_result=case_result,
            metrics=metrics,
            serve_error=None,
            server_log=server_log,
            case_dir=case_dir,
            serve_info=serve_info,
        )

    @staticmethod
    def _runner_api_kwargs(case: TestCase) -> dict:
        """Online-service endpoint info (``external_server.base_url`` /
        ``api_key``) for runner construction — empty for every
        veriflow-managed case and for host:port external servers."""
        ext = case.external_server
        if ext is None:
            return {}
        return {"api_base_url": ext.api_base_url, "api_key": ext.api_key}

    def _make_runner_with_url(self, case: TestCase, node, base_url: str, port: int):
        """Pick the runner class for a case's test tool (URL variant).

        Used for veriflow-managed servers, external pre-started servers,
        and dry-run previews.
        """
        tool = TestTool(case.test_tool)
        kw = self._runner_api_kwargs(case)
        if tool == TestTool.VLLM_BENCH:
            return VLLMBenchRunner(node, base_url, port, **kw)
        if tool == TestTool.LM_EVAL:
            return LMEvalRunner(node, base_url, port, **kw)
        if tool == TestTool.EVALSCOPE:
            return EvalScopeRunner(node, base_url, port, **kw)
        if tool == TestTool.EVALSCOPE_PERF:
            return EvalScopePerfRunner(node, base_url, port, **kw)
        if tool == TestTool.LONG_STABILITY:
            return LongStabilityRunner(node, base_url, port, **kw)
        if tool == TestTool.PREFIX_REPEAT:
            return PrefixRepeatRunner(node, base_url, port, **kw)
        if tool == TestTool.BADCASE:
            return BadCaseRunner(node, base_url, port, **kw)
        raise ValueError(f"unknown test_tool '{case.test_tool}'")

    def _make_preview_runner(self, case: TestCase, node, base_url: str, port: int):
        """Pick the runner used for ``--dry-run`` bench previews.

        Dispatches on the case's test tool so a dry run prints the *actual*
        tool command (e.g. ``lm_eval`` rather than ``vllm bench``).
        """
        tool = TestTool(case.test_tool)
        kw = self._runner_api_kwargs(case)
        if tool == TestTool.LM_EVAL:
            return LMEvalRunner(node, base_url, port, **kw)
        if tool == TestTool.EVALSCOPE:
            return EvalScopeRunner(node, base_url, port, **kw)
        if tool == TestTool.EVALSCOPE_PERF:
            return EvalScopePerfRunner(node, base_url, port, **kw)
        if tool == TestTool.PREFIX_REPEAT:
            return PrefixRepeatRunner(node, base_url, port, **kw)
        if tool == TestTool.BADCASE:
            return BadCaseRunner(node, base_url, port, **kw)
        # vllm_bench (and long_stability, which wraps it)
        return VLLMBenchRunner(node, base_url, port, **kw)

    def _collect_prometheus(
        self, server: VLLMServerManager, spec_method: SpecMethod
    ) -> MetricSet:
        if spec_method.method == "none":
            return MetricSet()
        try:
            ms = PrometheusCollector(server.base_url).collect_spec_metrics()
            if ms.metrics:
                logger.info("Prometheus spec metrics: %s", ms.as_dict())
            return ms
        except Exception as exc:
            logger.warning("Prometheus collection failed: %s", exc)
            return MetricSet()

    # ------------------------------------------------------------------ #
    def _record_case(
        self,
        project,
        case,
        node,
        model_config,
        spec_method,
        case_result,
        metrics,
        serve_error,
        server_log,
        case_dir,
        serve_info: Optional[dict] = None,
    ):
        import json

        if case_result is None:
            case_result = CaseResult(
                case_name=case.name,
                tool=case.test_tool,
                error=f"Server failed to start: {serve_error}",
            )
        elif serve_error:
            if not case_result.error:
                case_result.error = serve_error

        verdict = evaluate_criteria(case.criteria, metrics, case_result.error)

        # persist case result json
        case_result_path = os.path.join(case_dir, "case_result.json")
        logger.info("Writing case result: %s", case_result_path)
        with open(case_result_path, "w", encoding="utf-8") as f:
            json.dump(
                {
                    "test_case": case.name,
                    "tool": case.test_tool,
                    "dataset": case.dataset,
                    "raw": case_result.raw,
                    "error": case_result.error,
                    "metrics": metrics.as_dict(),
                    "verdict": verdict.as_dict(),
                },
                f,
                indent=2,
                ensure_ascii=False,
            )

        # request-rate tuning outcome (set by _attach_rate_tune), if any
        raw = case_result.raw if isinstance(case_result.raw, dict) else {}

        # evalscope text-quality scan (乱码/重复/火星文) — report-only
        text_quality = raw.get("text_quality")

        # badcase regression detail (test_tool: badcase) — the per-badcase
        # curl commands / response excerpts / failure reasons, lifted onto
        # the TestCaseRecord for the report's badcase 章节. Report-only: it
        # never feeds the PASS/FAIL verdict (the aggregate pass_rate does).
        badcase = raw.get("badcase") if isinstance(raw.get("badcase"), dict) else None

        # prefix-repeat outcome (set by PrefixRepeatRunner), if any
        prefix_summary = None
        if isinstance(raw.get("_prefix"), dict):
            pfx = raw["_prefix"]
            prefix_summary = {
                "repeat_rate": pfx.get("repeat_rate"),
                "input_len": pfx.get("input_len"),
                "input_len_range": pfx.get("input_len_range"),
                "output_len": pfx.get("output_len"),
                "prefix_num": pfx.get("prefix_num"),
                "dp": pfx.get("dp"),
                "warmup_hit_rate": (pfx.get("warmup_hit") or {}).get("hit_rate"),
                "main_hit_rate": (pfx.get("main_hit") or {}).get("hit_rate"),
            }

        # Cache-hierarchy hit rates (set by _attach_cache_hierarchy) —
        # the four per-case 命中率 (HBM / 外部 / DRAM / SSD). None when the
        # server exposes no /metrics or no connector tier was active (the
        # report then renders '-'). Absent when the tool never ran (server
        # failed to start / tuning failed before the test) -> None likewise.
        cache_hierarchy = (
            raw.get("_cache_hierarchy")
            if isinstance(raw.get("_cache_hierarchy"), dict)
            else None
        )

        # 测试数据量: completed vs configured counts from the tool's raw
        # output (planned-only when the run never produced raw)
        ds = effective_dataset(project, case)
        data_count, data_count_planned, data_count_note = _data_counts(case, ds, raw)

        # Mooncake master (project-level `mooncake_master:` block): stamp it
        # on the serve info so the report's chapter 2 renders the DRAM/SSD
        # hit-rate collection source (the same role metrics_prefillers plays
        # for PD external servers). The serve info is a fresh per-case dict,
        # so setdefault is only a guard against future callers reusing one.
        if serve_info is not None and project.mooncake_master is not None:
            serve_info.setdefault(
                "metrics_mooncake_master",
                [project.mooncake_master.host, project.mooncake_master.port],
            )

        return TestCaseRecord(
            project=project.name,
            case_name=case.name,
            model=case.model,
            node=node.name,
            test_tool=case.test_tool,
            dataset=case.dataset,
            concurrency=case.display_concurrency(ds),
            result=case_result,
            verdict=verdict,
            metrics=metrics.as_dict(),
            server_log=server_log,
            data_count=data_count,
            data_count_planned=data_count_planned,
            data_count_note=data_count_note,
            request_rate=raw.get("_request_rate"),
            request_rate_note=raw.get("_request_rate_note", ""),
            prefix_summary=prefix_summary,
            cache_hierarchy=cache_hierarchy,
            text_quality=text_quality,
            badcase=badcase,
            serve=serve_info,
            tool_commands=list(getattr(case_result, "commands", None) or []),
        )

    def _fail_resolve(self, project, case, reason) -> TestCaseRecord:
        """Config-resolution failure: no server started, automatic FAIL."""
        logger.error("Test case '%s' config resolution failed: %s", case.name, reason)
        sr = CaseResult(
            case_name=case.name,
            tool=case.test_tool,
            error=f"Config resolution error: {reason}",
        )
        verdict = evaluate_criteria(case.criteria, MetricSet(), sr.error)
        # config never resolved / run crashed: no raw output, so only the
        # configured count is known (actual=None)
        ds = effective_dataset(project, case)
        data_count, data_count_planned, data_count_note = _data_counts(case, ds, {})
        return TestCaseRecord(
            project=project.name,
            case_name=case.name,
            model=case.model,
            node=case.node,
            test_tool=case.test_tool,
            dataset=case.dataset,
            concurrency=case.display_concurrency(ds),
            result=sr,
            verdict=verdict,
            metrics={},
            server_log="",
            data_count=data_count,
            data_count_planned=data_count_planned,
            data_count_note=data_count_note,
        )

    def _record_crash(self, project, case, msg) -> TestCaseRecord:
        logger.error("Test case '%s' orchestrator crash: %s", case.name, msg)
        sr = CaseResult(
            case_name=case.name, tool=case.test_tool, error=f"Orchestrator crash: {msg}"
        )
        verdict = evaluate_criteria(case.criteria, MetricSet(), sr.error)
        # config never resolved / run crashed: no raw output, so only the
        # configured count is known (actual=None)
        ds = effective_dataset(project, case)
        data_count, data_count_planned, data_count_note = _data_counts(case, ds, {})
        return TestCaseRecord(
            project=project.name,
            case_name=case.name,
            model=case.model,
            node=case.node,
            test_tool=case.test_tool,
            dataset=case.dataset,
            concurrency=case.display_concurrency(ds),
            result=sr,
            verdict=verdict,
            metrics={},
            server_log="",
            data_count=data_count,
            data_count_planned=data_count_planned,
            data_count_note=data_count_note,
        )
