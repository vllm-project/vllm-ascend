"""Veriflow command-line interface."""
from __future__ import annotations

import argparse
import logging
import os
import sys
from typing import Optional

from veriflow.config import Project, load_config
from veriflow.dataset_store import (default_repo_id, ensure_raw_dataset,
                                    raw_store_task_of)
from veriflow.nodes import _fmt_size
from veriflow.orchestrator import VeriflowOrchestrator, VeriflowStartupError
from veriflow.report import ReportGenerator
from veriflow.request_rate_tuner import (
    DEFAULT_REQUEST_RATE,
    FULL_SCALE_INTERVAL_THRESHOLD,
    PROBE_DURATION_FACTOR,
    PROBE_MAX_NUM_PROMPTS,
    PROBE_NUM_PROMPTS,
    RATE_INTERVAL_THRESHOLD,
)

logger = logging.getLogger(__name__)

# Default project config — keep one project per file under config/, and pick
# which project to run by naming the file (or its stem) on the command line.
DEFAULT_CONFIG = "config/project1.yaml"
CONFIG_DIR = "config"


def resolve_config_path(value: str) -> str:
    """Resolve a --config value to a concrete file path.

    Accepts, in order of preference:
      * an existing file path (``config/project1.yaml`` or ``/abs/x.yaml``),
      * a bare project name → ``config/<name>.yaml`` (``project1``),
      * a name under config/ → ``config/<name>``.
    Falls back to the input verbatim (so the caller surfaces a clear
    "not found" error) when nothing matches.
    """
    if not value:
        return value
    if os.path.isfile(value):
        return value
    cand = os.path.join(CONFIG_DIR, f"{value}.yaml")
    if os.path.isfile(cand):
        return cand
    cand = os.path.join(CONFIG_DIR, f"{value}.yml")
    if os.path.isfile(cand):
        return cand
    cand = os.path.join(CONFIG_DIR, value)
    if os.path.isfile(cand):
        return cand
    return value


def list_available_configs() -> list[str]:
    """Project configs available under config/ (stems), for --list-configs."""
    out = []
    if os.path.isdir(CONFIG_DIR):
        for fn in sorted(os.listdir(CONFIG_DIR)):
            if fn.endswith((".yaml", ".yml")):
                out.append(os.path.join(CONFIG_DIR, fn))
    return out


# ---------------------------------------------------------------------- #
# --download-dataset: pre-fetch raw datasets (offline/air-gapped prep)
# ---------------------------------------------------------------------- #
def _collect_download_tasks(
        projects: list[Project]) -> tuple[dict[str, Optional[str]], dict[str, str]]:
    """Map a project's *test cases* to raw-store tasks.

    Returns ``(task -> repo_id_or_None, dataset_name -> task)``. Only
    datasets actually used by ``evalscope`` / ``evalscope_perf`` /
    ``prefix_repeat`` test cases are considered (dataset-level enumeration
    would mistake vllm_bench's ``dataset_name`` — random/spec_bench/custom —
    for an evalscope task). The repo id is the dataset's
    ``modelscope_dataset_id`` when it holds a remote id; a dataset whose
    ``modelscope_dataset_id`` is an existing local path is used as-is at run
    time, so it contributes no download task.
    """
    tasks: dict[str, Optional[str]] = {}
    by_name: dict[str, str] = {}
    for project in projects:
        for case in project.test_cases:
            ds = project.datasets.get(case.dataset)
            if ds is None:
                continue
            raw = (ds.modelscope_dataset_id or "").strip()
            explicit_local = bool(raw) and os.path.exists(raw)
            repo = raw if (raw and not explicit_local) else None
            if case.test_tool == "evalscope" and not explicit_local:
                # evalscope accuracy case defines the task (and repo id)
                task = ds.dataset_name or ds.name
                tasks[task] = repo
                by_name[case.dataset] = task
            elif case.test_tool in ("evalscope_perf", "prefix_repeat"):
                # both consume their corpus via resolve_perf_corpus, which
                # auto-downloads a missing raw-store dir at run time —
                # pre-fetching it here is exactly what `all` is for.
                # Corpus pointing at a raw-store dir: datasets/<task>
                ref = raw_store_task_of(ds.dataset_path or ds.local_path or "")
                if ref:
                    # keep a repo id registered by an accuracy case for the
                    # same task; map the dataset name either way
                    tasks.setdefault(ref, repo)
                    by_name[case.dataset] = ref
    return tasks, by_name


def _store_stats(path: str) -> tuple[int, int]:
    """(file_count, total_size) of everything under a raw-store dir."""
    files = 0
    size = 0
    for _root, _dirs, names in os.walk(path):
        for f in names:
            files += 1
            try:
                size += os.path.getsize(os.path.join(_root, f))
            except OSError:
                pass
    return files, size


def _download_datasets_cmd(projects: list[Project], value: str,
                           force: bool) -> int:
    """Pre-fetch raw dataset stores into ``datasets/<task>/`` and exit.

    The run-time resolution picks a pre-seeded store up as-is (step 3) with
    zero network, so after this command the whole project dir can be
    copied to an air-gapped machine.
    """
    tasks, by_name = _collect_download_tasks(projects)

    if value.strip().lower() == "all":
        wanted: dict[str, Optional[str]] = dict(tasks)
        if not wanted:
            logger.error("No evalscope/perf datasets referenced by this "
                         "project config — nothing to download.")
            return 2
    else:
        wanted = {}
        for name in value.split(","):
            name = name.strip()
            if not name:
                continue
            # accept a config dataset name or a bare evalscope task name
            task = by_name.get(name, name)
            wanted[task] = tasks.get(task)
        if not wanted:
            logger.error("No dataset names in --download-dataset value: %r",
                         value)
            return 2

    ready: list[str] = []
    failed: list[str] = []
    for task, repo in sorted(wanted.items()):
        if force and repo is None and default_repo_id(task) is None:
            logger.error("[download] %s: --force needs a repo id (dataset "
                         "modelscope_dataset_id or registry default) but none "
                         "is known — leaving the existing store untouched",
                         task)
            failed.append(task)
            continue
        path, note = ensure_raw_dataset(task, repo_id=repo, download=True,
                                        force=force)
        if path:
            files, size = _store_stats(path)
            logger.info("[download] %s: %s — %d files, %s",
                        task, note, files, _fmt_size(size))
            ready.append(task)
        else:
            logger.error("[download] %s: FAILED — %s", task, note)
            failed.append(task)

    logger.info("[download] %d/%d dataset store(s) ready%s",
                len(ready), len(wanted),
                f" (failed: {', '.join(failed)})" if failed else "")
    if ready:
        logger.info("[download] Offline: copy the project dir (including "
                    "datasets/) to the air-gapped machine — pre-seeded "
                    "datasets/<task>/ is picked up at run time with zero "
                    "network.")
    return 0 if not failed else 2


def parse_args(argv=None):
    p = argparse.ArgumentParser(
        prog="veriflow",
        description="Veriflow — LLM serving verification flow "
                    "(serve → test → check acceptance criteria → report). "
                    "One config file per project; pick the project by naming "
                    "the file (or its stem), e.g. -c project1.",
    )
    p.add_argument("--config", "-c", default=DEFAULT_CONFIG,
                   help="Project config file or project name "
                        "(default: %(default)s). 'project1' resolves to "
                        "config/project1.yaml. Keep multiple projects under "
                        "config/ and switch via this flag.")
    p.add_argument("--project", "-p", default=None,
                   help="Run only this project (default: the project in the config)")
    p.add_argument("--test-case", dest="test_case", default=None,
                   help="Run only this test case (comma-separated names run "
                        "several; within selected project)")
    p.add_argument("--results-dir", default=None,
                   help="Override results root directory")
    p.add_argument("--limit", type=int, default=None,
                   help="Fill the unified `limit` field: evalscope/lm_eval "
                        "--limit, vllm bench --num-prompts, evalscope perf "
                        "--number fallback (explicit per-tool args win)")
    p.add_argument("--list", action="store_true",
                   help="List the project's models/datasets/test cases, then exit")
    p.add_argument("--list-configs", action="store_true",
                   help="List available project config files under config/, then exit")
    p.add_argument("--dry-run", action="store_true",
                   help="Build and print the per-node `vllm serve` + bench "
                        "commands for each selected test case, then exit. "
                        "No servers are started and no SSH is used — use to "
                        "preview/verify the exact deploy commands.")
    p.add_argument("--download-dataset", dest="download_dataset", default=None,
                   help="Download raw dataset(s) into datasets/<task>/ and "
                        "exit — accepts comma-separated evalscope task "
                        "names or config dataset names, or 'all' for every "
                        "dataset the project references. Use to pre-fetch "
                        "datasets on an online machine before copying the "
                        "project to an offline (air-gapped) one.")
    p.add_argument("--force", action="store_true",
                   help="With --download-dataset: replace an existing "
                        "datasets/<task>/ store instead of keeping it")
    p.add_argument("--cleanup", action="store_true",
                   help="At startup of a vllm-managed project, kill stale "
                        "vllm/sglang serve processes and clear the torch AOT "
                        "compile cache on the served node(s). WITHOUT "
                        "--cleanup (the default) stale processes are only "
                        "DETECTED: if any are found the run aborts (exit 2) "
                        "telling you to rerun with --cleanup. No effect on "
                        "external_server projects (they manage no serve "
                        "processes — those do a connectivity probe instead).")
    p.add_argument("-v", "--verbose", action="count", default=0,
                   help="Increase logging verbosity (-v, -vv)")
    return p.parse_args(argv)


def setup_logging(verbosity: int, log_file: str):
    # Default to INFO so progress messages are visible without -v.
    # -v  -> DEBUG; -vv -> DEBUG (still capped).
    level = logging.INFO - 10 * verbosity
    level = max(level, logging.DEBUG)
    logging.basicConfig(
        level=level,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
        handlers=[
            logging.StreamHandler(sys.stdout),
            logging.FileHandler(log_file),
        ],
        force=True,
    )


def main(argv=None) -> int:
    args = parse_args(argv)

    results_root = args.results_dir or "results"
    os.makedirs(results_root, exist_ok=True)
    log_file = os.path.join(results_root, "veriflow.log")
    setup_logging(args.verbose, log_file)

    # List available project configs without loading anything.
    if args.list_configs:
        configs = list_available_configs()
        if not configs:
            print("(no project configs found under config/)")
        for path in configs:
            print(path)
        return 0

    # Resolve --config: a bare project name (e.g. 'project1') maps to
    # config/<name>.yaml, so config/ can hold many project files.
    config_path = resolve_config_path(args.config)
    if not os.path.exists(config_path):
        logger.error("Config file not found: %s (resolved from %s)",
                     config_path, args.config)
        return 2
    if config_path != args.config:
        logger.info("Resolved project config: %s -> %s", args.config, config_path)

    try:
        config = load_config(config_path)
    except (ValueError, FileNotFoundError) as exc:
        # A config error (engine mutual exclusivity, case/engine mismatch,
        # unknown block, missing required field) should surface as a clean
        # one-line error and a non-zero exit — not a traceback.
        logger.error("Config load failed for '%s': %s", config_path, exc)
        return 2
    if args.results_dir:
        logger.info("Overriding results_dir: %s", args.results_dir)
        config.results_dir = args.results_dir

    if args.list:
        for p in config.projects:
            print(f"[{p.name}] {p.description}")
            print(f"  config:   {config_path}")
            print(f"  models:   {', '.join(p.models) or '(none)'}")
            print(f"  datasets: {', '.join(p.datasets) or '(none)'}")
            print(f"  nodes:    {', '.join(p.nodes) or '(none)'}")
            print(f"  test cases ({len(p.test_cases)}):")
            for i, c in enumerate(p.test_cases, 1):
                node_desc = (f"external({c.external_server})"
                             if c.external_server else c.node)
                rate_desc = (f", rate={c.request_rate}"
                             if c.request_rate is not None else "")
                prefix_desc = (f", prefix={c.prefix}" if c.prefix else "")
                print(f"    {i}. {c.name}  ({c.test_tool}, {c.model}/{c.dataset}, "
                      f"node={node_desc}, spec={c.spec_method}{rate_desc}"
                      f"{prefix_desc}, {len(c.criteria)} criteria)")
        return 0

    # select project (one config = one project; --project is optional verification)
    projects = config.projects
    if args.project:
        projects = [p for p in config.projects if p.name == args.project]
        if not projects:
            logger.error("No project named '%s' in config", args.project)
            return 2
        logger.info("Selected project: %s", args.project)

    # pre-fetch raw datasets and exit (offline/air-gapped preparation)
    if args.download_dataset:
        return _download_datasets_cmd(projects, args.download_dataset,
                                      force=args.force)

    # filter test case if requested (comma-separated names allowed)
    if args.test_case:
        wanted = {n.strip() for n in args.test_case.split(",") if n.strip()}
        logger.info("Filtering to test case(s): %s", ", ".join(sorted(wanted)))
        for p in projects:
            p.test_cases = [c for c in p.test_cases if c.name in wanted]
        projects = [p for p in projects if p.test_cases]
        if not projects:
            logger.error("No test case named '%s'", args.test_case)
            return 2

    # apply --limit override: fills the unified `limit` field (the one
    # mapped fallback each tool reads; explicit per-tool args still win).
    if args.limit is not None:
        logger.info("Applying --limit override: %d", args.limit)
        for p in projects:
            for c in p.test_cases:
                c.limit = c.limit if c.limit is not None else args.limit

    # --dry-run: build & print commands, no launch.
    if args.dry_run:
        import shlex
        orch = VeriflowOrchestrator(config, results_root=config.results_dir,
                                    cleanup=args.cleanup)
        for project in projects:
            for case in project.test_cases:
                print(f"\n# project={project.name} test_case={case.name} "
                      f"tool={case.test_tool} spec={case.spec_method}")
                d = orch.dry_run_case(project, case)
                if d.get("error"):
                    print(f"  # ERROR: {d['error']}")
                    continue
                if d.get("external"):
                    e = d["external"]
                    if e.get("online"):
                        print(f"  # external online service: {e['base_url']} "
                              f"(model={e['model'] or '(server default)'}"
                              f"{', API_KEY configured' if e.get('auth') else ''}"
                              f") — veriflow will NOT launch or stop it; "
                              f"readiness probe GET {e['probe']}")
                    else:
                        print(f"  # external server (pre-started manually — "
                              f"veriflow will NOT launch or stop it): "
                              f"http://{e['host']}:{e['port']}")
                if d.get("rate_tune"):
                    print(f"  # request_rate: tune_max — veriflow first "
                          f"probe-tunes the max rate (start "
                          f"{DEFAULT_REQUEST_RATE}/s; each probe's prompt "
                          f"count is sized adaptively to sustain the load "
                          f"for ~{PROBE_DURATION_FACTOR}×service_time (the "
                          f"MIN E2EL seen so far, NOT the most-recent — an "
                          f"overloaded probe's queue-inflated E2EL must not "
                          f"explode the next probe's count), floored at "
                          f"{PROBE_NUM_PROMPTS} and capped at "
                          f"{PROBE_MAX_NUM_PROMPTS} so a high-capacity "
                          f"server's queue actually builds — the first "
                          f"probe uses the {PROBE_NUM_PROMPTS}-prompt floor "
                          f"since no prior E2EL exists yet; once the "
                          f"bracket narrows below "
                          f"{FULL_SCALE_INTERVAL_THRESHOLD}, confirmation "
                          f"switches to the case's real prompt count, "
                          f"refining until the bracket < "
                          f"{RATE_INTERVAL_THRESHOLD}), then runs the "
                          f"final test at the tuned rate (the bench "
                          f"preview below shows the start rate as a "
                          f"placeholder)")
                for node_name, role, cmd in d.get("serve", []):
                    tag = f" [{role}]" if role else ""
                    print(f"  # serve node={node_name}{tag}")
                    print("  " + " ".join(shlex.quote(c) for c in cmd))
                # per-instance env (e.g. ASCEND_RT_VISIBLE_DEVICES) for PD deploys
                env_map = d.get("env")
                if env_map:
                    print("  # env (per instance)")
                    for k, ev in env_map.items():
                        evs = " ".join(f"{ek}={ev[ek]}" for ek in ev)
                        print(f"  #   {k}: {evs}")
                if d.get("proxy"):
                    px_node, px_cmd = d["proxy"]
                    print(f"  # proxy node={px_node}")
                    print("  " + " ".join(shlex.quote(c) for c in px_cmd))
                if d.get("prefix_repeat"):
                    print(f"  # prefix_repeat: two-phase — phase 1 sends the "
                          f"warmup file (dp×prefix_num prefix rows, "
                          f"--output-len 1) to fill the prefix cache, phase 2 "
                          f"runs the real bench; prefix-cache hit rates are "
                          f"measured from the server's /metrics deltas "
                          f"(warmup = (dp-1)/dp — each prefix's 1st copy is "
                          f"cold; main ≈ repeat_rate)")
                    if d.get("bench_warmup"):
                        print(f"  # bench (phase 1: prefix warmup)")
                        print("  " + " ".join(shlex.quote(c)
                                              for c in d["bench_warmup"]))
                if d.get("bench"):
                    print(f"  # bench")
                    print("  " + " ".join(shlex.quote(c) for c in d["bench"]))
        return 0

    logger.info("Starting Veriflow run for project(s): %s",
                ", ".join(p.name for p in projects))
    # run_veriflow.sh's EXIT trap kills leftover serve processes; when this
    # run targets externally (manually) started servers, signal it to keep
    # its hands off them via the marker file it exported.
    marker = os.environ.get("VF_EXTERNAL_MARKER", "")
    if marker and any(c.external_server is not None
                      for p in projects for c in p.test_cases):
        try:
            with open(marker, "w") as f:
                f.write("external-server run\n")
            logger.info("External-server test case(s) present — serve "
                        "processes will NOT be killed on exit")
        except OSError as exc:
            logger.warning("Could not write external-server marker %s: %s",
                           marker, exc)
    # Total cases this run plans to execute — powers the progress marker on
    # the reports (rewritten after every completed case, so an interrupted
    # run still leaves a progress snapshot on disk).
    planned_total = sum(len(p.test_cases) for p in projects)
    orch = VeriflowOrchestrator(config, results_root=config.results_dir,
                                planned_total=planned_total,
                                cleanup=args.cleanup)
    interrupted = False
    startup_failed = False
    try:
        for project in projects:
            orch.run_project(project)
    except KeyboardInterrupt:
        # Ctrl-C mid-run: the per-case interim reports already hold the
        # progress; still write a final report so the on-disk snapshot is
        # fresh, then exit non-zero (the run did not complete).
        interrupted = True
        logger.warning("Run interrupted (Ctrl-C) — writing report for the "
                       "%d/%d completed case(s)", len(orch.records),
                       planned_total)
    except VeriflowStartupError as exc:
        # A pre-launch protective check failed (stale serve processes
        # without --cleanup, or an external server unreachable at startup).
        # No test case executed → no records → no report. Abort cleanly
        # with a non-zero exit so CI / agent loops detect it.
        startup_failed = True
        logger.error("Startup check failed — run aborted (no test cases "
                     "executed): %s", exc)

    if not startup_failed:
        report = ReportGenerator(orch.records, output_dir=orch.run_dir,
                                 run_id=orch.run_id,
                                 planned_total=planned_total,
                                 env_config=config.env)
        report_path = report.generate()

        passed = sum(1 for r in orch.records if r.verdict.passed)
        failed = len(orch.records) - passed
        logger.info("=" * 60)
        logger.info("Veriflow run complete: %d passed, %d failed",
                    passed, failed)
        logger.info("Report: %s", report_path)
        logger.info("=" * 60)

    if startup_failed:
        return 2
    if interrupted:
        logger.warning("Run was interrupted — the report covers only the "
                       "completed case(s)")
        return 130   # 128 + SIGINT: the run did not complete
    # exit non-zero if any test case failed — useful for CI / agent loops
    passed = sum(1 for r in orch.records if r.verdict.passed)
    failed = len(orch.records) - passed
    return 0 if failed == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
