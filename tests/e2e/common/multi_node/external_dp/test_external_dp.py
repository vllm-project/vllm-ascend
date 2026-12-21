import logging
import os
import subprocess
import sys
import threading
import time
from collections.abc import Callable
from contextlib import contextmanager
from pathlib import Path
from typing import Any

from tests.e2e.common.multi_node.external_dp.external_dp_config import (
    ExternalDPConfig,
    ExternalDPConfigLoader,
    RankInfo,
    RankResolver,
    resolve_current_node_index,
)
from tests.e2e.common.multi_node.external_dp.runtime import (
    ExternalDPProxyLauncher,
    ExternalDPServerManager,
    build_all_server_commands,
    create_kv_pool_manager,
    format_http_status,
    master_rank_health_url,
    profile_instance_for_rank,
    proxy_server_health_url,
    wait_master_rank_stopped,
    wait_ranks_ready,
)
from tests.e2e.common.multi_node.external_dp.utils import (
    collect_logs,
    write_benchmark_results_json,
)
from tests.e2e.common.multi_node.utils import ProxyServer
from tests.e2e.common.spec_decode import (
    extract_flag_value,
    get_speculative_num_tokens,
    make_chat_warmup_fn,
    select_acceptance_case,
)
from tools.aisbench import run_aisbench_cases
from tools.profiling.capture import ProfileSpec, ServeManifest, profile_root

logging.basicConfig(
    level=logging.INFO,
    format="[%(asctime)s] [%(levelname)s] %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger(__name__)

DEFAULT_LOG_ROOT = Path("/tmp/external_dp_logs")


def _install_special_dependencies(config: ExternalDPConfig) -> None:
    for package, version in config.special_dependencies.items():
        command = [
            sys.executable,
            "-m",
            "pip",
            "install",
            f"{package}=={version}",
        ]
        subprocess.call(command)


@contextmanager
def _heartbeat(
    task_name: str,
    *,
    interval: int = 30,
    status_fn: Callable[[], str] | None = None,
):
    start_time = time.monotonic()
    stop_event = threading.Event()

    def report_progress() -> None:
        while not stop_event.wait(interval):
            elapsed = int(time.monotonic() - start_time)
            status = ""
            if status_fn is not None:
                try:
                    status = f" {status_fn()}"
                except Exception as exc:  # pragma: no cover - diagnostic only
                    status = f" status_error={exc!r}"
            logger.info("%s still running: elapsed=%ds%s", task_name, elapsed, status)

    logger.info("%s started", task_name)
    thread = threading.Thread(target=report_progress, daemon=True)
    thread.start()
    try:
        yield
    finally:
        stop_event.set()
        thread.join(timeout=1)
        elapsed = int(time.monotonic() - start_time)
        logger.info("%s finished: elapsed=%ds", task_name, elapsed)


def _format_benchmark_cases(config: ExternalDPConfig) -> str:
    names = [str(case.get("benchmark_name", "<unnamed>")) for case in config.benchmark_cases]
    return ", ".join(names) if names else "<none>"


def _archive_rank_logs(log_root: Path, current_node_index: int) -> None:
    log_prefix = os.environ.get("LOG_PREFIX")
    if not log_prefix:
        return
    node_log_dir = log_root / f"node-{current_node_index}"
    output_tar = Path(log_prefix) / f"node_{current_node_index}_external_dp_logs.tar.gz"
    collect_logs(node_log_dir, output_tar)


def _get_first_server_cmd(config: ExternalDPConfig, ranks: list[RankInfo], all_commands: list) -> list[str]:
    if all_commands:
        return all_commands[0].cmd
    return []


def _decode_server_cmd(config: ExternalDPConfig, ranks: list[RankInfo], all_commands: list) -> list[str]:
    """Return the first decoder rank command, which owns the draft position count."""
    for rank, command in zip(ranks, all_commands):
        if rank.role == "decoder":
            return command.cmd
    return _get_first_server_cmd(config, ranks, all_commands)


def _speculative_num_tokens(config: ExternalDPConfig, ranks: list[RankInfo], all_commands: list) -> int:
    """Return the draft position count derived from the decode-side configuration."""
    return get_speculative_num_tokens(_decode_server_cmd(config, ranks, all_commands))


def _acceptance_case_index(config: ExternalDPConfig) -> int | None:
    """Return the accuracy benchmark index that owns the acceptance sampling window."""
    cases = [(str(case.get("benchmark_name")), case) for case in config.benchmark_cases]
    return select_acceptance_case(cases, config.acceptance_rate.get("benchmark"))


def _build_external_dp_servers(
    config: ExternalDPConfig, ranks: list[RankInfo]
) -> tuple[ProxyServer, ProxyServer, list[ProxyServer]]:
    completion_server = ProxyServer(config.routing.proxy_host, config.routing.proxy_port)

    if config.is_disaggregated_prefill:
        prefill_ranks = [r for r in ranks if r.role == "prefiller"]
        decode_ranks = [r for r in ranks if r.role == "decoder"]
        tokenize_server = ProxyServer(prefill_ranks[0].host, prefill_ranks[0].port)
        metrics_servers = [ProxyServer(rank.host, rank.port) for rank in decode_ranks]
    else:
        tokenize_server = completion_server
        metrics_servers = [completion_server]

    return completion_server, tokenize_server, metrics_servers


def _run_chat_completion_ext(
    config: ExternalDPConfig,
    completion_server: ProxyServer,
    tokenize_server: ProxyServer,
    first_server_cmd: list[str],
) -> None:
    from tools.send_request import resolve_prompt, send_v1_chat_completions

    prompts = config.chat_prompts or ["Hello!"]
    expected = config.expected_response or {}

    max_model_len_str = extract_flag_value(first_server_cmd, "--max-model-len")
    max_model_len = int(max_model_len_str) if max_model_len_str else None

    if isinstance(config.api_keyword_args, list):
        api_args_list = config.api_keyword_args
        if len(api_args_list) != len(prompts):
            raise ValueError(f"""
api_keyword_args list length ({len(api_args_list)}) must match prompts length ({len(prompts)})""")
    else:
        api_args_list = [config.api_keyword_args] * len(prompts)

    if isinstance(expected.get("per_prompt"), list):
        expected_list = expected["per_prompt"]
    else:
        expected_list = [expected] * len(prompts)

    for prompt_raw, api_args, exp in zip(prompts, api_args_list, expected_list):
        prompt, actual_prompt_tokens = resolve_prompt(tokenize_server, prompt_raw, use_chat=True)
        if actual_prompt_tokens is not None:
            exp = dict(exp) if exp else {}
            exp.setdefault("prompt_tokens", actual_prompt_tokens)
        send_v1_chat_completions(
            prompt,
            model=config.model,
            server=completion_server,
            request_args=api_args,
            expected=exp,
            max_model_len=max_model_len,
        )


def _run_aisbench_group_ext(
    config: ExternalDPConfig,
    cases: list[dict[str, Any]],
    task_name: str,
) -> list[Any]:
    """Run a subset of AISBench cases through the external DP proxy."""
    if not cases:
        return []
    with _heartbeat(
        task_name,
        status_fn=lambda: format_http_status("proxy", proxy_server_health_url(config)),
    ):
        return run_aisbench_cases(
            model=config.model,
            port=config.routing.proxy_port,
            aisbench_cases=cases,
            host_ip=config.routing.proxy_host,
        )


def _run_benchmarks_with_acceptance_window_ext(
    config: ExternalDPConfig,
    ranks: list[RankInfo],
    all_commands: list,
    completion_server: ProxyServer,
    metrics_servers: list[ProxyServer],
) -> None:
    """Sample draft counters around one accuracy benchmark and validate every position."""
    from tools.spec_decode_metrics import capture_baseline, measure_acceptance_rate, validate_acceptance_rates

    cases = config.benchmark_cases
    bound_index = _acceptance_case_index(config)
    baseline_val = config.acceptance_rate.get("baseline")
    tolerance = float(config.acceptance_rate.get("tolerance", 0.05))
    num_speculative_tokens = _speculative_num_tokens(config, ranks, all_commands)
    logger.info(
        "spec-decode sampling: benchmark=%s mode=external-dp-decoder-only positions=%s endpoints=%s "
        "baseline_positions=%s tolerance=%s",
        config.acceptance_rate.get("benchmark"),
        num_speculative_tokens,
        [f"{endpoint.host}:{endpoint.port}" for endpoint in metrics_servers],
        len(baseline_val) if isinstance(baseline_val, list) else 1,
        tolerance,
    )

    warmup_fn = make_chat_warmup_fn(completion_server.url_for("v1", "chat", "completions"), config.model)

    def write_results(results: list[Any]) -> None:
        write_benchmark_results_json(
            config=config,
            ranks=ranks,
            commands=all_commands,
            results=results,
        )

    results: list[Any] = [""] * len(cases)
    errors: list[Exception] = []

    # Unbound configs keep the legacy whole-session sampling window.
    if bound_index is None:
        spec_baseline = None
        try:
            logger.info("Capturing spec_decode baseline")
            spec_baseline = capture_baseline(metrics_servers, num_speculative_tokens, warmup_fn)
        except Exception as e:
            errors.append(e)
            logger.error("Failed to capture spec decode baseline: %s", e)

        try:
            results = _run_aisbench_group_ext(config, cases, "Running AISBench")
        except Exception as e:
            errors.append(e)
            logger.error("AISBench run failed: %s", e)
            results = ["" for _ in cases]
        write_results(results)

        if spec_baseline is not None and baseline_val is not None:
            try:
                _, all_rates = measure_acceptance_rate(metrics_servers, num_speculative_tokens, spec_baseline)
                validate_acceptance_rates(all_rates, baseline_val, tolerance)
            except Exception as e:
                errors.append(e)
                logger.error("Spec decode acceptance rate validation failed: %s", e)

        if errors:
            raise errors[0]
        return

    if baseline_val is None:
        logger.warning("acceptance_rate.baseline not set in config, skipping validation")
        write_results(_run_aisbench_group_ext(config, cases, "Running AISBench"))
        return

    def run_group(start_index: int, group: list[dict[str, Any]], task_name: str) -> None:
        try:
            group_results = _run_aisbench_group_ext(config, group, task_name)
        except Exception as e:
            errors.append(e)
            logger.error("Benchmark group starting at %d failed: %s", start_index, e)
            group_results = ["" for _ in group]
        for offset, result in enumerate(group_results):
            results[start_index + offset] = result

    run_group(0, cases[:bound_index], "Running AISBench (pre-accuracy)")

    spec_baseline = None
    try:
        logger.info("Capturing spec_decode baseline")
        spec_baseline = capture_baseline(metrics_servers, num_speculative_tokens, warmup_fn)
    except Exception as e:
        errors.append(e)
        logger.error("Failed to capture spec decode baseline: %s", e)

    # The accuracy workload always runs so accuracy evidence is never dropped by a counter failure.
    run_group(bound_index, cases[bound_index : bound_index + 1], "Running AISBench (accuracy)")

    if spec_baseline is not None:
        try:
            logger.info("Validating spec_decode acceptance rate across %d decoder rank(s)", len(metrics_servers))
            _, all_rates = measure_acceptance_rate(metrics_servers, num_speculative_tokens, spec_baseline)
            validate_acceptance_rates(all_rates, baseline_val, tolerance)
        except Exception as e:
            errors.append(e)
            logger.error("Spec decode acceptance rate validation failed: %s", e)

    # Remaining benchmarks still run after an acceptance failure so nightly evidence is preserved.
    run_group(bound_index + 1, cases[bound_index + 1 :], "Running AISBench (post-accuracy)")

    write_results(results)

    if errors:
        raise errors[0]


def _log_tp1_shm(config: ExternalDPConfig, node: int) -> None:
    """Report each Pod's shared memory policy and host memory before launching the local ranks."""
    if config.test_name != "DeepSeek-V4.1-Flash-w4a8-PD-MRV2" or node not in (0, 1):
        return
    if [(n.tp_size, n.dp_size_local, n.cp_size) for n in config.nodes] != [(1, 4, 4), (1, 16, 1)]:
        return

    def read(path: str) -> str:
        try:
            return Path(path).read_text(errors="replace").strip()
        except OSError:
            return ""

    role = ("P", "D")[node]
    status = dict(line.split(":", 1) for line in read("/proc/self/status").splitlines() if ":" in line)
    try:
        admin = str(bool(int(status.get("CapEff", ""), 16) & (1 << 21)))  # CAP_SYS_ADMIN
    except ValueError:
        admin = "unknown"
    mount = "unknown"
    for line in read("/proc/self/mountinfo").splitlines():
        left, _, right = line.partition(" - ")
        fields, fs = left.split(), right.split()
        if len(fields) >= 6 and fields[4] == "/dev/shm" and len(fs) >= 3:
            policy = next((opt for opt in fs[2].split(",") if opt.startswith("huge=")), "huge=unspecified")
            mount = f"{fs[0]} dev={fields[2]} {policy}"
            break
    shmem = read("/sys/kernel/mm/transparent_hugepage/shmem_enabled") or "unknown"
    print(f"TP1_SHM {role} mode=check mount={mount} CAP_SYS_ADMIN={admin} shmem_enabled={shmem}", flush=True)

    keys = ("MemTotal", "MemFree", "MemAvailable", "Cached", "Shmem", "ShmemHugePages", "ShmemPmdMapped")
    meminfo = {}
    for line in read("/proc/meminfo").splitlines():
        key, _, value = line.partition(":")
        if key in keys and value.strip():
            meminfo[key] = "".join(value.split())
    stats = " ".join(f"{key}={meminfo.get(key, 'unknown')}" for key in keys)
    print(f"TP1_SHM {role} meminfo {stats}", flush=True)

    # Keep exact 2 MiB blocks separate from the equivalent count including larger orders.
    try:
        page_size = os.sysconf("SC_PAGE_SIZE")
    except (AttributeError, OSError, ValueError):
        page_size = 0
    target = 2 * 1024 * 1024
    zones = []
    if page_size > 0 and target % page_size == 0:
        order = (target // page_size).bit_length() - 1
        for line in read("/proc/buddyinfo").splitlines():
            fields = line.split()
            if len(fields) <= 4 + order or fields[3] != "Normal":
                continue
            try:
                blocks = [int(count) for count in fields[4 + order :]]
            except ValueError:
                continue
            equivalent = sum(count << offset for offset, count in enumerate(blocks))
            zones.append(f"numa={fields[1].rstrip(',')} free_2mb_blocks={blocks[0]} free_2mb_equiv={equivalent}")
    for zone in zones or ["numa=unknown free_2mb_blocks=unknown free_2mb_equiv=unknown"]:
        print(f"TP1_SHM {role} buddyinfo page_size={page_size or 'unknown'} {zone}", flush=True)

    # Access checks are hints only. Never open either host-wide control for writing.
    for name in ("drop_caches", "compact_memory"):
        try:
            writable = str(os.access(f"/proc/sys/vm/{name}", os.W_OK))
        except OSError:
            writable = "unknown"
        print(f"TP1_SHM {role} {name}_writable={writable}", flush=True)


def test_external_dp() -> None:
    config = ExternalDPConfigLoader.from_yaml()
    _install_special_dependencies(config)
    ranks = RankResolver(config).resolve()
    current_node_index = resolve_current_node_index(config)
    _log_tp1_shm(config, current_node_index)
    log_root = Path(os.environ.get("EXTERNAL_DP_LOG_DIR", str(DEFAULT_LOG_ROOT)))
    max_wait_seconds = int(os.environ.get("EXTERNAL_DP_MAX_WAIT_SECONDS", "9000"))
    is_master = current_node_index == 0
    profile_spec = ProfileSpec.from_env()
    if is_master and profile_spec.enabled:
        ServeManifest(tuple(profile_instance_for_rank(rank) for rank in ranks)).write(
            profile_root() / "serve_manifest.json"
        )

    kv_pool_manager = create_kv_pool_manager(
        config=config,
        current_node_index=current_node_index,
        log_root=log_root,
    )
    proxy_launcher = ExternalDPProxyLauncher(
        config=config,
        ranks=ranks,
        current_node_index=current_node_index,
        log_root=log_root,
    )

    try:
        with (
            kv_pool_manager,
            ExternalDPServerManager(
                config=config,
                ranks=ranks,
                current_node_index=current_node_index,
                log_root=log_root,
                extra_envs=kv_pool_manager.server_envs,
            ),
            proxy_launcher,
        ):
            if is_master:
                wait_ranks_ready(ranks, timeout=max_wait_seconds)
                proxy_launcher.wait_ready()

                all_commands = build_all_server_commands(config, ranks)
                first_server_cmd = _get_first_server_cmd(config, ranks, all_commands)
                completion_server, tokenize_server, metrics_servers = _build_external_dp_servers(config, ranks)

                if "chat_completion" in config.test_content:
                    logger.info("Running chat_completion tests")
                    _run_chat_completion_ext(config, completion_server, tokenize_server, first_server_cmd)

                target = f"http://{config.routing.proxy_host}:{config.routing.proxy_port}"
                logger.info(
                    "Running AISBench cases: model=%s target=%s cases=[%s]",
                    config.model,
                    target,
                    _format_benchmark_cases(config),
                )
                if "spec_decode_acceptance" in config.test_content:
                    _run_benchmarks_with_acceptance_window_ext(
                        config=config,
                        ranks=ranks,
                        all_commands=all_commands,
                        completion_server=completion_server,
                        metrics_servers=metrics_servers,
                    )
                else:
                    results = _run_aisbench_group_ext(config, config.benchmark_cases, "Running AISBench")
                    logger.info("AISBench completed: results=%d", len(results or []))
                    write_benchmark_results_json(
                        config=config,
                        ranks=ranks,
                        commands=all_commands,
                        results=results,
                    )

                wait_ranks_ready(ranks, timeout=30)
            else:
                master_url = master_rank_health_url(ranks)
                with _heartbeat(
                    "Waiting for master external DP rank to stop",
                    status_fn=lambda: format_http_status("master", master_url),
                ):
                    wait_master_rank_stopped(ranks, timeout=max_wait_seconds)
    finally:
        _archive_rank_logs(log_root, current_node_index)
