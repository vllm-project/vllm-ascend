import contextlib
import json
import logging
import os
import shlex
import signal
import subprocess
import tarfile
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import IO, TYPE_CHECKING, Any

from tests.e2e.common.multi_node.benchmark_results import (
    build_task_entry,
    extract_hardware,
    filter_environment,
    get_vllm_version,
    write_results_json,
)
from tests.e2e.common.multi_node.external_dp.external_dp_config import (
    ROUTING_DISAGGREGATED_PREFILL,
    ExternalDPConfig,
    RankInfo,
)
from tests.e2e.nightly.scripts.result_postprocess import postprocess_benchmark_results

logger = logging.getLogger(__name__)

if TYPE_CHECKING:
    from tests.e2e.common.multi_node.external_dp.runtime import ServerCommand

SENSITIVE_ENV_TOKENS = ("TOKEN", "SECRET", "PASSWORD", "ACCESS_KEY")
LOG_TAIL_BYTES = 64 * 1024


def format_server_cmd(cmd: list[str], env: dict[str, str] | None = None) -> str:
    env_parts: list[str] = []
    for key, value in sorted((env or {}).items()):
        display_value = "***" if any(token in key.upper() for token in SENSITIVE_ENV_TOKENS) else str(value)
        env_parts.append(f"{key}={shlex.quote(display_value)}")
    return " ".join([*env_parts, shlex.join(cmd)])


# One shared append handle per log file so every process on a node can write to
# the same node log without interleaving partial lines.
_LOG_SINKS: dict[Path, tuple[IO[str], threading.Lock]] = {}
_LOG_SINKS_LOCK = threading.Lock()


def _log_sink(log_file: Path) -> tuple[IO[str], threading.Lock]:
    with _LOG_SINKS_LOCK:
        sink = _LOG_SINKS.get(log_file)
        if sink is None:
            log_file.parent.mkdir(parents=True, exist_ok=True)
            handle = log_file.open("a", encoding="utf-8", errors="replace", buffering=1)
            sink = (handle, threading.Lock())
            _LOG_SINKS[log_file] = sink
        return sink


def _pump_output(pipe: IO[str], log_file: Path, prefix: str) -> None:
    """Copy a process pipe into the shared log, one complete line at a time."""
    handle, lock = _log_sink(log_file)
    with pipe:
        for line in iter(pipe.readline, ""):
            if not line:
                break
            if prefix:
                line = f"{prefix} {line}"
            with lock:
                handle.write(line)
                handle.flush()


def start_logged_process(
    cmd: list[str],
    env: dict[str, str],
    log_file: Path,
    log_prefix: str = "",
) -> subprocess.Popen:
    """Start ``cmd`` with its output appended to ``log_file``.

    Without a prefix the child writes to the file directly, which is the
    historical behaviour. With a prefix the parent pumps the child's output and
    tags every line, so several ranks can share one per-node log while keeping
    the origin of each line.
    """
    log_file.parent.mkdir(parents=True, exist_ok=True)
    merged_env = {**os.environ, **env}
    header = f"{log_prefix + ' ' if log_prefix else ''}Starting command: {format_server_cmd(cmd, env)}\n"
    if not log_prefix:
        with log_file.open("ab") as f:
            f.write(header.encode())
            f.flush()
            return subprocess.Popen(
                cmd,
                stdout=f,
                stderr=subprocess.STDOUT,
                env=merged_env,
                start_new_session=True,
            )

    handle, lock = _log_sink(log_file)
    with lock:
        handle.write(header)
        handle.flush()
    process = subprocess.Popen(
        cmd,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        env=merged_env,
        start_new_session=True,
        text=True,
        bufsize=1,
    )
    threading.Thread(
        target=_pump_output,
        args=(process.stdout, log_file, log_prefix),
        daemon=True,
    ).start()
    return process


def terminate_process_tree(pid: int, timeout: int = 30) -> None:
    """Terminate a rank and its whole process group."""
    try:
        import psutil
    except ModuleNotFoundError:
        try:
            os.killpg(pid, signal.SIGTERM)
        except ProcessLookupError:
            return
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            try:
                os.kill(pid, 0)
            except ProcessLookupError:
                return
            time.sleep(0.2)
        try:
            os.killpg(pid, signal.SIGKILL)
        except ProcessLookupError:
            return
        return

    try:
        parent = psutil.Process(pid)
    except psutil.NoSuchProcess:
        parent = None

    targets = list(parent.children(recursive=True)) if parent is not None else []
    if parent is not None:
        targets.append(parent)
    for process in targets:
        with contextlib.suppress(psutil.NoSuchProcess, psutil.AccessDenied):
            process.terminate()
    with contextlib.suppress(ProcessLookupError, PermissionError):
        os.killpg(pid, signal.SIGTERM)

    if targets:
        _, alive = psutil.wait_procs(targets, timeout=timeout)
        for process in alive:
            with contextlib.suppress(psutil.NoSuchProcess, psutil.AccessDenied):
                process.kill()
    else:
        time.sleep(min(timeout, 1))
    with contextlib.suppress(ProcessLookupError, PermissionError):
        os.killpg(pid, signal.SIGKILL)
    if targets:
        psutil.wait_procs(targets, timeout=5)


def is_http_ready(url: str, timeout: float = 5.0) -> bool:
    try:
        with urllib.request.urlopen(url, timeout=timeout) as response:
            return 200 <= response.status < 300
    except (urllib.error.URLError, TimeoutError, OSError):
        return False


def wait_http_ready(url: str, timeout: int, interval: float = 2.0) -> None:
    deadline = time.monotonic() + timeout
    last_error: Exception | None = None
    while time.monotonic() < deadline:
        try:
            with urllib.request.urlopen(url, timeout=5) as response:
                if 200 <= response.status < 300:
                    return
        except (urllib.error.URLError, TimeoutError, OSError) as exc:
            last_error = exc
        time.sleep(interval)
    raise TimeoutError(f"Timed out waiting for HTTP ready: {url}; last_error={last_error}")


def wait_http_unready(url: str, timeout: int, interval: float = 5.0) -> None:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if not is_http_ready(url):
            return
        time.sleep(interval)
    raise TimeoutError(f"Timed out waiting for HTTP unready: {url}")


def collect_logs(src_dir: Path, output_tar: Path) -> None:
    if not src_dir.exists():
        return
    output_tar.parent.mkdir(parents=True, exist_ok=True)
    with tarfile.open(output_tar, "w:gz") as tar:
        tar.add(src_dir, arcname=src_dir.name)


def read_log_tail(log_file: Path, max_lines: int) -> str:
    """Return the last ``max_lines`` lines of a live log, capped at 64 KiB.

    Raises ``OSError`` when the log cannot be read so callers can decide how to
    surface the failure.
    """
    if max_lines <= 0:
        return ""
    with log_file.open("rb") as handle:
        handle.seek(0, os.SEEK_END)
        size = handle.tell()
        handle.seek(max(size - LOG_TAIL_BYTES, 0))
        content = handle.read().decode("utf-8", errors="replace")
    lines = content.splitlines()[-max_lines:]
    if size > LOG_TAIL_BYTES:
        lines.insert(0, "...")
    return "\n".join(lines)


def _common_command_envs(commands: list["ServerCommand"]) -> dict[str, str]:
    if not commands:
        return {}

    common_keys = set(commands[0].env)
    for command in commands[1:]:
        common_keys.intersection_update(command.env)

    common_envs: dict[str, str] = {}
    for key in sorted(common_keys):
        values = {command.env[key] for command in commands}
        if len(values) == 1:
            common_envs[key] = next(iter(values))
    return common_envs


def _extract_dtype(config: ExternalDPConfig, commands: list["ServerCommand"]) -> str:
    has_w8a8 = "w8a8" in config.model.lower()
    has_quant_ascend = any("--quantization ascend" in command.display_cmd for command in commands)
    return "w8a8" if has_w8a8 and has_quant_ascend else "bf16"


def _extract_features(commands: list["ServerCommand"]) -> list[str]:
    if not commands:
        return []
    features: list[str] = []
    command_args = [command.cmd for command in commands]
    command_displays = [" ".join(shlex.quote(arg) for arg in command.cmd) for command in commands]
    if any("--pipeline-parallel-size" in cmd for cmd in command_args):
        features.append("pipeline_parallel")
    if any("--async-scheduling" in cmd for cmd in command_args):
        features.append("async_scheduling")
    if any("--enable-expert-parallel" in cmd for cmd in command_args):
        features.append("expert_parallel")
    if any("--speculative-config" in cmd for cmd in command_args):
        features.append("speculative")
    if any("cudagraph_mode" in display for display in command_displays):
        features.append("aclgraph")

    for command in commands:
        flag = next(
            (candidate for candidate in ("--additional-config", "--additional_config") if candidate in command.cmd),
            None,
        )
        if flag is None:
            continue
        flag_index = command.cmd.index(flag)
        additional_config = json.loads(command.cmd[flag_index + 1])
        if additional_config.get("enable_fused_mc2") and "fused_mc2" not in features:
            features.append("fused_mc2")

        if additional_config.get("enable_mlapo") and "mlapo" not in features:
            features.append("mlapo")

    feature_envs = {
        "VLLM_ASCEND_ENABLE_TOPK_OPTIMIZE": "topk_optimize",
    }
    for env_key, feature_name in feature_envs.items():
        values = [str(command.env.get(env_key, "0")) for command in commands]
        if any(value not in ("0", "", "false", "False") for value in values):
            features.append(feature_name)
    return features


def _build_serve_cmd(
    config: ExternalDPConfig,
    ranks: list[RankInfo],
    commands: list["ServerCommand"],
) -> dict[str, Any]:
    entries: dict[str, str] = {}
    for rank, command in zip(ranks, commands):
        prefix = rank.role
        if config.routing.type == ROUTING_DISAGGREGATED_PREFILL:
            if rank.role == "prefiller":
                prefix = (
                    "prefill_pp_master"
                    if rank.nnodes > 1 and not rank.is_headless
                    else "prefill_pp_worker"
                    if rank.is_headless
                    else "prefill"
                )
            else:
                prefix = "decode"
        entries[f"{prefix}-node{rank.node_index}-rank{rank.local_rank}"] = command.display_cmd
    key = "external_dp_pd" if config.routing.type == ROUTING_DISAGGREGATED_PREFILL else "external_dp"
    return {key: entries}


def build_benchmark_results(
    *,
    config: ExternalDPConfig,
    ranks: list[RankInfo],
    commands: list["ServerCommand"],
    results: list[Any],
) -> dict[str, Any]:
    valid_items = [(case["benchmark_name"], case) for case in config.benchmark_cases]
    tasks = [build_task_entry(key, case, result) for (key, case), result in zip(valid_items, results)]
    runner = os.environ.get("VLLM_CI_RUNNER", "")
    common_envs = _common_command_envs(commands)

    return {
        "model_name": config.model,
        "hardware": extract_hardware(runner),
        "dtype": _extract_dtype(config, commands),
        "feature": _extract_features(commands),
        "vllm_version": get_vllm_version(),
        "vllm_ascend_version": os.environ.get("VLLM_ASCEND_REF", ""),
        "tasks": tasks,
        "serve_cmd": _build_serve_cmd(config, ranks, commands),
        "environment": filter_environment(common_envs),
    }


def write_benchmark_results_json(
    *,
    config: ExternalDPConfig,
    ranks: list[RankInfo],
    commands: list["ServerCommand"],
    results: list[Any],
    output_dir: Path | None = None,
) -> Path:
    output = build_benchmark_results(config=config, ranks=ranks, commands=commands, results=results)
    job_name = os.environ.get("BENCHMARK_JOB_NAME", "") or config.test_name.replace(" ", "-")
    path = write_results_json(output, job_name=job_name, output_dir=output_dir)
    valid_items = [(case["benchmark_name"], case) for case in config.benchmark_cases]
    postprocess_benchmark_results(
        [(key, case, result) for (key, case), result in zip(valid_items, results)],
        job_name=job_name,
    )
    return path
