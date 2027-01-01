import contextlib
import json
import logging
import os
import shlex
import shutil
import signal
import subprocess
import sys
import tarfile
import tempfile
import time
import urllib.error
import urllib.request
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import TYPE_CHECKING, Any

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
OPENSSL_LIBRARY_DIRS = (
    "/usr/lib/aarch64-linux-gnu",
    "/lib/aarch64-linux-gnu",
    "/usr/lib64",
    "/usr/lib/x86_64-linux-gnu",
    "/usr/lib",
    "/usr/local/lib",
)
OPENSSL_LIBRARY_VERSIONS = (".so.3", ".so.1.1")


def format_server_cmd(cmd: list[str], env: dict[str, str] | None = None) -> str:
    env_parts: list[str] = []
    for key, value in sorted((env or {}).items()):
        display_value = "***" if any(token in key.upper() for token in SENSITIVE_ENV_TOKENS) else str(value)
        env_parts.append(f"{key}={shlex.quote(display_value)}")
    return " ".join([*env_parts, shlex.join(cmd)])


def start_logged_process(cmd: list[str], env: dict[str, str], log_file: Path) -> subprocess.Popen:
    log_file.parent.mkdir(parents=True, exist_ok=True)
    merged_env = {**os.environ, **env}
    with log_file.open("ab") as f:
        f.write(f"Starting command: {format_server_cmd(cmd, env)}\n".encode())
        f.flush()
        return subprocess.Popen(
            cmd,
            stdout=f,
            stderr=subprocess.STDOUT,
            env=merged_env,
            start_new_session=True,
        )


def terminate_process_tree(pid: int, timeout: int = 30, *, kill_group: bool = False) -> None:
    """Terminate a rank and, optionally, its whole process group.

    ``kill_group=False`` keeps the original parent/descendant behaviour so
    existing callers are unaffected. ``pool_ab.py`` opts in to also sweep
    processes that left the rank's tree (multi-leg teardown and a leader that
    already exited).
    """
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
        if not kill_group:
            return
        parent = None

    targets = list(parent.children(recursive=True)) if parent is not None else []
    if parent is not None:
        targets.append(parent)
    if kill_group:
        for process in targets:
            with contextlib.suppress(psutil.NoSuchProcess, psutil.AccessDenied):
                process.terminate()
        with contextlib.suppress(ProcessLookupError, PermissionError):
            os.killpg(pid, signal.SIGTERM)
    else:
        for process in targets:
            process.terminate()

    if targets:
        _, alive = psutil.wait_procs(targets, timeout=timeout)
        for process in alive:
            if kill_group:
                with contextlib.suppress(psutil.NoSuchProcess, psutil.AccessDenied):
                    process.kill()
            else:
                process.kill()
    elif kill_group:
        # The leader is already gone; give its group a moment to exit before the
        # group-wide SIGKILL.
        time.sleep(0.1)

    if kill_group:
        with contextlib.suppress(ProcessLookupError, PermissionError):
            os.killpg(pid, signal.SIGKILL)
        if targets:
            psutil.wait_procs(targets, timeout=5)


def _find_shared_library(search_dirs: list[Path], name: str) -> Path | None:
    return next((directory / name for directory in search_dirs if (directory / name).exists()), None)


def _create_openssl_shim() -> Path | None:
    """Create a temporary shim exposing unversioned OpenSSL libraries when needed."""
    search_dirs = [Path(path) for path in os.environ.get("LD_LIBRARY_PATH", "").split(os.pathsep) if path]
    search_dirs.extend(Path(path) for path in OPENSSL_LIBRARY_DIRS)
    search_dirs = list(dict.fromkeys(search_dirs))
    if _find_shared_library(search_dirs, "libcrypto.so") is not None:
        return None
    for version in OPENSSL_LIBRARY_VERSIONS:
        crypto = _find_shared_library(search_dirs, f"libcrypto{version}")
        if crypto is None:
            continue
        # UBSIO dlopens libcrypto.so, while some images only ship versioned OpenSSL libraries.
        # TODO: Remove this shim once UBSIO resolves versioned OpenSSL libraries or the image ships libcrypto.so.
        shim_dir = Path(tempfile.mkdtemp(prefix="mmc_openssl_"))
        (shim_dir / "libcrypto.so").symlink_to(crypto.resolve())
        ssl_lib = _find_shared_library(search_dirs, f"libssl{version}")
        if ssl_lib is not None:
            (shim_dir / "libssl.so").symlink_to(ssl_lib.resolve())
        return shim_dir
    return None


@contextmanager
def run_standalone_memcache(config_path: Path, timeout: int) -> Iterator[None]:
    ready = config_path.with_suffix(".ready")
    ready.unlink(missing_ok=True)
    log = config_path.with_suffix(".log")
    script = """
import sys
from pathlib import Path
from threading import Event

from memcache_hybrid import DistributedObjectStore

store = DistributedObjectStore()
result = store.init(0)
if result != 0:
    raise RuntimeError(f"Standalone MemCache initialization failed with code {result}")
Path(sys.argv[1]).touch()
Event().wait()
"""
    shim_dir = _create_openssl_shim()
    env = {"MMC_LOCAL_CONFIG_PATH": str(config_path)}
    if shim_dir is not None:
        library_path_parts = [str(shim_dir)]
        inherited_library_path = os.environ.get("LD_LIBRARY_PATH", "")
        if inherited_library_path:
            library_path_parts.append(inherited_library_path)
        env["LD_LIBRARY_PATH"] = os.pathsep.join(library_path_parts)
    try:
        process = start_logged_process([sys.executable, "-c", script, str(ready)], env, log)
        try:
            deadline = time.monotonic() + timeout
            while process.poll() is None and time.monotonic() < deadline:
                if ready.is_file():
                    yield
                    return
                time.sleep(0.1)
            raise RuntimeError(f"Standalone MemCache did not become ready (exit code {process.poll()}). See {log}")
        finally:
            if process.poll() is None:
                terminate_process_tree(process.pid, timeout=10)
            process.wait(timeout=10)
    finally:
        if shim_dir is not None:
            shutil.rmtree(shim_dir, ignore_errors=True)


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

    Raises ``OSError`` when the log cannot be read.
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
