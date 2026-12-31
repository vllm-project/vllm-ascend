"""MindIE Motor Coordinator helpers for single-node and distributed PD tests."""

import subprocess
import sys
import time
from collections.abc import Sequence
from pathlib import Path

from tests.e2e.common.multi_node.external_dp.external_dp_config import RankInfo
from tests.e2e.common.multi_node.external_dp.utils import is_http_ready, start_logged_process
from tests.e2e.common.multi_node.utils import ProxyServer

MOTOR_READY_MESSAGE = "Coordinator ready with"
PROXY_READY_POLL_SECONDS = 1


def _instance_endpoints(ranks: Sequence[RankInfo | ProxyServer]) -> str:
    if not ranks:
        raise ValueError("A Motor instance requires at least one non-headless HTTP rank")
    ports_by_host: dict[str, list[int]] = {}
    for rank in ranks:
        ports_by_host.setdefault(rank.host, []).append(rank.port)
    return ";".join(f"{host}:{','.join(map(str, ports))}" for host, ports in ports_by_host.items())


def build_command(
    host: str,
    port: int,
    prefill: Sequence[RankInfo | ProxyServer],
    decode: Sequence[RankInfo | ProxyServer],
    dispatch_mode: str,
) -> list[str]:
    """Build the MindIE Coordinator command for the supplied HTTP endpoints."""
    return [
        sys.executable,
        "-m",
        "coord",
        "--host",
        host,
        "--port",
        str(port),
        "--dispatch-mode",
        dispatch_mode,
        "--prefill",
        _instance_endpoints(prefill),
        "--decode",
        _instance_endpoints(decode),
    ]


def start(cmd: list[str], log_file: Path) -> tuple[subprocess.Popen, int]:
    """Launch Coordinator and record where this run starts in the append-only log."""
    motor_dir = log_file.parent / "motor"
    motor_dir.mkdir(parents=True, exist_ok=True)
    offset = log_file.stat().st_size if log_file.exists() else 0
    return start_logged_process(cmd, {"MOTOR_LOG_PATH": str(motor_dir)}, log_file), offset


def health_url(host: str, port: int) -> str:
    return f"http://{host}:{port}/v1/models"


def wait_ready(process: subprocess.Popen | None, log_file: Path, url: str, timeout: int, log_offset: int = 0) -> None:
    """Wait for P/D registration and the Coordinator HTTP API to become available."""
    assert process is not None, "Motor must be started before checking readiness"
    deadline = time.monotonic() + timeout
    with log_file.open(encoding="utf-8", errors="replace") as log:
        log.seek(log_offset)
        registered = False
        while time.monotonic() < deadline:
            return_code = process.poll()
            if return_code is not None:
                raise RuntimeError(f"Motor exited with code {return_code}; see {log_file}")
            registered = registered or MOTOR_READY_MESSAGE in log.read()
            if registered and is_http_ready(url, timeout=PROXY_READY_POLL_SECONDS):
                return
            time.sleep(PROXY_READY_POLL_SECONDS)
    raise TimeoutError(f"Motor did not register its P/D instances and serve {url}; see {log_file}")
