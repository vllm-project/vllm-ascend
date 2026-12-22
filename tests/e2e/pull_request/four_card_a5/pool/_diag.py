# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Ascend project
"""Temporary startup diagnostics for the A5 KV-pool A/B watch cases.

The DP workers die during engine startup without a Python traceback in the
regular logs, so dump the container memory state, per-rank engine logs, the
mooncake service log and kernel messages when the runner fails to start.
"""

from __future__ import annotations

import contextlib
import os
import subprocess
import sys
import threading
import time
from importlib import util as importlib_util
from pathlib import Path

CGROUP_ROOT = Path("/sys/fs/cgroup")
DP_LOG_ROOT = Path("/tmp/vllm_dp_runner")
POOL_LOG_ROOT = Path("/tmp/vllm_ascend_single_node_kv_pool")
ERROR_KEYWORDS = (
    "Traceback",
    "Error",
    "error",
    "Exception",
    "SIG",
    "Killed",
    "kill",
    "OOM",
    "oom",
    "No CLOS",
    "CLOS",
    "hixl",
    "HIXL",
    "UB",
    "ub_",
    "Failed",
    "failed",
    "abort",
)


def _read_text(path: Path, limit: int = 8192) -> str:
    try:
        with path.open("r", encoding="utf-8", errors="replace") as handle:
            return handle.read(limit)
    except OSError as exc:
        return f"<unreadable: {exc}>"


def _run_command(cmd: list[str], timeout: int = 15, max_lines: int = 120) -> str:
    try:
        completed = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
    except (OSError, subprocess.TimeoutExpired) as exc:
        return f"<command {cmd[0]} failed: {exc}>"
    output = (completed.stdout + completed.stderr).splitlines()
    return "\n".join(output[-max_lines:]) or "<empty>"


def _tail_lines(path: Path, max_lines: int = 60) -> str:
    try:
        with path.open("rb") as handle:
            handle.seek(0, os.SEEK_END)
            size = handle.tell()
            handle.seek(max(size - 32768, 0))
            content = handle.read().decode("utf-8", errors="replace")
    except OSError as exc:
        return f"<unreadable: {exc}>"
    return "\n".join(content.splitlines()[-max_lines:])


def _error_lines_from(paths: list[Path], max_matches: int = 60) -> list[str]:
    matches: list[str] = []
    for path in paths:
        try:
            with path.open("r", encoding="utf-8", errors="replace") as handle:
                for lineno, line in enumerate(handle, 1):
                    if any(keyword in line for keyword in ERROR_KEYWORDS):
                        matches.append(f"{path.name}:{lineno}: {line.rstrip()}")
                        if len(matches) >= max_matches:
                            return matches
        except OSError:
            continue
    return matches


def _memory_stat_mib(key: str) -> str:
    for line in _read_text(CGROUP_ROOT / "memory/memory.stat", 32768).splitlines():
        if line.startswith(f"{key} "):
            return str(int(line.split()[1]) >> 20)
    return "?"


def _disk_free_gib(path: str) -> str:
    try:
        stat = os.statvfs(path)
        return str((stat.f_bavail * stat.f_frsize) >> 30)
    except OSError:
        return "?"


@contextlib.contextmanager
def startup_heartbeat(tag: str, interval: float = 15.0):
    """Log container memory while DPVllmRunner blocks waiting for workers."""
    stop = threading.Event()
    started = time.monotonic()
    try:
        import resource

        core_limit = str(resource.getrlimit(resource.RLIMIT_CORE))
    except Exception as exc:  # pragma: no cover - diagnostic only
        core_limit = f"<{exc}>"
    core_pattern = _read_text(Path("/proc/sys/kernel/core_pattern"), 256).strip()
    print(
        f"[diag:{tag}] cwd={os.getcwd()} core_pattern={core_pattern} core_limit={core_limit}",
        flush=True,
    )

    def _beat() -> None:
        beat = 0
        while not stop.wait(interval):
            beat += 1
            usage = _read_text(CGROUP_ROOT / "memory/memory.usage_in_bytes", 64).strip()
            limit = _read_text(CGROUP_ROOT / "memory/memory.limit_in_bytes", 64).strip()
            failcnt = _read_text(CGROUP_ROOT / "memory/memory.failcnt", 64).strip()
            oom = _read_text(CGROUP_ROOT / "memory/memory.oom_control", 512).replace("\n", " ").strip()
            mem_available = "?"
            for line in _read_text(Path("/proc/meminfo"), 8192).splitlines():
                if line.startswith("MemAvailable:"):
                    mem_available = line.split()[1]
                    break
            print(
                f"[diag:{tag}] heartbeat t={int(time.monotonic() - started)}s "
                f"usage={int(usage) >> 20 if usage.isdigit() else usage}MiB "
                f"limit={int(limit) >> 20 if limit.isdigit() else limit}MiB "
                f"anon={_memory_stat_mib('anon')}MiB file={_memory_stat_mib('file')}MiB "
                f"shmem={_memory_stat_mib('shmem')}MiB MemAvailable={mem_available}kB "
                f"disk_root={_disk_free_gib('/')}GiB disk_tmp={_disk_free_gib('/tmp')}GiB "
                f"disk_shm={_disk_free_gib('/dev/shm')}GiB "
                f"failcnt={failcnt} oom=({oom})",
                flush=True,
            )
            if beat % 4 == 0:
                for path in ("/tmp", "/__w", "/root/.cache", "/var"):
                    output = _run_command(["du", "-x", "-k", "-d1", path], timeout=10, max_lines=15)
                    print(f"[diag:{tag}] disk usage {path}:\n{output}", flush=True)
                core_files = sorted(
                    str(path) for base in (Path.cwd(), Path("/tmp")) for path in base.glob("core*") if path.is_file()
                )
                print(f"[diag:{tag}] core files={core_files or 'none'}", flush=True)
                ps_output = _run_command(["ps", "-eo", "pid,stat,wchan:24,comm"], timeout=10, max_lines=600)
                worker_lines = [
                    line
                    for line in ps_output.splitlines()
                    if "VLLM" in line or "EngineCore" in line
                ]
                print(f"[diag:{tag}] worker wchan:\n" + ("\n".join(worker_lines[:30]) or "<none>"), flush=True)

    thread = threading.Thread(target=_beat, name="startup-heartbeat", daemon=True)
    thread.start()
    try:
        yield
    finally:
        stop.set()
        thread.join(timeout=2)


def dump_startup_state(tag: str, *, full: bool = False) -> None:
    """Print a compact, structured snapshot of the runtime state."""
    print(f"[diag:{tag}] ===== startup state begin (full={full}) =====", flush=True)
    for rel in (
        "memory.max",
        "memory.current",
        "memory.high",
        "memory.events",
        "memory.swap.max",
        "memory.swap.current",
        "memory.oom.group",
        "pids.max",
        "pids.current",
        "memory/memory.limit_in_bytes",
        "memory/memory.usage_in_bytes",
        "memory/memory.failcnt",
        "memory/memory.oom_control",
    ):
        value = _read_text(CGROUP_ROOT / rel, 1024).strip()
        print(f"[diag:{tag}] cgroup/{rel}={value}", flush=True)
    print(f"[diag:{tag}] python={sys.executable}", flush=True)
    print(f"[diag:{tag}] sys.path={sys.path}", flush=True)
    for module_name in ("ops", "ops.indexer_prologue_qw_vllm", "cann_ops_transformer", "deep_select"):
        try:
            spec = importlib_util.find_spec(module_name)
            origin = spec.origin if spec else None
        except Exception as exc:
            origin = f"<{type(exc).__name__}: {exc}>"
        print(f"[diag:{tag}] find_spec({module_name})={origin}", flush=True)

    stat_lines = _read_text(CGROUP_ROOT / "memory.stat", 16384).splitlines()
    wanted = (
        "anon ",
        "file ",
        "shmem ",
        "kernel ",
        "slab ",
        "pagetables ",
        "sock ",
        "unevictable ",
    )
    for line in stat_lines:
        if line.startswith(wanted):
            print(f"[diag:{tag}] memory.stat {line}", flush=True)

    meminfo = _read_text(Path("/proc/meminfo"), 8192).splitlines()
    for line in meminfo:
        if line.startswith(("MemTotal:", "MemFree:", "MemAvailable:", "Shmem:", "HugePages_Total:", "HugePages_Free:")):
            print(f"[diag:{tag}] /proc/meminfo {line}", flush=True)

    for fs_path in ("/dev/shm", "/tmp", "/"):
        try:
            stat = os.statvfs(fs_path)
            total = stat.f_blocks * stat.f_frsize
            free = stat.f_bavail * stat.f_frsize
            print(f"[diag:{tag}] statvfs {fs_path} total={total >> 30}GiB free={free >> 30}GiB", flush=True)
        except OSError as exc:
            print(f"[diag:{tag}] statvfs {fs_path} failed: {exc}", flush=True)

    for line in _read_text(Path("/proc/mounts"), 65536).splitlines():
        parts = line.split()
        if len(parts) >= 3 and parts[1] in ("/", "/tmp", "/dev/shm"):
            print(f"[diag:{tag}] mount {line}", flush=True)
    port_range = _read_text(Path("/proc/sys/net/ipv4/ip_local_port_range"), 128).strip()
    print(f"[diag:{tag}] ip_local_port_range={port_range}", flush=True)

    print(f"[diag:{tag}] npu-smi:\n{_run_command(['npu-smi', 'info'], timeout=15, max_lines=80)}", flush=True)
    print(
        f"[diag:{tag}] top memory processes:\n"
        f"{_run_command(['ps', '-eo', 'pid,ppid,stat,rss,vsz,comm,args', '--sort=-rss'], timeout=10, max_lines=20)}",
        flush=True,
    )

    if not full:
        print(f"[diag:{tag}] ===== startup state end =====", flush=True)
        return

    dp_dirs = sorted(DP_LOG_ROOT.glob("*"), key=lambda p: p.stat().st_mtime if p.exists() else 0)
    if dp_dirs:
        newest = dp_dirs[-1]
        rank_logs = sorted(newest.glob("rank-*.log"))
        print(f"[diag:{tag}] dp log dir={newest} files={[p.name for p in rank_logs]}", flush=True)
        for rank_log in rank_logs:
            size = rank_log.stat().st_size if rank_log.exists() else -1
            print(f"[diag:{tag}] --- tail {rank_log.name} size={size} ---", flush=True)
            print(_tail_lines(rank_log, max_lines=80), flush=True)
        matches = _error_lines_from(rank_logs)
        print(f"[diag:{tag}] error keyword matches in rank logs:", flush=True)
        print("\n".join(matches) or "<none>", flush=True)
    else:
        print(f"[diag:{tag}] no dp log dirs under {DP_LOG_ROOT}", flush=True)

    for pool_log in sorted(POOL_LOG_ROOT.glob("*/mooncake.log")):
        print(f"[diag:{tag}] --- tail {pool_log} ---", flush=True)
        print(_tail_lines(pool_log, max_lines=40), flush=True)

    print(f"[diag:{tag}] dmesg tail:\n{_run_command(['dmesg'], timeout=10, max_lines=60)}", flush=True)
    print(f"[diag:{tag}] ===== startup state end =====", flush=True)
