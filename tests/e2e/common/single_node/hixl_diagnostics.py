# SPDX-License-Identifier: Apache-2.0
"""Collect diagnostics for the single-node A5 HIXL CLI without changing the serving environment."""

import os
import shutil
import signal
import subprocess
import sys
import time
from contextlib import suppress
from pathlib import Path
from tempfile import mkdtemp

SYSTEMD_DETECT_VIRT = "/usr/bin/systemd-detect-virt"
_PROC = Path("/proc")
_MAX_PROCESSES = 8


def _diagnose(command: list[str], env: dict[str, str]) -> None:
    """Keep optional checks bounded and let the CLI determine whether the test passes."""
    print(f"[HIXL] Checking {command[0]}", flush=True)
    try:
        result = subprocess.run(command, env=env, timeout=10)
        print(f"[HIXL] {command[0]} exit={result.returncode}", flush=True)
    except (OSError, subprocess.SubprocessError) as error:
        print(f"[HIXL] Diagnostic unavailable: {error}", flush=True)


def _log_container(env: dict[str, str]) -> None:
    # DCMI can fall back to this exact command when neither Docker marker matches.
    # Report the match without publishing the runner's cgroup paths.
    print(f"[HIXL] /.dockerenv exists={os.access('/.dockerenv', os.F_OK)}", flush=True)
    try:
        cgroup = (_PROC / "self/cgroup").read_text(errors="replace").lower()
        marker = "docker-" in cgroup or "docker/" in cgroup
        print(f"[HIXL] /proc/self/cgroup docker_marker={marker}", flush=True)
    except OSError as error:
        print(f"[HIXL] Cannot read cgroup: {error}", flush=True)
    detector = SYSTEMD_DETECT_VIRT
    print(f"[HIXL] {detector} -c executable={os.access(detector, os.X_OK)}", flush=True)
    _diagnose([detector, "-c"], env)


def _log_runtime(tool: str, env: dict[str, str]) -> None:
    print(f"[HIXL] ASCEND_RT_VISIBLE_DEVICES={env.get('ASCEND_RT_VISIBLE_DEVICES')}", flush=True)
    topo = Path("/usr/local/Ascend/driver/topo/950")
    try:
        files = {p.name: os.access(p, os.R_OK) for p in sorted(topo.iterdir()) if p.suffix == ".json"}
        print(f"[HIXL] Topology file readability in {topo}: {files}", flush=True)
    except OSError as error:
        print(f"[HIXL] Cannot list topology files: {error}", flush=True)
    _log_container(env)
    _diagnose(["npu-smi", "info"], env)
    _diagnose(["ldd", tool], env)
    # DCMI is loaded with dlopen, so ldd alone cannot verify its availability.
    dcmi_check = """import ctypes
try:
    ctypes.CDLL("libdcmi.so")
except OSError as error:
    print(f"[HIXL] Cannot load libdcmi.so: {error}")
else:
    print("[HIXL] Loaded libdcmi.so")
"""
    _diagnose([sys.executable, "-c", dcmi_check], env)


def _read_proc(path: Path) -> str:
    try:
        return path.read_text(errors="replace").strip()
    except OSError as error:
        # Tasks may exit between reads, and kernel stacks can require extra privileges.
        return f"<{type(error).__name__}>"


def _log_process_tree(pid: int) -> list[int]:
    """Follow children of every thread before attaching a debugger to any process."""
    discovered = [pid]
    targets = [pid]
    # Appending here visits children in breadth-first order and bounds the whole snapshot.
    for current in discovered:
        try:
            tasks = sorted((_PROC / str(current) / "task").iterdir())
        except OSError as error:
            print(f"[HIXL] Cannot list tasks for pid={current}: {error}", flush=True)
            continue
        if current != pid:
            targets.append(current)
        for task in tasks:
            name = _read_proc(task / "comm")
            wait = _read_proc(task / "wchan")
            children = _read_proc(task / "children")
            print(f"[HIXL] pid={current} tid={task.name} name={name} wchan={wait} children=[{children}]", flush=True)
            if task.name == str(current) or wait == "do_wait":
                print(f"[HIXL] tid={task.name} kernel stack: {_read_proc(task / 'stack')}", flush=True)
            for child in children.split():
                if len(discovered) >= _MAX_PROCESSES:
                    break
                if child.isdecimal() and int(child) not in discovered:
                    discovered.append(int(child))
    return targets


def _log_timeout(pid: int, env: dict[str, str]) -> None:
    pids = _log_process_tree(pid)
    # One bounded session for the whole tree. Do not print frame arguments.
    command = [
        "gdb",
        "-nx",
        "-batch",
        "-iex",
        "set auto-load off",
        "-iex",
        "set debuginfod enabled off",
        "-iex",
        "set print frame-arguments none",
        "-p",
        str(pid),
    ]
    for target in pids:
        if target != pid:
            command.extend(["-ex", f"attach {target}"])
        command.extend(["-ex", "thread apply all bt 20", "-ex", "detach"])
    _diagnose(command, env)


def run_hixl_tool(command: list[str], *, directory: Path, env: dict[str, str], timeout: int) -> None:
    """Run the original multi-device command once and collect evidence before killing a stalled CLI."""
    _log_runtime(command[0], env)
    levels = [x for x in env.get("ASCEND_MODULE_LOG_LEVEL", "").split(":") if x and x.partition("=")[0] != "GE"]
    child_env = {**env, "ASCEND_MODULE_LOG_LEVEL": ":".join([*levels, "GE=0"])}
    # The nightly workflow archives /tmp/test-logs even when pytest fails.
    root = Path("/tmp/test-logs")
    try:
        logs = mkdtemp(prefix="hixl-", dir=root if root.is_dir() else directory.parent)
        child_env.update(ASCEND_PROCESS_LOG_PATH=logs, ASCEND_SLOG_PRINT_TO_STDOUT="0")
        print(f"[HIXL] CANN logs (GE=0): {logs}", flush=True)
    except OSError as error:
        print(f"[HIXL] Cannot create log directory: {error}", flush=True)
        child_env["ASCEND_SLOG_PRINT_TO_STDOUT"] = "1"

    # The CLI uses printf. Flush each device's progress into the nightly pytest log.
    stdbuf = shutil.which("stdbuf", path=env.get("PATH"))
    args = [stdbuf, "-oL", "-eL", *command] if stdbuf else command
    if not stdbuf:
        print("[HIXL] stdbuf unavailable, CLI progress may be buffered", flush=True)
    start = time.monotonic()
    with subprocess.Popen(args, env=child_env, start_new_session=True) as process:
        try:
            print(f"[HIXL] pid={process.pid} timeout={timeout}s command={args}", flush=True)
            status = process.wait(timeout=timeout)
        except subprocess.TimeoutExpired:
            print(f"[HIXL] Timed out after {timeout}s, collecting thread state", flush=True)
            _log_timeout(process.pid, env)
            raise
        finally:
            if process.poll() is None:
                # Stop DCMI children too, before the probes reuse the same NPUs.
                with suppress(ProcessLookupError):
                    os.killpg(process.pid, signal.SIGKILL)
            try:
                tables = sorted(p.name for p in directory.glob("local_comm_res_*.json"))
                print(f"[HIXL] After {time.monotonic() - start:.1f}s found {len(tables)} tables: {tables}", flush=True)
            except OSError as error:
                print(f"[HIXL] Cannot list output files: {error}", flush=True)
        if status:
            raise subprocess.CalledProcessError(status, args)
