# SPDX-License-Identifier: Apache-2.0
"""Collect diagnostics for the single-node A5 HIXL CLI without changing the serving environment."""

import os
import shutil
import subprocess
import sys
import time
from pathlib import Path
from tempfile import mkdtemp


def _diagnose(command: list[str], env: dict[str, str]) -> None:
    """Keep optional checks bounded and let the CLI determine whether the test passes."""
    print(f"[HIXL] Checking {command[0]}", flush=True)
    try:
        subprocess.run(command, env=env, check=True, timeout=10)
    except (OSError, subprocess.SubprocessError) as error:
        print(f"[HIXL] Diagnostic unavailable: {error}", flush=True)


def _log_runtime(tool: str, env: dict[str, str]) -> None:
    print(f"[HIXL] ASCEND_RT_VISIBLE_DEVICES={env.get('ASCEND_RT_VISIBLE_DEVICES')}", flush=True)
    topo = Path("/usr/local/Ascend/driver/topo/950")
    try:
        files = {p.name: os.access(p, os.R_OK) for p in sorted(topo.iterdir()) if p.suffix == ".json"}
        print(f"[HIXL] Topology file readability in {topo}: {files}", flush=True)
    except OSError as error:
        print(f"[HIXL] Cannot list topology files: {error}", flush=True)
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


def _log_timeout(pid: int, env: dict[str, str]) -> None:
    # Save wait channels even in minimal images with no ps or debugger.
    tasks = Path(f"/proc/{pid}/task")
    try:
        for task in sorted(tasks.iterdir()):
            try:
                name = (task / "comm").read_text(errors="replace").strip()
                wait = (task / "wchan").read_text().strip()
                print(f"[HIXL] tid={task.name} name={name} wchan={wait}", flush=True)
            except FileNotFoundError:
                continue  # Thread exited during inspection.
    except OSError as error:
        print(f"[HIXL] Cannot read thread state: {error}", flush=True)
    # Some runners allow attaching to our own child. Do not print frame arguments.
    _diagnose(
        [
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
            "-ex",
            "thread apply all bt 20",
            "-ex",
            "detach",
        ],
        env,
    )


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
    with subprocess.Popen(args, env=child_env) as process:
        try:
            print(f"[HIXL] pid={process.pid} timeout={timeout}s command={args}", flush=True)
            status = process.wait(timeout=timeout)
        except subprocess.TimeoutExpired:
            print(f"[HIXL] Timed out after {timeout}s, collecting thread state", flush=True)
            _log_timeout(process.pid, env)
            raise
        finally:
            if process.poll() is None:
                process.kill()
            try:
                tables = sorted(p.name for p in directory.glob("local_comm_res_*.json"))
                print(f"[HIXL] After {time.monotonic() - start:.1f}s found {len(tables)} tables: {tables}", flush=True)
            except OSError as error:
                print(f"[HIXL] Cannot list output files: {error}", flush=True)
        if status:
            raise subprocess.CalledProcessError(status, args)
