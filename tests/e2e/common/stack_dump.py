# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Ascend project
"""Print the stacks of processes that stopped responding, before a test tears them down.

Everything is printed to stdout so that it lands in the CI log next to the engine logs.
"""

from __future__ import annotations

import contextlib
import shlex
import shutil
import subprocess
import time
from collections.abc import Sequence
from typing import TypeAlias

import psutil

# `(tool, arguments)`. Every installed tool runs against every process: `py-spy` prints the
# Python frames and `gdb` the native frames, which is what a hang inside a C/C++ library needs.
STACK_DUMP_TOOLS: tuple[tuple[str, str], ...] = (
    ("py-spy", "dump --pid {pid}"),
    ("gdb", "-p {pid} -batch -ex 'set pagination off' -ex 'thread apply all bt'"),
)
# `gdb` reads the symbols of every shared object of the target, which takes minutes for a
# process that maps the CANN libraries.
COMMAND_TIMEOUT_SECONDS = 120.0
# Once a dump has taken this long, the processes still pending are skipped.
TOTAL_TIMEOUT_SECONDS = 900.0

StackDumpTarget: TypeAlias = tuple[int, str]


def find_stack_dump_tools() -> list[tuple[str, str, str]]:
    """Return `(tool, path, arguments)` for every installed tool, in the order they should run."""
    tools = []
    for tool, arguments in STACK_DUMP_TOOLS:
        path = shutil.which(tool)
        if path is not None:
            tools.append((tool, path, arguments))
    return tools


def _run_stack_dump_tool(tool: str, path: str, arguments: str, pid: int) -> str:
    command = [path, *shlex.split(arguments.format(pid=pid))]
    try:
        result = subprocess.run(command, capture_output=True, text=True, timeout=COMMAND_TIMEOUT_SECONDS, check=False)
    except subprocess.TimeoutExpired:
        return f"<{tool} did not finish within {COMMAND_TIMEOUT_SECONDS:.0f}s>"
    output = f"{result.stdout}\n{result.stderr}".strip()
    if result.returncode != 0:
        # A failed attach says why, for example that the container is not allowed to ptrace.
        return f"<{tool} exited with code {result.returncode}>\n{output}"
    return output


def process_tree_targets(pid: int, label: str) -> list[StackDumpTarget]:
    """Return `(pid, label)` for the process and each of its descendants that are still alive."""
    try:
        root = psutil.Process(pid)
        processes = [root, *root.children(recursive=True)]
    except (psutil.NoSuchProcess, psutil.AccessDenied):
        # A process that already exited has nothing left to dump.
        return []
    targets = []
    for process in processes:
        with contextlib.suppress(psutil.NoSuchProcess, psutil.AccessDenied):
            targets.append((process.pid, f"{label} {process.name()}"))
    return targets


def dump_stacks(targets: Sequence[StackDumpTarget], total_timeout: float = TOTAL_TIMEOUT_SECONDS) -> None:
    """Print the stacks of every target with every installed tool.

    Each tool covers every target before the next tool starts, and the dump stops once
    `total_timeout` has elapsed. The fast tool therefore reaches every process even when the
    slow one runs out of time, so list the process that most likely hangs first.
    """
    tools = find_stack_dump_tools()
    if not tools:
        names = ", ".join(tool for tool, _ in STACK_DUMP_TOOLS)
        print(f"[stack_dump] no stack dump tool is installed ({names}); stacks cannot be printed", flush=True)
        return

    deadline = time.monotonic() + total_timeout
    for tool, path, arguments in tools:
        for index, (pid, label) in enumerate(targets):
            if time.monotonic() > deadline:
                pending = len(targets) - index
                print(
                    f"[stack_dump] {total_timeout:.0f}s budget exhausted; skipping {tool} for the remaining {pending}",
                    flush=True,
                )
                return
            print(f"[stack_dump] pid={pid} {label} [{tool}]", flush=True)
            print(_run_stack_dump_tool(tool, path, arguments, pid), flush=True)
