# Copyright (c) 2025 Huawei Technologies Co., Ltd. All Rights Reserved.
# Copyright 2023 The vLLM team.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# This file is a part of the vllm-ascend project.
#
"""Execute historical MRV1/MRV2 comparisons: serve, gate, collect, compare, manifest.

Real runs require ``--repo-root`` at the exact historical comparison revision
and its vLLM 0.33.0 environment. Current main has only MRV2. The standalone
collector/comparator and ``rehearse --stub`` remain usable on current main.

Every step guards the next one:

1. ``mrv_dual_run.py plan`` writes the two rewritten config trees; the serve
   command of the matching backend is rendered (never split: JSON arguments and
   `${VAR}` placeholders survive verbatim) and launched through ``sh -c``.
2. Readiness polls ``/health`` until the timeout; a dead, silent or port-owning
   server is aborted and killed before anything else runs.
3. The log gate calls ``mrv_dual_run.py verify-log``. Only an explicit
   ``... is set; using Model Runner V1|V2`` line passes; unset/fallback/
   contradictory logs abort and **no collect file is written**, so a failed run
   cannot leave half data that later looks complete.
4. ``mrv1_mrv2_compare.py collect`` replays the prompt set with the client env
   matching the server, then the server is stopped (SIGTERM, then kill) and the
   log hash is recorded.
5. After both backends, ``mrv1_mrv2_compare.py compare`` writes compare.md and
   compare.json. A comparison mismatch is a result (exit 1), not an
   orchestration failure.

``rehearse --stub`` runs exactly the same orchestration with an injectable serve
command and health URL: the bundled ``_stub-server`` answers ``/health`` and
``POST /v1/completions`` deterministically and prints a real runner log line, so
the rehearsal exercises the same ``Popen``, gate, collect and compare calls a real
NPU run would.

Only the standard library plus ``regex`` (the repository lint whitelist) is
imported. No command is ever handed to a shell keyword: the serve command is
rendered as one string and passed to ``Popen(["sh", "-c", rendered])``, and no
display string is split into tokens. Exit codes: 0 parity holds (PASS), 1 the
comparison reports a mismatch (FAIL), 2 unusable input, placeholder, readiness,
gate or collect failure, or the comparison is INCONCLUSIVE (evidence
insufficient).
"""

# ruff: noqa: E402

from __future__ import annotations

import os
import sys

# Running 'python tools/mrv_parity_run.py' puts tools/ first on sys.path, where
# the tools/bisect subpackage shadows the standard library bisect module that
# urllib.request -> tempfile -> random need. Drop that entry so the standard
# library always wins, exactly like tools/mrv1_mrv2_compare.py does.
_SCRIPT_DIR = os.path.dirname(os.path.realpath(__file__))
if sys.path and os.path.realpath(sys.path[0] or ".") == _SCRIPT_DIR:
    sys.path.pop(0)

import argparse
import atexit
import contextlib
import hashlib
import json
import math
import shlex
import signal
import socket
import subprocess
import time
import urllib.error
import urllib.request
from dataclasses import dataclass, field, replace
from datetime import datetime, timezone
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from importlib.machinery import EXTENSION_SUFFIXES
from pathlib import Path
from typing import Any

import regex as re

EXIT_OK, EXIT_MISMATCH, EXIT_INPUT_ERROR = 0, 1, 2
RUNNER_ENV = "VLLM_USE_V2_MODEL_RUNNER"
BACKENDS = ("mrv1", "mrv2")
BACKEND_VALUES = {"mrv1": "0", "mrv2": "1"}
LOG_TAGS = {"mrv1": "V1", "mrv2": "V2"}
MANIFEST_FIELDS = (
    "repo_commit", "vllm_release_tag", "image_tag", "cann_version", "torch_version", "torch_npu_version", "model_id",
    "model_revision", "hardware", "graph_mode", "config_yaml", "backend_expected", "server_log_sha256",
    "commands", "generated_at",
)  # fmt: skip
PLACEHOLDER_PATTERN = re.compile(r"\$\{(?P<name>[A-Za-z_][A-Za-z0-9_]*)\}")
SHELL_VAR_PATTERN = re.compile(r"\$(?P<name>[A-Za-z_][A-Za-z0-9_]*)")
PD_MARKERS = (
    "kv-transfer-config",
    "kv_transfer_config",
    "prefill-decode",
    "prefill_decode",
    "env_prefill",
    "env_decode",
)
SERVER_LOG_SHA256_NOTE = "null by design: one run has two server logs, so read backends.<backend>.log_sha256 instead"
SECTION_PATTERN = re.compile(r"^(?P<key>[A-Za-z_][A-Za-z0-9_]*)[ \t]*:")
TOOLS_DIR = Path(__file__).resolve().parent
REPO_ROOT = TOOLS_DIR.parent
HISTORICAL_REPO_COMMIT = "7d7cceaa1c779a5dafe6c0481f1db398f2ae6914"
HISTORICAL_VLLM_VERSION = "0.33.0"
HISTORICAL_VLLM_COMMIT = "4ba787ec9959e566d3b587a796dff07673324da5"
HISTORICAL_TORCH_VERSION = "2.10.0+cpu"
HISTORICAL_TORCH_NPU_VERSION = "2.10.0.post7"
DUAL_TOOL = TOOLS_DIR / "mrv_dual_run.py"
COMPARE_TOOL = TOOLS_DIR / "mrv1_mrv2_compare.py"
DEFAULT_REQUESTS = TOOLS_DIR / "mrv1_mrv2_prompts.jsonl"
RELEASE_TAG_FILE = ".github/vllm-release-tag.commit"
DEFAULT_PORT_BASE = 8000
DEFAULT_READINESS_TIMEOUT = 1800.0
CHILD_ENV_KEYS = (
    RUNNER_ENV,
    "SERVER_PORT",
    "PYTHONPATH",
    "ASCEND_RT_VISIBLE_DEVICES",
    "VLLM_ENGINE_READY_TIMEOUT_S",
    "VLLM_USE_MODELSCOPE",
    "VLLM_BATCH_INVARIANT",
    "VLLM_USE_BREAKABLE_CUDAGRAPH",
    "VLLM_ASCEND_MRV2_SEEDED_SAMPLING",
    "VLLM_ASCEND_UNFUSED_ADD_RMS_NORM",
    "VLLM_ASCEND_CANONICAL_SFA_INDICES",
    "HCCL_OP_EXPANSION_MODE",
    "HCCL_BUFFSIZE",
    "HCCL_DETERMINISTIC",
    "LCCL_DETERMINISTIC",
    "ATB_MATMUL_SHUFFLE_K_ENABLE",
    "ATB_LLM_LCOC_ENABLE",
    "OMP_NUM_THREADS",
)
REQUIRED_IDENTITY_FIELDS = ("model_revision", "cann_version", "torch_version", "torch_npu_version")
IDENTITY_FIELDS = (*REQUIRED_IDENTITY_FIELDS, "image_tag", "hardware", "graph_mode")
STUB_WARNING = "stub rehearsal output, not real measurement"
SIGNAL_ABORT_REASON: str | None = None
COMPARE_VERDICTS = {EXIT_OK: "pass", EXIT_MISMATCH: "fail", EXIT_INPUT_ERROR: "inconclusive"}
FORCE_KILL_SIGNAL = getattr(signal, "SIGKILL", 9)
DEFAULT_COLLECT_TIMEOUT = 3600.0
GATE_TIMEOUT_SECONDS = 120.0
PLAN_TIMEOUT_SECONDS = 300.0
GIT_TIMEOUT_SECONDS = 30.0
HEALTH_REQUEST_TIMEOUT_SECONDS = 2.0
PROBE_TIMEOUT_SECONDS = 0.2
PORT_DRAIN_GRACE_SECONDS = 2.0
HASH_CHUNK_BYTES = 65536
DEFAULT_STOP_GRACE = 10.0
DEFAULT_HEALTH_URL = "http://127.0.0.1:${PORT}/health"
DEFAULT_BASE_URL = "http://127.0.0.1:${PORT}"
DEFAULT_SERVE_COMMAND = (
    "{python} {tool} _stub-server --port ${PORT} --backend ${BACKEND} --log-mode ${STUB_LOG_MODE} "
    "--tokens ${STUB_TOKENS}"
)
STUB_LOG_MODES = ("explicit", "unset", "fallback", "both")
STUB_PROMPT_TOKENS = ("stub", "token") + tuple(f"word{index}" for index in range(2, 32))
STUB_PROMPT_LOGPROBS = tuple(-0.1 * (index + 1) for index in range(len(STUB_PROMPT_TOKENS)))
HEALTH_POLL_SECONDS = 0.2
PORT_DRAIN_POLL_SECONDS = 0.05
GROUP_REAP_POLL_SECONDS = 0.1
ATEXIT_STOP_GRACE_SECONDS = 1.0
REAP_TIMEOUT_SECONDS = 5.0
MAX_PARENT_CHAIN_DEPTH = 64
RESERVED_VARIABLES = (RUNNER_ENV, "SERVER_PORT", "PORT", "BACKEND", "CONFIG", "PYTHONPATH")

# Values substituted into a serve command end up in Popen(["sh", "-c", ...]).
# Reject characters that can start a new command, substitute a command or
# comment out the rest of the line; the templates themselves are trusted, the
# values are not.
SHELL_METACHARACTERS = frozenset(";|&$`<>\\\"'\n\r#!()")


def reject_shell_metacharacters(name: str, value: str) -> None:
    """Refuse a variable value that could change the meaning of a sh -c command."""
    offending = sorted({character for character in value if character in SHELL_METACHARACTERS})
    if offending:
        shown = ", ".join(repr(character) for character in offending)
        raise InputError(
            f"variable {name!r} contains shell metacharacter(s) {shown}; refusing to render it into a command"
        )


LIVE_PROCESSES: set[Any] = set()
LIVE_PORTS: set[int] = set()
LIVE_GROUPS: dict[int, int] = {}
SERVER_ROOTS: set[int] = set()
SERVER_PGIDS: set[int] = set()
MAX_STUB_TOKENS = len(STUB_PROMPT_TOKENS)
EXAMPLES = """examples:
  python tools/mrv_parity_run.py rehearse --stub --data-dir /tmp/t4rehearse
  python tools/mrv_parity_run.py run --configs GLM-5.2-W8A8C8-MTP-A5-dual-nodes --dest /tmp/t4dest \
      --data-dir /tmp/t4data --dry-run
  python tools/mrv_parity_run.py run --configs <config> --dest /tmp/t4dest --data-dir /tmp/t4data \
      --model-revision <revision> --cann-version <version> --torch-version <version> --torch-npu-version <version>
"""


class InputError(ValueError):
    """The request, the plan or the rendered command cannot be used."""


class Aborted(RuntimeError):
    """A run step failed and the run must stop without collecting any data."""


class SignalAbort(RuntimeError):
    """A termination signal arrived; child process groups were killed and the run aborts."""


def fail(message: str, code: int = EXIT_INPUT_ERROR) -> int:
    """Print one error on stderr and return the exit code that carries it."""
    print(f"error: {message}", file=sys.stderr)
    return code


def is_windows() -> bool:
    """Platform switch kept as a function so tests can patch it without touching os.name."""
    return os.name == "nt"


def _process_group_available() -> bool:
    """Whether this host can signal a whole process group."""
    return hasattr(os, "killpg") and hasattr(os, "getpgid")


def listening_pids(port: int) -> list[int]:
    """PIDs in LISTEN state on a port; a missing query tool warns and yields []."""
    if is_windows():
        try:
            result = subprocess.run(["netstat", "-ano", "-p", "TCP"], capture_output=True, text=True, check=False)
        except OSError as exc:
            print(f"warning: cannot list listeners on port {port}: {exc}", file=sys.stderr)
            return []
        pids: set[int] = set()
        for line in result.stdout.splitlines():
            fields = line.split()
            if len(fields) >= 5 and fields[0] == "TCP" and fields[1].endswith(f":{port}") and fields[3] == "LISTENING":
                with contextlib.suppress(ValueError):
                    pids.add(int(fields[4]))
        return sorted(pids)
    try:
        result = subprocess.run(
            ["lsof", "-nP", f"-iTCP:{port}", "-sTCP:LISTEN", "-t"],
            capture_output=True,
            text=True,
            check=False,
        )
    except FileNotFoundError:
        print(
            f"warning: lsof is unavailable; cannot attribute a listener on port {port}; leaving it alone",
            file=sys.stderr,
        )
        return []
    except OSError as exc:
        print(f"warning: cannot list listeners on port {port}: {exc}", file=sys.stderr)
        return []
    pids = set()
    for token in result.stdout.split():
        with contextlib.suppress(ValueError):
            pids.add(int(token))
    return sorted(pids)


def _windows_parent_map() -> dict[int, int] | None:
    """PID -> parent PID for the whole host, or None when the query is unavailable."""
    script = "Get-CimInstance Win32_Process | Select-Object ProcessId,ParentProcessId | ConvertTo-Json -Compress"
    try:
        result = subprocess.run(
            ["powershell", "-NoProfile", "-Command", script], capture_output=True, text=True, check=False
        )
    except OSError:
        return None
    if result.returncode != 0 or not result.stdout.strip():
        return None
    try:
        payload = json.loads(result.stdout)
    except json.JSONDecodeError:
        return None
    items = [payload] if isinstance(payload, dict) else payload
    if not isinstance(items, list):
        return None
    parents: dict[int, int] = {}
    for item in items:
        if not isinstance(item, dict):
            continue
        with contextlib.suppress(KeyError, TypeError, ValueError):
            parents[int(item["ProcessId"])] = int(item["ParentProcessId"])
    return parents


def pid_owned_by_server(pid: int) -> bool:
    """True only for a pid inside a server tree launched by this process.

    The executor's own pid/pgid and the collect clients are never owned by a
    server tree, so a foreign listener is never killed.
    """
    if pid == os.getpid():
        return False
    if is_windows():
        parents = _windows_parent_map()
        if not parents:
            return False
        current = pid
        for _ in range(MAX_PARENT_CHAIN_DEPTH):
            if current in SERVER_ROOTS:
                return True
            if not current:
                return False
            current = parents.get(current, 0)
        return False
    try:
        pgid = os.getpgid(pid)
    except OSError:
        return False
    with contextlib.suppress(OSError):
        if pgid == os.getpgid(0):
            return False
    return pgid in SERVER_PGIDS or pid in SERVER_ROOTS


def owned_listeners(port: int) -> tuple[list[int], list[int]]:
    """Split the listeners on a port into this run's server tree and everything else."""
    owned: list[int] = []
    external: list[int] = []
    for pid in listening_pids(port):
        if pid_owned_by_server(pid):
            owned.append(pid)
        else:
            external.append(pid)
    return owned, external


def kill_port_owners(port: int) -> bool:
    """Kill only owned listeners left on our port; foreign listeners get a warning."""
    owned, external = owned_listeners(port)
    if external:
        print(
            f"warning: port {port} is held by process(es) {external} outside this run's server tree; "
            "leaving them alone",
            file=sys.stderr,
        )
    if not owned:
        return False
    for pid in owned:
        if is_windows():
            subprocess.run(["taskkill", "/F", "/T", "/PID", str(pid)], capture_output=True, check=False)
        else:
            with contextlib.suppress(OSError):
                os.kill(pid, signal.SIGTERM)
    if not is_windows():
        deadline = time.monotonic() + PORT_DRAIN_GRACE_SECONDS
        while time.monotonic() < deadline and listening_pids(port):
            time.sleep(PORT_DRAIN_POLL_SECONDS)
        for pid in owned:
            with contextlib.suppress(OSError):
                os.kill(pid, FORCE_KILL_SIGNAL)
    return True


def terminate_process_groups(grace: float = DEFAULT_STOP_GRACE) -> None:
    """SIGTERM the server groups, wait grace, then SIGKILL survivors; used by the handler and atexit."""
    for process in list(LIVE_PROCESSES):
        try:
            if process.poll() is not None:
                continue
            if is_windows():
                subprocess.run(["taskkill", "/F", "/T", "/PID", str(process.pid)], capture_output=True, check=False)
            else:
                pgid = LIVE_GROUPS.get(process.pid)
                if pgid is not None:
                    with contextlib.suppress(OSError):
                        os.killpg(pgid, signal.SIGTERM)
                else:
                    with contextlib.suppress(OSError):
                        process.terminate()
        except (OSError, AttributeError):
            with contextlib.suppress(OSError):
                process.terminate()
    deadline = time.monotonic() + max(0.0, grace)
    while time.monotonic() < deadline and any(p.poll() is None for p in LIVE_PROCESSES):
        time.sleep(GROUP_REAP_POLL_SECONDS)
    for process in list(LIVE_PROCESSES):
        if process.poll() is not None:
            continue
        if is_windows():
            subprocess.run(["taskkill", "/F", "/T", "/PID", str(process.pid)], capture_output=True, check=False)
        else:
            pgid = LIVE_GROUPS.get(process.pid)
            if pgid is not None:
                with contextlib.suppress(OSError):
                    os.killpg(pgid, FORCE_KILL_SIGNAL)
            else:
                with contextlib.suppress(OSError):
                    process.kill()
    for port in list(LIVE_PORTS):
        with contextlib.suppress(OSError):
            kill_port_owners(port)


def cleanup_live_processes() -> None:
    """Kill every server this process still owns; registered with atexit."""
    terminate_process_groups(grace=ATEXIT_STOP_GRACE_SECONDS)
    for process in list(LIVE_PROCESSES):
        try:
            if process.poll() is None:
                process.kill()
                process.wait(timeout=REAP_TIMEOUT_SECONDS)
        except (OSError, subprocess.TimeoutExpired):
            pass
        LIVE_PROCESSES.discard(process)


def handle_termination(signum: int, frame: Any) -> None:
    """Signal handler: signal the child groups, wait their grace, then kill survivors."""
    global SIGNAL_ABORT_REASON
    signame = signal.Signals(signum).name if signum in signal.valid_signals() else str(signum)
    SIGNAL_ABORT_REASON = f"terminated by {signame}"
    terminate_process_groups()
    raise SignalAbort(SIGNAL_ABORT_REASON)


def install_signal_handlers() -> list[str]:
    """Install SIGTERM/SIGINT/SIGHUP handlers; returns the names that were installed."""
    installed: list[str] = []
    for name in ("SIGTERM", "SIGINT", "SIGHUP", "SIGBREAK"):
        signum = getattr(signal, name, None)
        if signum is None:
            continue
        try:
            signal.signal(signum, handle_termination)
        except (OSError, ValueError):
            continue
        installed.append(name)
    return installed


atexit.register(cleanup_live_processes)


@dataclass(frozen=True)
class CommandResult:
    """The parts of a finished child command this tool reasons about."""

    returncode: int
    stdout: str = ""
    stderr: str = ""


@dataclass
class Launch:
    """A running server process and the log file it writes to."""

    process: Any
    log_path: Path
    port: int | None = None


@dataclass(frozen=True)
class Options:
    """Everything the orchestration needs that the CLI can change."""

    dest: Path
    requests: Path
    health_url: str
    base_url: str
    port_base: int
    readiness_timeout: float | None
    collect_timeout: float
    stop_grace: float
    variables: dict[str, str]
    dry_run: bool
    allow_single_command: bool
    reuse_dir: bool
    image_tag: str | None = None
    cann_version: str | None = None
    torch_version: str | None = None
    torch_npu_version: str | None = None
    model_revision: str | None = None
    hardware: str | None = None
    graph_mode: str | None = None
    glm_mixed: bool = False
    repo_root: Path | None = None
    native_extension: dict[str, str] | None = None

    @property
    def runtime_root(self) -> Path:
        """Repository whose configs and runtime the historical launch uses."""
        return self.repo_root if self.repo_root is not None else REPO_ROOT


@dataclass
class ConfigPlan:
    """One config to run: its rewritten copies, its model and its serve commands."""

    slug: str
    index: int
    data_dir: Path
    config_yaml: str | None
    model: str
    commands: dict[str, str]
    copies: dict[str, Path]
    env: dict[str, str] = field(default_factory=dict)
    command_count: int = 1
    command_counts: dict[str, int] = field(default_factory=dict)
    single_command_override: bool = False
    run_mode: str = "real"
    engine_ready_timeout: float | None = None


@dataclass
class BackendRun:
    """What one backend produced; a step that never ran leaves its values None."""

    backend: str
    port: int = 0
    log_path: Path | None = None
    collect_path: Path | None = None
    rendered: str | None = None
    readiness_s: float | None = None
    log_sha256: str | None = None
    exit_status: int | None = None
    collect_exit: int | None = None
    collect_records: int | None = None
    gate_stdout: str | None = None
    env_overrides: dict[str, str] = field(default_factory=dict)
    collect_argv: list[str] = field(default_factory=list)
    ignored_commands: int = 0
    missing_placeholders: list[dict[str, Any]] = field(default_factory=list)
    unresolved_variables: list[dict[str, Any]] = field(default_factory=list)
    resolved_from_environ: list[str] = field(default_factory=list)
    serve_command: str | None = None
    child_env_subset: dict[str, str] = field(default_factory=dict)
    readiness_timeout: float | None = None
    readiness_source: str | None = None


def _process_group_alive(pgid: int) -> bool:
    """Whether any process is still a member of the POSIX process group."""
    try:
        os.killpg(pgid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    return True


def _signal_process_group(pgid: int, sig: int) -> None:
    with contextlib.suppress(OSError):
        os.killpg(pgid, sig)


def _wait_process_group(pgid: int, timeout: float) -> bool:
    """Wait for the group to become empty; True when it did."""
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if not _process_group_alive(pgid):
            return True
        time.sleep(0.05)
    return not _process_group_alive(pgid)


class Executor:
    """Runs child commands and servers; the unit tests substitute this class."""

    def run(
        self, argv: list[str], cwd: Path, env: dict[str, str] | None = None, timeout: float | None = None
    ) -> CommandResult:
        """Run one CLI command without a shell and capture its output."""
        completed = subprocess.run(
            argv, cwd=str(cwd), env=env, capture_output=True, text=True, timeout=timeout, check=False
        )
        return CommandResult(completed.returncode, completed.stdout, completed.stderr)

    def launch(self, rendered: str, cwd: Path, env: dict[str, str], log_path: Path, port: int | None) -> Launch:
        """Start one server through ``sh -c`` with its log redirected to a file."""
        log_path.parent.mkdir(parents=True, exist_ok=True)
        with log_path.open("w", encoding="utf-8") as handle:
            process = subprocess.Popen(
                ["sh", "-c", rendered],
                cwd=str(cwd),
                env=env,
                stdout=handle,
                stderr=subprocess.STDOUT,
                start_new_session=True,
            )
        LIVE_PROCESSES.add(process)
        if port is not None:
            LIVE_PORTS.add(port)
        pgid: int | None = None
        if _process_group_available():
            with contextlib.suppress(OSError):
                pgid = os.getpgid(process.pid)
        SERVER_ROOTS.add(process.pid)
        if pgid is not None:
            SERVER_PGIDS.add(pgid)
            LIVE_GROUPS[process.pid] = pgid
        return Launch(process, log_path, port)

    def stop(self, launch: Launch, grace: float) -> int | None:
        """Stop a server tree: taskkill /T on Windows, the POSIX process group otherwise."""
        process = launch.process
        pgid = LIVE_GROUPS.get(process.pid)
        if is_windows():
            # A reaped pid may already belong to another process: never taskkill it.
            if process.poll() is None:
                subprocess.run(["taskkill", "/F", "/T", "/PID", str(process.pid)], capture_output=True, check=False)
            if process.poll() is None:
                with contextlib.suppress(subprocess.TimeoutExpired):
                    process.wait(timeout=grace)
                if process.poll() is None:
                    process.kill()
        elif pgid is not None:
            # The group can outlive its leader, so inspect the pgid rather than
            # the root Popen: a shell that exited early must not hide children.
            if _process_group_alive(pgid):
                _signal_process_group(pgid, signal.SIGTERM)
                if not _wait_process_group(pgid, grace):
                    _signal_process_group(pgid, FORCE_KILL_SIGNAL)
                    _wait_process_group(pgid, grace)
            with contextlib.suppress(subprocess.TimeoutExpired):
                process.wait(timeout=grace)
        else:
            if process.poll() is None:
                with contextlib.suppress(OSError):
                    process.terminate()
            try:
                process.wait(timeout=grace)
            except subprocess.TimeoutExpired:
                with contextlib.suppress(OSError):
                    process.kill()
                with contextlib.suppress(subprocess.TimeoutExpired):
                    process.wait(timeout=grace)
        if launch.port is not None:
            kill_port_owners(launch.port)
            LIVE_PORTS.discard(launch.port)
        LIVE_PROCESSES.discard(process)
        SERVER_ROOTS.discard(process.pid)
        if pgid is not None and not _process_group_alive(pgid):
            SERVER_PGIDS.discard(pgid)
            LIVE_GROUPS.pop(process.pid, None)
        return process.returncode


def indent_of(line: str) -> int:
    """Leading whitespace count of one line."""
    return len(line) - len(line.lstrip())


def scan_scalar(raw: str) -> str | None:
    """Read a one line yaml scalar, dropping quotes and a trailing comment."""
    text = raw.strip()
    if not text or text.startswith("#"):
        return None
    if len(text) >= 2 and text[0] in "'\"" and text[-1] == text[0]:
        return text[1:-1]
    return text.split(" #", 1)[0].strip() or None


def top_section(lines: list[str], key: str) -> tuple[int, int] | None:
    """Line range of one top level yaml key."""
    for index, line in enumerate(lines):
        match = SECTION_PATTERN.match(line)
        if match is None or match.group("key") != key:
            continue
        for later in range(index + 1, len(lines)):
            if SECTION_PATTERN.match(lines[later]) is not None:
                return index, later
        return index, len(lines)
    return None


def anchor_index(lines: list[str], name: str) -> int | None:
    """Line index where ``&name`` is defined."""
    pattern = re.compile(r"&[ \t]*" + re.escape(name) + r"\b")
    return next((index for index, line in enumerate(lines) if indent_of(line) == 0 and pattern.search(line)), None)


def mapping_entries(lines: list[str], key_index: int, key_indent: int, depth: int = 0) -> dict[str, str]:
    """Env entries of one yaml mapping, resolving ``<<: *anchor`` merges."""
    if depth > 5:
        raise InputError("yaml anchor chain is too deep or recursive")
    entries: dict[str, str] = {}
    for index in range(key_index + 1, len(lines)):
        line = lines[index]
        body = line.strip()
        if not body or body.startswith("#"):
            continue
        if indent_of(line) <= key_indent:
            break
        if body.startswith("<<:"):
            name = body.split("*")[-1].strip()
            anchor = anchor_index(lines, name)
            if anchor is None:
                raise InputError(f"yaml anchor &{name} is not defined")
            entries.update(mapping_entries(lines, anchor, indent_of(lines[anchor]), depth + 1))
            continue
        key, separator, raw = body.partition(":")
        value = scan_scalar(raw) if separator else None
        if value is not None:
            entries[key.strip()] = value
    return entries


def env_float(env: dict[str, str], name: str) -> float | None:
    """Read a positive float from a config env mapping; unusable values are ignored."""
    raw = env.get(name)
    if raw is None:
        return None
    try:
        value = float(raw)
    except ValueError:
        return None
    return value if value > 0 else None


def config_env(text: str) -> dict[str, str]:
    """The env mapping the case runner would export for this config's first case/node."""
    lines = text.splitlines()
    for section_key in ("templates", "deployment", "test_cases"):
        section = top_section(lines, section_key)
        if section is None:
            continue
        start, end = section
        item = next((index for index in range(start + 1, end) if lines[index].lstrip().startswith("-")), None)
        if item is None:
            continue
        pattern = re.compile(r"^(?P<lead>[ \t]*(?:-[ \t]*)?)envs[ \t]*:(?P<rest>.*)$")
        found = None
        for index in range(item, end):
            match = pattern.match(lines[index])
            if match is not None:
                found = (index, len(match.group("lead")), match.group("rest"))
                break
        if found is None:
            continue
        key_index, key_indent, rest = found
        raw = rest.strip()
        if raw.startswith("*"):
            name = raw.split("*")[-1].strip()
            anchor = anchor_index(lines, name)
            if anchor is None:
                raise InputError(f"yaml anchor &{name} is not defined")
            return mapping_entries(lines, anchor, indent_of(lines[anchor]))
        return mapping_entries(lines, key_index, key_indent)
    return {}


def top_scalar(text: str, key: str) -> str | None:
    """Value of one top level yaml scalar."""
    match = re.search(rf"(?m)^{re.escape(key)}:[ \t]*(?P<rest>[^\n#]*)", text)
    return scan_scalar(match.group("rest")) if match is not None else None


def config_num_nodes(text: str) -> int | None:
    """The num_nodes header of a config, None when the config is single node."""
    raw = top_scalar(text, "num_nodes")
    try:
        return int(raw) if raw is not None else None
    except ValueError:
        return None


def is_pd_config(rel: str, text: str) -> bool:
    """Whether a config describes a prefill/decode disaggregated deployment."""
    if "-PD" in Path(rel).stem.upper() or "-PD." in rel.upper():
        return True
    lowered = text.lower()
    return any(marker in lowered for marker in PD_MARKERS)


def single_command_problem(
    rel: str, count: int, carrier: str | None, num_nodes: int | None, pd: bool, allow: bool
) -> str | None:
    """Refuse to run only the first of several node commands, and say why."""
    if count <= 1:
        return None
    if not allow:
        return (
            f"{rel}: {count} serve commands (one per node); running only the first would drop {count - 1} of them. "
            "Pass --allow-single-command only for an otherwise single-node config"
        )
    if carrier == "external_templates":
        return (
            f"{rel}: external_templates configs need every node command; this executor cannot run them, "
            "not even with --allow-single-command"
        )
    if num_nodes is not None and num_nodes > 1:
        return f"{rel}: num_nodes={num_nodes}; multi-node launch is out of scope, not even with --allow-single-command"
    if pd:
        return (
            f"{rel}: PD (prefill/decode disaggregated) configs are out of scope, not even with --allow-single-command"
        )
    return None


def format_variable_problems(plan: ConfigPlan, backend: str, problems: list[dict[str, Any]]) -> str:
    """One message that names every missing placeholder and unresolved shell variable."""
    placeholders = [item for item in problems if item["kind"] == "placeholder"]
    variables = [item for item in problems if item["kind"] == "variable"]
    parts: list[str] = []
    if placeholders:
        parts.append(f"unresolved placeholder(s) {json.dumps(placeholders)}; pass --var NAME=VALUE")
    if variables:
        parts.append(f"unresolved variable(s) {json.dumps(variables)}; pass --var NAME=VALUE or export them")
    return f"{plan.config_yaml or plan.slug} ({backend}): " + "; ".join(parts)


def validate_url(url: str, option: str) -> None:
    """Refuse a URL that cannot be polled, before any server is launched.

    ``urllib`` reports a URL without a scheme as a transport error, so readiness
    polling would retry it until the whole budget (1800 s by default) is gone and
    then blame the server. Failing here names the option instead.
    """
    if not url.lower().startswith(("http://", "https://")):
        raise InputError(f"{option} must start with http:// or https://, got {url!r}")


def base_variables(port: int, backend: str) -> dict[str, str]:
    """Variables every serve command, health URL and base URL may use."""
    value = BACKEND_VALUES[backend]
    return {"PORT": str(port), "SERVER_PORT": str(port), "BACKEND": backend, RUNNER_ENV: value}


def port_for(port_base: int, config_index: int, backend: str) -> int:
    """Port for one config/backend pair; the two backends of a config never collide."""
    return port_base + config_index * len(BACKENDS) + BACKENDS.index(backend)


def port_is_open(port: int) -> bool:
    """Whether something already listens on the loopback port."""
    with socket.socket() as sock:
        sock.settimeout(PROBE_TIMEOUT_SECONDS)
        return sock.connect_ex(("127.0.0.1", port)) == 0


def sha256_file(path: Path) -> str:
    """SHA256 of a file, read in chunks."""
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(HASH_CHUNK_BYTES), b""):
            digest.update(chunk)
    return digest.hexdigest()


def tail_of(path: Path, limit: int = 20) -> str:
    """Last lines of a log, for an abort message."""
    try:
        lines = path.read_text(encoding="utf-8", errors="replace").splitlines()
    except OSError:
        return ""
    return "\n".join(lines[-limit:])


def wait_for_health(url: str, process: Any, timeout: float) -> float:
    """Poll ``url`` until it answers; abort on timeout or on a server that already exited."""
    started = time.monotonic()
    deadline = started + timeout
    while time.monotonic() < deadline:
        if process is not None and process.poll() is not None:
            raise Aborted(f"server exited with {process.returncode} before it became ready")
        try:
            with urllib.request.urlopen(url, timeout=HEALTH_REQUEST_TIMEOUT_SECONDS):
                return round(time.monotonic() - started, 3)
        except (urllib.error.URLError, OSError):
            time.sleep(HEALTH_POLL_SECONDS)
    raise Aborted(f"server was not ready within {timeout}s ({url})")


def git_head(repo_root: Path | None = None) -> str | None:
    """HEAD commit of the repository, or None when git cannot answer."""
    try:
        completed = subprocess.run(
            ["git", "-C", str(repo_root or REPO_ROOT), "rev-parse", "HEAD"],
            capture_output=True,
            text=True,
            timeout=GIT_TIMEOUT_SECONDS,
            check=False,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    return (completed.stdout.strip() or None) if completed.returncode == 0 else None


def read_release_tag(repo_root: Path | None = None) -> str | None:
    """The aligned vLLM release tag, or None when unreadable."""
    try:
        tag = ((repo_root or REPO_ROOT) / RELEASE_TAG_FILE).read_text(encoding="utf-8").strip()
    except OSError:
        return None
    return tag or None


def utc_now() -> str:
    """Current UTC time as an ISO 8601 string ending in Z."""
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat().replace("+00:00", "Z")


def record_command(
    records: list[dict[str, Any]],
    stage: str,
    backend: str | None,
    argv: list[str],
    cwd: Path,
    env_overrides: dict[str, str],
    result: CommandResult | None,
    *,
    timeout_s: float | None = None,
) -> None:
    """Append one child command to the manifest command log."""
    records.append(
        {
            "stage": stage,
            "backend": backend,
            "argv": list(argv),
            "cwd": str(cwd),
            "env": {key: value for key, value in env_overrides.items() if key in CHILD_ENV_KEYS},
            "returncode": result.returncode if result is not None else None,
            **({"timeout_s": timeout_s} if timeout_s is not None else {}),
        }
    )


class VariableResolver:
    """Expand ``${VAR}`` and bare ``$VAR`` with --var > config env > os.environ precedence.

    Env values reach the child process as a mapping, so no shell expands them:
    this class is the only place that turns ``$PYTHON_LIB_DIR`` into a path.
    A variable that references itself (``$LD_LIBRARY_PATH`` inside
    ``LD_LIBRARY_PATH``) takes the previous ``os.environ`` value instead of
    recursing, so prepending to a path cannot loop.
    """

    def __init__(self, variables: dict[str, str], config_env: dict[str, str], environ: Any) -> None:
        self.variables = dict(variables)
        self.raw = dict(config_env)
        self.environ = environ
        self.rendered: dict[str, str] = {}
        self.problems: dict[str, list[tuple[str, str]]] = {}
        self.resolved_from_environ: set[str] = set()
        self.busy: set[str] = set()

    def value_of(self, name: str, owner: str | None) -> str | None:
        """Resolve one variable name; ``owner`` enables the self-reference rule."""
        if name in self.variables:
            return self.variables[name]
        if name == owner:
            value = self.environ.get(name)
            if value is not None:
                self.resolved_from_environ.add(name)
            return value
        if name in self.rendered:
            return self.rendered[name]
        if name in self.raw:
            return self.render_env(name)
        value = self.environ.get(name)
        if value is not None:
            self.resolved_from_environ.add(name)
        return value

    def render_env(self, key: str) -> str | None:
        """Render one config env value, expanding the variables it references."""
        if key in self.rendered:
            return self.rendered[key]
        if key in self.busy or key not in self.raw:
            return None
        self.busy.add(key)
        text, missing = self.expand(self.raw[key], owner=key)
        self.busy.discard(key)
        self.problems[key] = missing
        if missing:
            return None
        self.rendered[key] = text
        return text

    def expand(
        self,
        text: str,
        owner: str | None = None,
        substitute_bare: bool = True,
        shell_context: bool = False,
    ) -> tuple[str, list[tuple[str, str]]]:
        """Expand placeholders and optionally bare variables; report whatever is left.

        With shell_context=True the rendered text is about to be spliced into a command
        run by sh -c, so a value containing shell metacharacters is rejected
        instead of being rendered.
        """
        missing: list[tuple[str, str]] = []

        def placeholder(match: Any) -> str:
            value = self.value_of(match.group("name"), owner)
            if value is None:
                missing.append((match.group("name"), "placeholder"))
                return match.group(0)
            if shell_context:
                reject_shell_metacharacters(match.group("name"), value)
            return value

        expanded = PLACEHOLDER_PATTERN.sub(placeholder, text)

        def bare(match: Any) -> str:
            value = self.value_of(match.group("name"), owner)
            if value is None:
                missing.append((match.group("name"), "variable"))
                return match.group(0)
            if substitute_bare and shell_context:
                reject_shell_metacharacters(match.group("name"), value)
            return value if substitute_bare else match.group(0)

        expanded = SHELL_VAR_PATTERN.sub(bare, expanded)
        return expanded, missing

    def render_all_env(self) -> tuple[dict[str, str], dict[str, list[tuple[str, str]]]]:
        """Render every config env value; return the values plus the per-key problems."""
        for key in self.raw:
            self.render_env(key)
        return dict(self.rendered), {key: value for key, value in self.problems.items() if value}


def served_model_name(command: str, checkpoint: str, resolver: VariableResolver) -> str:
    """Return the first explicit HTTP model alias, or the checkpoint vLLM serves by default."""
    flag = "--served-model-name"
    if flag not in command:
        return checkpoint
    try:
        args = iter(shlex.split(command))
    except ValueError as exc:
        raise InputError(f"cannot read {flag} from the serve command: {exc}") from exc
    for arg in args:
        option, equals, value = arg.partition("=")
        if option == flag:
            name = value if equals else next(args, "")
            if not name or (not equals and name.startswith("-")):
                raise InputError(f"{flag} requires a model name")
            return resolver.expand(name)[0]
    return checkpoint


def collect_command(model: str, options: Options, run: BackendRun, base_url: str) -> list[str]:
    """The ``mrv1_mrv2_compare.py collect`` argv for one backend."""
    return [
        sys.executable,
        str(COMPARE_TOOL),
        "collect",
        "--backend",
        run.backend,
        "--base-url",
        base_url,
        "--model",
        model,
        *(["--glm-mixed"] if options.glm_mixed else ["--requests", str(options.requests)]),
        "--out",
        str(run.collect_path),
    ]


def effective_readiness_timeout(plan: ConfigPlan, options: Options) -> tuple[float, str]:
    """Resolve the readiness budget: the config value wins unless the CLI asks for more.

    The config's VLLM_ENGINE_READY_TIMEOUT_S describes the model load budget, so
    the default 1800 s is only a fallback; an explicit --readiness-timeout may
    enlarge it but never silently shorten what the config asked for.
    """
    config_value = plan.engine_ready_timeout
    cli_value = options.readiness_timeout
    if cli_value is None:
        if config_value is not None:
            return config_value, "config"
        return DEFAULT_READINESS_TIMEOUT, "default"
    if config_value is not None and config_value > cli_value:
        return config_value, "config"
    return cli_value, "cli"


def execute_backend(
    plan: ConfigPlan, run: BackendRun, options: Options, executor: Executor, records: list[dict[str, Any]]
) -> None:
    """Launch, gate, collect and stop one backend; mutate ``run`` with what happened."""
    run.port = port_for(options.port_base, plan.index, run.backend)
    if plan.single_command_override:
        run.ignored_commands = max(0, plan.command_counts.get(run.backend, plan.command_count) - 1)
    variables = dict(options.variables)
    variables.update(base_variables(run.port, run.backend))
    variables["CONFIG"] = str(plan.copies[run.backend])
    resolver = VariableResolver(variables, plan.env, os.environ)
    problems: list[dict[str, Any]] = []
    seen: set[tuple[str, str, str]] = set()

    def record(entries: list[tuple[str, str]], location: str) -> None:
        for name, kind in entries:
            key = (name, location, kind)
            if key in seen:
                continue
            seen.add(key)
            problems.append(
                {
                    "config": plan.config_yaml or plan.slug,
                    "backend": run.backend,
                    "variable": name,
                    "location": location,
                    "kind": kind,
                }
            )

    rendered, missing = resolver.expand(plan.commands[run.backend], substitute_bare=False, shell_context=True)
    run.rendered = rendered
    record(missing, "command")
    health_url, health_missing = resolver.expand(options.health_url, substitute_bare=False)
    record(health_missing, "health")
    base_url, base_missing = resolver.expand(options.base_url, substitute_bare=False)
    record(base_missing, "base")
    # A URL that still carries an unresolved variable is reported through the
    # variable problem list (and refused as unusable input); checking its scheme
    # here would replace that message with a misleading one about the option.
    if not health_missing:
        validate_url(health_url, "--health-url")
    if not base_missing:
        validate_url(base_url, "--base-url")
    rendered_env, env_problems = resolver.render_all_env()
    for name, entries in env_problems.items():
        record(entries, f"env:{name}")
    overrides = {name: rendered_env.get(name, plan.env[name]) for name in plan.env}
    # --var values reach the child through os.environ below; the whitelisted ones
    # are part of what the manifest has to prove about the server environment.
    overrides.update({name: value for name, value in options.variables.items() if name in CHILD_ENV_KEYS})
    overrides[RUNNER_ENV] = BACKEND_VALUES[run.backend]
    overrides["SERVER_PORT"] = str(run.port)
    if options.repo_root is not None and plan.run_mode == "real":
        overrides["PYTHONPATH"] = str(options.runtime_root) + (
            os.pathsep + os.environ["PYTHONPATH"] if os.environ.get("PYTHONPATH") else ""
        )
        # Invoke the selected historical environment's interpreter, not an
        # unrelated vllm executable found earlier on PATH.
        if not rendered.startswith("vllm serve "):
            raise InputError("historical configs must start their command with 'vllm serve '")
        rendered = f"{shlex.quote(sys.executable)} -m vllm.entrypoints.cli.main " + rendered[len("vllm ") :]
        run.rendered = rendered
    run.env_overrides = overrides
    run.resolved_from_environ = sorted(resolver.resolved_from_environ)
    run.readiness_timeout, run.readiness_source = effective_readiness_timeout(plan, options)
    run.serve_command = rendered
    run.child_env_subset = {key: overrides[key] for key in CHILD_ENV_KEYS if key in overrides}
    run.log_path = plan.data_dir / run.backend / "server.log"
    run.collect_path = plan.data_dir / run.backend / "collect.jsonl"
    api_model = served_model_name(rendered, plan.model, resolver)
    run.collect_argv = collect_command(api_model, options, run, base_url)
    run.missing_placeholders = [item for item in problems if item["kind"] == "placeholder"]
    run.unresolved_variables = [item for item in problems if item["kind"] == "variable"]
    if problems and not options.dry_run:
        raise InputError(format_variable_problems(plan, run.backend, problems))
    if options.dry_run:
        return
    if port_is_open(run.port):
        raise Aborted(f"port {run.port} is already in use before the {run.backend} server starts")
    env = {**os.environ, **overrides, **options.variables}
    launch: Launch | None = None
    log_path = run.log_path
    try:
        try:
            launch = executor.launch(rendered, options.runtime_root, env, log_path, run.port)
        except OSError as exc:
            # A missing sh, a refused exec or an unreadable log must abort with a
            # manifest, never with a traceback.
            raise Aborted(f"cannot launch the {run.backend} server: {exc}") from exc
        run.readiness_s = wait_for_health(
            health_url, launch.process, run.readiness_timeout or DEFAULT_READINESS_TIMEOUT
        )
        gate_argv = [sys.executable, str(DUAL_TOOL), "verify-log", "--log", str(log_path), "--expect", run.backend]
        gate = executor.run(gate_argv, options.runtime_root, env, GATE_TIMEOUT_SECONDS)
        record_command(records, "verify-log", run.backend, gate_argv, options.runtime_root, overrides, gate)
        run.gate_stdout = gate.stdout.strip() or None
        if gate.returncode != 0:
            detail = (gate.stderr or gate.stdout).strip() or tail_of(log_path)
            raise Aborted(f"{run.backend} log gate failed with {gate.returncode}: {detail}")
        try:
            collected = executor.run(run.collect_argv, options.runtime_root, env, options.collect_timeout)
        except subprocess.TimeoutExpired as exc:
            record_command(
                records,
                "collect",
                run.backend,
                run.collect_argv,
                options.runtime_root,
                overrides,
                None,
                timeout_s=exc.timeout,
            )
            raise Aborted(f"{run.backend} collect timed out after {exc.timeout:g}s") from exc
        record_command(records, "collect", run.backend, run.collect_argv, options.runtime_root, overrides, collected)
        run.collect_exit = collected.returncode
        if collected.returncode != 0:
            raise Aborted(f"{run.backend} collect failed with {collected.returncode}: {collected.stderr.strip()}")
        run.collect_records = count_records(run.collect_path)
    finally:
        if launch is not None:
            run.exit_status = executor.stop(launch, options.stop_grace)
        if log_path.is_file():
            run.log_sha256 = sha256_file(log_path)


def count_records(path: Path | None) -> int | None:
    """Number of JSONL records in a collect output, None when unreadable."""
    if path is None or not path.is_file():
        return None
    return sum(1 for line in path.read_text(encoding="utf-8").splitlines() if line.strip())


def validate_data_dir(data_dir: Path) -> None:
    """Refuse a --data-dir that exists as a regular file, before anything mkdirs it."""
    if data_dir.exists() and data_dir.is_file():
        raise InputError(f"--data-dir {data_dir} is a regular file, not a directory")


def prepare_data_dir(data_dir: Path, reuse: bool) -> tuple[bool, list[str]]:
    """Refuse a non-empty data dir unless --reuse-dir, and move old comparison reports out.

    The old reports are archived (reuse) or must not exist (fresh dir), so compare
    can rely on a report being newly written instead of guessing from its mtime.
    """
    validate_data_dir(data_dir)
    if not data_dir.exists():
        return False, []
    if not any(data_dir.iterdir()):
        return False, []
    if not reuse:
        raise InputError(f"--data-dir {data_dir} already exists and is not empty; pass --reuse-dir to continue in it")
    archived: list[str] = []
    for name, previous_name in (("compare.md", "compare.prev.md"), ("compare.json", "compare.prev.json")):
        report = data_dir / name
        if report.is_file():
            previous = data_dir / previous_name
            report.replace(previous)
            archived.append(str(previous))
    for name in ("compare.md", "compare.json"):
        leftover = data_dir / name
        if leftover.exists():
            leftover.unlink()
    return True, archived


def report_residual_servers(ports: list[int]) -> bool:
    """Report listeners left on our ports; False only for owned (server tree) leftovers.

    A foreign listener on the same port is only a warning: it belongs to another
    process and must not change this run's exit code.
    """
    leaked = False
    for port in ports:
        owned, external = owned_listeners(port)
        if external:
            print(
                f"warning: port {port} is held by process(es) {external} outside this run's server tree",
                file=sys.stderr,
            )
        if owned:
            leaked = True
            pid_text = ", ".join(str(pid) for pid in owned)
            print(
                f"error: residual server still listening on port {port} (pid {pid_text}); "
                "the server process tree did not stop",
                file=sys.stderr,
            )
    return not leaked


def validate_readiness_timeout(value: float | None) -> None:
    """Reject a nonsensical readiness budget before it reaches the manifest."""
    if value is not None and value <= 0:
        raise InputError(f"--readiness-timeout must be positive, got {value:g}")


def build_manifest(
    plan: ConfigPlan,
    runs: dict[str, BackendRun],
    records: list[dict[str, Any]],
    compare: dict[str, Any],
    abort_reason: str | None,
    options: Options,
    archived_compare: list[str] | None = None,
    reused_dir: bool = False,
) -> dict[str, Any]:
    """The manifest: the plan fields, the per backend facts and the command log."""
    manifest: dict[str, Any] = {field: None for field in MANIFEST_FIELDS}
    manifest["repo_commit"] = git_head(options.runtime_root)
    manifest["native_extension"] = options.native_extension
    manifest["vllm_release_tag"] = read_release_tag(options.runtime_root)
    manifest["model_id"] = plan.model
    manifest["config_yaml"] = plan.config_yaml
    manifest["backend_expected"] = list(BACKENDS)
    manifest["generated_at"] = utc_now()
    manifest["commands"] = records
    manifest["backends"] = {
        backend: {
            "log_sha256": run.log_sha256,
            "exit_status": run.exit_status,
            "readiness_s": run.readiness_s,
            "collect_exit": run.collect_exit,
            "collect_records": run.collect_records,
            "server_log": str(run.log_path) if run.log_path else None,
            "collect": str(run.collect_path) if run.collect_path else None,
            "gate_stdout": run.gate_stdout,
            "ignored_commands": run.ignored_commands,
            "serve_command": run.serve_command,
            "child_env_subset": run.child_env_subset,
            "readiness_timeout": run.readiness_timeout,
            "readiness_source": run.readiness_source,
        }
        for backend, run in runs.items()
    }
    manifest["command_count"] = plan.command_count
    manifest["resolved_from_environ"] = sorted({name for run in runs.values() for name in run.resolved_from_environ})
    manifest["single_command_override"] = plan.single_command_override
    manifest["server_log_sha256_note"] = SERVER_LOG_SHA256_NOTE
    manifest["config_slug"] = plan.slug
    manifest["data_dir"] = str(plan.data_dir)
    manifest["dest"] = str(options.dest)
    manifest["abort_reason"] = abort_reason
    manifest["compare_exit"] = compare.get("exit")
    manifest["compare_verdict"] = compare.get("verdict")
    manifest["compare_md"] = compare.get("md")
    manifest["compare_json"] = compare.get("json")
    manifest["compare_reports"] = compare.get("reports", {})
    manifest["compare_note"] = compare.get("note")
    if manifest["compare_exit"] is None:
        # Only this plan's commands count; a shared log must not leak another
        # plan's compare result, and a failed json run must not look like a 0.
        prefix = str(plan.data_dir)

        def plan_compare_record(suffix: str) -> dict[str, Any] | None:
            for record in records:
                if record["stage"] != "compare":
                    continue
                if not any(str(argument).startswith(prefix) for argument in record["argv"]):
                    continue
                if any(str(argument).endswith(suffix) for argument in record["argv"]):
                    return record
            return None

        md_record = plan_compare_record("compare.md")
        json_record = plan_compare_record("compare.json")
        if md_record is None:
            manifest["compare_note"] = "compare did not run for this plan"
        elif not (plan.data_dir / "compare.md").is_file():
            manifest["compare_note"] = "compare produced no compare.md for this plan"
        elif json_record is None or not (plan.data_dir / "compare.json").is_file():
            manifest["compare_note"] = "compare produced no compare.json for this plan"
        elif json_record["returncode"] not in COMPARE_VERDICTS:
            manifest["compare_note"] = "compare json run failed; compare_exit left null"
        else:
            manifest["compare_exit"] = md_record["returncode"]
    manifest["run_mode"] = plan.run_mode
    manifest["warning"] = STUB_WARNING if plan.run_mode == "stub" else None
    manifest["identity_source"] = (
        "cli" if any(getattr(options, identity_field) for identity_field in IDENTITY_FIELDS) else "unset"
    )
    for identity_field in IDENTITY_FIELDS:
        manifest[identity_field] = getattr(options, identity_field)
    manifest["reused_dir"] = reused_dir
    manifest["archived_compare"] = archived_compare or []
    first_run = next(iter(runs.values()), None)
    manifest["readiness_timeout"] = first_run.readiness_timeout if first_run else None
    manifest["readiness_source"] = first_run.readiness_source if first_run else None
    return manifest


def run_compare(
    plan: ConfigPlan, options: Options, executor: Executor, records: list[dict[str, Any]]
) -> dict[str, Any]:
    """Run the N1 compare tool for both report formats."""
    collect_a = plan.data_dir / "mrv1" / "collect.jsonl"
    collect_b = plan.data_dir / "mrv2" / "collect.jsonl"
    if not collect_a.is_file() or not collect_b.is_file():
        raise Aborted("compare requested but a collect file is missing")
    base = [sys.executable, str(COMPARE_TOOL), "compare", "--a", str(collect_a), "--b", str(collect_b)]
    info: dict[str, Any] = {"exit": None, "verdict": None, "md": None, "json": None, "reports": {}}
    for suffix, path in (("md", plan.data_dir / "compare.md"), ("json", plan.data_dir / "compare.json")):
        # Structural guarantee: prepare_data_dir moved/removed old reports, so a
        # pre-existing file here is a bug, never a previous run's result.
        if path.exists():
            raise Aborted(f"stale {path.name} was present before compare; refusing to reuse it")
        argv = [*base, "--out", str(path)]
        result = executor.run(argv, options.runtime_root, None, None)
        record_command(records, "compare", None, argv, options.runtime_root, {}, result)
        detail = result.stderr.strip() or result.stdout.strip() or "no output"
        # Exit 0/1/2 are all verdicts the compare tool can legitimately reach;
        # any other code or a missing report is a pipeline failure.
        if result.returncode not in COMPARE_VERDICTS:
            raise Aborted(f"compare crashed with {result.returncode} ({detail})")
        if not path.is_file():
            raise Aborted(f"compare exited {result.returncode} and produced no {path.name} this run ({detail})")
        stat = path.stat()
        info["reports"][suffix] = {
            "path": str(path),
            "size": stat.st_size,
            "mtime_ns": stat.st_mtime_ns,
            "inode": stat.st_ino,
        }
        info[suffix] = str(path)
        verdict = COMPARE_VERDICTS[result.returncode]
        if suffix == "md":
            info["exit"] = result.returncode
            info["verdict"] = verdict
        elif info["verdict"] is not None and verdict != info["verdict"]:
            raise Aborted(f"compare report formats disagree: md says {info['verdict']}, json says {verdict}")
    return info


def print_dry_run(
    plan: ConfigPlan, runs: dict[str, BackendRun], options: Options, records: list[dict[str, Any]]
) -> None:
    """Print the sequence ``run`` would execute; never launch, never write."""
    unresolved = [item for run in runs.values() for item in run.missing_placeholders + run.unresolved_variables]
    payload = {
        "dry_run": True,
        "config": plan.slug,
        "config_yaml": plan.config_yaml,
        "data_dir": str(plan.data_dir),
        "dest": str(options.dest),
        "command_count": plan.command_count,
        "single_command_override": plan.single_command_override,
        "ignored_commands": {run.backend: run.ignored_commands for run in runs.values()},
        "unresolved_variables": unresolved,
        "resolved_from_environ": sorted({name for run in runs.values() for name in run.resolved_from_environ}),
        "plan_argv": [record["argv"] for record in records if record["stage"] == "plan"],
        "run_mode": plan.run_mode,
        "readiness_timeout": next(iter(runs.values())).readiness_timeout if runs else None,
        "readiness_source": next(iter(runs.values())).readiness_source if runs else None,
        "identity_source": "cli" if any(getattr(options, field) for field in IDENTITY_FIELDS) else "unset",
        "backends": [
            {
                "backend": run.backend,
                "port": run.port,
                "serve_command": run.rendered,
                "env_overrides": run.env_overrides,
                "gate_argv": [
                    sys.executable,
                    str(DUAL_TOOL),
                    "verify-log",
                    "--log",
                    str(run.log_path),
                    "--expect",
                    run.backend,
                ],
                "collect_argv": run.collect_argv,
                "child_env_subset": run.child_env_subset,
                "server_log": str(run.log_path),
                "collect": str(run.collect_path),
                "ignored_commands": run.ignored_commands,
                "unresolved_variables": run.missing_placeholders + run.unresolved_variables,
                "resolved_from_environ": run.resolved_from_environ,
            }
            for run in runs.values()
        ],
    }
    print(json.dumps(payload, indent=2, ensure_ascii=False))


def execute_config(
    plan: ConfigPlan, options: Options, executor: Executor, records: list[dict[str, Any]] | None = None
) -> int:
    """Run one config end to end; returns the process exit code."""
    runs: dict[str, BackendRun] = {}
    records = [] if records is None else records
    compare: dict[str, Any] = {"exit": None, "verdict": None, "md": None, "json": None}
    abort_reason: str | None = None
    reused_dir = False
    archived_compare: list[str] = []
    if not options.dry_run:
        try:
            reused_dir, archived_compare = prepare_data_dir(plan.data_dir, options.reuse_dir)
        except InputError as exc:
            return fail(str(exc))
    try:
        if not math.isfinite(options.collect_timeout) or options.collect_timeout <= 0:
            raise InputError("--collect-timeout must be positive and finite")
        if plan.run_mode == "real" and not options.dry_run:
            missing = [
                f"--{field.replace('_', '-')}"
                for field in REQUIRED_IDENTITY_FIELDS
                if not (getattr(options, field) or "").strip()
            ]
            if not plan.model.strip():
                missing.append("config model ID")
            if missing:
                raise InputError(f"Real parity runs require model and runtime identity: {', '.join(missing)}")
        for backend in BACKENDS:
            run = BackendRun(backend=backend)
            runs[backend] = run
            execute_backend(plan, run, options, executor, records)
        if options.dry_run:
            print_dry_run(plan, runs, options, records)
            unresolved = [item for run in runs.values() for item in run.missing_placeholders + run.unresolved_variables]
            if unresolved:
                return fail(
                    f"{plan.slug}: dry-run found {len(unresolved)} unresolved value(s): {json.dumps(unresolved)}"
                )
            return EXIT_OK
        compare = run_compare(plan, options, executor, records)
    except (Aborted, InputError, SignalAbort) as exc:
        abort_reason = str(exc)
        if isinstance(exc, SignalAbort) and SIGNAL_ABORT_REASON:
            abort_reason = SIGNAL_ABORT_REASON
    if options.dry_run:
        return fail(abort_reason or "dry-run failed")
    manifest = build_manifest(plan, runs, records, compare, abort_reason, options, archived_compare, reused_dir)
    manifest_path = plan.data_dir / "manifest.json"
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    manifest_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    if abort_reason is not None:
        return fail(f"{plan.slug}: {abort_reason}")
    print(f"manifest: {manifest_path}")
    verdict = compare.get("verdict")
    if verdict == "fail":
        print(f"compare reports a mismatch: {compare['md']}", file=sys.stderr)
        return EXIT_MISMATCH
    if verdict == "inconclusive":
        print(f"compare is INCONCLUSIVE (evidence insufficient): {compare['md']}", file=sys.stderr)
        return EXIT_INPUT_ERROR
    print(f"parity holds for {plan.slug}: {compare['md']}")
    return EXIT_OK


def parse_variables(pairs: list[str]) -> dict[str, str]:
    """Turn ``NAME=VALUE`` arguments into the variable map `${NAME}` renders from."""
    variables: dict[str, str] = {}
    for pair in pairs:
        name, separator, value = pair.partition("=")
        if not separator or not name:
            raise InputError(f"--var expects NAME=VALUE, got {pair!r}")
        if name in RESERVED_VARIABLES:
            raise InputError(f"--var {name} is reserved ({', '.join(RESERVED_VARIABLES)}); the executor owns that name")
        reject_shell_metacharacters(name, value)
        variables[name] = value
    return variables


def plan_argv(options: Options, slugs: list[str] | None = None) -> list[str]:
    """The ``mrv_dual_run.py plan`` invocation the orchestration uses to materialise copies."""
    argv = [
        sys.executable,
        str(DUAL_TOOL),
        "plan",
        "--dest",
        str(options.dest),
        "--repo-root",
        str(options.runtime_root),
    ]
    if options.dry_run:
        argv.append("--print-only")
    if slugs and len(slugs) == 1:
        slug = slugs[0]
        argv += ["--only", slug if slug.endswith(".yaml") else slug + ".yaml"]
    return argv


def matches_slug(path: str, slug: str) -> bool:
    """Whether a plan entry belongs to the ``--configs`` slug."""
    return Path(path).stem == slug or path == slug or path.endswith("/" + slug + ".yaml")


def load_plans(
    slugs: list[str], data_dir: Path, options: Options, executor: Executor, records: list[dict[str, Any]]
) -> tuple[list[ConfigPlan], list[str]]:
    """Materialise the copies once and turn the plan JSON into the execution inputs.

    A config with several node commands is not silently reduced to its first
    command: that is recorded as a problem and ``run_real`` refuses to start
    anything unless ``--allow-single-command`` explicitly allows a single-node
    config to run only its first command.
    """
    argv = plan_argv(options, slugs)
    result = executor.run(argv, options.runtime_root, None, PLAN_TIMEOUT_SECONDS)
    record_command(records, "plan", None, argv, options.runtime_root, {}, result)
    if result.returncode != 0:
        raise InputError(f"mrv_dual_run.py plan failed with {result.returncode}: {result.stderr.strip()}")
    payload = json.loads(result.stdout)
    total = len(slugs)
    plans: list[ConfigPlan] = []
    problems: list[str] = []
    for index, slug in enumerate(slugs):
        entry = next((item for item in payload["configs"] if matches_slug(item["path"], slug)), None)
        if entry is None:
            raise InputError(f"{slug!r} is not one of the pinned GLM configs the planner found")
        commands: dict[str, str] = {}
        copies: dict[str, Path] = {}
        models: set[str] = set()
        command_counts: dict[str, int] = {}
        for backend in BACKENDS:
            candidates = entry["targets"][backend]["commands"]
            command_counts[backend] = len(candidates)
            commands[backend] = candidates[0]["display"]
            models.add(candidates[0]["model"])
            dest = entry["targets"][backend]["dest"]
            copies[backend] = Path(dest) if dest else options.runtime_root / entry["path"]
        if None in models or len(models) != 1:
            raise InputError(f"{entry['path']}: cannot determine the checkpoint model ID")
        try:
            config_text = (options.runtime_root / entry["path"]).read_text(encoding="utf-8")
        except OSError:
            config_text = copies["mrv1"].read_text(encoding="utf-8")
        command_count = max(command_counts.values())
        num_nodes = config_num_nodes(config_text)
        pd_config = is_pd_config(entry["path"], config_text)
        problem = single_command_problem(
            entry["path"], command_count, entry.get("carrier"), num_nodes, pd_config, options.allow_single_command
        )
        override = bool(options.allow_single_command and command_count > 1 and problem is None)
        if override:
            print(
                f"warning: {entry['path']}: only the first of {command_count} serve commands will run "
                f"(--allow-single-command); {command_count - 1} node command(s) ignored",
                file=sys.stderr,
            )
        if problem is not None:
            problems.append(problem)
        plan_data_dir = data_dir if total == 1 else data_dir / slug
        engine_env = config_env(copies["mrv1"].read_text(encoding="utf-8"))
        resolver = VariableResolver(options.variables, engine_env, os.environ)
        model, _ = resolver.expand(models.pop(), substitute_bare=True)
        plans.append(
            ConfigPlan(
                slug=slug,
                index=index,
                data_dir=plan_data_dir,
                config_yaml=entry["path"],
                model=model,
                commands=commands,
                copies=copies,
                env=engine_env,
                engine_ready_timeout=env_float(engine_env, "VLLM_ENGINE_READY_TIMEOUT_S"),
                command_count=command_count,
                command_counts=command_counts,
                single_command_override=override,
            )
        )
    return plans, problems


def stub_command() -> str:
    """The bundled stub server as a serve command template."""
    return DEFAULT_SERVE_COMMAND.replace("{python}", shlex.quote(sys.executable)).replace(
        "{tool}", shlex.quote(str(Path(__file__).resolve()))
    )


def rehearse_options(args: argparse.Namespace) -> Options:
    """Options for a rehearsal: identical to a real run except for the serve command."""
    validate_readiness_timeout(args.readiness_timeout)
    variables = parse_variables(args.var)
    variables["STUB_LOG_MODE"] = args.log_mode
    variables["STUB_TOKENS"] = str(args.stub_tokens)
    return Options(
        dest=Path(args.data_dir).resolve() / "dest",
        requests=Path(args.requests).resolve(),
        health_url=args.health_url,
        base_url=args.base_url,
        port_base=args.port_base,
        readiness_timeout=args.readiness_timeout,
        collect_timeout=args.collect_timeout,
        stop_grace=DEFAULT_STOP_GRACE,
        variables=variables,
        dry_run=False,
        allow_single_command=False,
        reuse_dir=bool(args.reuse_dir),
        image_tag=args.image_tag,
        cann_version=args.cann_version,
        torch_version=args.torch_version,
        torch_npu_version=args.torch_npu_version,
        model_revision=args.model_revision,
        hardware=args.hardware,
        graph_mode=args.graph_mode,
    )


def run_rehearse(args: argparse.Namespace) -> int:
    """Entry point of ``rehearse``: the real orchestration with a stub server."""
    if not args.stub:
        return fail("rehearse currently only supports --stub; pass --stub to confirm the stub server")
    if not 0 < args.stub_tokens <= MAX_STUB_TOKENS:
        return fail(f"--stub-tokens must be between 1 and {MAX_STUB_TOKENS}, got {args.stub_tokens}")
    try:
        data_dir = Path(args.data_dir).resolve()
        validate_data_dir(data_dir)
        serve_cmd = args.serve_cmd or stub_command()
        options = rehearse_options(args)
        plan = ConfigPlan(
            slug="rehearse",
            index=0,
            data_dir=data_dir,
            config_yaml=None,
            model="stub-model",
            commands={backend: serve_cmd for backend in BACKENDS},
            copies={backend: Path(".") for backend in BACKENDS},
            env={},
            run_mode="stub",
        )
    except (InputError, OSError) as exc:
        return fail(str(exc))
    code = execute_config(plan, options, Executor())
    ports = [port_for(options.port_base, plan.index, backend) for backend in BACKENDS]
    if not report_residual_servers(ports) and code == EXIT_OK:
        return EXIT_INPUT_ERROR
    return code


def _residual_ports(plans: list[ConfigPlan], options: Options) -> list[int]:
    """Every port the given plans would bind, for the end-of-run residual check."""
    return [port_for(options.port_base, plan.index, backend) for plan in plans for backend in BACKENDS]


def validate_historical_runtime(repo_root: Path) -> dict[str, str]:
    """Refuse real dual runs unless the selected checkout and interpreter match."""
    if not (repo_root / "vllm_ascend/worker/v1/model_runner.py").is_file():
        raise InputError("MRV1 is absent; current main cannot run a dual-run comparison")
    if git_head(repo_root) != HISTORICAL_REPO_COMMIT:
        raise InputError(f"real dual runs require --repo-root at {HISTORICAL_REPO_COMMIT}")
    status = subprocess.run(
        ["git", "-C", str(repo_root), "status", "--porcelain", "--untracked-files=all", "--", "vllm_ascend", "csrc"],
        capture_output=True,
        text=True,
        timeout=GIT_TIMEOUT_SECONDS,
        check=False,
    )
    if status.returncode or status.stdout.strip():
        raise InputError("historical runtime sources must be clean before a real dual run")
    env = dict(os.environ)
    env["PYTHONPATH"] = str(repo_root) + (os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")
    probe = subprocess.run(
        [
            sys.executable,
            "-c",
            "import importlib.metadata, importlib.util, json, pathlib, torch, vllm, vllm_ascend; "
            "native = importlib.util.find_spec('vllm_ascend.vllm_ascend_C'); "
            "print(json.dumps({'vllm_version': vllm.__version__, "
            "'plugin': str(pathlib.Path(vllm_ascend.__file__).resolve()), "
            "'vllm_source': str(pathlib.Path(vllm.__file__).resolve().parents[1]), "
            "'torch_version': torch.__version__, "
            "'torch_npu_version': importlib.metadata.version('torch-npu'), "
            "'native_extension': native.origin if native else None}))",
        ],
        cwd=repo_root,
        env=env,
        capture_output=True,
        text=True,
        timeout=PLAN_TIMEOUT_SECONDS,
        check=False,
    )
    try:
        identity = json.loads(probe.stdout.splitlines()[-1]) if probe.returncode == 0 else {}
    except (ValueError, IndexError):
        identity = {}
    if (
        identity.get("vllm_version", "").split("+")[0] != HISTORICAL_VLLM_VERSION
        or identity.get("plugin") != str(repo_root / "vllm_ascend/__init__.py")
        or identity.get("torch_version") != HISTORICAL_TORCH_VERSION
        or identity.get("torch_npu_version") != HISTORICAL_TORCH_NPU_VERSION
    ):
        raise InputError(
            "activate the historical vLLM 0.33.0 environment with torch 2.10.0+cpu and "
            "torch-npu 2.10.0.post7; the selected plugin source must be importable"
        )
    upstream_root = identity.get("vllm_source")
    if not upstream_root or git_head(Path(upstream_root)) != HISTORICAL_VLLM_COMMIT:
        raise InputError(f"historical vLLM source checkout must be at {HISTORICAL_VLLM_COMMIT}")
    # Editable finders can resolve a sibling installation even when the
    # selected checkout supplies the correct Python package.
    origin = identity.get("native_extension")
    native = Path(origin).resolve() if isinstance(origin, str) and origin else None
    if (
        native is None
        or native.parent != repo_root / "vllm_ascend"
        or native.name not in {f"vllm_ascend_C{suffix}" for suffix in EXTENSION_SUFFIXES}
        or not native.is_file()
    ):
        raise InputError("build the matching native plugin extension in the selected historical checkout")
    return {"path": str(native), "sha256": sha256_file(native)}


def run_real(args: argparse.Namespace) -> int:
    """Entry point of the run subcommand: the real configs, without a shell."""
    slugs = [slug.strip() for slug in args.configs.split(",") if slug.strip()]
    if not slugs:
        return fail("--configs needs at least one config slug")
    try:
        # Child tools and servers run inside the selected historical checkout.
        # Resolve user paths before that cwd change so every process uses the
        # same inputs, generated configurations and output directory.
        data_dir = Path(args.data_dir).resolve()
        validate_data_dir(data_dir)
        validate_readiness_timeout(args.readiness_timeout)
        options = Options(
            dest=Path(args.dest).resolve(),
            repo_root=Path(args.repo_root).resolve(),
            requests=Path(args.requests).resolve(),
            health_url=args.health_url,
            base_url=args.base_url,
            port_base=args.port_base,
            readiness_timeout=args.readiness_timeout,
            collect_timeout=args.collect_timeout,
            stop_grace=DEFAULT_STOP_GRACE,
            variables=parse_variables(args.var),
            dry_run=bool(args.dry_run),
            allow_single_command=bool(args.allow_single_command),
            reuse_dir=bool(args.reuse_dir),
            image_tag=args.image_tag,
            cann_version=args.cann_version,
            glm_mixed=args.glm_mixed,
            torch_version=args.torch_version,
            torch_npu_version=args.torch_npu_version,
            model_revision=args.model_revision,
            hardware=args.hardware,
            graph_mode=args.graph_mode,
        )
        if not options.dry_run:
            options = replace(options, native_extension=validate_historical_runtime(options.runtime_root))
        records: list[dict[str, Any]] = []
        plans, problems = load_plans(slugs, data_dir, options, Executor(), records)
    except (InputError, OSError, SignalAbort, subprocess.SubprocessError, json.JSONDecodeError) as exc:
        return fail(str(exc))
    if options.dry_run:
        exit_code = EXIT_INPUT_ERROR if problems else EXIT_OK
        for plan in plans:
            if execute_config(plan, options, Executor(), records) == EXIT_INPUT_ERROR:
                exit_code = EXIT_INPUT_ERROR
        for problem in problems:
            print(f"error: {problem}", file=sys.stderr)
        return exit_code
    if problems:
        for problem in problems:
            print(f"error: {problem}", file=sys.stderr)
        return fail(f"{len(problems)} config(s) cannot be run by this executor; nothing was launched")
    for plan in plans:
        plan.data_dir.mkdir(parents=True, exist_ok=True)
    exit_code = EXIT_OK
    for plan in plans:
        code = execute_config(plan, options, Executor(), records)
        exit_code = max(exit_code, code) if code != EXIT_OK else exit_code
        if code == EXIT_INPUT_ERROR:
            if not report_residual_servers(_residual_ports(plans, options)) and exit_code == EXIT_OK:
                return EXIT_INPUT_ERROR
            return code
    if not report_residual_servers(_residual_ports(plans, options)) and exit_code == EXIT_OK:
        return EXIT_INPUT_ERROR
    return exit_code


class StubHandler(BaseHTTPRequestHandler):
    """Deterministic stand-in for the OpenAI completions endpoint."""

    tokens: int = len(STUB_PROMPT_TOKENS)

    def log_message(self, *args: Any) -> None:
        """Keep the stub log to the runner line this tool has to verify."""
        return None

    def send_json(self, status: int, payload: dict[str, Any]) -> None:
        """Write one JSON response."""
        body = json.dumps(payload).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self) -> None:
        """Health endpoint used by readiness polling."""
        if self.path.split("?")[0] == "/health":
            self.send_json(200, {"status": "ok"})
        else:
            self.send_json(404, {"error": "not found"})

    def do_POST(self) -> None:
        """Completions endpoint used by ``collect``."""
        length = int(self.headers.get("Content-Length", "0"))
        request = json.loads(self.rfile.read(length)) if length else {}
        if self.path.split("?")[0] != "/v1/completions":
            self.send_json(404, {"error": "not found"})
            return
        tokens = list(STUB_PROMPT_TOKENS[: self.tokens])
        token_ids = list(range(self.tokens))
        logprob_tokens = (
            [f"token_id:{token}" for token in token_ids] if request.get("return_tokens_as_token_ids") else tokens
        )
        logprobs = list(STUB_PROMPT_LOGPROBS[: self.tokens])
        self.send_json(
            200,
            {
                "id": "stub",
                "object": "text_completion",
                "model": "stub-model",
                "choices": [
                    {
                        "index": 0,
                        "text": " ".join(tokens),
                        "logprobs": {"tokens": logprob_tokens, "token_logprobs": logprobs},
                        "token_ids": token_ids if request.get("return_token_ids") else None,
                        "finish_reason": "length",
                    }
                ],
            },
        )


def runner_log_lines(backend: str, log_mode: str) -> list[str]:
    """The runner line(s) the stub prints, shaped like ``vllm_ascend/mrv2_utils.py``."""
    explicit = f"{RUNNER_ENV}={BACKEND_VALUES[backend]} is set; using Model Runner {LOG_TAGS[backend]}."
    unset = f"{RUNNER_ENV} is unset; using Model Runner V2 by default."
    fallback = "Model Runner V2 does not yet support drafted tokens; using the V1 model runner instead."
    if log_mode == "both":
        return [explicit, unset]
    if log_mode == "unset":
        return [unset]
    if log_mode == "fallback":
        return [fallback]
    return [explicit]


def run_stub_server(args: argparse.Namespace) -> int:
    """Entry point of the hidden ``_stub-server`` used by the rehearsal."""
    if not 0 < args.tokens <= MAX_STUB_TOKENS:
        print(
            f"error: --tokens must be between 1 and {MAX_STUB_TOKENS}, got {args.tokens}",
            file=sys.stderr,
        )
        return EXIT_INPUT_ERROR
    for line in runner_log_lines(args.backend, args.log_mode):
        print(line, flush=True)
    handler = type("BoundStubHandler", (StubHandler,), {"tokens": args.tokens})
    server = ThreadingHTTPServer(("127.0.0.1", args.port), handler)
    print(f"stub server listening on 127.0.0.1:{args.port}", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        return EXIT_OK
    finally:
        server.server_close()
    return EXIT_OK


def add_common_options(parser: argparse.ArgumentParser, *, allow_mixed: bool = False) -> None:
    """Options shared by ``run`` and ``rehearse``."""
    parser.add_argument("--port-base", type=int, default=DEFAULT_PORT_BASE, help="first port; backends take +1")
    workload = parser.add_mutually_exclusive_group()
    workload.add_argument("--requests", default=str(DEFAULT_REQUESTS), help="prompt JSONL replayed by collect")
    if allow_mixed:
        workload.add_argument("--glm-mixed", action="store_true", help="run five four-way 16/512-token GLM-5.1 cohorts")
    parser.add_argument("--health-url", default=DEFAULT_HEALTH_URL, help="readiness URL, placeholders allowed")
    parser.add_argument("--base-url", default=DEFAULT_BASE_URL, help="server root for collect, placeholders allowed")
    parser.add_argument(
        "--readiness-timeout",
        type=float,
        default=None,
        help=(
            "server readiness budget in seconds; default: the config VLLM_ENGINE_READY_TIMEOUT_S, "
            f"else {DEFAULT_READINESS_TIMEOUT:g}; the larger of this and the config value wins"
        ),
    )
    parser.add_argument("--collect-timeout", type=float, default=DEFAULT_COLLECT_TIMEOUT)
    parser.add_argument(
        "--reuse-dir",
        action="store_true",
        help="continue in a non-empty --data-dir, archiving the old compare.md as compare.prev.md",
    )
    parser.add_argument("--var", action="append", default=[], metavar="NAME=VALUE", help="placeholder value")
    parser.add_argument("--image-tag", default=None, help="container image tag recorded in the manifest")
    parser.add_argument("--cann-version", default=None, help="CANN version (required for real runs)")
    parser.add_argument("--torch-version", default=None, help="PyTorch version (required for real runs)")
    parser.add_argument("--torch-npu-version", default=None, help="torch_npu version (required for real runs)")
    parser.add_argument("--model-revision", default=None, help="model revision (required for real runs)")
    parser.add_argument("--hardware", default=None, help="hardware recorded in the manifest")
    parser.add_argument("--graph-mode", default=None, help="graph mode recorded in the manifest")


def build_parser() -> argparse.ArgumentParser:
    """Command line definition shared by ``main`` and the unit tests."""
    parser = argparse.ArgumentParser(
        prog="mrv_parity_run",
        description="Run the MRV1/MRV2 parity pipeline: serve, gate, collect, compare, manifest.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=EXAMPLES,
    )
    subparsers = parser.add_subparsers(dest="command", required=True)
    rehearse = subparsers.add_parser("rehearse", help="run the whole pipeline against the bundled stub")
    rehearse.add_argument("--stub", action="store_true", help="confirm the stub server instead of a real one")
    rehearse.add_argument("--data-dir", required=True, help="directory that receives the run products")
    rehearse.add_argument("--serve-cmd", default=None, help="serve command template to launch instead of the stub")
    rehearse.add_argument("--log-mode", choices=STUB_LOG_MODES, default="explicit", help="runner line the stub prints")
    rehearse.add_argument(
        "--stub-tokens",
        type=int,
        default=len(STUB_PROMPT_TOKENS),
        help=(
            "number of tokens the stub server returns (1..32); below --min-comparable-positions "
            "the compare step is inconclusive"
        ),
    )
    add_common_options(rehearse)
    rehearse.set_defaults(handler=run_rehearse)
    run = subparsers.add_parser("run", help="run the pipeline for one or more pinned GLM configs")
    run.add_argument("--repo-root", default=str(REPO_ROOT), help="historical checkout containing both model runners")
    run.add_argument("--configs", required=True, help="comma separated config slugs")
    run.add_argument("--data-dir", required=True, help="directory that receives the run products")
    run.add_argument("--dest", required=True, help="directory that receives the rewritten config copies")
    run.add_argument("--dry-run", action="store_true", help="print the sequence; launch nothing")
    run.add_argument(
        "--allow-single-command",
        action="store_true",
        help="allow a single-node config with several node commands to run only the first one",
    )
    add_common_options(run, allow_mixed=True)
    run.set_defaults(handler=run_real)
    stub = subparsers.add_parser("_stub-server", help="deterministic stub server used by rehearse")
    stub.add_argument("--port", type=int, required=True)
    stub.add_argument("--backend", choices=BACKENDS, default="mrv1")
    stub.add_argument("--log-mode", choices=STUB_LOG_MODES, default="explicit")
    stub.add_argument("--tokens", type=int, default=len(STUB_PROMPT_TOKENS))
    stub.set_defaults(handler=run_stub_server)
    return parser


def main(argv: list[str] | None = None) -> int:
    """Parse argv, install the termination handlers and dispatch to the subcommand."""
    args = build_parser().parse_args(argv)
    # The stub owns no child processes. Keep the default SIGTERM action:
    # socketserver can catch SignalAbort while dispatching a request and
    # resume polling after the parent has requested shutdown.
    if args.handler is not run_stub_server:
        install_signal_handlers()
    try:
        return args.handler(args)
    except SignalAbort as exc:
        print(f"error: {exc}", file=sys.stderr)
        return EXIT_INPUT_ERROR


if __name__ == "__main__":
    sys.exit(main())
