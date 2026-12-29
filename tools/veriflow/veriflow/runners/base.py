"""Base test runner and result container."""
from __future__ import annotations

import logging
import os
import shlex
import subprocess
from dataclasses import dataclass, field
from datetime import datetime
from typing import Optional

from veriflow.config import ModelConfig, SpecMethod, TestCase, DatasetConfig
from veriflow.env_utils import build_node_env
from veriflow.config import NodeConfig

logger = logging.getLogger(__name__)


@dataclass
class CaseResult:
    """Outcome of running one test tool for one case.

    ``raw`` holds the tool's native output dict (for the report's detail
    section and for criteria evaluation). ``error`` is set when the
    tool itself failed to run; criteria may still fail independently.
    """

    case_name: str
    tool: str
    raw: dict = field(default_factory=dict)
    error: Optional[str] = None
    duration_s: float = 0.0
    # The tool's execution command line(s) as (label, argv) pairs — one
    # entry for single-shot tools, one per phase for multi-phase ones
    # (prefix_repeat: warmup + main; long_stability: first round, later
    # rounds only vary --seed). Flows into the report's 测试命令 section;
    # set BEFORE the tool runs, so a failed run still shows its command.
    commands: list = field(default_factory=list)


@dataclass
class ToolRun:
    """Outcome of one test-tool subprocess invocation.

    ``returncode`` is ``None`` when the tool was killed by veriflow's
    ``tool_timeout``. ``log_path`` is the file ALL of the tool's stdout +
    stderr was written to (in real time), ``output`` the tail of that file
    for inline logging / error messages.
    """

    returncode: Optional[int]
    log_path: str
    output: str


def _read_tail(path: str, max_bytes: int) -> str:
    """Last ``max_bytes`` of a file, decoded leniently (progress bars,
    partial lines and odd encodings must never break a runner)."""
    try:
        with open(path, "rb") as f:
            f.seek(0, os.SEEK_END)
            size = f.tell()
            f.seek(max(0, size - max_bytes))
            return f.read().decode("utf-8", errors="replace")
    except OSError:
        return ""


def bench_arg(args: Optional[dict], name: str):
    """Value of bench arg ``name`` in an args dict (dash and underscore
    spellings both count), else ``None``. When two spellings of the same
    flag coexist — a case-level ``max-concurrency`` kept after the
    project's underscore-spelled common block, since the merge is
    shallow — the LAST one wins, mirroring argparse's last-occurrence
    semantics on the emitted command line."""
    value = None
    for k, v in (args or {}).items():
        if str(k).lstrip("-").replace("-", "_") == name:
            value = v
    return value


def append_flags(cmd: list, args: Optional[dict], *,
                 underscore_to_dash: bool = True,
                 skip: Optional[set] = None) -> None:
    """Append a ``{flag: value}`` dict's CLI tokens onto ``cmd`` in place.

    ``True`` → bare flag; ``False``/``None`` → skipped; everything else →
    ``--flag value``. ``underscore_to_dash`` converts underscores in keys
    (the evalscope CLI spells its flags with dashes; vllm bench accepts
    both spellings). ``skip`` names keys to leave out (normalized: leading
    ``--`` stripped, dashes to underscores) — flags emitted elsewhere or
    dropped by a guard.
    """
    for key, value in (args or {}).items():
        if skip and str(key).lstrip("-").replace("-", "_") in skip:
            continue
        flag = key if str(key).startswith("--") else f"--{key}"
        if underscore_to_dash:
            flag = flag.replace("_", "-")
        if value is True:
            cmd.append(flag)
        elif value is False or value is None:
            continue
        else:
            cmd += [flag, str(value)]


def _timeout(case) -> Optional[int]:
    """Per-invocation subprocess timeout from the case's ``tool_timeout``:
    0 / None (the default) means unbounded (long runs / huge evals)."""
    tt = getattr(case, "tool_timeout", None)
    return tt if tt and tt > 0 else None


class TestRunner:
    """Abstract test runner."""

    name: str = "base"
    # Human label of the tool command in error strings ("vllm bench serve",
    # "evalscope perf", ...) — differs from ``name`` where the CLI spells
    # it with spaces.
    tool_label: str = "base"

    def __init__(self, node: NodeConfig, base_url: str, port: int = 0,
                 api_base_url: Optional[str] = None,
                 api_key: Optional[str] = None):
        self.node = node
        self.base_url = base_url
        self.port = port
        # Tools talk to the server over HTTP from the machine veriflow runs
        # on: a local server is reached at 127.0.0.1, a remote one at its
        # host. An explicit ``api_base_url`` (online services) replaces the
        # derived URL entirely.
        self.host = "127.0.0.1" if node.is_local else node.host
        self.api_base_url = api_base_url
        # Bearer token for OpenAI-compatible endpoints (online services):
        # delivered to the tool via OPENAI_API_KEY (vllm bench builds its
        # Authorization header from it, lm_eval's OpenAI client falls back
        # to it; evalscope additionally takes it as an explicit --api-key
        # flag) and masked in every recorded artifact — see ``redact``.
        self.api_key = api_key
        # Env for the test-tool subprocess. Tools always run locally (they
        # hit the server over HTTP), so for a non-local serve node the env
        # is the LOCAL machine's — os.environ (into which load_config has
        # already exported the project's shared `env:` vars) plus Ascend
        # sourcing and the vllm-on-PATH fixup — never the remote node's
        # serve env.
        self.env = build_node_env(node) if node.is_local else build_node_env(
            NodeConfig(name="local", vllm_bin="vllm")
        )
        if api_key:
            self.env = dict(self.env)
            self.env["OPENAI_API_KEY"] = api_key

    @property
    def api_url(self) -> str:
        """The OpenAI API root the tools target (version path included):
        the explicit online-service ``api_base_url``, else the derived
        ``http://host:port/v1``."""
        return self.api_base_url or f"http://{self.host}:{self.port}/v1"

    def redact(self, cmd: list) -> list:
        """Mask the API key in a command line meant for RECORDING (tool
        log headers, the report's 测试命令 section, JSON artifacts) — the
        real command stays on the execution path only."""
        if not self.api_key:
            return list(cmd)
        return [c.replace(self.api_key, "***") if isinstance(c, str)
                else c for c in cmd]

    def run(self, case: TestCase, model_config: ModelConfig,
            dataset_config: DatasetConfig, spec_method: SpecMethod,
            output_dir: str) -> CaseResult:
        raise NotImplementedError

    # -- helpers --------------------------------------------------------
    def _ensure_dir(self, path: str) -> str:
        os.makedirs(path, exist_ok=True)
        return path

    def _tool_failed_result(self, result: CaseResult, tool: ToolRun,
                            timeout: Optional[int]) -> Optional[CaseResult]:
        """Populate ``result.error`` for a timed-out / failed tool run.

        Returns ``result`` (ready to return to the caller) when the run
        failed, ``None`` when the tool completed cleanly.
        """
        if tool.returncode is None:
            result.error = (f"{self.tool_label} timed out after {timeout}s "
                            f"(process killed). Full log: {tool.log_path}")
            logger.error("[%s] %s", self.name, result.error)
            return result
        if tool.returncode != 0:
            logger.error("%s failed (rc=%d):\n%s", self.tool_label,
                         tool.returncode, tool.output[-3000:])
            result.error = (
                f"{self.tool_label} failed with return code "
                f"{tool.returncode}.\n"
                f"output (tail):\n{tool.output[-3000:]}\n"
                f"Full log: {tool.log_path}"
            )
            return result
        return None

    def _run_tool(self, cmd: list[str], log_dir: str, *,
                  timeout: Optional[int] = None,
                  tail_bytes: int = 8192) -> ToolRun:
        """Run one test tool, saving its COMPLETE stdout+stderr to a log file.

        The tool's output is redirected straight into
        ``<log_dir>/<name>.log`` (the file stays open for the whole run),
        so it grows in real time and everything printed before a timeout /
        kill is preserved — the first place to look when a tool misbehaves.
        Repeated invocations append, each headed by timestamp + the full
        command line. stdout and stderr are merged (tools put diagnostics
        on either stream).

        Returns the returncode (``None`` on timeout), the log path and the
        output's tail for inline logging / error messages.
        """
        os.makedirs(log_dir, exist_ok=True)
        log_path = os.path.join(log_dir, f"{self.name}.log")
        timeout_s = f"{timeout}s" if timeout else "unbounded"
        header = (
            f"\n===== {datetime.now():%Y-%m-%d %H:%M:%S} "
            f"veriflow {self.name} run =====\n"
            f"$ {' '.join(shlex.quote(c) for c in self.redact(cmd))}\n"
            f"(cwd: {os.getcwd()}; timeout: {timeout_s})\n\n"
        )
        rc: Optional[int] = None
        with open(log_path, "a", encoding="utf-8") as log:
            log.write(header)
            log.flush()
            try:
                proc = subprocess.run(
                    cmd, stdout=log, stderr=subprocess.STDOUT,
                    env=self.env, timeout=timeout,
                )
                rc = proc.returncode
            except subprocess.TimeoutExpired:
                # subprocess.run already killed + waited for the tool; the
                # log file holds everything it managed to print.
                log.write(f"\n!!! veriflow: {self.name} timed out after "
                          f"{timeout_s} — process killed; the output above "
                          f"is everything it printed.\n")
        return ToolRun(returncode=rc, log_path=log_path,
                       output=_read_tail(log_path, tail_bytes))
