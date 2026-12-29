"""Compute-node lifecycle management.

A ``NodeManager`` owns the lifecycle of a vLLM server process on either
the local host or a remote host reached over SSH (cross-node support).
The manager is intentionally *transport-agnostic* at the API level: it
takes a fully-built command list and a host/port for health checks, and
exposes ``start / stop / is_ready``. The orchestrator only ever talks
to this interface.

Remote nodes use SSH with key-based auth (no passwords). The remote
server is started via ``ssh ... '<cmd> > logfile 2>&1 &'`` so it keeps
running after the ssh call returns; we then poll the OpenAI health
endpoint on ``host:port``. Stop sends SIGTERM (then SIGKILL) to the
remote process group via ssh.
"""
from __future__ import annotations

import logging
import os
import shlex
import shutil
import signal
import subprocess
import time
from typing import Optional

import requests

from veriflow.config import NodeConfig
from veriflow.env_utils import build_node_env, build_remote_env_exports

logger = logging.getLogger(__name__)

# Key fragments that mark an env var as secret-ish: its value is redacted
# from logs (never written verbatim into veriflow.log / the console).
_SECRET_KEY_MARKERS = ("TOKEN", "SECRET", "PASSWORD", "PASSWD",
                       "KEY", "CREDENTIAL", "AUTH")


def redact_env(env: dict) -> dict:
    """Copy of ``env`` with secret-looking values masked as ``<redacted>``.

    For artifacts that persist the configured environment (the report's
    测试环境配置 chapter, veriflow_report.json) — same policy as the
    serve-startup log lines: keys carrying a secret-ish marker never have
    their value written out.
    """
    return {
        k: ("<redacted>"
            if any(m in str(k).upper() for m in _SECRET_KEY_MARKERS) else v)
        for k, v in (env or {}).items()
    }


def _fmt_env(env: dict) -> str:
    """``k=v k=v`` join for logging, redacting secret-looking values.

    The env block is advertised as the equivalent of ``export K=V`` —
    where credentials (HF_TOKEN, proxy auth, ...) routinely live — so log
    lines must never echo those values into the persistent run log.
    """
    return " ".join(f"{k}={v}" for k, v in redact_env(env).items())

# Serve-process patterns a previous (crashed / SIGKILLed) run may have left
# behind. "vllm serve" is the main serve process; "VLLM::" catches the
# retitled worker / EngineCore / APIServer processes (setproctitle), which
# are what actually hold device memory after a hard kill.
STALE_SERVE_PATTERNS = ("vllm serve", "VLLM::",
                        "sglang.launch_server", "sglang serve")

# The same patterns as EREs that cannot match themselves when embedded in a
# remote cleanup snippet's own command line ("vllm serve" -> "vllm[ ]serve"):
# over ssh, pkill -f would otherwise kill the remote shell running the very
# snippet (its argv contains the pattern text itself).
STALE_SERVE_PATTERNS_SSH = tuple(
    pat.replace(" ", "[ ]").replace(".", "[.]").replace(":", "[:]")
    for pat in STALE_SERVE_PATTERNS)


def ssh_base_cmd(node: NodeConfig) -> list[str]:
    """Base ssh command line for a remote node (no remote command yet)."""
    cmd = ["ssh", "-o", "StrictHostKeyChecking=no",
           "-o", "ConnectTimeout=10"]
    if node.port != 22:
        cmd += ["-p", str(node.port)]
    if node.key_path:
        cmd += ["-i", node.key_path]
    target = f"{node.user}@{node.host}" if node.user else node.host
    cmd.append(target)
    return cmd


class NodeManager:
    """Manage a (possibly remote) vLLM server process."""

    def __init__(self, node: NodeConfig):
        self.node = node
        self.process: Optional[subprocess.Popen] = None
        self.log_path: Optional[str] = None
        # remote bookkeeping
        self._remote_pid: Optional[int] = None

    # ------------------------------------------------------------------ #
    # API
    # ------------------------------------------------------------------ #
    def start(self, cmd: list[str], host: str, port: int,
              log_dir: str, log_name: str, *,
              wait_ready: bool = True,
              ready_timeout: int = 900,
              ready_kind: str = "http",
              ready_path: str = "/health",
              env_extra: Optional[dict] = None,
              stream_log: Optional[bool] = None) -> str:
        """Start ``cmd`` on the node. Returns the server log path.

        ``host``/``port`` describe where the server will be reachable
        for readiness checks.

        ``wait_ready=False`` skips the readiness poll — used for headless
        worker vLLM instances in a multi-node/PD deploy, which expose no
        API endpoint; their readiness is implied by the proxy/master
        coming up. ``ready_kind`` selects the probe: ``http`` (GET
        ``ready_path`` expect 200, default for vLLM), ``tcp`` (port open,
        for a custom proxy), ``none`` (skip). ``ready_timeout`` overrides
        the default (DP/PD startup is slow).

        ``env_extra`` adds per-process env overrides (e.g. the
        ``ASCEND_RT_VISIBLE_DEVICES`` slice for one of several vLLM
        processes on a node) layered onto the node's resolved env.
        ``stream_log`` (defaults to ``wait_ready``) controls whether the
        remote launch keeps a ``tail -f`` SSH stream open — set False for
        non-ready workers so a node running many processes doesn't hold
        many SSH streams.
        """
        os.makedirs(log_dir, exist_ok=True)
        local_log = os.path.join(log_dir, log_name)
        self.log_path = local_log
        if stream_log is None:
            stream_log = wait_ready

        logger.info("Node '%s' log path: %s", self.node.name, local_log)
        # Config-driven env vars (project `env:` block + node `env:`) applied
        # to every process launched on this node — logged (secrets redacted)
        # so the export is as visible as it would be in a hand-run shell.
        if self.node.env:
            logger.info("Node '%s' env (from config): %s", self.node.name,
                        _fmt_env(self.node.env))
        if env_extra:
            logger.info("Node '%s' extra env: %s", self.node.name,
                        _fmt_env(env_extra))

        if self.node.is_local:
            self._start_local(cmd, local_log, env_extra)
        else:
            self._start_remote(cmd, local_log, host, port, env_extra,
                               stream_log)

        if not wait_ready or ready_kind == "none":
            logger.info("Node '%s' launched (skip readiness probe)", self.node.name)
            return local_log

        if not self.wait_for_ready(host, port, timeout=ready_timeout,
                                   kind=ready_kind, path=ready_path):
            tail = self._log_tail(80)
            logger.error("Server on node '%s' failed to become ready; log tail:\n%s",
                          self.node.name, tail)
            self.stop()
            raise RuntimeError(
                f"Server on node '{self.node.name}' failed to become "
                f"ready at {host}:{port} within timeout"
            )
        logger.info("Server ready on node '%s' at %s:%d", self.node.name, host, port)
        return local_log

    def wait_for_ready(self, host: str, port: int, timeout: int = 900,
                       kind: str = "http", path: str = "/health") -> bool:
        """Poll until ready or timeout. ``kind``: http | tcp."""
        deadline = time.time() + timeout
        while time.time() < deadline:
            # bail early if a local process died
            if self.node.is_local and self.process and self.process.poll() is not None:
                logger.error("Local server process exited early (code %d)",
                             self.process.returncode)
                return False
            if kind == "tcp":
                try:
                    import socket
                    with socket.create_connection((host, port), timeout=5):
                        return True
                except Exception:
                    pass
            else:  # http
                url = f"http://{host}:{port}{path}"
                try:
                    resp = requests.get(url, timeout=5)
                    if resp.status_code == 200:
                        return True
                except Exception:
                    pass
            time.sleep(5)
        return False

    def stop(self):
        """Stop the server (local SIGTERM→SIGKILL, or remote pkill)."""
        logger.info("Stopping server on node '%s'", self.node.name)
        if self.node.is_local:
            self._stop_local()
        else:
            self._stop_remote()
        self.process = None
        self._remote_pid = None
        time.sleep(3)
        logger.info("Server stopped on node '%s'", self.node.name)

    # ------------------------------------------------------------------ #
    # Local
    # ------------------------------------------------------------------ #
    def _start_local(self, cmd: list[str], log_path: str,
                     env_extra: Optional[dict] = None):
        env = build_node_env(self.node)
        if env_extra:
            for k, v in env_extra.items():
                env[str(k)] = str(v)
        logger.info("Starting local server: %s", " ".join(shlex.quote(c) for c in cmd))
        log_fh = open(log_path, "w")
        self.process = subprocess.Popen(
            cmd, stdout=log_fh, stderr=subprocess.STDOUT,
            env=env, preexec_fn=os.setsid,
        )

    def _stop_local(self):
        if self.process:
            logger.info("Stopping local server (pid=%d)", self.process.pid)
            try:
                os.killpg(os.getpgid(self.process.pid), signal.SIGTERM)
                self.process.wait(timeout=30)
            except Exception:
                try:
                    os.killpg(os.getpgid(self.process.pid), signal.SIGKILL)
                    self.process.wait(timeout=10)
                except Exception:
                    pass

    # ------------------------------------------------------------------ #
    # Remote (SSH, cross-node)
    # ------------------------------------------------------------------ #
    def _ssh_base(self) -> list[str]:
        return ssh_base_cmd(self.node)

    def _start_remote(self, cmd: list[str], local_log: str,
                      host: str, port: int,
                      env_extra: Optional[dict] = None,
                      stream_log: bool = True):
        """Launch the server on a remote node over SSH.

        We nohup the command in the background on the remote, capture its
        PID, and (optionally) tail the log back to the local logfile so the
        local operator can inspect failures. The remote process survives
        the ssh call (setsid + nohup + disown). When ``stream_log`` is
        False the ssh call returns after launching (no ``tail -f`` kept
        alive) — used for non-ready workers so a node running many
        processes doesn't hold many SSH streams.
        """
        logger.info("Remote vLLM serve command on %s: %s",
                    self.node.name, " ".join(shlex.quote(c) for c in cmd))
        work_dir = self.node.work_dir or f"/tmp/veriflow_{self.node.name}"
        remote_log = f"{work_dir}/server_{port}.log"
        env_exports = build_remote_env_exports(self.node)
        if env_extra:
            for k, v in env_extra.items():
                k, v = str(k), str(v)
                env_exports += f"export {k}={shlex.quote(v)}; "
        quoted_cmd = " ".join(shlex.quote(c) for c in cmd)

        # Remote shell snippet: mkdir, export the node's env vars (HCCL/GLOO/
        # local_ip …) + per-process overrides, nohup the server, capture its
        # PID; optionally stream the log back.
        tail_clause = f"tail -n +1 -f {remote_log}" if stream_log else "true"
        remote_snippet = (
            f"mkdir -p {work_dir} && "
            f"cd {work_dir} && "
            f"{env_exports}"
            f"nohup {quoted_cmd} > {remote_log} 2>&1 & "
            f"echo $! > {work_dir}/server_{port}.pid; "
            f"echo PID=$(cat {work_dir}/server_{port}.pid); "
            f"{tail_clause}"
        )

        ssh = self._ssh_base() + [remote_snippet]
        logger.info("Starting remote server on %s@%s (log=%s)",
                    self.node.user, self.node.host, remote_log)
        log_fh = open(local_log, "w")
        self.process = subprocess.Popen(
            ssh, stdout=log_fh, stderr=subprocess.STDOUT,
            start_new_session=True,
        )
        # Give the remote a moment to write the pid file, then read it.
        time.sleep(8 if stream_log else 3)
        self._fetch_remote_pid(port)

    def _fetch_remote_pid(self, port: int):
        work_dir = self.node.work_dir or f"/tmp/veriflow_{self.node.name}"
        pid_file = f"{work_dir}/server_{port}.pid"
        try:
            r = subprocess.run(
                self._ssh_base() + [f"cat {pid_file} 2>/dev/null || true"],
                capture_output=True, text=True, timeout=20,
            )
            pid = r.stdout.strip()
            # accept only the last numeric token
            for tok in reversed(pid.split()):
                if tok.isdigit():
                    self._remote_pid = int(tok)
                    logger.info("Remote server pid=%d", self._remote_pid)
                    return
        except Exception as exc:
            logger.warning("Could not read remote pid: %s", exc)
        self._remote_pid = None

    def _stop_remote(self):
        # Kill the streaming tail (local ssh process) first.
        if self.process:
            try:
                os.killpg(os.getpgid(self.process.pid), signal.SIGTERM)
            except Exception:
                try:
                    self.process.kill()
                except Exception:
                    pass
        # Then kill the remote server by pid (whole process group).
        if self._remote_pid:
            try:
                subprocess.run(
                    self._ssh_base() + [f"kill -TERM -{self._remote_pid} 2>/dev/null || true"],
                    capture_output=True, text=True, timeout=30,
                )
                time.sleep(3)
                subprocess.run(
                    self._ssh_base() + [f"kill -KILL -{self._remote_pid} 2>/dev/null || true"],
                    capture_output=True, text=True, timeout=30,
                )
            except Exception as exc:
                logger.warning("Remote stop failed: %s", exc)
        else:
            # Fallback: pkill by command pattern.
            subprocess.run(
                self._ssh_base() + ["pkill -TERM -f 'vllm serve' 2>/dev/null || true"],
                capture_output=True, text=True, timeout=30,
            )

    # ------------------------------------------------------------------ #
    # Logs
    # ------------------------------------------------------------------ #
    def _log_tail(self, n: int = 50) -> str:
        if not self.log_path or not os.path.exists(self.log_path):
            return "(no log file)"
        try:
            with open(self.log_path, errors="ignore") as fh:
                lines = fh.readlines()
            return "".join(lines[-n:])
        except Exception as exc:
            return f"(failed to read log: {exc})"

    def dump_log_tail(self, n: int = 50):
        logger.error("=== Server log tail (%s) ===", self.node.name)
        for line in self._log_tail(n).splitlines():
            logger.error(line.rstrip())


# ---------------------------------------------------------------------- #
# Startup hygiene: stale serve processes + torch AOT compile cache
# ---------------------------------------------------------------------- #
def _fmt_size(num_bytes: float) -> str:
    """Human-readable byte size for log lines."""
    size = float(num_bytes)
    for unit in ("B", "KB", "MB", "GB", "TB"):
        if size < 1024 or unit == "TB":
            return f"{size:.0f} {unit}" if unit == "B" else f"{size:.1f} {unit}"
        size /= 1024
    return f"{size:.1f} TB"  # unreachable, keeps type-checkers happy


def _ssh_run(node: NodeConfig, snippet: str, timeout: int = 90) -> str:
    """Run a shell snippet on a remote node; return its stdout.

    Best-effort: ssh failures (node down, auth refused) are logged as
    warnings and returned as ``""`` — startup cleanup must never abort a
    run; the run itself surfaces the real error when it tries to serve.
    """
    try:
        r = subprocess.run(ssh_base_cmd(node) + [snippet],
                           capture_output=True, text=True, timeout=timeout)
        if r.returncode != 0:
            logger.warning("Remote cleanup on node '%s' exited %d: %s",
                           node.name, r.returncode, (r.stderr or "").strip())
        return (r.stdout or "").strip()
    except Exception as exc:
        logger.warning("SSH to node '%s' failed during startup cleanup: %s",
                       node.name, exc)
        return ""


def _log_remote_cleanup(node: NodeConfig, out: str):
    """Echo a remote cleanup snippet's stdout into the log."""
    for line in out.splitlines():
        if line.strip().startswith("WARNING:"):
            logger.warning("Node '%s': %s", node.name, line.strip())
        elif line.strip():
            logger.info("Node '%s': %s", node.name, line.strip())


def kill_stale_serve_processes(node: NodeConfig) -> None:
    """Kill leftover ``vllm serve`` / sglang server processes on a node.

    A crashed or hard-killed run can leave serve processes (and their
    retitled ``VLLM::*`` workers) behind, still holding device memory —
    which makes the next ``vllm serve`` fail to start. TERM first, then
    KILL; survivors (e.g. stuck in uninterruptible sleep) are warned
    about, since they usually explain a subsequent startup failure.
    Best-effort: never raises.
    """
    try:
        if node.is_local:
            _kill_stale_local(node)
        else:
            _kill_stale_remote(node)
    except Exception as exc:
        logger.warning("Stale-serve cleanup on node '%s' failed: %s",
                       node.name, exc)


def detect_stale_serve_processes(node: NodeConfig) -> list[str]:
    """DETECT (do NOT kill) leftover ``vllm serve`` / sglang server processes
    on a node — the startup guard's eyes.

    Mirrors :func:`kill_stale_serve_processes` but pgrep-only: returns the
    full ``pgrep -af`` lines (pid + command line) so the orchestrator can log
    them and tell the user to rerun with ``--cleanup``. Best-effort: never
    raises — on any failure returns ``[]`` (a detect error must not block a
    run; the run itself surfaces the real error when it tries to serve).
    """
    try:
        if node.is_local:
            return _pgrep_stale_local()
        return _pgrep_stale_remote(node)
    except Exception as exc:
        logger.warning("Stale-serve detection on node '%s' failed: %s",
                       node.name, exc)
        return []


def _pgrep_stale_local() -> list[str]:
    found: list[str] = []
    for pat in STALE_SERVE_PATTERNS:
        r = subprocess.run(["pgrep", "-af", pat],
                           capture_output=True, text=True)
        if r.returncode == 0:
            found.extend(l.strip() for l in r.stdout.splitlines() if l.strip())
    return found


def _kill_stale_local(node: NodeConfig) -> None:
    stale = _pgrep_stale_local()
    if not stale:
        logger.info("Node '%s': no stale serve processes", node.name)
        return
    logger.info("Node '%s': killing %d stale serve process(es): %s",
                node.name, len(stale), "; ".join(stale))
    for pat in STALE_SERVE_PATTERNS:
        subprocess.run(["pkill", "-TERM", "-f", pat], capture_output=True)
    time.sleep(2)
    for pat in STALE_SERVE_PATTERNS:
        subprocess.run(["pkill", "-KILL", "-f", pat], capture_output=True)
    time.sleep(1)
    left = _pgrep_stale_local()
    if left:
        logger.warning(
            "Node '%s': %d stale serve process(es) survived SIGKILL (likely "
            "stuck in uninterruptible sleep — device memory may still be "
            "held): %s", node.name, len(left), "; ".join(left))


def _kill_stale_remote(node: NodeConfig) -> None:
    pats = " ".join(shlex.quote(p) for p in STALE_SERVE_PATTERNS_SSH)
    snippet = (
        f"stale=$(for p in {pats}; do pgrep -f \"$p\"; done | sort -u); "
        "if [ -z \"$stale\" ]; then echo 'no stale serve processes'; exit 0; fi; "
        "echo \"killing stale pids: $stale\"; "
        f"for p in {pats}; do pkill -TERM -f \"$p\" 2>/dev/null; done; "
        "sleep 2; "
        f"for p in {pats}; do pkill -KILL -f \"$p\" 2>/dev/null; done; "
        "sleep 1; "
        f"left=$(for p in {pats}; do pgrep -f \"$p\"; done | sort -u); "
        "if [ -n \"$left\" ]; then echo \"WARNING: survived SIGKILL: $left\"; "
        "else echo 'stale serve processes cleared'; fi"
    )
    _log_remote_cleanup(node, _ssh_run(node, snippet))


def _pgrep_stale_remote(node: NodeConfig) -> list[str]:
    """Remote pgrep-only counterpart of :func:`_pgrep_stale_local`.

    Uses ``pgrep -af`` (full command line) so the returned lines carry the
    pid + argv for logging. Lines are deduped: the same pid may match both
    ``"vllm serve"`` and ``"VLLM::"`` (the retitled workers), so a naive
    concatenation would double-list it.
    """
    pats = " ".join(shlex.quote(p) for p in STALE_SERVE_PATTERNS_SSH)
    snippet = f'for p in {pats}; do pgrep -af "$p"; done'
    out = _ssh_run(node, snippet)
    seen: list[str] = []
    for line in out.splitlines():
        s = line.strip()
        if s and s not in seen:
            seen.append(s)
    return seen


def clear_torch_aot_compile_cache(node: NodeConfig) -> None:
    """Delete the contents of vLLM's torch AOT compile cache on a node.

    Frequent vLLM restarts can corrupt the AOT-compiled artifacts under
    ``$VLLM_CACHE_ROOT/torch_compile_cache/torch_aot_compile`` (``/root/
    .cache/vllm/...`` when serving as root), making the next ``vllm serve``
    die at startup — vLLM's own error message suggests removing this cache.
    Only the directory's *contents* are removed (vLLM regenerates them on
    the next start). Best-effort: never raises.
    """
    try:
        if node.is_local:
            _clear_aot_cache_local(node)
        else:
            _clear_aot_cache_remote(node)
    except Exception as exc:
        logger.warning("Compile-cache cleanup on node '%s' failed: %s",
                       node.name, exc)


def _local_cache_root(node: NodeConfig) -> str:
    """vLLM cache root as the node's serve process would see it."""
    # str(): a raw YAML-typed value (int/bool) must not turn os.path.join
    # into a TypeError that swallows the whole cache cleanup.
    node_root = (node.env or {}).get("VLLM_CACHE_ROOT")
    if node_root:
        cache_root = str(node_root)
    else:
        cache_root = (os.environ.get("VLLM_CACHE_ROOT")
                      or os.path.expanduser("~/.cache/vllm"))
    return os.path.join(cache_root, "torch_compile_cache", "torch_aot_compile")


def _dir_size(path: str) -> int:
    total = 0
    for root, _dirs, names in os.walk(path):
        for f in names:
            try:
                total += os.path.getsize(os.path.join(root, f))
            except OSError:
                pass
    return total


def _clear_aot_cache_local(node: NodeConfig) -> None:
    aot_dir = _local_cache_root(node)
    if not os.path.isdir(aot_dir):
        logger.info("Node '%s': no torch AOT compile cache at %s — "
                    "nothing to clear", node.name, aot_dir)
        return
    removed, failed = 0, []
    freed = 0
    for name in os.listdir(aot_dir):
        child = os.path.join(aot_dir, name)
        try:
            if os.path.isdir(child) and not os.path.islink(child):
                freed += _dir_size(child)
                shutil.rmtree(child)
            else:
                freed += os.path.getsize(child)
                os.unlink(child)
            removed += 1
        except OSError as exc:
            failed.append(f"{name}: {exc}")
    if failed:
        logger.warning("Node '%s': cleared %d/%d entries (%s) from %s; "
                       "failed: %s", node.name, removed, removed + len(failed),
                       _fmt_size(freed), aot_dir, "; ".join(failed))
    else:
        logger.info("Node '%s': cleared torch AOT compile cache %s "
                    "(%d entries, %s)", node.name, aot_dir, removed,
                    _fmt_size(freed))


def _clear_aot_cache_remote(node: NodeConfig) -> None:
    # Honor a VLLM_CACHE_ROOT from the node's env exports, else the remote
    # login shell's, else the default ~/.cache/vllm — mirroring what the
    # remote `vllm serve` process itself resolves.
    exports = build_remote_env_exports(node)
    snippet = (
        f"{exports}"
        "d=\"${VLLM_CACHE_ROOT:-$HOME/.cache/vllm}/torch_compile_cache/torch_aot_compile\"; "
        "if [ -d \"$d\" ]; then "
        "kb=$(du -sk \"$d\" 2>/dev/null | cut -f1); "
        "find \"$d\" -mindepth 1 -delete 2>/dev/null; "
        "left=$(find \"$d\" -mindepth 1 2>/dev/null | wc -l); "
        "if [ \"$left\" -gt 0 ]; then "
        "echo \"WARNING: $left entries could not be deleted from $d\"; "
        "else echo \"cleared $d (${kb:-0} KB)\"; fi; "
        "else echo \"no torch AOT compile cache at $d\"; fi"
    )
    _log_remote_cleanup(node, _ssh_run(node, snippet))
