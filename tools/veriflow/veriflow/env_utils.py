"""Environment variable utilities.

Source CANN/NPU env scripts into a subprocess environment dict. Also
ensures the directory holding the `vllm` binary is on PATH so that
`vllm serve` / `vllm bench` resolve regardless of the caller's PATH.
"""
from __future__ import annotations

import logging
import os
import shlex
import shutil
import subprocess
from typing import Optional

from veriflow import config as _config
from veriflow.config import NodeConfig

logger = logging.getLogger(__name__)

# Absolute path for the `env` dump inside source_ascend_env's bash snippet:
# a PATH-shadowed `env` (e.g. the uv version-manager shim on some WSL boxes)
# prints nothing and the sourced Ascend vars would be silently lost.
ENV_BIN = "/usr/bin/env" if os.path.exists("/usr/bin/env") else "env"

# HuggingFace mirror endpoint for dataset downloads
HF_ENDPOINT = os.environ.get("HF_ENDPOINT", "https://hf-mirror.com")
os.environ.setdefault("HF_ENDPOINT", HF_ENDPOINT)

# Hosts/addresses that should never go through an HTTP proxy when the
# framework talks to a locally or locally-routed vLLM server. The private
# ranges are CIDRs — requests (and aiohttp) honor them; a bare
# "192.168.0.0" would only ever match that exact host.
NO_PROXY_HOSTS = ["127.0.0.1", "localhost", "0.0.0.0",
                  "192.168.0.0/16", "100.100.0.0/16"]


def _build_no_proxy_value(*existing: Optional[str]) -> str:
    """Return a comma-separated no_proxy value merging every ``existing``
    spelling (both the lowercase and uppercase forms are honored — one
    must not shadow the other) with the fixed local/routed addresses.
    """
    hosts: set[str] = set()
    for value in existing:
        if value:
            hosts.update(h.strip() for h in str(value).split(",") if h.strip())
    hosts.update(NO_PROXY_HOSTS)
    return ",".join(sorted(hosts))


def _update_process_no_proxy():
    """Merge the fixed no_proxy list into the current process environment.

    This ensures ``requests`` calls made by VeriFlow itself (e.g. health
    checks against 127.0.0.1:8000) bypass any corporate HTTP proxy, and
    child processes inherit the same setting. Re-run by ``load_config``
    after the config's ``env:`` vars are applied so a config no_proxy /
    NO_PROXY takes effect too.
    """
    value = _build_no_proxy_value(os.environ.get("no_proxy"),
                                  os.environ.get("NO_PROXY"))
    os.environ["no_proxy"] = value
    os.environ["NO_PROXY"] = value


_update_process_no_proxy()


def _merge_no_proxy(env: dict) -> dict:
    """Ensure the local/routed serving addresses are in no_proxy / NO_PROXY.

    Merges any existing ``no_proxy`` AND ``NO_PROXY`` values (a config-set
    uppercase NO_PROXY must not be shadowed by the lowercase one) with the
    fixed list above. The result is written back to both ``no_proxy`` and
    ``NO_PROXY`` so it is picked up by tools that look at either form.
    """
    value = _build_no_proxy_value(env.get("no_proxy"), env.get("NO_PROXY"))
    env["no_proxy"] = value
    env["NO_PROXY"] = value
    return env


def _ensure_vllm_on_path(env: dict, vllm_bin: str = "vllm") -> dict:
    """Ensure the directory containing the vllm binary is on PATH."""
    resolved = shutil.which(vllm_bin, path=env.get("PATH")) or shutil.which(vllm_bin)
    if resolved:
        vllm_dir = os.path.dirname(resolved)
        path = env.get("PATH", os.environ.get("PATH", ""))
        if vllm_dir not in path.split(os.pathsep):
            env["PATH"] = f"{vllm_dir}{os.pathsep}{path}"
    return env


# Cache for source_ascend_env, keyed on the script list: the bash spawn
# costs 0.5-3s per call on an Ascend box and build_node_env is called once
# per server start plus once per runner construction — the result is
# byte-identical each time. Cleared implicitly never; load_config changes
# the key (the script list), which re-spawns once. NOTE: the cached value
# snapshots os.environ of the first call for that key.
_ascend_env_cache: dict[tuple[str, ...], dict] = {}


def source_ascend_env() -> dict:
    """Source Ascend environment scripts, return the merged env vars.

    Reads :data:`veriflow.config.ASCEND_ENV_SCRIPTS` *live* (module
    attribute, not an import-time copy) so the YAML ``env.ascend_scripts``
    value applied by ``load_config`` takes effect. Nothing configured →
    nothing is sourced (the plain inherited environment). Configured script
    paths that don't exist (or a failing ``source``) warn loudly — before,
    a bad override silently dropped the whole CANN/NPU environment.
    """
    scripts = [s for s in _config.ASCEND_ENV_SCRIPTS if s]
    key = tuple(scripts)
    cached = _ascend_env_cache.get(key)
    if cached is not None:
        return cached.copy()

    missing = [s for s in scripts if not os.path.exists(s)]
    if missing:
        # Every script in the list was explicitly configured — a missing
        # one is always worth a loud warning.
        logger.warning(
            "Ascend env script(s) not found — NOT sourced (fix or remove "
            "env.ascend_scripts; the CANN/NPU environment is absent): %s",
            ", ".join(missing))
    env = os.environ.copy()
    source_cmds = [f"source {s}" for s in scripts if os.path.exists(s)]
    if source_cmds:
        try:
            result = subprocess.run(
                ["bash", "-c", " && ".join(source_cmds) + f" && {ENV_BIN}"],
                capture_output=True, text=True, timeout=30,
            )
            if result.returncode != 0:
                logger.warning(
                    "Sourcing Ascend env failed (rc=%d) — continuing "
                    "WITHOUT the CANN/NPU environment: %s",
                    result.returncode, result.stderr.strip()[:500])
            else:
                for line in result.stdout.splitlines():
                    if "=" in line:
                        key_, _, val = line.partition("=")
                        env[key_] = val
        except Exception as exc:
            logger.warning("Failed to source Ascend env: %s", exc)
    env = _ensure_vllm_on_path(env)
    _ascend_env_cache[key] = env
    # Copy: callers layer their own vars on top of the result.
    return env.copy()


def build_node_env(node: NodeConfig) -> dict:
    """Env for a local subprocess on the given node.

    For local nodes we source the Ascend env (a no-op if the scripts are
    absent), apply the node's merged env vars (project ``env.vars`` +
    per-node ``env``), derive the network interface vars the multi-node
    deploy relies on (``HCCL_IF_IP`` from ``local_ip``, the ``*SOCKET_IFNAME``
    vars from ``nic_name``), and ensure vllm is on PATH. Remote nodes get
    their own environment via SSH (see :func:`build_remote_env_exports`).
    """
    return resolve_node_env(node)


def _derive_network_env(env: dict) -> dict:
    """Mirror the shell ``export X=$local_ip`` / ``export X=$nic_name``
    pattern the multi-node vLLM deploy commands rely on. Only sets a
    derived var when the user hasn't set it explicitly.
    """
    local_ip = env.get("local_ip")
    if local_ip and "HCCL_IF_IP" not in env:
        env["HCCL_IF_IP"] = local_ip
    nic = env.get("nic_name")
    if nic:
        env.setdefault("GLOO_SOCKET_IFNAME", nic)
        env.setdefault("TP_SOCKET_IFNAME", nic)
        env.setdefault("HCCL_SOCKET_IFNAME", nic)
    return env


def resolve_node_env(node: NodeConfig) -> dict:
    """Full environment dict for a node's vllm serve process.

    Layers (later overrides earlier): OS env ← sourced Ascend env ←
    node's merged ``env`` (project shared + per-node) ← derived network
    vars ← vllm-on-PATH fixup.
    """
    env = source_ascend_env()
    for k, v in (node.env or {}).items():
        env[str(k)] = str(v)
    _derive_network_env(env)
    _merge_no_proxy(env)
    if node.vllm_bin and node.vllm_bin != "vllm":
        env = _ensure_vllm_on_path(env, node.vllm_bin)
    return env


def build_remote_env_exports(node: NodeConfig) -> str:
    """``export K='V'; ...`` string for a remote SSH launch.

    Remote nodes can't use the local ``env=`` dict, so we emit shell
    ``export`` statements for the node's *own* env vars (project shared +
    per-node, already merged into ``node.env`` at load time) plus the
    derived network vars — mirroring the user's ``export ...`` block
    before ``vllm serve``. The remote shell's pre-existing env (PATH,
    etc.) is left untouched; vllm is resolved via ``node.vllm_bin``.
    """
    env: dict = {}
    for k, v in (node.env or {}).items():
        env[str(k)] = str(v)
    _derive_network_env(env)
    _merge_no_proxy(env)
    parts: list[str] = []
    for k, v in env.items():
        parts.append(f"export {k}={shlex.quote(str(v))}")
    return "; ".join(parts) + "; " if parts else ""
