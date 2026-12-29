"""vLLM inference server manager.

Builds the ``vllm serve`` command line from a ``ModelConfig`` + optional
speculative-decoding ``SpecMethod`` + vLLM flag overrides, then hands it
to a ``NodeManager`` which runs it locally or on a remote node
(cross-node). The manager exposes ``start / stop`` and a ``base_url``
property for the health/metrics endpoints.

For a *multi-node* distributed deployment (e.g. 2-node data-parallel),
``MultiNodeVLLMServerManager`` builds one command per node-role from the
same shared base flags + per-role overrides, starts the headless workers
first, then the master (which serves the API and is health-checked).
"""
from __future__ import annotations

import json
import logging
import os
from datetime import datetime
from typing import Optional

from veriflow.config import (
    ModelConfig,
    NodeConfig,
    NodeRole,
    PDDeploy,
    PDGroup,
    SpecMethod,
)
from veriflow.nodes import NodeManager
from veriflow.runners.base import append_flags

logger = logging.getLogger(__name__)


# vLLM-unsupported speculative extra_args (SGLang-only) that we strip.
_VLLM_UNSUPPORTED_SPEC_ARGS = {"eagle_topk"}


def _normalize_keys(d: dict) -> dict:
    """Allow YAML to use either ``foo_bar`` or ``foo-bar`` by normalizing
    keys to underscore form (vLLM accepts both, but we standardize)."""
    out = {}
    for k, v in d.items():
        out[str(k).replace("-", "_") if "_" not in str(k) else str(k)] = v
    return out


def _build_spec_config(model_config: ModelConfig,
                      spec_method: Optional[SpecMethod]) -> Optional[str]:
    """Build the ``--speculative-config`` JSON string, or None."""
    if not spec_method or spec_method.method == "none":
        return None
    spec_args = {
        "method": spec_method.method,
        "num_speculative_tokens": spec_method.num_speculative_tokens,
    }
    # draft model resolution per method
    for key in ("eagle3", "dflash", "dspark"):
        if spec_method.method == key:
            draft = (model_config.draft_models.get(key)
                     or spec_method.draft_model)
            if draft:
                spec_args["model"] = draft
    spec_args.update(_normalize_keys(spec_method.extra_args))
    for bad in _VLLM_UNSUPPORTED_SPEC_ARGS:
        spec_args.pop(bad, None)
    return json.dumps(spec_args)


def _merge_flags(base_flags: dict, model_config: ModelConfig,
                 extra_flags: Optional[dict] = None) -> dict:
    """Merge flag layers (later overrides earlier):

    base flags ← extra (case/role) flags ← model overrides.
    """
    flags = dict(base_flags)
    if extra_flags:
        flags.update(_normalize_keys(extra_flags))
    if model_config.tensor_parallel_size:
        flags["tensor_parallel_size"] = model_config.tensor_parallel_size
    if model_config.max_model_len:
        flags["max_model_len"] = model_config.max_model_len
    if model_config.dtype:
        flags["dtype"] = model_config.dtype
    if not model_config.trust_remote_code:
        flags.pop("trust_remote_code", None)
    return flags


def build_serve_command(vllm_bin: str, model_config: ModelConfig,
                        base_flags: dict,
                        spec_method: Optional[SpecMethod] = None,
                        extra_flags: Optional[dict] = None) -> list[str]:
    """Build a full ``vllm serve`` command from shared + per-node flags.

    Used by both the single-node ``VLLMServerManager`` and the multi-node
    manager, so the command shape is identical across paths.
    """
    cmd = [vllm_bin, "serve", model_config.path]
    flags = _merge_flags(base_flags, model_config, extra_flags)

    # speculative-config is a single JSON arg, emitted explicitly rather
    # than as a passthrough flag.
    spec_cfg = _build_spec_config(model_config, spec_method)
    if spec_cfg:
        cmd.extend(["--speculative-config", spec_cfg])

    if model_config.served_model_name:
        flags.setdefault("served_model_name", model_config.served_model_name)

    # vllm serve accepts underscore and dash spellings alike — keys keep
    # their normalized (underscore) form.
    append_flags(cmd, flags, underscore_to_dash=False)
    return cmd


class VLLMServerManager:
    """Build and run a vLLM serve command on a single node."""

    def __init__(self, node: NodeConfig, base_flags: Optional[dict] = None):
        self.node_cfg = node
        self.base_flags = dict(base_flags or {})
        self.node = NodeManager(node)
        self.log_path: Optional[str] = None
        self.host = self.base_flags.get("host", "0.0.0.0")
        # For local nodes, health-check against localhost regardless of
        # the bind host (which is usually 0.0.0.0).
        if node.is_local:
            self.health_host = "127.0.0.1"
        else:
            self.health_host = node.host
        self.port = int(self.base_flags.get("port", 8000))

    @property
    def base_url(self) -> str:
        return f"http://{self.health_host}:{self.port}"

    # ------------------------------------------------------------------ #
    def build_command(self, model_config: ModelConfig,
                      spec_method: Optional[SpecMethod] = None) -> list[str]:
        """Build the full `vllm serve` command for the given model."""
        # Case-level overrides already merged into self.base_flags by start().
        vllm_bin = self.node_cfg.vllm_bin or "vllm"
        return build_serve_command(
            vllm_bin, model_config, self.base_flags, spec_method)

    def start(self, model_config: ModelConfig,
              spec_method: Optional[SpecMethod] = None,
              case_flags: Optional[dict] = None,
              log_dir: str = ".",
              wait_ready: bool = True,
              ready_timeout: int = 900) -> str:
        """Start the server. Returns the log file path."""
        self.stop()

        # Case-level flag overrides (highest precedence for a single node).
        if case_flags:
            merged = dict(self.base_flags)
            merged.update(_normalize_keys(case_flags))
            self.base_flags = merged
            self.port = int(self.base_flags.get("port", 8000))
            self.host = self.base_flags.get("host", "0.0.0.0")
            self.health_host = ("127.0.0.1" if self.node_cfg.is_local
                                else self.node_cfg.host)

        os.makedirs(log_dir, exist_ok=True)
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        spec_tag = spec_method.name if spec_method else "baseline"
        log_name = f"vllm_{model_config.name}_{spec_tag}_{timestamp}.log"

        cmd = self.build_command(model_config, spec_method)
        logger.info("vLLM serve command: %s", " ".join(cmd))

        self.log_path = self.node.start(
            cmd, host=self.host, port=self.port,
            log_dir=log_dir, log_name=log_name,
            wait_ready=wait_ready, ready_timeout=ready_timeout,
        )
        logger.info("vLLM server base_url: %s", self.base_url)
        return self.log_path

    def stop(self):
        logger.info("Stopping single-node vLLM server on '%s'", self.node_cfg.name)
        self.node.stop()

    def dump_log_tail(self, n: int = 50):
        self.node.dump_log_tail(n)


class MultiNodeVLLMServerManager:
    """Multi-node distributed vLLM deployment (data-parallel / TP-over-nodes).

    ``roles[0]`` is the *master* — it serves the API (no ``--headless``)
    and is health-checked; the rest are *workers* — started headless with
    ``wait_ready=False`` (no ``/health`` endpoint). All nodes share the
    base vLLM flags; each role adds its own overrides (e.g. a worker
    carries ``headless`` / ``data_parallel_start_rank``). The bench tool
    targets the master's ``host:port``.
    """

    def __init__(self, node_configs: list[NodeConfig],
                 roles: list[NodeRole],
                 base_flags: dict,
                 model_config: ModelConfig,
                 spec_method: Optional[SpecMethod] = None):
        assert node_configs, "MultiNodeVLLMServerManager needs >=1 node"
        assert len(node_configs) == len(roles), \
            "node_configs and roles must align 1:1"
        self.node_configs = node_configs
        self.roles = roles
        self.base_flags = dict(base_flags)
        self.model_config = model_config
        self.spec_method = spec_method if spec_method and spec_method.method != "none" else None

        # Per-role NodeManagers (lifecycle owners).
        self.managers: list[NodeManager] = [NodeManager(nc) for nc in node_configs]
        self.log_paths: list[Optional[str]] = [None] * len(node_configs)

        # Master is roles[0]; its host:port is what the bench targets.
        master_flags = dict(self.base_flags)
        master_flags.update(_normalize_keys(self.roles[0].vllm_flags))
        self.host = master_flags.get("host", "0.0.0.0")
        master_cfg = node_configs[0]
        self.health_host = ("127.0.0.1" if master_cfg.is_local
                            else master_cfg.host)
        self.port = int(master_flags.get("port", 8000))

    @property
    def base_url(self) -> str:
        return f"http://{self.health_host}:{self.port}"

    @property
    def master_node_config(self) -> NodeConfig:
        return self.node_configs[0]

    # ------------------------------------------------------------------ #
    def build_commands(self) -> list[tuple[NodeRole, NodeConfig, list[str]]]:
        """Per-node ``vllm serve`` commands (shared flags + role overrides)."""
        out = []
        for nc, role in zip(self.node_configs, self.roles):
            # Merge per-role env overrides into the node config's env so the
            # remote/local launch picks them up (node-level wins).
            if role.env:
                nc.env = {**(nc.env or {}), **role.env}
            vllm_bin = nc.vllm_bin or "vllm"
            cmd = build_serve_command(
                vllm_bin, self.model_config, self.base_flags,
                self.spec_method, extra_flags=role.vllm_flags)
            out.append((role, nc, cmd))
        return out

    def start(self, log_dir: str,
              worker_settle_s: int = 5,
              master_ready_timeout: int = 1500) -> str:
        """Start workers (headless) then master (health-checked).

        Returns the master log path.
        """
        os.makedirs(log_dir, exist_ok=True)
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        spec_tag = (self.spec_method.name if self.spec_method else "baseline")
        commands = self.build_commands()

        # Workers first (roles[1:]); they're headless, no health check.
        for idx in range(1, len(commands)):
            role, nc, cmd = commands[idx]
            log_name = (f"vllm_{self.model_config.name}_{spec_tag}_"
                        f"{nc.name}_{timestamp}.log")
            logger.info("vLLM serve command [%s/worker]: %s",
                        nc.name, " ".join(cmd))
            self.log_paths[idx] = self.managers[idx].start(
                cmd, host=self.host, port=self.port,
                log_dir=log_dir, log_name=log_name,
                wait_ready=False)
        if len(commands) > 1:
            # Give workers a moment to begin and reach for the master RPC.
            import time as _t
            _t.sleep(worker_settle_s)

        # Master (roles[0]); health-checked with a generous DP timeout.
        role, nc, cmd = commands[0]
        log_name = (f"vllm_{self.model_config.name}_{spec_tag}_"
                    f"{nc.name}_master_{timestamp}.log")
        logger.info("vLLM serve command [%s/master]: %s", nc.name, " ".join(cmd))
        self.log_paths[0] = self.managers[0].start(
            cmd, host=self.host, port=self.port,
            log_dir=log_dir, log_name=log_name,
            wait_ready=True, ready_timeout=master_ready_timeout)
        logger.info("Multi-node master ready, base_url: %s", self.base_url)
        return self.log_paths[0]

    def stop(self):
        """Stop master first, then workers."""
        logger.info("Stopping multi-node vLLM deployment")
        for idx in reversed(range(len(self.managers))):
            try:
                self.managers[idx].stop()
            except Exception as exc:
                logger.warning("stop [%s] failed: %s",
                               self.node_configs[idx].name, exc)

    def dump_log_tail(self, n: int = 50):
        for nc, mgr in zip(self.node_configs, self.managers):
            logger.error("=== Server log tail (%s) ===", nc.name)
            mgr.dump_log_tail(n)


class PDDeploymentManager:
    """Prefill/Decode disaggregation deployment.

    Spawns many vLLM processes (one per DP rank) across prefill/decode
    node groups, each with its own ``ASCEND_RT_VISIBLE_DEVICES`` slice,
    ``--data-parallel-rank`` and ``--port``; then a proxy process
    (``load_balance_proxy_*.py``) which the bench targets. Replaces
    ``launch_online_dp.py`` + ``run_dp_template.sh``: all vLLM flags are
    declarative in YAML, veriflow is the launcher.

    All vLLM instances are launched ``wait_ready=False`` (they expose no
    single API — the proxy routes); readiness is probed on the proxy
    (``ready_kind`` from ``proxy.ready``, default ``tcp``).
    """

    def __init__(self, node_configs_by_name: dict,
                 deploy: PDDeploy,
                 base_flags: dict,
                 model_config: ModelConfig,
                 spec_method: Optional[SpecMethod] = None):
        self.nodes_by_name = node_configs_by_name
        self.deploy = deploy
        self.base_flags = dict(base_flags)
        self.model_config = model_config
        self.spec_method = (spec_method if spec_method
                            and spec_method.method != "none" else None)
        # Per-instance NodeManagers (one per vLLM process) + proxy manager.
        self.instance_managers: list[NodeManager] = []
        self.proxy_manager: Optional[NodeManager] = None
        self.log_paths: list[Optional[str]] = []
        self.proxy_log: Optional[str] = None

    # ------------------------------------------------------------------ #
    def _group_instances(self, group: PDGroup):
        """Yield (NodeConfig, role, rank, port, env_extra, cmd) per
        vLLM process in a group."""
        merged_flags = _merge_flags(self.base_flags, self.model_config,
                                     group.vllm_flags)
        # Group-level dp/tp/address are plain vllm flags already in
        # group.vllm_flags; fall back to group fields if not set there.
        merged_flags.setdefault("data_parallel_size", group.dp_size)
        merged_flags.setdefault("data_parallel_address", group.dp_address)
        merged_flags.setdefault("data_parallel_rpc_port", group.dp_rpc_port)
        merged_flags.setdefault("tensor_parallel_size", group.tp_size)
        for placement in group.placements:
            nc = self.nodes_by_name.get(placement.node)
            if nc is None:
                raise RuntimeError(
                    f"PD placement references unknown node '{placement.node}'")
            for i in range(placement.dp_size_local):
                rank = placement.dp_rank_start + i
                port = group.vllm_start_port + i
                visible = ",".join(
                    str(x) for x in range(i * group.tp_size,
                                          (i + 1) * group.tp_size))
                env_extra = {"ASCEND_RT_VISIBLE_DEVICES": visible}
                env_extra.update(group.env)
                cmd = build_serve_command(
                    nc.vllm_bin or "vllm", self.model_config, merged_flags,
                    self.spec_method,
                    extra_flags={"data_parallel_rank": rank, "port": port})
                yield nc, group.role, rank, port, env_extra, cmd

    def build_instances(self) -> list[dict]:
        """All vLLM instance launches (for --dry-run / start)."""
        out = []
        for group in self.deploy.groups:
            for nc, role, rank, port, env_extra, cmd in self._group_instances(group):
                out.append({"node": nc.name, "role": role, "rank": rank,
                            "port": port, "env_extra": env_extra,
                            "cmd": cmd})
        return out

    def _routing_lists(self):
        """Auto-generate prefiller/decoder host:port lists from groups
        when the proxy doesn't specify them explicitly."""
        proxy = self.deploy.proxy
        if not proxy:
            return [], [], [], []
        ph, pp, dh, dp_ = ([] if not proxy.prefiller_hosts else list(proxy.prefiller_hosts),
                            [] if not proxy.prefiller_ports else list(proxy.prefiller_ports),
                            [] if not proxy.decoder_hosts else list(proxy.decoder_hosts),
                            [] if not proxy.decoder_ports else list(proxy.decoder_ports))
        if not ph and not pp:
            for g in self.deploy.groups:
                if g.role != "prefill":
                    continue
                for pl in g.placements:
                    nc = self.nodes_by_name.get(pl.node)
                    for i in range(pl.dp_size_local):
                        ph.append(nc.host)
                        pp.append(str(g.vllm_start_port + i))
        if not dh and not dp_:
            for g in self.deploy.groups:
                if g.role != "decode":
                    continue
                for pl in g.placements:
                    nc = self.nodes_by_name.get(pl.node)
                    for i in range(pl.dp_size_local):
                        dh.append(nc.host)
                        dp_.append(str(g.vllm_start_port + i))
        return ph, pp, dh, dp_

    def build_proxy_command(self):
        """Return (NodeConfig, cmd) for the proxy, or (None, [])."""
        proxy = self.deploy.proxy
        if not proxy or not proxy.script:
            return None, []
        nc = (self.nodes_by_name.get(proxy.node)
              if proxy.node else next(iter(self.nodes_by_name.values())))
        cmd = ["python", proxy.script,
               "--port", str(proxy.port),
               "--host", proxy.host]
        ph, pp, dh, dp_ = self._routing_lists()
        if ph:
            cmd += ["--prefiller-hosts", *ph]
        if pp:
            cmd += ["--prefiller-ports", *pp]
        if dh:
            cmd += ["--decoder-hosts", *dh]
        if dp_:
            cmd += ["--decoder-ports", *dp_]
        cmd += list(proxy.extra_args)
        return nc, cmd

    # ------------------------------------------------------------------ #
    def start(self, log_dir: str, proxy_ready_timeout: int = 600) -> str:
        """Start all vLLM instances (no readiness probe) then the proxy
        (probed via ``proxy.ready``). Returns the proxy log path."""
        os.makedirs(log_dir, exist_ok=True)
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        spec_tag = (self.spec_method.name if self.spec_method else "baseline")

        # All vLLM instances: wait_ready=False, no log streaming (they're
        # not the API target; the proxy routes).
        for inst in self.build_instances():
            nc = self.nodes_by_name[inst["node"]]
            mgr = NodeManager(nc)
            self.instance_managers.append(mgr)
            log_name = (f"vllm_{self.model_config.name}_{spec_tag}_"
                        f"{nc.name}_{inst['role']}_rank{inst['rank']}_"
                        f"port{inst['port']}_{timestamp}.log")
            logger.info("vLLM serve [%s/%s rank=%d port=%d]: %s",
                        nc.name, inst["role"], inst["rank"], inst["port"],
                        " ".join(inst["cmd"]))
            lp = mgr.start(inst["cmd"], host="0.0.0.0", port=inst["port"],
                           log_dir=log_dir, log_name=log_name,
                           wait_ready=False, ready_kind="none",
                           env_extra=inst["env_extra"], stream_log=False)
            self.log_paths.append(lp)

        # Proxy (the bench target): probe per proxy.ready.
        proxy_nc, proxy_cmd = self.build_proxy_command()
        if proxy_nc is None:
            raise RuntimeError("PD deploy requires a proxy with a script path")
        self.proxy_manager = NodeManager(proxy_nc)
        proxy = self.deploy.proxy
        log_name = f"proxy_{proxy.port}_{timestamp}.log"
        logger.info("PD proxy command [%s]: %s", proxy_nc.name, " ".join(proxy_cmd))
        ready_kind = proxy.ready or "tcp"
        self.proxy_log = self.proxy_manager.start(
            proxy_cmd, host=proxy.host, port=proxy.port,
            log_dir=log_dir, log_name=log_name,
            wait_ready=(ready_kind != "none"), ready_kind=ready_kind,
            ready_timeout=proxy_ready_timeout, stream_log=True)
        self._proxy_host = proxy.host
        self._proxy_port = proxy.port
        logger.info("PD proxy ready, base_url: %s", self.base_url)
        return self.proxy_log

    @property
    def base_url(self) -> str:
        host = getattr(self, "_proxy_host", "127.0.0.1")
        # local proxy: health/bench against localhost regardless of bind host.
        if getattr(self, "proxy_manager", None) and self.proxy_manager.node.is_local:
            host = "127.0.0.1"
        return f"http://{host}:{getattr(self, '_proxy_port', 1999)}"

    @property
    def port(self) -> int:
        return getattr(self, "_proxy_port", 1999)

    @property
    def proxy_node_config(self) -> NodeConfig:
        return self.proxy_manager.node if self.proxy_manager else None

    def stop(self):
        """Stop the proxy first, then all vLLM instances (reverse order)."""
        if self.proxy_manager:
            try:
                self.proxy_manager.stop()
            except Exception as exc:
                logger.warning("proxy stop failed: %s", exc)
        for mgr in reversed(self.instance_managers):
            try:
                mgr.stop()
            except Exception as exc:
                logger.warning("instance stop failed: %s", exc)

    def dump_log_tail(self, n: int = 50):
        if self.proxy_manager:
            logger.error("=== Proxy log tail ===")
            self.proxy_manager.dump_log_tail(n)
        for i, mgr in enumerate(self.instance_managers):
            logger.error("=== Instance log tail [%d] ===", i)
            mgr.dump_log_tail(n)
