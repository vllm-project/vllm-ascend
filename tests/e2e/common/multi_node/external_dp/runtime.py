import json
import logging
import os
import shutil
import socket
import subprocess
import sys
import time
from collections.abc import Callable, Iterable
from contextlib import ExitStack
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import regex as re

from tests.e2e.common.kv_pool.config import (
    MemcacheKVPoolConfig,
    MooncakeKVPoolConfig,
    format_memcache_config,
    write_standalone_memcache_config,
)
from tests.e2e.common.multi_node.external_dp import utils
from tests.e2e.common.multi_node.external_dp.external_dp_config import (
    PROXY_BACKEND_MOTOR,
    ROUTING_DISAGGREGATED_PREFILL,
    ExternalDPConfig,
    NodeTemplate,
    RankInfo,
    replace_cluster_placeholders,
)
from tests.e2e.common.multi_node.external_dp.utils import (
    format_server_cmd,
    is_http_ready,
    read_log_tail,
    start_logged_process,
    terminate_process_tree,
    wait_http_ready,
    wait_http_unready,
)
from tests.e2e.common.multi_node.utils import get_net_interface
from tools.profiling.capture import ProfileSpec, ServeInstance, configure_profiler_command
from vllm_ascend.device.hardware_profile import get_current_hardware_profile

logger = logging.getLogger(__name__)

SERVER_READY_TIMEOUT_SECONDS = 3600
KV_POOL_READY_TIMEOUT_SECONDS = 300
MOTOR_READY_MESSAGE = "Coordinator ready with"
PROXY_READY_POLL_SECONDS = 1
# Opt-in startup diagnostics: merged tails of the per-rank log files.
RANK_LOG_TAIL_LINES = int(os.environ.get("KV_POOL_PD_RANK_LOG_TAIL_LINES", "8"))
RANK_LOG_ERROR_TAIL_LINES = int(os.environ.get("KV_POOL_PD_RANK_LOG_ERROR_TAIL_LINES", "200"))
PROGRESS_LOG_INTERVAL_SECONDS = int(os.environ.get("KV_POOL_PD_PROGRESS_LOG_INTERVAL_S", "30"))
MOONCAKE_EVICTION_HIGH_WATERMARK_RATIO = 0.9
MOONCAKE_EVICTION_RATIO = 0.1
MOONCAKE_DEFAULT_KV_LEASE_TTL = 11000
MOONCAKE_LIBRARY_PATHS = (
    "/usr/local/Ascend/ascend-toolkit/latest/python/site-packages/mooncake",
    "/usr/local/Ascend/ascend-toolkit/latest/python/site-packages",
)
PRIMARY_NODE_INDEX = 0
TEMPLATE_VAR_RE = re.compile(r"\$\{([A-Za-z_][A-Za-z0-9_]*)\}")
ENV_VAR_RE = re.compile(r"(?<!\$)\$([A-Za-z_][A-Za-z0-9_]*)")


@dataclass(frozen=True)
class ServerCommand:
    """Rendered command, env, and printable command line."""

    cmd: list[str]
    env: dict[str, str]
    display_cmd: str


RankProcess = tuple[subprocess.Popen, RankInfo, Path]


class ExternalDPKVPoolManager:
    """Common lifecycle for a KV pool service running on node 0."""

    def __init__(
        self,
        *,
        config: ExternalDPConfig,
        current_node_index: int,
        log_root: Path,
        kill_process_group: bool = False,
    ):
        self.config = config
        self.current_node_index = current_node_index
        self.log_root = log_root
        self.kill_process_group = kill_process_group
        self.process: subprocess.Popen | None = None
        self.server_envs: dict[str, str] = {}

    @property
    def pool_type(self) -> str:
        if self.config.kv_pool is None:
            raise RuntimeError("KV pool is not configured")
        return self.config.kv_pool.type

    @property
    def pool_config(self) -> dict[str, Any]:
        if self.config.kv_pool is None:
            raise RuntimeError("KV pool is not configured")
        return self.config.kv_pool.config

    @property
    def service_host(self) -> str:
        return self.config.cluster_ips[PRIMARY_NODE_INDEX]

    def start(self) -> None:
        self._write_config()
        if self.current_node_index == PRIMARY_NODE_INDEX:
            self._start_service()
        self._wait_ready()

    def _write_config(self) -> None:
        raise NotImplementedError

    def _start_service(self) -> None:
        raise NotImplementedError

    def _ready_ports(self) -> tuple[int, ...]:
        raise NotImplementedError

    def _wait_ready(self, timeout: int = KV_POOL_READY_TIMEOUT_SECONDS) -> None:
        pending_ports = set(self._ready_ports())
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            if self.process is not None and self.process.poll() is not None:
                raise RuntimeError(
                    f"{self.pool_type} service exited before becoming ready with code {self.process.returncode}"
                )
            for port in tuple(pending_ports):
                try:
                    with socket.create_connection((self.service_host, port), timeout=2):
                        pending_ports.remove(port)
                except OSError:
                    pass
            if not pending_ports:
                logger.info("%s KV pool ready on node 0", self.pool_type)
                return
            time.sleep(1)
        raise TimeoutError(
            f"Timed out waiting for {self.pool_type} KV pool at {self.service_host}; ports={sorted(pending_ports)}"
        )

    @staticmethod
    def _write_text_atomic(path: Path, content: str) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        temporary_path = path.with_suffix(f"{path.suffix}.tmp")
        temporary_path.write_text(content, encoding="utf-8")
        temporary_path.replace(path)

    def cleanup(self) -> None:
        if self.process is None:
            return
        logger.info("Stopping %s KV pool service pid=%d", self.pool_type, self.process.pid)
        terminate_process_tree(self.process.pid, kill_group=self.kill_process_group)
        self.process = None

    def __enter__(self):
        try:
            self.start()
        except Exception:
            self.cleanup()
            raise
        return self

    def __exit__(self, exc_type, exc_value, traceback):
        self.cleanup()


class ExternalDPMooncakeManager(ExternalDPKVPoolManager):
    """Materialize Mooncake config and manage one cluster-wide master."""

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.config_path = (self.log_root / f"node-{self.current_node_index}" / "runtime" / "mooncake.json").resolve()

    @property
    def mooncake_config(self) -> MooncakeKVPoolConfig:
        kv_pool = self.config.kv_pool
        if not isinstance(kv_pool, MooncakeKVPoolConfig):
            raise TypeError("Mooncake manager requires MooncakeKVPoolConfig")
        return kv_pool

    @property
    def master_address(self) -> str:
        return f"{self.service_host}:{self.mooncake_config.master_port}"

    def _write_config(self) -> None:
        local_ip = self.config.cluster_ips[self.current_node_index]
        store_config = replace_cluster_placeholders(
            self.pool_config,
            cluster_ips=self.config.cluster_ips,
            local_ip=local_ip,
            current_node_index=self.current_node_index,
        )
        store_config["master_server_address"] = self.master_address
        ssd_offload_root = store_config.get("ssd_offload_path")
        if ssd_offload_root:
            # Tier-3 (DRAM + SSD): every contributing worker creates its own
            # rank_<id> subdirectory under this root when its store initialises
            # (mooncake_backend "Mode A"), so the root itself has to exist and be
            # writable on BOTH nodes before any rank starts. Each node's manager
            # materialises its own copy of this config, so each one prepares its
            # local root; a missing or read-only directory would otherwise only
            # surface as an opaque store-setup failure inside the worker.
            self._prepare_ssd_offload_root(str(ssd_offload_root))
        self._write_text_atomic(
            self.config_path,
            json.dumps(store_config, indent=2, ensure_ascii=False),
        )
        self.server_envs = {
            "MOONCAKE_CONFIG_PATH": str(self.config_path),
            "MOONCAKE_MASTER": self.master_address,
        }
        logger.info(
            "Generated Mooncake config for node %d: %s",
            self.current_node_index,
            self.config_path,
        )

    def _prepare_ssd_offload_root(self, root: str) -> None:
        os.makedirs(root, exist_ok=True)
        probe = Path(root) / ".kv_pool_pd_offload_probe"
        try:
            probe.write_text("", encoding="utf-8")
            probe.unlink()
        except OSError as exc:
            raise RuntimeError(
                f"mooncake tier-3 SSD offload root {root!r} is not writable on this node ({exc}); "
                "point kv_pool.config.ssd_offload_path at a writable host directory"
            ) from exc
        # Offloaded data outlives the engine that wrote it, so a root reused
        # across legs or runs still holds what an earlier one left in the
        # connector's rank_<id> directories. Drop those: a tier-3 watch measures
        # what the current leg writes to and reads from the storage tier, and
        # stale files would pass for this leg's spill. Nothing else under the
        # root is touched.
        stale_rank_dirs = [path for path in Path(root).glob("rank_*") if path.is_dir()]
        for path in stale_rank_dirs:
            shutil.rmtree(path, ignore_errors=True)
        logger.info(
            "Mooncake SSD offload root ready on node %d: %s (%d stale rank directories removed)",
            self.current_node_index,
            root,
            len(stale_rank_dirs),
        )

    def _start_service(self) -> None:
        cmd = [
            "mooncake_master",
            "--port",
            str(self.mooncake_config.master_port),
            "--metrics_port",
            str(self.mooncake_config.metrics_port),
            "--eviction_high_watermark_ratio",
            str(MOONCAKE_EVICTION_HIGH_WATERMARK_RATIO),
            "--eviction_ratio",
            str(MOONCAKE_EVICTION_RATIO),
            "--default_kv_lease_ttl",
            str(MOONCAKE_DEFAULT_KV_LEASE_TTL),
            # Tier-3 cases append their own master flags here, e.g.
            # --enable_offload=true for the SSD-offload storage tier: without
            # it every worker's disk-segment mount fails with UNABLE_OFFLOAD
            # and the store init aborts.
            *self.mooncake_config.master_extra_args,
        ]
        inherited_library_path = os.environ.get("LD_LIBRARY_PATH", "")
        library_path_parts = [*MOONCAKE_LIBRARY_PATHS]
        if inherited_library_path:
            library_path_parts.append(inherited_library_path)
        env = {"LD_LIBRARY_PATH": os.pathsep.join(library_path_parts)}
        log_file = self.log_root / f"node-{self.current_node_index}" / "mooncake-master.log"
        self.process = start_logged_process(cmd, env, log_file)
        logger.info("Mooncake master launched at %s", self.master_address)

    def _ready_ports(self) -> tuple[int, ...]:
        return (self.mooncake_config.master_port,)


class ExternalDPMemcacheManager(ExternalDPKVPoolManager):
    """Materialize Memcache configs and manage one cluster-wide MetaService."""

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        runtime_dir = self.log_root / f"node-{self.current_node_index}" / "runtime"
        self.meta_config_path = (runtime_dir / "mmc-meta.conf").resolve()
        self.local_config_path = (runtime_dir / "mmc-local.conf").resolve()
        self.standalone_config_path = (
            self.local_config_path.with_name("mmc-local-standalone.conf")
            if get_current_hardware_profile().memcache_requires_standalone
            else None
        )
        self._provider_stack = ExitStack()

    @property
    def memcache_config(self) -> MemcacheKVPoolConfig:
        kv_pool = self.config.kv_pool
        if not isinstance(kv_pool, MemcacheKVPoolConfig):
            raise TypeError("Memcache manager requires MemcacheKVPoolConfig")
        return kv_pool

    def start(self) -> None:
        super().start()
        if self.standalone_config_path is not None:
            self._provider_stack.enter_context(
                utils.run_standalone_memcache(self.standalone_config_path, KV_POOL_READY_TIMEOUT_SECONDS)
            )

    def cleanup(self) -> None:
        try:
            self._provider_stack.close()
        finally:
            super().cleanup()

    def _write_config(self) -> None:
        local_ip = self.config.cluster_ips[self.current_node_index]
        rendered_config = replace_cluster_placeholders(
            self.pool_config,
            cluster_ips=self.config.cluster_ips,
            local_ip=local_ip,
            current_node_index=self.current_node_index,
        )
        meta_config = dict(rendered_config["meta"])
        local_config = dict(rendered_config["local"])
        meta_service_url = f"tcp://{self.service_host}:{self.memcache_config.meta_service_port}"
        config_store_url = f"tcp://{self.service_host}:{self.memcache_config.config_store_port}"
        meta_config["ock.mmc.meta_service_url"] = meta_service_url
        meta_config["ock.mmc.meta_service.config_store_url"] = config_store_url
        local_config["ock.mmc.meta_service_url"] = meta_service_url
        local_config["ock.mmc.local_service.config_store_url"] = config_store_url
        if self.standalone_config_path is not None:
            local_config = write_standalone_memcache_config(
                self.standalone_config_path, local_config, self.memcache_config.standalone_dram_size
            )
        self._write_text_atomic(self.meta_config_path, format_memcache_config(meta_config))
        self._write_text_atomic(self.local_config_path, format_memcache_config(local_config))
        self.server_envs = {"MMC_LOCAL_CONFIG_PATH": str(self.local_config_path)}
        logger.info("Generated Memcache configs for node %d", self.current_node_index)

    def _start_service(self) -> None:
        cmd = [
            sys.executable,
            "-c",
            "from memcache_hybrid import MetaService; MetaService.main()",
        ]
        env = {"MMC_META_CONFIG_PATH": str(self.meta_config_path)}
        log_file = self.log_root / f"node-{self.current_node_index}" / "memcache-meta-service.log"
        self.process = start_logged_process(cmd, env, log_file)
        logger.info("Memcache MetaService launched on node 0")

    def _ready_ports(self) -> tuple[int, ...]:
        return (
            self.memcache_config.meta_service_port,
            self.memcache_config.config_store_port,
        )


class NullKVPoolManager:
    """No-op context manager used when kv_pool is not configured."""

    def __init__(self):
        self.server_envs: dict[str, str] = {}

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_value, traceback):
        return None


def create_kv_pool_manager(
    *,
    config: ExternalDPConfig,
    current_node_index: int,
    log_root: Path,
    kill_process_group: bool = False,
) -> ExternalDPKVPoolManager | NullKVPoolManager:
    kwargs = {
        "config": config,
        "current_node_index": current_node_index,
        "log_root": log_root,
        "kill_process_group": kill_process_group,
    }
    if config.kv_pool is None:
        return NullKVPoolManager()
    if isinstance(config.kv_pool, MooncakeKVPoolConfig):
        return ExternalDPMooncakeManager(**kwargs)
    if isinstance(config.kv_pool, MemcacheKVPoolConfig):
        return ExternalDPMemcacheManager(**kwargs)
    raise TypeError(f"Unsupported KV pool config: {type(config.kv_pool).__name__}")


def profile_instance_for_rank(
    rank: RankInfo,
    *,
    endpoints: tuple[str, ...] = (),
) -> ServeInstance:
    """Use the same target identity for server configuration and capture."""
    role = {"prefiller": "prefill", "decoder": "decode"}.get(rank.role, "unified")
    prefix = role if role != "unified" else "dp"
    name = f"{prefix}-node{rank.node_index}-dp{rank.dp_rank}"
    return ServeInstance.from_endpoint(
        name,
        f"http://{rank.host}:{rank.port}",
        node_index=rank.node_index,
        endpoints=endpoints,
    )


def profile_instances_for_ranks(
    config: ExternalDPConfig,
    ranks: list[RankInfo],
) -> tuple[ServeInstance, ...]:
    """Build profiling manifest targets for HTTP ranks, deduplicating multi-port supervisors."""
    http_ranks = [rank for rank in ranks if not rank.is_headless]
    if not config.data_parallel_multi_port:
        return tuple(profile_instance_for_rank(rank) for rank in http_ranks)
    ranks_by_node: dict[int, list[RankInfo]] = {}
    for rank in http_ranks:
        ranks_by_node.setdefault(rank.node_index, []).append(rank)
    instances: list[ServeInstance] = []
    for node_ranks in ranks_by_node.values():
        leader = node_ranks[0]
        endpoints = tuple(f"http://{rank.host}:{rank.port}" for rank in node_ranks) if len(node_ranks) > 1 else ()
        instances.append(profile_instance_for_rank(leader, endpoints=endpoints))
    return tuple(instances)


class ServerCommandBuilder:
    """Render rank templates into vLLM serve commands."""

    def __init__(self, config: ExternalDPConfig):
        self.config = config

    def build(self, rank: RankInfo, template: NodeTemplate) -> ServerCommand:
        variables = self._build_variables(rank)
        rendered_env = self._render_envs(template.envs, rank, variables)
        rendered_args = [
            self._render_string(
                arg,
                rank=rank,
                braced_variables=variables,
                unbraced_variables=rendered_env,
                allow_missing_unbraced=False,
            )
            for arg in template.server_cmd_template
        ]
        cmd = ["vllm", "serve", self.config.model, *rendered_args]
        spec = ProfileSpec.from_env()
        if spec.enabled:
            cmd = configure_profiler_command(cmd, profile_instance_for_rank(rank), spec)

        env = {key: str(value) for key, value in rendered_env.items()}
        display_cmd = format_server_cmd(cmd, env)
        return ServerCommand(cmd=cmd, env=env, display_cmd=display_cmd)

    def build_all(self, ranks: list[RankInfo]) -> list[ServerCommand]:
        if self.config.data_parallel_multi_port:
            commands = {
                rank.node_index: self.build(rank, self.config.launch_templates[rank.node_index])
                for rank in ranks
                if rank.local_rank == 0
            }
            return [commands[rank.node_index] for rank in ranks]
        return [self.build(rank, self.config.launch_templates[rank.node_index]) for rank in ranks]

    def _build_variables(self, rank: RankInfo) -> dict[str, str]:
        visible_devices = rank.visible_devices
        if self.config.data_parallel_multi_port:
            visible_devices = ",".join(map(str, range(self.config.nodes[rank.node_index].devices_per_node)))
        return {
            "MODEL": self.config.model,
            "PORT_START": str(rank.port_start),
            "PORT": str(rank.port),
            "DP_SIZE": str(rank.dp_size),
            "DP_SIZE_LOCAL": str(rank.dp_size_local),
            "DP_RANK_START": str(rank.dp_rank - rank.local_rank),
            "DP_RANK": str(rank.dp_rank),
            "LOCAL_RANK": str(rank.local_rank),
            "TP_SIZE": str(rank.tp_size),
            "CP_SIZE": str(rank.cp_size),
            "SP_SIZE": str(rank.sp_size),
            "PP_SIZE": str(rank.pp_size),
            "DP_ADDRESS": rank.dp_address,
            "DP_RPC_PORT": str(rank.dp_rpc_port),
            "VISIBLE_DEVICES": visible_devices,
            "NODE_INDEX": str(rank.node_index),
            "CONFIG_INDEX": str(rank.node_index),
            "PP_LAYER_PARTITION": rank.pp_layer_partition,
            "NNODES": str(rank.nnodes),
            "NODE_RANK": str(rank.node_rank),
            "MASTER_ADDR": rank.master_addr,
            "MASTER_PORT": str(rank.master_port),
            "DISTRIBUTED_EXECUTOR_BACKEND": rank.distributed_executor_backend,
        }

    def _render_envs(
        self,
        envs: dict[str, Any],
        rank: RankInfo,
        variables: dict[str, str],
    ) -> dict[str, str]:
        rendered_envs: dict[str, str] = {}
        for key, value in envs.items():
            if isinstance(value, str):
                value = self._render_string(
                    value,
                    rank=rank,
                    braced_variables=variables,
                    unbraced_variables={**os.environ, **rendered_envs},
                    allow_missing_unbraced=True,
                )
            rendered_envs[str(key)] = str(value)
        return rendered_envs

    def _render_string(
        self,
        value: str,
        *,
        rank: RankInfo,
        braced_variables: dict[str, str],
        unbraced_variables: dict[str, str],
        allow_missing_unbraced: bool,
    ) -> str:
        value = replace_cluster_placeholders(
            value,
            cluster_ips=self.config.cluster_ips,
            local_ip=rank.host,
            current_node_index=rank.node_index,
        )
        value = self._render_variables(
            value,
            braced_variables,
            pattern=TEMPLATE_VAR_RE,
            allow_missing=False,
        )
        return self._render_variables(
            value,
            unbraced_variables,
            pattern=ENV_VAR_RE,
            allow_missing=allow_missing_unbraced,
        )

    @staticmethod
    def _render_variables(
        value: str,
        variables: dict[str, str],
        *,
        pattern: re.Pattern[str],
        allow_missing: bool,
    ) -> str:
        def repl(match: re.Match[str]) -> str:
            key = match.group(1)
            if key not in variables:
                if allow_missing:
                    return ""
                raise KeyError(f"Unknown external DP template variable: {key}")
            return variables[key]

        return pattern.sub(repl, value)


class ExternalDPServerManager:
    """Start and stop the external DP ranks owned by the current node."""

    def __init__(
        self,
        *,
        config: ExternalDPConfig,
        ranks: list[RankInfo],
        current_node_index: int,
        log_root: Path,
        extra_envs: dict[str, str] | None = None,
        startup_diagnostics: bool = False,
        kill_process_group: bool = False,
        log_subdir: str | None = None,
        check_peer: Callable[[], None] | None = None,
    ):
        self.config = config
        self.ranks = ranks
        self.current_node_index = current_node_index
        self.log_root = log_root
        self.extra_envs = dict(extra_envs or {})
        self.startup_diagnostics = startup_diagnostics
        self.kill_process_group = kill_process_group
        self.log_subdir = log_subdir
        self.check_peer = check_peer
        self.command_builder = ServerCommandBuilder(config)
        self.dist_envs = build_dist_envs(
            config.cluster_ips[current_node_index],
            config.cluster_ips[0],
        )
        self.rank_processes: list[RankProcess] = []

    def start_current_node(self) -> None:
        local_ranks = [rank for rank in self.ranks if rank.node_index == self.current_node_index]
        # One vLLM supervisor exposes every local DP endpoint in multi-port mode.
        launch_ranks = local_ranks[:1] if self.config.data_parallel_multi_port else local_ranks
        logger.info(
            "Starting %d vLLM processes for %d external DP endpoints on node %d",
            len(launch_ranks),
            len(local_ranks),
            self.current_node_index,
        )
        try:
            for rank in launch_ranks:
                template = self.config.launch_templates[rank.node_index]
                template = type(template)(
                    envs={**template.envs, **self.dist_envs, **self.extra_envs},
                    server_cmd_template=template.server_cmd_template,
                )
                server_cmd = self.command_builder.build(rank, template)
                log_file = self._rank_log_file(rank)
                logger.info(
                    "External DP server command node=%s role=%s rank=%s: %s",
                    rank.node_index,
                    rank.role,
                    rank.local_rank,
                    server_cmd.display_cmd,
                )
                process = start_logged_process(server_cmd.cmd, server_cmd.env, log_file)
                self.rank_processes.append((process, rank, log_file))

            wait_ranks_ready(
                local_ranks,
                timeout=SERVER_READY_TIMEOUT_SECONDS,
                rank_processes=self.rank_processes,
                startup_diagnostics=self.startup_diagnostics,
                check_peer=self.check_peer,
            )
        except Exception:
            self.cleanup()
            raise

    def __enter__(self):
        self.start_current_node()
        return self

    def __exit__(self, exc_type, exc_value, traceback):
        self.cleanup()

    def check_alive(self) -> None:
        _raise_if_rank_process_exited(self.rank_processes)

    def cleanup(self) -> None:
        for process, rank, _log_file in reversed(self.rank_processes):
            logger.info(
                "Stopping external DP rank node=%d rank=%d pid=%d",
                rank.node_index,
                rank.local_rank,
                process.pid,
            )
            terminate_process_tree(process.pid, kill_group=self.kill_process_group)
        self.rank_processes.clear()

    def _rank_log_file(self, rank: RankInfo) -> Path:
        return rank_log_file(self.log_root, rank, self.log_subdir)


def rank_log_file(log_root: Path, rank: RankInfo, log_subdir: str | None = None) -> Path:
    node_dir = log_root / f"node-{rank.node_index}"
    if log_subdir is not None:
        node_dir /= log_subdir
    return node_dir / f"rank-{rank.local_rank}.log"


class ExternalDPProxyLauncher:
    """Launch the external DP proxy on the configured proxy node."""

    def __init__(
        self,
        *,
        config: ExternalDPConfig,
        ranks: list[RankInfo],
        current_node_index: int,
        log_root: Path,
        kill_process_group: bool = False,
        log_subdir: str | None = None,
    ):
        self.config = config
        self.ranks = ranks
        self.current_node_index = current_node_index
        self.log_root = log_root
        self.kill_process_group = kill_process_group
        self.log_subdir = log_subdir
        self.pid: int | None = None
        self.process: subprocess.Popen | None = None
        log_dir = log_root / f"node-{current_node_index}"
        if log_subdir is not None:
            log_dir /= log_subdir
        self.log_file = log_dir / "proxy.log"
        self.log_offset = 0

    def start(self) -> None:
        if self.current_node_index != self.config.routing.proxy_node_index:
            logger.info("Current node is not proxy node, skip launching external DP proxy")
            return

        if self.config.data_parallel_multi_port:
            wait_ranks_ready(self.ranks, timeout=SERVER_READY_TIMEOUT_SECONDS)
        cmd = build_proxy_server_cmd(self.config, self.ranks)
        envs = {}
        if self.config.routing.backend == PROXY_BACKEND_MOTOR:
            motor_log_dir = self.log_file.parent / "motor"
            motor_log_dir.mkdir(parents=True, exist_ok=True)
            envs["MOTOR_LOG_PATH"] = str(motor_log_dir)
            self.log_offset = self.log_file.stat().st_size if self.log_file.exists() else 0
        self.process = start_logged_process(cmd, envs, self.log_file)
        self.pid = self.process.pid
        logger.info("External DP proxy launched: %s", proxy_server_health_url(self.config))

    def wait_ready(self, timeout: int = 300) -> None:
        url = proxy_server_health_url(self.config)
        if self.config.routing.backend == PROXY_BACKEND_MOTOR:
            self._wait_motor_ready(url, timeout)
        else:
            wait_http_ready(url, timeout=timeout)
        logger.info("External DP proxy ready: %s", url)

    def _wait_motor_ready(self, url: str, timeout: int) -> None:
        assert self.process is not None, "Motor must be started before checking readiness"
        deadline = time.monotonic() + timeout
        with self.log_file.open(encoding="utf-8", errors="replace") as log:
            log.seek(self.log_offset)
            registered = False
            while time.monotonic() < deadline:
                return_code = self.process.poll()
                if return_code is not None:
                    raise RuntimeError(f"Motor exited with code {return_code}; see {self.log_file}")
                registered = registered or MOTOR_READY_MESSAGE in log.read()
                if registered and is_http_ready(url, timeout=PROXY_READY_POLL_SECONDS):
                    return
                time.sleep(PROXY_READY_POLL_SECONDS)
        raise TimeoutError(f"Motor did not register its P/D instances and serve {url}; see {self.log_file}")

    def __enter__(self):
        self.start()
        return self

    def __exit__(self, exc_type, exc_value, traceback):
        self.cleanup()

    def cleanup(self) -> None:
        if self.pid is None:
            return
        logger.info("Stopping external DP proxy pid=%d", self.pid)
        terminate_process_tree(self.pid, kill_group=self.kill_process_group)
        self.pid = None
        self.process = None


def build_all_server_commands(config: ExternalDPConfig, ranks: list[RankInfo]) -> list[ServerCommand]:
    return ServerCommandBuilder(config).build_all(ranks)


def build_dist_envs(cur_ip: str, master_ip: str) -> dict[str, str]:
    nic_name = get_net_interface(cur_ip)
    return {
        "HCCL_IF_IP": cur_ip,
        "HCCL_SOCKET_IFNAME": nic_name,
        "GLOO_SOCKET_IFNAME": nic_name,
        "TP_SOCKET_IFNAME": nic_name,
        "LOCAL_IP": cur_ip,
        "NIC_NAME": nic_name,
        "MASTER_IP": master_ip,
    }


def disaggregated_http_ranks(ranks: list[RankInfo]) -> tuple[list[RankInfo], list[RankInfo]]:
    """Return non-headless HTTP-serving prefiller and decoder ranks."""
    prefiller_ranks = [r for r in ranks if r.role == "prefiller" and not r.is_headless]
    decoder_ranks = [r for r in ranks if r.role == "decoder" and not r.is_headless]
    if not prefiller_ranks or not decoder_ranks:
        raise ValueError("disaggregated_prefill requires non-headless prefiller and decoder ranks")
    return prefiller_ranks, decoder_ranks


def build_proxy_server_cmd(config: ExternalDPConfig, ranks: list[RankInfo]) -> list[str]:
    routing = config.routing

    if routing.type == ROUTING_DISAGGREGATED_PREFILL:
        prefiller_ranks, decoder_ranks = disaggregated_http_ranks(ranks)
        listen_args = ["--host", routing.proxy_host, "--port", str(routing.proxy_port)]
        if routing.backend == PROXY_BACKEND_MOTOR:
            return [
                sys.executable,
                "-m",
                "coord",
                *listen_args,
                "--dispatch-mode",
                routing.dispatch_mode,
                "--prefill",
                _motor_instance_endpoints(prefiller_ranks),
                "--decode",
                _motor_instance_endpoints(decoder_ranks),
            ]
        cmd = [sys.executable, routing.proxy_script, *listen_args]
        cmd.extend(["--prefiller-hosts", *[rank.host for rank in prefiller_ranks]])
        cmd.extend(["--prefiller-ports", *[str(rank.port) for rank in prefiller_ranks]])
        cmd.extend(["--decoder-hosts", *[rank.host for rank in decoder_ranks]])
        cmd.extend(["--decoder-ports", *[str(rank.port) for rank in decoder_ranks]])
        return cmd

    raise ValueError(f"Unsupported routing.type: {routing.type}")


def _motor_instance_endpoints(ranks: list[RankInfo]) -> str:
    if not ranks:
        raise ValueError("A Motor instance requires at least one non-headless HTTP rank")
    ports_by_host: dict[str, list[int]] = {}
    for rank in ranks:
        ports_by_host.setdefault(rank.host, []).append(rank.port)
    return ";".join(f"{host}:{','.join(map(str, ports))}" for host, ports in ports_by_host.items())


def proxy_server_health_url(config: ExternalDPConfig) -> str:
    routing = config.routing
    path = "/v1/models" if routing.backend == PROXY_BACKEND_MOTOR else "/healthcheck"
    return f"http://{routing.proxy_host}:{routing.proxy_port}{path}"


def rank_health_url(rank: RankInfo) -> str:
    return f"http://{rank.host}:{rank.port}/health"


def master_rank_health_url(ranks: list[RankInfo]) -> str:
    for rank in ranks:
        if rank.node_index == 0 and rank.local_rank == 0:
            return rank_health_url(rank)
    raise RuntimeError("External DP master rank was not found")


def rank_label(rank: RankInfo) -> str:
    return f"node={rank.node_index} rank={rank.local_rank} role={rank.role} url={rank_health_url(rank)}"


def format_http_status(label: str, url: str) -> str:
    status = "ready" if is_http_ready(url, timeout=1.0) else "waiting"
    return f"{label}={status} url={url}"


def _format_rank_statuses(
    ranks: list[RankInfo],
    rank_ready: dict[RankInfo, bool],
) -> str:
    parts = []
    for rank in ranks:
        status = "ready" if rank_ready[rank] else "waiting"
        parts.append(f"  {rank_label(rank)} status={status}")
    return "\n".join(parts)


_RANK_LOG_TIME_RE = re.compile(r"\d{2}:\d{2}:\d{2}(?:[.,]\d+)?")


def _collect_rank_tails(
    entries: Iterable[tuple[RankInfo, Path]],
    max_lines: int,
) -> list[tuple[str, int, int, str]]:
    """Read per-rank tails and order the lines by their timestamp."""
    records: list[tuple[str, int, int, str]] = []
    for order, (rank, log_file) in enumerate(entries):
        try:
            content = read_log_tail(log_file, max_lines)
        except OSError as exc:
            content = f"<cannot read {log_file}: {exc}>"
        last_timestamp = ""
        for line_number, line in enumerate(content.splitlines()):
            match = _RANK_LOG_TIME_RE.search(line)
            if match:
                last_timestamp = match.group(0)
            prefix = f"[node={rank.node_index} rank={rank.local_rank}]"
            records.append((last_timestamp, order, line_number, f"{prefix} {line}"))
    return sorted(records)


def _log_rank_tails(
    entries: Iterable[tuple[RankInfo, Path]],
    max_lines: int,
    header: str,
) -> None:
    """Print per-rank tails merged by timestamp so the job log keeps the interleaving.

    Ranks still write to isolated files; the merge happens on the read side only.

    TODO: drop the timestamp merge and print plain per-rank tails once this PR
    is debugged; the per-rank layout is the end state.
    """
    records = _collect_rank_tails(entries, max_lines)
    logger.info("\n".join([header, *(f"  {record[3]}" for record in records)]))


def _raise_if_rank_process_exited(
    rank_processes: list[RankProcess] | None,
    *,
    startup_diagnostics: bool = False,
) -> None:
    if not rank_processes:
        return

    exited = []
    exited_logs = []
    for process, rank, log_file in rank_processes:
        returncode = process.poll()
        if returncode is not None:
            exited.append(f"{rank_label(rank)} pid={process.pid} returncode={returncode} log={log_file}")
            exited_logs.append((rank, log_file))

    if exited:
        if startup_diagnostics:
            _log_rank_tails(
                exited_logs,
                RANK_LOG_ERROR_TAIL_LINES,
                "External DP rank exited before ready, rank log tails:",
            )
        raise RuntimeError("External DP rank process exited before ready: " + "; ".join(exited))


def _log_startup_progress(
    rank_logs: list[tuple[RankInfo, Path]],
    ranks: list[RankInfo],
    rank_ready: dict[RankInfo, bool],
    elapsed: int,
) -> None:
    """Print pending rank state plus a short merged tail of their logs."""
    pending = [(rank, log_file) for rank, log_file in rank_logs if not rank_ready[rank]]
    lines = [f"Startup progress: ready={sum(rank_ready.values())}/{len(ranks)} elapsed={elapsed}s"]
    for rank, log_file in pending:
        try:
            stat = log_file.stat()
            size, age = stat.st_size, int(time.time() - stat.st_mtime)
        except OSError:
            size, age = -1, -1
        lines.append(f"  pending {rank_label(rank)} size={size}B last_write_age={age}s")
    if pending:
        records = _collect_rank_tails(pending, RANK_LOG_TAIL_LINES)
        lines.extend(f"  {record[3]}" for record in records)
    logger.info("\n".join(lines))


def wait_ranks_ready(
    ranks: Iterable[RankInfo],
    timeout: int,
    rank_processes: list[RankProcess] | None = None,
    *,
    startup_diagnostics: bool = False,
    check_peer: Callable[[], None] | None = None,
) -> None:
    ranks = list(ranks)
    rank_ready = {rank: rank.is_headless for rank in ranks}
    http_ranks = [rank for rank in ranks if not rank.is_headless]
    rank_logs = [(rank, log_file) for _process, rank, log_file in rank_processes or []]

    started = time.monotonic()
    deadline = started + timeout
    # Default: keep the original per-rank status line every 30s. The opt-in
    # diagnostics path additionally dumps merged log tails while ranks start.
    last_log_time = 0.0
    last_progress = started
    if startup_diagnostics and rank_logs:
        logger.info(
            "External DP rank logs are kept per rank under %s; progress tails every %ds",
            rank_logs[0][1].parent,
            PROGRESS_LOG_INTERVAL_SECONDS,
        )

    while True:
        _raise_if_rank_process_exited(rank_processes, startup_diagnostics=startup_diagnostics)
        if check_peer is not None:
            check_peer()

        all_ready = True
        unhealthy_after_ready = []
        for rank in http_ranks:
            if is_http_ready(rank_health_url(rank), timeout=1.0):
                if not rank_ready[rank]:
                    logger.info("[READY] External DP rank %s", rank_label(rank))
                rank_ready[rank] = True
            else:
                all_ready = False
                if rank_ready[rank]:
                    unhealthy_after_ready.append(rank)

        if unhealthy_after_ready:
            if startup_diagnostics:
                unhealthy = set(unhealthy_after_ready)
                _log_rank_tails(
                    [(rank, log_file) for rank, log_file in rank_logs if rank in unhealthy],
                    RANK_LOG_ERROR_TAIL_LINES,
                    "External DP rank became unhealthy after ready, rank log tails:",
                )
            failed = "; ".join(rank_label(rank) for rank in unhealthy_after_ready)
            raise RuntimeError(f"External DP rank became unhealthy after ready: {failed}")

        if all_ready:
            return

        now = time.monotonic()
        if startup_diagnostics:
            if now - last_progress >= PROGRESS_LOG_INTERVAL_SECONDS:
                _log_startup_progress(rank_logs, ranks, rank_ready, int(now - started))
                last_progress = now
        elif now - last_log_time >= 30:
            logger.info(
                "Polling external DP ranks: ready=%d/%d\n%s",
                sum(rank_ready.values()),
                len(ranks),
                _format_rank_statuses(ranks, rank_ready),
            )
            last_log_time = now

        if now >= deadline:
            pending = [rank for rank in ranks if not rank_ready[rank]]
            if startup_diagnostics:
                pending_set = set(pending)
                _log_rank_tails(
                    [(rank, log_file) for rank, log_file in rank_logs if rank in pending_set],
                    RANK_LOG_ERROR_TAIL_LINES,
                    f"Timed out after {timeout}s waiting for external DP ranks, rank log tails:",
                )
            pending_labels = "; ".join(rank_label(rank) for rank in pending)
            raise TimeoutError(f"Timed out waiting for external DP ranks ready: {pending_labels}")

        time.sleep(5)


def wait_master_rank_stopped(ranks: list[RankInfo], timeout: int) -> None:
    url = master_rank_health_url(ranks)
    wait_http_ready(url, timeout=SERVER_READY_TIMEOUT_SECONDS)
    logger.info("Hanging until master external DP rank stops: %s", url)
    wait_http_unready(url, timeout=timeout)
