import logging
import os
import socket
import subprocess
import time
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import regex as re

from tests.e2e.common.multi_node.utils import (
    get_available_port,
    get_net_interface,
    load_yaml_mapping,
    resolve_cluster_ips,
    resolve_current_node_index,
    setup_logger,
)
from tests.e2e.common.spec_decode import extract_flag_value

setup_logger()
logger = logging.getLogger(__name__)

DEFAULT_CONFIG_BASE_PATH = "tests/SIT/cases/models/configs/GLM/"
DEFAULT_SERVER_PORT = 8080


@dataclass(frozen=True)
class NodeInfo:
    index: int
    ip: str
    server_cmd: str
    envs: dict[str, Any] | None = None
    headless: bool = False

    def __post_init__(self):
        if not self.ip:
            raise ValueError("NodeInfo.ip must not be empty")

    def __str__(self) -> str:
        return f"NodeInfo(\n  index={self.index},\n  ip={self.ip},\n  headless={self.headless},\n)"


class DisaggregatedPrefillCfg:
    def __init__(self, raw_cfg: dict, num_nodes: int):
        self.prefiller_indices: list[int] = raw_cfg.get("prefiller_host_index", [])
        self.decoder_indices: list[int] = raw_cfg.get("decoder_host_index", [])

        if not self.decoder_indices:
            raise RuntimeError("decoder_host_index must be provided")

        self._validate(num_nodes)

        self.decode_start_index = self.decoder_indices[0]
        self.num_prefillers = len(self.prefiller_indices)
        self.num_decoders = len(self.decoder_indices)

    def _validate(self, num_nodes: int):
        overlap = set(self.prefiller_indices) & set(self.decoder_indices)
        if overlap:
            raise AssertionError(f"Prefiller and decoder overlap: {overlap}")

        all_indices = self.prefiller_indices + self.decoder_indices
        if any(i >= num_nodes for i in all_indices):
            raise ValueError("Disaggregated prefill index out of range")

    def is_prefiller(self, index: int) -> bool:
        return index in self.prefiller_indices

    def is_decoder(self, index: int) -> bool:
        return index in self.decoder_indices

    def master_ip_for_node(self, index: int, nodes: list[NodeInfo]) -> str:
        if self.is_prefiller(index):
            return nodes[0].ip
        return nodes[self.decode_start_index].ip


class DistEnvBuilder:
    def __init__(
        self,
        *,
        cur_node: NodeInfo,
        master_ip: str,
    ):
        self.cur_ip = cur_node.ip
        self.nic_name = get_net_interface(self.cur_ip)
        self.master_ip = master_ip

        self.base_envs = dict(cur_node.envs or {})

    def build(self) -> dict:
        envs = dict(self.base_envs)
        if envs.get("NCCL_SOCKET_IFNAME") == "$IFACE_NAME":
            envs["NCCL_SOCKET_IFNAME"] = self.nic_name

        envs.update(
            {
                "HCCL_IF_IP": self.cur_ip,
                "HCCL_SOCKET_IFNAME": self.nic_name,
                "GLOO_SOCKET_IFNAME": self.nic_name,
                "TP_SOCKET_IFNAME": self.nic_name,
                "LOCAL_IP": self.cur_ip,
                "NIC_NAME": self.nic_name,
                "MASTER_IP": self.master_ip,
            }
        )

        return {k: str(v) for k, v in envs.items()}


class ProxyLauncher:
    def __init__(
        self,
        *,
        nodes: list[NodeInfo],
        envs: dict,
        proxy_port: int,
        cur_index: int,
        disagg_cfg: DisaggregatedPrefillCfg | None = None,
    ):
        self.nodes = nodes
        self.cfg = disagg_cfg
        self.server_port = envs.get("SERVER_PORT", DEFAULT_SERVER_PORT)
        self.proxy_port = proxy_port
        self.proxy_script = envs.get(
            "DISAGGREGATED_PREFILL_PROXY_SCRIPT",
            "examples/disaggregated_prefill_v1/load_balance_proxy_server_example.py",
        )
        self.envs = envs
        self.is_master = cur_index == 0
        self.cur_ip = nodes[cur_index].ip
        self.process: subprocess.Popen[bytes] | None = None

    def __enter__(self):
        if not self.is_master or self.cfg is None:
            logger.info("Not launching proxy on non-master node")
            return self
        prefiller_ips = [self.nodes[i].ip for i in self.cfg.prefiller_indices if not self.nodes[i].headless]
        decoder_ips = [self.nodes[i].ip for i in self.cfg.decoder_indices if not self.nodes[i].headless]

        cmd = [
            "python",
            self.proxy_script,
            "--host",
            self.cur_ip,
            "--port",
            str(self.proxy_port),
            "--prefiller-hosts",
            *prefiller_ips,
            "--prefiller-ports",
            *[str(self.server_port)] * len(prefiller_ips),
            "--decoder-hosts",
            *decoder_ips,
            "--decoder-ports",
            *[str(self.server_port)] * len(decoder_ips),
        ]

        logger.info("Launching proxy: %s", " ".join(cmd))
        self.process = subprocess.Popen(cmd, env={**os.environ, **self.envs})
        return self

    def __exit__(self, exc_type, exc, tb):
        if not self.process:
            return
        logger.info("Stopping proxy server...")
        self.process.terminate()
        try:
            self.process.wait(timeout=5)
        except subprocess.TimeoutExpired:
            self.process.kill()


class MultiNodeConfig:
    def __init__(
        self,
        *,
        model: str,
        test_name: str,
        nodes: list[NodeInfo],
        npu_per_node: int,
        disaggregated_prefill: dict | None,
        benchmark_cases: list[dict],
        special_dependencies: dict,
        test_content: list[str] | None = None,
        acceptance_rate: dict | None = None,
    ):
        self.model = model
        self.test_name = test_name
        self.nodes = nodes
        self.npu_per_node = npu_per_node
        self.benchmark_cases = benchmark_cases
        self.test_content = test_content or []
        self.acceptance_rate = acceptance_rate or {}

        self.cur_index = self._resolve_cur_index()
        self.cur_node = self.nodes[self.cur_index]
        self.special_dependencies = special_dependencies

        self.disagg_cfg = DisaggregatedPrefillCfg(disaggregated_prefill, len(nodes)) if disaggregated_prefill else None

        master_ip = (
            self.disagg_cfg.master_ip_for_node(self.cur_index, self.nodes) if self.disagg_cfg else self.nodes[0].ip
        )
        # The proxy binds this node's IP (--host), so probe availability on
        # the same address instead of loopback only.
        self.proxy_port = get_available_port(host=self.cur_node.ip)

        self.envs = DistEnvBuilder(
            cur_node=self.cur_node,
            master_ip=master_ip,
        ).build()
        if _colocated_recipe_prefix(self):
            # Both pods mount /root/.cache from the same PVC. Keep JIT locks and
            # build products local while sharing model weights and startup markers.
            self.envs["TORCH_EXTENSIONS_DIR"] = f"/tmp/torch_extensions/internal_dp_{self.cur_index}"
        logger.info("Node %d envs: %s", self.cur_index, self.envs)

        self.server_cmd = self._expand_env(self.cur_node.server_cmd)

    def _resolve_cur_index(self) -> int:
        return resolve_current_node_index([node.ip for node in self.nodes])

    def _expand_env(self, cmd: str) -> str:
        pattern = re.compile(r"\$(\w+)|\$\{(\w+)\}")

        def repl(m):
            key = m.group(1) or m.group(2)
            return self.envs.get(key, m.group(0))

        return pattern.sub(repl, cmd)

    @property
    def world_size(self) -> int:
        return len(self.nodes) * self.npu_per_node

    @property
    def is_master(self) -> bool:
        return self.cur_index == 0

    @property
    def server_port(self) -> int:
        return self.envs.get("SERVER_PORT", DEFAULT_SERVER_PORT)

    @property
    def master_ip(self) -> str:
        return self.nodes[0].ip

    @property
    def benchmark_endpoint(self) -> tuple[str, int]:
        """
        Endpoint used by benchmark clients.
        """
        master_ip = self.nodes[0].ip
        server_port = self.envs.get("SERVER_PORT", DEFAULT_SERVER_PORT)
        if self.disagg_cfg:
            return master_ip, self.proxy_port
        return master_ip, server_port


def _colocated_recipe_prefix(config: MultiNodeConfig) -> str | None:
    prefix = os.getenv("LOG_PREFIX")
    if (
        not prefix
        or os.getenv("CONFIG_BASE_PATH") != f"{prefix}/recipe"
        or not os.getenv("LWS_LEADER_ADDRESS")
        or config.disagg_cfg
        or len(config.nodes) != 2
        or config.nodes[0].headless
        or not config.nodes[1].headless
    ):
        return None
    return prefix


@contextmanager
def colocated_startup(config: MultiNodeConfig, timeout: float = 1800) -> Iterator[None]:
    """Synchronize two LWS pods after installation, before the headless handshake starts."""
    prefix = _colocated_recipe_prefix(config)
    if not prefix:
        yield
        return

    # LOG_PREFIX is shared on the PVC and unique to this LWS invocation.
    directory = Path(prefix) / "internal_dp_startup"
    directory.mkdir(parents=True, exist_ok=True)
    rank = config.cur_index
    peer = 1 - rank

    def wait_for_peer(stage: str, deadline: float) -> None:
        if (directory / f"failed_{peer}").exists():
            raise RuntimeError(f"Node {peer} failed while node {rank} waited for {stage}")
        if time.monotonic() >= deadline:
            raise TimeoutError(f"Node {rank} timed out waiting for {stage} in {directory}")
        time.sleep(1)

    try:
        (directory / f"ready_{rank}").touch()
        logger.info("Node %d ready, waiting for node %d in %s", rank, peer, directory)
        deadline = time.monotonic() + timeout
        while not (directory / f"ready_{peer}").exists():
            wait_for_peer(f"node {peer} preparation", deadline)

        # HTTP health depends on DP1 joining. Only wait for the frontend's RPC listener.
        if not config.is_master:
            port = extract_flag_value(config.server_cmd, "--data-parallel-rpc-port")
            if port:
                address = (config.master_ip, int(port))
                logger.info("Waiting for leader DP RPC at %s", address)
                deadline = time.monotonic() + timeout
                while True:
                    try:
                        with socket.create_connection(address, timeout=2):
                            break
                    except OSError:
                        wait_for_peer(f"leader DP RPC {address}", deadline)
        logger.info("Node %d released from internal DP startup barrier", rank)
        yield
    except Exception:
        (directory / f"failed_{rank}").touch()
        raise


class MultiNodeConfigLoader:
    """Load MultiNodeConfig from yaml file."""

    DEFAULT_CONFIG_NAME = "GLM5_3-W8A8-A3-dual-nodes.yaml"

    @classmethod
    def from_yaml(cls, yaml_path: str | None = None) -> MultiNodeConfig:
        config = cls._load_yaml(yaml_path)
        cls._validate_root(config)

        nodes = cls._parse_nodes(config)
        benchmarks = cls._parse_benchmarks(config)

        return MultiNodeConfig(
            model=config["model"],
            test_name=config.get("test_name", "untitled_test"),
            nodes=nodes,
            npu_per_node=config.get("npu_per_node", 16),
            disaggregated_prefill=config.get("disaggregated_prefill"),
            special_dependencies=config.get("special_dependencies", {}),
            benchmark_cases=list(benchmarks.values()),
            test_content=config.get("test_content"),
            acceptance_rate=config.get("acceptance_rate"),
        )

    @classmethod
    def _load_yaml(cls, yaml_path: str | None) -> dict:
        return load_yaml_mapping(
            yaml_path,
            default_name=cls.DEFAULT_CONFIG_NAME,
            default_base_path=DEFAULT_CONFIG_BASE_PATH,
            description="config",
        )

    @staticmethod
    def _validate_root(cfg: dict):
        required = ["model", "deployment", "num_nodes", "npu_per_node", "benchmarks"]
        missing = [k for k in required if k not in cfg]
        if missing:
            raise KeyError(f"Missing required config fields: {missing}")

    @classmethod
    def _parse_nodes(cls, cfg: dict) -> list[NodeInfo]:
        num_nodes = cfg["num_nodes"]
        deployments = cfg["deployment"]

        if len(deployments) != num_nodes:
            raise AssertionError(f"deployment size ({len(deployments)}) != num_nodes ({num_nodes})")

        for idx, deploy in enumerate(deployments):
            if deploy.get("envs") is None:
                raise KeyError(f"deployment[{idx}].envs is required for multi-node configs")

        cluster_ips = cls._resolve_cluster_ips(cfg, num_nodes)

        nodes: list[NodeInfo] = []
        for idx, deploy in enumerate(deployments):
            cmd = deploy.get("server_cmd", "")
            envs = deploy["envs"]
            nodes.append(
                NodeInfo(
                    index=idx,
                    ip=cluster_ips[idx],
                    server_cmd=cmd,
                    envs=envs,
                    headless="--headless" in cmd,
                )
            )
        return nodes

    @staticmethod
    def _parse_benchmarks(cfg: dict) -> dict:
        return {
            name: {
                **case,
                "benchmark_name": name,
                "benchmark_artifact_name": f"{cfg.get('test_name', 'untitled_test')}__{name}",
            }
            for name, case in (cfg.get("benchmarks") or {}).items()
        }

    @staticmethod
    def _resolve_cluster_ips(cfg: dict, num_nodes: int) -> list[str]:
        return resolve_cluster_ips(
            cfg,
            num_nodes,
            cluster_hosts_log_message=(
                "Using cluster_hosts from config. This typically indicates that your current environment is a "
                "non-Kubernetes environment."
            ),
            dns_log_message="Resolving cluster IPs via DNS...",
        )
