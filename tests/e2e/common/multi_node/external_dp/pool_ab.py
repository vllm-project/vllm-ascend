# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Ascend project
"""KV pool A/B watch over a PD deployment (leg A: pool, leg B: local prefix cache)."""

from __future__ import annotations

import contextlib
import hashlib
import inspect
import json
import os
import queue
import socket
import sys
import tarfile
import threading
import time
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

import pytest
import regex as re
import requests
from prometheus_client.parser import text_string_to_metric_families
from transformers import AutoTokenizer

from tests.e2e.common.multi_node.external_dp.external_dp_config import (
    ExternalDPConfig,
    NodeTemplate,
    RankInfo,
    RankResolver,
    resolve_current_node_index,
)
from tests.e2e.common.multi_node.external_dp.runtime import (
    ExternalDPMooncakeManager,
    ExternalDPProxyLauncher,
    ExternalDPServerManager,
    RankProcess,
    build_proxy_server_cmd,
    create_kv_pool_manager,
    rank_label,
    wait_ranks_ready,
)
from tests.e2e.common.multi_node.external_dp.utils import read_log_tail, start_logged_process
from tests.e2e.pull_request.kv_pool_watch import (
    AB_THROUGHPUT_LIMIT,
    DELAYED_BLOCKS_METRIC,
    HITS_METRIC,
    LOAD_KEYS_METRIC,
    PREFIX_HITS_METRIC,
    QUERIES_METRIC,
    WatchObservationError,
    WatchSetupError,
    build_pool_accuracy_prompt,
    expected_pool_hit_tokens,
    extract_pool_answer,
    resolve_model_path,
    run_pool_ab,
    run_pool_hit_sequence,
)

BLOCK_SIZE = 128
POOL_SECRET = "7391"
# Pressure prompts of a tier-3 case take their secrets from this range, one
# index per prompt. The range stays clear of a case's secret, which is
# checked where the prompts are built.
PRESSURE_SECRET_BASE = 55000
SECRET_ACC_MAX_TOKENS = 32

# Shared with runtime.py so both waits stay inside the nightly job budget.
READY_TIMEOUT_SECONDS = int(os.environ.get("KV_POOL_PD_READY_TIMEOUT_S", "3600"))
PROXY_READY_TIMEOUT_SECONDS = int(os.environ.get("KV_POOL_PD_PROXY_READY_TIMEOUT_S", "600"))
STOP_TIMEOUT_SECONDS = int(os.environ.get("KV_POOL_PD_STOP_TIMEOUT_S", "600"))
REQUEST_TIMEOUT_SECONDS = int(os.environ.get("KV_POOL_PD_REQUEST_TIMEOUT_S", "1800"))
# Per-run engine/proxy logs, archived under LOG_PREFIX for CI collection.
LOG_ROOT = Path(os.environ.get("KV_POOL_PD_LOG_DIR", "/tmp/kv_pool_pd_logs"))
POOL_METRICS = (
    HITS_METRIC,
    QUERIES_METRIC,
    LOAD_KEYS_METRIC,
    DELAYED_BLOCKS_METRIC,
    PREFIX_HITS_METRIC,
)
# Mooncake master counters that move when the SSD offload tier is in use: one
# per completed offload (DRAM -> SSD), and one per lookup the master serves
# from the SSD tier or promotes SSD -> DRAM. The patterns match the exported
# metric family names regardless of their prefix.
STORAGE_TIER_WRITE_METRICS = {"offload_completed": r"(?:^|_)master_offload_completed(?:_total)?$"}
STORAGE_TIER_READ_METRICS = {
    "file_cache_hits": r"(?:^|_)file_cache_hit_nums(?:_total)?$",
    "promotions_completed": r"(?:^|_)master_promotion_completed(?:_total)?$",
    "promotions_admitted": r"(?:^|_)master_promotion_admitted(?:_total)?$",
}
# Reported for context only: lookups the master served from DRAM.
STORAGE_TIER_CONTEXT_METRICS = {"mem_cache_hits": r"(?:^|_)mem_cache_hit_nums(?:_total)?$"}
# Pool state, reported with every window so that a failed run can be read on
# its own: how full the pool is, and whether writes, evictions, offloads or
# promotions ran into trouble.
STORAGE_TIER_USAGE_METRICS = {
    "allocated_bytes": r"(?:^|_)master_allocated_bytes$",
    "capacity_bytes": r"(?:^|_)master_total_capacity_bytes$",
}
STORAGE_TIER_DIAGNOSTIC_METRICS = {
    "put_alloc_failures": r"(?:^|_)master_put_start_alloc_failures(?:_total)?$",
    "put_partial_allocations": r"(?:^|_)master_put_start_partial_allocations(?:_total)?$",
    "evictions": r"(?:^|_)master_successful_evictions(?:_total)?$",
    "offloads_enqueued": r"(?:^|_)master_offload_enqueued(?:_total)?$",
    "offloads_failed": r"(?:^|_)master_offload_failed(?:_total)?$",
    "offloads_rejected": r"(?:^|_)master_offload_enqueue_rejected(?:_total)?$",
    "promotions_failed": r"(?:^|_)master_promotion_failed(?:_total)?$",
}
STORAGE_TIER_METRICS = {
    **STORAGE_TIER_WRITE_METRICS,
    **STORAGE_TIER_READ_METRICS,
    **STORAGE_TIER_CONTEXT_METRICS,
    **STORAGE_TIER_USAGE_METRICS,
    **STORAGE_TIER_DIAGNOSTIC_METRICS,
}
# Windows between the marks the hit sequence reports, in order.
STORAGE_TIER_WINDOWS = (
    ("baseline", "after_r1", "R1"),
    ("after_r1", "before_r2", "pressure prompts"),
    ("before_r2", "after_r3", "R2/R3"),
)
MIB = 1024 * 1024
GIB = 1024 * MIB
STORAGE_TIER_SCRAPE_TIMEOUT_SECONDS = 30


LOG_ERROR_TAIL_LINES = int(os.environ.get("KV_POOL_PD_LOG_ERROR_TAIL_LINES", "200"))
# Mooncake logs this per rank once its pool segment is mounted.
POOL_MOUNT_MARKER = b"Mounting segment"
POOL_MOUNT_POLL_SECONDS = float(os.environ.get("KV_POOL_PD_MOUNT_POLL_S", "5"))
POOL_MOUNT_TIMEOUT_SECONDS = float(os.environ.get("KV_POOL_PD_MOUNT_TIMEOUT_S", "300"))


def _template_uses_store_connector(config: ExternalDPConfig, node_index: int) -> bool:
    """Whether this node's launch template attaches an AscendStoreConnector."""
    if node_index < 0 or node_index >= len(config.launch_templates):
        return False
    arguments = config.launch_templates[node_index].server_cmd_template
    if "--kv-transfer-config" not in arguments:
        return False
    transfer = json.loads(arguments[arguments.index("--kv-transfer-config") + 1])
    connectors = transfer.get("kv_connector_extra_config", {}).get("connectors", [])
    return any(connector.get("kv_connector") == "AscendStoreConnector" for connector in connectors)


def _wait_pool_mounts(case_name: str, rank_processes: list[RankProcess], *, timeout: float) -> None:
    """Block until every local rank with a store connector has mounted its pool segment."""
    if not rank_processes:
        return
    pending = {log_file: rank_label(rank) for _process, rank, log_file in rank_processes}
    started = time.monotonic()
    while pending:
        for log_file in list(pending):
            with contextlib.suppress(OSError):
                if POOL_MOUNT_MARKER in log_file.read_bytes():
                    pending.pop(log_file)
        if not pending:
            break
        elapsed = time.monotonic() - started
        if elapsed >= timeout:
            labels = ", ".join(sorted(pending.values()))
            print(f"[kv_pool_pd] leg={case_name} pool segments not mounted after {int(elapsed)}s: {labels}", flush=True)
            return
        time.sleep(POOL_MOUNT_POLL_SECONDS)
    print(
        f"[kv_pool_pd] leg={case_name} pool segments mounted on all "
        f"{len(rank_processes)} store-connector local rank(s)",
        flush=True,
    )


def _wait_pool_mounts_if_needed(config: ExternalDPConfig, case_name: str, rank_processes: list[RankProcess]) -> None:
    """Wait for this node's store-connector ranks to mount their pool segments."""
    if config.kv_pool is None or config.kv_pool.type != "mooncake":
        return
    mount_ranks = [item for item in rank_processes if _template_uses_store_connector(config, item[1].node_index)]
    if not mount_ranks:
        print(
            f"[kv_pool_pd] leg={case_name} no local rank uses AscendStoreConnector; skip pool mount wait",
            flush=True,
        )
        return
    _wait_pool_mounts(case_name, mount_ranks, timeout=POOL_MOUNT_TIMEOUT_SECONDS)


def _dump_leg_logs(case_name: str, node_index: int) -> None:
    """Print this node's rank and proxy log tails so a failed leg is diagnosable."""
    node_dir = LOG_ROOT / case_name / f"node-{node_index}"
    if not node_dir.is_dir():
        return
    for log_file in sorted(node_dir.glob("*.log")):
        try:
            tail = read_log_tail(log_file, LOG_ERROR_TAIL_LINES)
        except OSError:
            continue
        if tail:
            print(
                f"[kv_pool_pd] {case_name} {log_file.name} tail (last {LOG_ERROR_TAIL_LINES} lines):\n{tail}",
                flush=True,
            )


def _archive_leg_logs(node_index: int) -> None:
    """Pack every leg's raw logs under the archive name CI already collects."""
    log_prefix = os.environ.get("LOG_PREFIX")
    if not log_prefix or not LOG_ROOT.is_dir():
        return
    compat_tar = Path(log_prefix) / f"node_{node_index}_external_dp_logs.tar.gz"
    with contextlib.suppress(OSError), tarfile.open(compat_tar, "w:gz") as archive:
        for case_dir in sorted(LOG_ROOT.iterdir()):
            leg_dir = case_dir / f"node-{node_index}"
            if case_dir.is_dir() and leg_dir.is_dir():
                archive.add(leg_dir, arcname=Path(case_dir.name) / leg_dir.name)


@dataclass(frozen=True)
class PoolABCase:
    """Watch parameters from the deployment YAML's ``pool_ab`` block."""

    case_name: str
    prompt_tokens: int
    lcm_block_size: int
    control_port: int
    check_output: bool = True
    # Spec-decode models drop the trailing shared block(s) from the pool hash,
    # so their hit count is checked as a lower bound instead of an exact value.
    hit_lower_bound: bool = False
    block_size: int = BLOCK_SIZE
    secret: str = POOL_SECRET
    accuracy_max_tokens: int = SECRET_ACC_MAX_TOKENS
    perf_prompt_tokens: int | None = None
    perf_shared_tokens: int | None = None
    perf_seed_block_tokens: int = 0
    token_identity: bool = False
    acceptance_ratio: float | None = None
    # Drop the highest and lowest per-wave throughput before averaging; the
    # default keeps the aggregate of the last five waves.
    trim_perf_waves: bool = False
    reset_pool_leg_local_cache: bool = False
    # Start the pool leg first by default; cases can opt into the control leg
    # first to isolate errors on engines that need no pool to come up.
    pool_first: bool = True
    # --- Tier-3 (DRAM + SSD) supplement, PR #24542's pattern ----------------
    # Distinct cold prompts decoded between R1 and R2 push the oldest pages -
    # the shared prefix - past the pool's eviction watermark and down to the
    # storage tier, so R2/R3 keep the full expected hit count only when the
    # storage tier serves the spilled pages back. 0 keeps the plain two-tier
    # sequence; the prompts are built on the driver from distinct secrets.
    pressure_prompts: int = 0
    # Length of each pressure prompt; None keeps the accuracy prompt length.
    pressure_prompt_tokens: int | None = None
    # Settle window after the pressure prompts for asynchronously offloading
    # backends (mooncake queues its SSD writes off the put path); 0 keeps the
    # sequence tight for synchronous tiers.
    pressure_settle_seconds: float = 0.0
    # Looser A/B throughput gate for tier-3 legs: spilled pages reload through
    # the storage tier, which costs throughput without being a pool defect.
    # None keeps the DRAM-only AB_THROUGHPUT_LIMIT.
    throughput_limit: float | None = None
    # Fail the pool leg unless the storage tier took part in this run: the
    # master must have completed an offload before R2 and served or promoted
    # SSD objects during R2/R3 (a mooncake pool with SSD offload).
    require_storage_tier_io: bool = False
    # Optional post-perf hook, e.g. a case's tier-3 storage readback check.
    after_perf: Callable[[Any], None] | None = None


def _role_for(config: ExternalDPConfig, node_index: int) -> str:
    if node_index in config.routing.groups.get("prefiller", []):
        return "prefill"
    if node_index in config.routing.groups.get("decoder", []):
        return "decode"
    raise RuntimeError(f"node {node_index} has no prefiller/decoder role in {config.routing.groups}")


def _ranks_by_role(ranks: list[RankInfo], role: str) -> list[RankInfo]:
    selected = [rank for rank in ranks if rank.role == role]
    if not selected:
        raise RuntimeError(f"no {role} ranks were resolved")
    return selected


def _http_prefill_ranks(ranks: list[RankInfo]) -> list[RankInfo]:
    """Prefill ranks that expose an API server (PP headless stages do not)."""
    selected = [rank for rank in _ranks_by_role(ranks, "prefiller") if not rank.is_headless]
    if not selected:
        raise RuntimeError("no HTTP prefiller ranks were resolved")
    return selected


def _template_value(arguments: list[str], flag: str) -> str:
    index = arguments.index(flag)
    return arguments[index + 1]


def _max_model_len(config: ExternalDPConfig) -> int:
    return int(_template_value(config.launch_templates[0].server_cmd_template, "--max-model-len"))


def _served_model_name(config: ExternalDPConfig) -> str:
    """Read the served name from the deployment template (single source of truth)."""
    return _template_value(config.launch_templates[0].server_cmd_template, "--served-model-name")


def _drop_store_connector(arguments: list[str]) -> list[str]:
    """B leg: keep only the PD transfer connector (no external pool)."""
    if "--kv-transfer-config" not in arguments:
        return arguments
    index = arguments.index("--kv-transfer-config")
    transfer_config = json.loads(arguments[index + 1])
    connectors = transfer_config.get("kv_connector_extra_config", {}).get("connectors")
    if not connectors:
        return arguments
    transfer_config["kv_connector_extra_config"]["connectors"] = [
        connector for connector in connectors if connector.get("kv_connector") != "AscendStoreConnector"
    ]
    updated = list(arguments)
    updated[index + 1] = json.dumps(transfer_config)
    return updated


def _uses_layerwise_push(config: ExternalDPConfig) -> bool:
    """True when the P->D link is the layerwise push connector."""
    for template in config.launch_templates:
        arguments = template.server_cmd_template
        if "--kv-transfer-config" not in arguments:
            continue
        transfer = json.loads(arguments[arguments.index("--kv-transfer-config") + 1])
        connectors = transfer.get("kv_connector_extra_config", {}).get("connectors", [])
        for connector in connectors:
            extra = connector.get("kv_connector_extra_config") or {}
            if connector.get("kv_connector") == "MooncakeConnectorV2" and extra.get("use_layerwise", False):
                return True
    return False


def _leg_config(base: ExternalDPConfig, *, use_pool: bool) -> ExternalDPConfig:
    """A leg keeps the pool templates; B leg drops the pool and uses local APC."""
    prefiller_nodes = set(base.routing.groups.get("prefiller", []))
    templates: list[NodeTemplate] = []
    for node_index, template in enumerate(base.launch_templates):
        arguments = list(template.server_cmd_template)
        if not use_pool:
            arguments = _drop_store_connector(arguments)
            # The control needs local prefill hits. Keep the configured decode policy.
            if node_index in prefiller_nodes:
                arguments = [
                    "--enable-prefix-caching" if argument == "--no-enable-prefix-caching" else argument
                    for argument in arguments
                ]
        templates.append(NodeTemplate(envs=dict(template.envs), server_cmd_template=arguments))
    return replace(base, launch_templates=templates, kv_pool=base.kv_pool if use_pool else None)


def _log_leg_config(config: ExternalDPConfig, *, case_name: str, node_index: int) -> None:
    """Print the effective connector config of each launch template for CI logs."""
    pool_type = config.kv_pool.type if config.kv_pool is not None else "none"
    for index, template in enumerate(config.launch_templates):
        arguments = template.server_cmd_template
        kv_transfer_config = "none"
        if "--kv-transfer-config" in arguments:
            kv_transfer_config = arguments[arguments.index("--kv-transfer-config") + 1]
        print(
            f"[kv_pool_pd] leg={case_name} node={node_index} template={index} "
            f"pool={pool_type} kv_transfer_config={kv_transfer_config}",
            flush=True,
        )


# --- leg control channel ----------------------------------------------------


class _ControlChannel:
    """Line-delimited JSON channel between the driver and one follower node."""

    def __init__(self, sock: socket.socket):
        self._socket = sock
        self._stream = sock.makefile("rwb")

    def send(self, payload: dict[str, Any]) -> None:
        self._stream.write((json.dumps(payload) + "\n").encode())
        self._stream.flush()

    def recv(self, timeout: float | None = None) -> dict[str, Any]:
        if timeout is not None:
            self._socket.settimeout(timeout)
        try:
            line = self._stream.readline()
        finally:
            if timeout is not None:
                self._socket.settimeout(None)
        if not line:
            raise ConnectionError("PD control channel closed by the peer")
        message = json.loads(line)
        if message.get("event") == "error":
            raise RuntimeError(f"decode node failed: {message.get('error')}")
        return message

    def close(self) -> None:
        with contextlib.suppress(Exception):
            self._stream.close()
        with contextlib.suppress(Exception):
            self._socket.close()


class _ControlServer:
    """Accept one control connection per non-driver node."""

    def __init__(self, port: int, host: str, expected_clients: int = 1, timeout: int = READY_TIMEOUT_SECONDS):
        self.port = port
        self.host = host
        self.expected_clients = expected_clients
        self.timeout = timeout
        self._listener: socket.socket | None = None
        self.channels: dict[int, _ControlChannel] = {}

    def __enter__(self) -> _ControlServer:
        listener = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        listener.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        # Bind the driver's own cluster address (the one followers dial)
        # instead of all interfaces (CodeQL CWE-1327).
        listener.bind((self.host, self.port))
        listener.listen(max(1, self.expected_clients))
        self._listener = listener
        deadline = time.monotonic() + float(self.timeout)
        print(
            f"[kv_pool_pd] wait {self.expected_clients} node(s) on control port {self.port}",
            flush=True,
        )
        while len(self.channels) < self.expected_clients:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise TimeoutError(
                    f"only {len(self.channels)}/{self.expected_clients} nodes connected "
                    f"on port {self.port} in {self.timeout}s"
                )
            listener.settimeout(remaining)
            try:
                connection, peer = listener.accept()
            except TimeoutError as exc:
                raise TimeoutError(
                    f"only {len(self.channels)}/{self.expected_clients} nodes connected "
                    f"on port {self.port} in {self.timeout}s"
                ) from exc
            connection.settimeout(None)
            channel = _ControlChannel(connection)
            # Bound only the handshake so a stray connection cannot stall the driver.
            connection.settimeout(60.0)
            try:
                hello = channel.recv()
            except TimeoutError as exc:
                raise TimeoutError(f"no hello from {peer} on port {self.port}") from exc
            finally:
                connection.settimeout(None)
            if hello.get("cmd") != "hello":
                raise RuntimeError(f"expected hello from {peer}, got {hello!r}")
            node_index = int(hello["node_index"])
            if node_index in self.channels:
                raise RuntimeError(f"node {node_index} connected twice on port {self.port}")
            self.channels[node_index] = channel
            print(f"[kv_pool_pd] node {node_index} connected from {peer}", flush=True)
        return self

    def broadcast(self, payload: dict[str, Any]) -> None:
        for node_index in sorted(self.channels):
            self.channels[node_index].send(payload)

    def wait_all(self, event: str, timeout: float | None = None) -> dict[int, dict[str, Any]]:
        """Collect one event per follower, bounded by a single overall deadline."""
        deadline = None if timeout is None else time.monotonic() + timeout
        messages: dict[int, dict[str, Any]] = {}
        for node_index in sorted(self.channels):
            remaining = None if deadline is None else deadline - time.monotonic()
            if remaining is not None and remaining <= 0:
                raise TimeoutError(f"node {node_index} did not reply {event!r} in {timeout}s")
            try:
                messages[node_index] = self.channels[node_index].recv(timeout=remaining)
            except TimeoutError as exc:
                raise TimeoutError(f"node {node_index} did not reply {event!r} in {timeout}s") from exc
        for node_index, message in messages.items():
            if message.get("event") != event:
                raise RuntimeError(f"node {node_index} replied {message!r}, expected {event!r}")
        return messages

    def __exit__(self, exc_type, exc_value, traceback) -> None:
        for node_index in sorted(self.channels):
            with contextlib.suppress(Exception):
                self.channels[node_index].send({"cmd": "exit"})
            self.channels[node_index].close()
        self.channels.clear()
        if self._listener is not None:
            self._listener.close()
            self._listener = None


def _connect_control(control_host: str, port: int, timeout: int = READY_TIMEOUT_SECONDS) -> _ControlChannel:
    deadline = time.monotonic() + timeout
    last_error: Exception | None = None
    while time.monotonic() < deadline:
        try:
            connection = socket.create_connection((control_host, port), timeout=10)
        except OSError as exc:
            last_error = exc
            time.sleep(2)
            continue
        # A follower blocks for the whole leg, so the connect timeout must not apply.
        connection.settimeout(None)
        return _ControlChannel(connection)
    raise TimeoutError(f"cannot connect to the driver control port {control_host}:{port}: {last_error}")


# --- HTTP watch client ------------------------------------------------------


def _session_id(prompt_ids: list[int]) -> str:
    """Stable key over the prompt prefix so related requests pin to one prefill rank."""
    digest = hashlib.sha256()
    digest.update(str(len(prompt_ids)).encode())
    for token in prompt_ids[:128]:
        digest.update(b",")
        digest.update(str(token).encode())
    return digest.hexdigest()


@dataclass
class _PDWatchClient:
    """Drive A/B traffic through the PD load-balance proxy; pool counters are summed over prefill ranks."""

    proxy_host: str
    proxy_port: int
    served_model_name: str
    metrics_prefill: list[RankInfo]
    reset_ranks: list[RankInfo]
    # Set for a pool leg whose mooncake pool has the SSD offload tier.
    storage_tier: MooncakeStorageTierProbe | None = None
    # Pressure prompts use the cold-write prompt's affinity session.
    session_id_override: str | None = None

    def _completion(self, prompt_ids: list[int], *, max_tokens: int, min_tokens: int = 1) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "model": self.served_model_name,
            "prompt": prompt_ids,
            "max_tokens": max_tokens,
            "min_tokens": min_tokens,
            "temperature": 0,
            "return_token_ids": True,
        }
        response = requests.post(
            f"http://{self.proxy_host}:{self.proxy_port}/v1/completions",
            json=payload,
            headers={"X-Session-Id": self.session_id_override or _session_id(prompt_ids)},
            timeout=REQUEST_TIMEOUT_SECONDS,
        )
        response.raise_for_status()
        try:
            return response.json()
        except ValueError as exc:
            body = response.text[:500].replace("\n", "\\n")
            raise RuntimeError(
                "proxy returned a non-JSON completion response: "
                f"status={response.status_code} "
                f"content_type={response.headers.get('Content-Type', '')!r} body={body!r}"
            ) from exc

    def _generate_one(self, prompt_ids: list[int], max_tokens: int) -> tuple[list[int], str]:
        completion = self._completion(prompt_ids, max_tokens=max_tokens)
        choice = completion["choices"][0]
        output_ids = list(choice.get("token_ids") or [])
        return list(prompt_ids) + output_ids, choice.get("text") or ""

    def generate_greedy(self, prompts: list[list[int]], max_tokens: int) -> list[tuple[list[int], str]]:
        with ThreadPoolExecutor(max_workers=max(1, len(prompts))) as executor:
            futures = [executor.submit(self._generate_one, prompt_ids, max_tokens) for prompt_ids in prompts]
            return [future.result() for future in futures]

    def reset_prefix_cache(self, *, reset_running_requests: bool, reset_connector: bool) -> bool:
        # The proxy aggregates HTTP status codes, but an engine can return
        # HTTP 200 with success=false while cache blocks are still in use.
        for rank in self.reset_ranks:
            response = requests.post(
                f"http://{rank.host}:{rank.port}/reset_prefix_cache",
                params={
                    "reset_running_requests": str(reset_running_requests).lower(),
                    "reset_external": str(reset_connector).lower(),
                },
                timeout=30,
            )
            response.raise_for_status()
            assert response.json()["success"], f"Local prefix-cache reset failed on {rank.host}:{rank.port}"
        return True

    def get_metrics(self) -> dict[str, float]:
        totals = {name: 0.0 for name in POOL_METRICS}
        for rank in self.metrics_prefill:
            response = requests.get(f"http://{rank.host}:{rank.port}/metrics", timeout=30)
            response.raise_for_status()
            for family in text_string_to_metric_families(response.text):
                if family.name not in totals:
                    continue
                # Skip the ``_created`` sibling sample; it is a timestamp, not a count.
                names = {family.name, f"{family.name}_total"}
                totals[family.name] += sum(sample.value for sample in family.samples if sample.name in names)
        return totals


class _AffinityProxyLauncher(ExternalDPProxyLauncher):
    """Start the load-balance proxy that matches the leg's PD transfer mode."""

    def start(self) -> None:
        if self.current_node_index != self.config.routing.proxy_node_index:
            return
        cmd = build_proxy_server_cmd(self.config, self.ranks)
        if _uses_layerwise_push(self.config):
            if "layerwise" not in Path(self.config.routing.proxy_script).name:
                raise RuntimeError(
                    "the P->D link is layerwise push but routing.proxy_script is not the layerwise proxy: "
                    f"{self.config.routing.proxy_script}"
                )
        else:
            cmd.append("--enable-prefill-affinity")
        log_file = self.log_root / f"node-{self.current_node_index}" / "proxy.log"
        self.pid = start_logged_process(cmd, {}, log_file).pid


# --- PD legs ----------------------------------------------------------------


def _wait_leg_ready(
    control: _ControlServer,
    ranks: list[RankInfo],
    manager: ExternalDPServerManager,
) -> None:
    """Wait for follower ready and rank health together so either failure is immediate."""
    outcomes: queue.Queue[tuple[str, Exception | None]] = queue.Queue()

    def _report(label: str, wait: Callable[[], Any]) -> None:
        try:
            wait()
        except Exception as exc:  # re-raised on the driver thread with its own traceback
            outcomes.put((label, exc))
        else:
            outcomes.put((label, None))

    waits: tuple[tuple[str, Callable[[], Any]], ...] = (
        ("follower nodes", lambda: control.wait_all("ready", timeout=READY_TIMEOUT_SECONDS)),
        (
            "external DP ranks",
            lambda: wait_ranks_ready(
                ranks,
                timeout=READY_TIMEOUT_SECONDS,
                rank_processes=manager.rank_processes,
                startup_diagnostics=True,
            ),
        ),
    )
    for label, wait in waits:
        threading.Thread(target=_report, args=(label, wait), name=f"kv_pool_pd_{label}", daemon=True).start()
    for _ in waits:
        label, error = outcomes.get()
        if error is not None:
            raise RuntimeError(f"leg readiness failed while waiting for {label}") from error


@contextlib.contextmanager
def _driver_leg(
    base: ExternalDPConfig,
    control: _ControlServer,
    *,
    ranks: list[RankInfo],
    node_index: int,
    use_pool: bool,
    case_name: str,
):
    """Start every node and the proxy for one leg, yield the watch client, then tear down."""
    config = _leg_config(base, use_pool=use_pool)
    _log_leg_config(config, case_name=case_name, node_index=node_index)
    log_root = LOG_ROOT / case_name
    pool_manager = create_kv_pool_manager(
        config=config,
        current_node_index=node_index,
        log_root=log_root,
        kill_process_group=True,
    )
    try:
        with pool_manager:
            control.broadcast({"cmd": "start", "leg": case_name, "use_pool": use_pool})
            with ExternalDPServerManager(
                config=config,
                ranks=ranks,
                current_node_index=node_index,
                log_root=log_root,
                extra_envs=pool_manager.server_envs,
                startup_diagnostics=True,
                kill_process_group=True,
            ) as manager:
                _wait_leg_ready(control, ranks, manager)
                # The proxy owns the PD handshake; the watch never talks to a rank.
                with _AffinityProxyLauncher(
                    config=config,
                    ranks=ranks,
                    current_node_index=node_index,
                    log_root=log_root,
                    kill_process_group=True,
                ) as proxy:
                    proxy.wait_ready(timeout=PROXY_READY_TIMEOUT_SECONDS)
                    # Let the pool backend finish mounting before the first request.
                    if use_pool:
                        _wait_pool_mounts_if_needed(config, case_name, manager.rank_processes)
                    settle_seconds = float(os.environ.get("KV_POOL_PD_LEG_SETTLE_S", "60"))
                    if settle_seconds > 0:
                        time.sleep(settle_seconds)
                    storage_tier = None
                    mooncake_manager = pool_manager if isinstance(pool_manager, ExternalDPMooncakeManager) else None
                    ssd_pool = _mooncake_ssd_config(config) if mooncake_manager is not None else None
                    if mooncake_manager is not None and ssd_pool is not None:
                        # The master runs on the driver node. Its counters,
                        # taken from here, tell a three-tier leg from one that
                        # stayed in DRAM.
                        try:
                            storage_tier = MooncakeStorageTierProbe(
                                metrics_url=f"http://127.0.0.1:{mooncake_manager.mooncake_config.metrics_port}/metrics",
                                offload_root=str(ssd_pool["ssd_offload_path"]),
                            )
                        except requests.RequestException as exc:
                            raise WatchObservationError(
                                f"[{case_name}] cannot read the mooncake master metrics on the driver node: {exc}"
                            ) from exc
                    print(
                        f"[kv_pool_pd] leg={case_name} pool={int(use_pool)} all nodes ready, "
                        f"proxy={config.routing.proxy_host}:{config.routing.proxy_port}",
                        flush=True,
                    )
                    yield _PDWatchClient(
                        proxy_host=config.routing.proxy_host,
                        proxy_port=config.routing.proxy_port,
                        served_model_name=_served_model_name(config),
                        metrics_prefill=_http_prefill_ranks(ranks),
                        # Reset decode on both legs, preserving B's local prefill hits.
                        reset_ranks=[
                            rank for rank in ranks if not rank.is_headless and (use_pool or rank.role == "decoder")
                        ],
                        storage_tier=storage_tier,
                    )
    finally:
        body_failed = sys.exc_info()[0] is not None
        if body_failed:
            _dump_leg_logs(case_name, node_index)
        teardown_error: Exception | None = None
        try:
            control.broadcast({"cmd": "stop"})
            control.wait_all("stopped", timeout=STOP_TIMEOUT_SECONDS)
        except Exception as exc:  # noqa: BLE001 - keep the body error as the diagnosis
            teardown_error = exc
        with contextlib.suppress(Exception):
            _archive_leg_logs(node_index)
        if teardown_error is not None and not body_failed:
            raise RuntimeError(f"a follower node did not stop cleanly: {teardown_error}") from teardown_error


def _run_follower_legs(
    base: ExternalDPConfig,
    ranks: list[RankInfo],
    node_index: int,
    driver_ip: str,
    case: PoolABCase,
) -> None:
    """Serve local ranks for each leg the driver announces, until it exits."""
    channel = _connect_control(driver_ip, case.control_port)
    try:
        channel.send({"cmd": "hello", "node_index": node_index})
        while True:
            message = channel.recv()
            command = message.get("cmd")
            if command == "start":
                use_pool = bool(message.get("use_pool"))
                leg = str(message["leg"])
                config = _leg_config(base, use_pool=use_pool)
                _log_leg_config(config, case_name=leg, node_index=node_index)
                log_root = LOG_ROOT / leg
                try:
                    with (
                        create_kv_pool_manager(
                            config=config,
                            current_node_index=node_index,
                            log_root=log_root,
                            kill_process_group=True,
                        ) as pool_manager,
                        ExternalDPServerManager(
                            config=config,
                            ranks=ranks,
                            current_node_index=node_index,
                            log_root=log_root,
                            extra_envs=pool_manager.server_envs,
                            startup_diagnostics=True,
                            kill_process_group=True,
                        ) as manager,
                    ):
                        wait_ranks_ready(
                            ranks,
                            timeout=READY_TIMEOUT_SECONDS,
                            rank_processes=manager.rank_processes,
                            startup_diagnostics=True,
                        )
                        # Report ready only after this node's pool segments are mounted.
                        if use_pool:
                            _wait_pool_mounts_if_needed(config, leg, manager.rank_processes)
                        channel.send({"event": "ready"})
                        stop = channel.recv()
                        if stop.get("cmd") != "stop":
                            raise RuntimeError(f"expected stop, got {stop!r}")
                    channel.send({"event": "stopped"})
                finally:
                    # Archive before the exception unwinds so failed legs still upload.
                    with contextlib.suppress(Exception):
                        _archive_leg_logs(node_index)
            elif command == "exit":
                return
            else:
                raise RuntimeError(f"unknown control command: {command!r}")
    except Exception as exc:
        # Report the failure before the channel closes so the driver fails fast
        # instead of polling unready ranks until its own timeout.
        with contextlib.suppress(Exception):
            channel.send({"event": "error", "error": f"node {node_index} leg failed: {exc}"})
        raise
    finally:
        channel.close()


def _mooncake_ssd_config(config: ExternalDPConfig) -> dict[str, Any] | None:
    """The pool config of a case whose mooncake pool carries the SSD offload storage tier, else ``None``."""
    kv_pool = config.kv_pool
    if kv_pool is None or kv_pool.type != "mooncake" or not kv_pool.config.get("enable_ssd_offload"):
        return None
    return kv_pool.config


def _require_mooncake_ssd_offload(config: ExternalDPConfig) -> None:
    """Skip a tier-3 mooncake case whose runner cannot serve the SSD tier.

    Runs on the driver *after* the follower nodes have connected, so the skip
    exits both nodes cleanly instead of leaving a follower blocked on the
    control port until its readiness timeout. The capability gates mirror
    ``vllm_ascend/.../mooncake_backend.py``: ``enable_ssd_offload`` /
    ``ssd_offload_path`` in ``MooncakeDistributedStore.setup()`` (Mooncake
    >= 0.3.11; the master side additionally needs ``--enable_offload=true``
    via ``master_extra_args`` or every worker's disk-segment mount fails with
    UNABLE_OFFLOAD), the SSD -> DRAM prefetch on exists checks
    (``ExistOptions.prefetch_to_memory``, kvcache-ai/Mooncake#4272), and the
    ``setup()`` config-dict overload that carries the prefetch keys
    (``_mooncake_setup_has_config_dict`` in the backend) - without the
    prefetch, or when ``setup()`` cannot receive it, the backend silently
    disables the prefetch, the SSD read path is unusable and the tier-3 leg
    would be a false coverage entry rather than a protection case.
    """
    if _mooncake_ssd_config(config) is None:
        return
    try:
        from mooncake.store import ExistOptions, MooncakeDistributedStore  # type: ignore
    except ImportError as exc:
        pytest.skip(f"mooncake tier-3 needs the mooncake python package importable by the driver: {exc}")
    setup = MooncakeDistributedStore.setup
    try:
        setup_has_ssd = "enable_ssd_offload" in inspect.signature(setup).parameters
    except (TypeError, ValueError):
        # pybind11 overloaded bindings often reject inspect.signature.
        setup_has_ssd = "enable_ssd_offload" in (setup.__doc__ or "")
    if not setup_has_ssd:
        pytest.skip(
            "mooncake tier-3 needs Mooncake >= 0.3.11 (enable_ssd_offload/ssd_offload_path in "
            "MooncakeDistributedStore.setup); upgrade the runner image or drop the *_ssd nightly entry"
        )
    # The backend disables the prefetch when setup() has no config-dict
    # overload to receive its keys, so a runner that passes the checks above
    # but not this one runs the case with the SSD read path silently off and
    # the hit floor then fails as a pool defect instead of a skip.
    setup_doc = setup.__doc__ if isinstance(setup.__doc__, str) else ""
    if not ("Supported keys:" in setup_doc and "enable_ssd_prefetch" in setup_doc):
        pytest.skip(
            "mooncake tier-3 needs a setup() config-dict overload carrying enable_ssd_prefetch "
            "(kvcache-ai/Mooncake#4272); without it the backend disables the SSD -> DRAM prefetch "
            "and the SSD read path is unusable"
        )
    # A pybind11 binding can expose the option on instances only, so probe one
    # as the backend does. What the constructor raises on another Mooncake
    # build is not knowable here, so any failure means "no prefetch".
    try:
        has_prefetch = hasattr(ExistOptions(), "prefetch_to_memory")
    except Exception:  # noqa: BLE001 - the constructor is opaque on other Mooncake builds
        has_prefetch = False
    if not has_prefetch:
        pytest.skip(
            "mooncake tier-3 needs the SSD -> DRAM prefetch on exists checks "
            "(ExistOptions.prefetch_to_memory, kvcache-ai/Mooncake#4272); without it the SSD read "
            "path is unusable"
        )


class MooncakeStorageTierProbe:
    """This leg's storage-tier I/O of a mooncake pool with SSD offload.

    The master counts every offload it completes and every lookup it serves
    from the SSD tier, so the growth of its counters over a window shows
    whether the storage tier was written to and read from in that window. The
    size of this node's offload directory is kept alongside as a second write
    signal, for masters that do not export the offload counter.
    """

    def __init__(self, *, metrics_url: str, offload_root: str) -> None:
        self.metrics_url = metrics_url
        self.offload_root = offload_root
        # Taken before the first request: the manager has just cleared the
        # directory and the master counters start from this leg's traffic.
        self.baseline = self.snapshot()

    def snapshot(self) -> dict[str, float]:
        """Master counters and the offload-directory size; metrics the master does not export are left out."""
        values = self._master_counters()
        values["offload_dir_bytes"] = float(self._offload_dir_bytes())
        return values

    def _master_counters(self) -> dict[str, float]:
        response = requests.get(self.metrics_url, timeout=STORAGE_TIER_SCRAPE_TIMEOUT_SECONDS)
        response.raise_for_status()
        values: dict[str, float] = {}
        for family in text_string_to_metric_families(response.text):
            # prometheus_client drops ``_total`` from a counter's family name.
            sample_names = {family.name, f"{family.name}_total"}
            for key, pattern in STORAGE_TIER_METRICS.items():
                if key not in values and re.search(pattern, family.name.lower()):
                    values[key] = sum(sample.value for sample in family.samples if sample.name in sample_names)
        return values

    def _offload_dir_bytes(self) -> int:
        total = 0
        for dirpath, _dirnames, filenames in os.walk(self.offload_root):
            for filename in filenames:
                with contextlib.suppress(OSError):
                    total += os.path.getsize(os.path.join(dirpath, filename))
        return total


def _counter_growth(after: dict[str, float], before: dict[str, float]) -> dict[str, float]:
    """Growth of every counter present in both snapshots."""
    return {key: after[key] - before[key] for key in after.keys() & before.keys()}


def _growth_text(value: float | None) -> str:
    return "n/a" if value is None else f"+{value:.0f}"


def _pool_store_ranks(config: ExternalDPConfig) -> int:
    """Workers that mount a pool segment: one per device of every prefill node."""
    prefill_nodes = config.routing.groups.get("prefiller", [])
    return sum(config.nodes[node].devices_per_node for node in prefill_nodes)


def _pool_usage_text(snapshot: dict[str, float]) -> str:
    """Share of the pool's memory that is allocated, if the master reports it."""
    allocated = snapshot.get("allocated_bytes")
    capacity = snapshot.get("capacity_bytes")
    if allocated is None or not capacity:
        return "occupancy n/a"
    return f"{allocated / capacity:.0%} full ({allocated / GIB:.1f} of {capacity / GIB:.1f} GiB)"


class StorageTierEvidence:
    """Reports, and gates on, a leg's storage-tier counters taken at the hit sequence's marks.

    Three windows are reported between the leg's baseline and the marks
    ``after_r1``, ``before_r2`` and ``after_r3``: pool occupancy, failed or
    partial writes, evictions, offloads and promotions, and the SSD reads of
    the hit rounds. Two things are then required of a tier-3 leg: an offload
    completed before R2 (a write), and an SSD object served or promoted by the
    master during R2/R3 (a read), so the hit rounds did not come from DRAM
    alone. A counter that cannot be observed is an environment problem; a
    window that stayed flat is a sizing problem of the case, not a pool defect.
    """

    def __init__(self, probe: MooncakeStorageTierProbe, *, store_ranks: int = 0) -> None:
        self._probe = probe
        # Prefill workers that mount a segment; pool-wide bytes are divided by
        # it to give the payload of one prompt per rank.
        self._store_ranks = store_ranks
        self.marks: dict[str, dict[str, float]] = {}

    def mark(self, phase: str) -> None:
        try:
            self.marks[phase] = self._probe.snapshot()
        except requests.RequestException as exc:
            raise WatchObservationError(
                f"cannot read the mooncake master metrics at {self._probe.metrics_url}: {exc}"
            ) from exc

    def snapshot(self) -> dict[str, float]:
        """Read the current master counters, mapping endpoint failures to an environment error."""
        try:
            return self._probe.snapshot()
        except requests.RequestException as exc:
            raise WatchObservationError(
                f"cannot read the mooncake master metrics at {self._probe.metrics_url}: {exc}"
            ) from exc

    def wait_for_write(
        self,
        baseline: dict[str, float],
        *,
        timeout: float,
        poll_seconds: float = 5.0,
    ) -> dict[str, float]:
        """Wait until this leg's offload write shows up in the master counters or directory."""
        deadline = time.monotonic() + timeout
        snapshot = self.snapshot()
        while True:
            written = _counter_growth(snapshot, baseline)
            if written.get("offload_completed", 0.0) > 0 or written.get("offload_dir_bytes", 0.0) > 0:
                return snapshot
            if time.monotonic() >= deadline:
                return snapshot
            time.sleep(poll_seconds)
            snapshot = self.snapshot()

    def report(self, *, tag: str) -> None:
        """Print every window whose end has been marked, so a failed round still leaves its trace."""
        snapshots = {"baseline": self._probe.baseline, **self.marks}
        for start, end, name in STORAGE_TIER_WINDOWS:
            if end in snapshots:
                print(
                    f"[kv_pool_ssd] {tag} {name}: {self._window_text(snapshots[start], snapshots[end], name)}",
                    flush=True,
                )

    def _window_text(self, before: dict[str, float], after: dict[str, float], name: str) -> str:
        growth = _counter_growth(after, before)
        parts = [f"pool {_pool_usage_text(after)}"]
        if name == "R1" and "allocated_bytes" in after and self._store_ranks and after["allocated_bytes"] > 0:
            per_rank_mb = after["allocated_bytes"] / self._store_ranks / MIB
            parts.append(f"one prompt holds about {per_rank_mb:.0f} MB per prefill rank ({self._store_ranks} ranks)")
        # Trouble counters are printed even at zero: "no failed write" is a
        # finding of its own when a run has to be read after the fact.
        parts += [f"{key}={_growth_text(growth[key])}" for key in STORAGE_TIER_DIAGNOSTIC_METRICS if key in growth]
        moved = (*STORAGE_TIER_WRITE_METRICS, *STORAGE_TIER_READ_METRICS, *STORAGE_TIER_CONTEXT_METRICS)
        parts += [f"{key}={_growth_text(growth[key])}" for key in moved if growth.get(key)]
        if growth.get("offload_dir_bytes"):
            parts.append(f"offload directory on the driver node +{growth['offload_dir_bytes'] / MIB:.1f} MiB")
        return ", ".join(parts)

    def check(self, *, tag: str) -> None:
        self.report(tag=tag)
        missing = [end for _, end, _ in STORAGE_TIER_WINDOWS if end not in self.marks]
        if missing:
            raise WatchObservationError(
                f"[{tag}] the hit sequence reported no {missing} storage-tier mark; "
                "the storage-tier I/O of this leg cannot be verified"
            )
        written = _counter_growth(self.marks["before_r2"], self._probe.baseline)
        read = _counter_growth(self.marks["after_r3"], self.marks["before_r2"])
        self._check_storage_io(
            written=written,
            read=read,
            tag=tag,
            write_phase="before R2",
            read_phase="R2/R3",
        )

    def check_post_perf(
        self,
        *,
        before_pressure: dict[str, float],
        after_pressure: dict[str, float],
        after_readback: dict[str, float],
        tag: str,
    ) -> None:
        """Gate a post-perf mooncake tier-3 run on its pressure-write and readback windows."""
        self.report_post_perf(
            before_pressure=before_pressure,
            after_pressure=after_pressure,
            after_readback=after_readback,
            tag=tag,
        )
        self._check_storage_io(
            written=_counter_growth(after_pressure, before_pressure),
            read=_counter_growth(after_readback, after_pressure),
            tag=tag,
            write_phase="before the tier-3 readback",
            read_phase="the tier-3 readback",
        )

    def report_post_perf(
        self,
        *,
        before_pressure: dict[str, float],
        after_pressure: dict[str, float],
        after_readback: dict[str, float],
        tag: str,
    ) -> None:
        """Print the post-perf pressure and readback windows before gating them."""
        print(
            f"[kv_pool_ssd] {tag} pressure prompts: "
            f"{self._window_text(before_pressure, after_pressure, 'pressure prompts')}",
            flush=True,
        )
        print(
            f"[kv_pool_ssd] {tag} tier-3 readback: "
            f"{self._window_text(after_pressure, after_readback, 'tier-3 readback')}",
            flush=True,
        )

    def _check_storage_io(
        self,
        *,
        written: dict[str, float],
        read: dict[str, float],
        tag: str,
        write_phase: str,
        read_phase: str,
    ) -> None:
        read_text = ", ".join(f"{key}={_growth_text(read.get(key))}" for key in STORAGE_TIER_READ_METRICS)
        if not any(key in read for key in STORAGE_TIER_READ_METRICS):
            raise WatchObservationError(
                f"[{tag}] the mooncake master at {self._probe.metrics_url} exports none of "
                f"{sorted(STORAGE_TIER_READ_METRICS)}, so the storage-tier read-back during {read_phase} "
                "cannot be verified; upgrade Mooncake or give the master its metrics port"
            )
        if written.get("offload_completed", 0.0) <= 0 and written.get("offload_dir_bytes", 0.0) <= 0:
            raise WatchSetupError(
                f"[{tag}] nothing reached the storage tier {write_phase} "
                f"(offload_completed={_growth_text(written.get('offload_completed'))}, offload directory "
                f"+{written.get('offload_dir_bytes', 0.0) / MIB:.1f} MiB): the pressure prompts did not cross "
                f"the eviction watermark and {read_phase} was served from DRAM. Resize the DRAM segment, the "
                "pressure prompts or their count so that the working set crosses the watermark."
            )
        if not any(read[key] > 0 for key in STORAGE_TIER_READ_METRICS if key in read):
            offloads = written.get("offload_completed")
            spill_text = (
                f"{offloads:.0f} offloads completed"
                if offloads is not None
                else f"{written.get('offload_dir_bytes', 0.0) / MIB:.1f} MiB landed in the offload directory"
            )
            raise WatchSetupError(
                f"[{tag}] the master served no SSD object during {read_phase} ({read_text}) although {spill_text} "
                f"{write_phase}. Either the eviction never reached the shared prefix (add pressure prompts so "
                f"that it does), or this Mooncake build does not count SSD reads in "
                f"{sorted(STORAGE_TIER_READ_METRICS)}. Compare the offload volume with the shared prefix's "
                "pool payload before trusting the hit count."
            )


def run_pool_ab_case(config: ExternalDPConfig, case: PoolABCase) -> None:
    """Run the pool A/B watch for one PD deployment config."""
    ranks = RankResolver(config).resolve()
    node_index = resolve_current_node_index(config)
    driver_index = config.routing.proxy_node_index
    role = _role_for(config, node_index)
    print(
        f"[kv_pool_pd] case={case.case_name} node={node_index} role={role} "
        f"driver={driver_index} cluster={config.cluster_ips} model={config.model}",
        flush=True,
    )
    if node_index != driver_index:
        _run_follower_legs(config, ranks, node_index, config.cluster_ips[driver_index], case)
        return

    max_model_len = _max_model_len(config)
    tokenizer = AutoTokenizer.from_pretrained(resolve_model_path(config.model), trust_remote_code=True)
    prefix = build_pool_accuracy_prompt(tokenizer, case.prompt_tokens, max_model_len, secret=case.secret)
    pressure_prompt_tokens = case.pressure_prompt_tokens or case.prompt_tokens
    # Tier-3 pressure prompts (PR #24542's pattern): distinct cold payloads of
    # the same shape as the shared prefix. The secret fact sentence repeats
    # throughout build_pool_accuracy_prompt, so a different secret changes the
    # tokens in every region of the prefix - every lcm block hashes
    # differently and each pressure round is a real cold write. The pool leg
    # decodes them between R1 and R2 to push the shared prefix past the pool's
    # eviction watermark into the storage tier; their answers are never checked.
    # There is one secret per requested prompt, so a count above a fixed table
    # is never truncated behind the case's sizing, which assumes that count.
    pressure_secrets = [str(PRESSURE_SECRET_BASE + index) for index in range(max(0, case.pressure_prompts))]
    assert case.secret not in pressure_secrets, "a pressure prompt must not carry the shared prefix's secret"
    pressure_ids = [
        build_pool_accuracy_prompt(tokenizer, pressure_prompt_tokens, max_model_len, secret=secret)
        for secret in pressure_secrets
    ]
    prefill_ranks = _http_prefill_ranks(ranks)
    decode_ranks = _ranks_by_role(ranks, "decoder")
    print(
        f"[kv_pool_pd] prompt_tokens={len(prefix)} "
        f"max_model_len={max_model_len} lcm={case.lcm_block_size} "
        f"pressure_prompts={len(pressure_ids)} pressure_prompt_tokens={pressure_prompt_tokens} "
        f"prefill_ranks={len(prefill_ranks)} decode_ranks={len(decode_ranks)}",
        flush=True,
    )

    def accuracy(runner: Any) -> list[float]:
        outputs = runner.generate_greedy([prefix], max_tokens=case.accuracy_max_tokens)
        token_ids, text = outputs[0]
        completion_ids = token_ids[len(prefix) :] if len(token_ids) > len(prefix) else token_ids
        try:
            answer = extract_pool_answer(text)
        except AssertionError as exc:
            print(
                f"[kv_pool_acc] case={case.case_name} answer extraction failed: {exc} "
                f"text={text!r} completion_ids={list(completion_ids)[:64]!r} total_tokens={len(token_ids)}",
                flush=True,
            )
            raise
        if answer != case.secret:
            raise AssertionError("KV pool answer does not match the planted secret")
        print(
            f"[kv_pool_acc] case={case.case_name} answer_len={len(answer)} "
            f"completion_ids={list(completion_ids)[:64]!r} total_tokens={len(token_ids)}",
            flush=True,
        )
        return [1.0]

    def hit(runner: Any) -> dict[str, Any]:
        evidence = None
        if case.require_storage_tier_io:
            if runner.storage_tier is None:
                raise WatchSetupError(
                    f"[{case.case_name}] requires_storage_tier_io needs a mooncake pool with "
                    "enable_ssd_offload on the pool leg"
                )
            evidence = StorageTierEvidence(runner.storage_tier, store_ranks=_pool_store_ranks(config))
        try:
            summary = run_pool_hit_sequence(
                runner,
                block_size=case.block_size,
                prompt_tokens=len(prefix),
                prompt_ids=prefix,
                # Prefill affinity pins every copy to one P rank, so hits do not scale.
                replicas=1,
                reset_local_cache=case.reset_pool_leg_local_cache,
                lcm_block_size=case.lcm_block_size,
                # Spec-decode models expose fewer trailing blocks, so gate the floor.
                min_hit_tokens=(
                    expected_pool_hit_tokens(len(prefix), case.lcm_block_size) if case.hit_lower_bound else None
                ),
                answer_secret=case.secret,
                # The checked answer needs the room it has in the accuracy
                # phase: on a shorter budget an answer that opens with a
                # preamble is cut off and reads as a wrong number.
                max_tokens=case.accuracy_max_tokens,
                # DSpark cold/hit generation is not bit-identical; skip H3 for it.
                check_output=case.check_output,
                pressure_prompts=pressure_ids or None,
                pressure_settle_seconds=case.pressure_settle_seconds,
                pressure_session_id=_session_id(prefix) if pressure_ids else None,
                # Tier-3 evidence: difference the storage-tier counters across
                # the hit sequence and fail a leg that the storage tier did
                # not take part in.
                storage_probe=evidence.mark if evidence is not None else None,
                tag=case.case_name,
            )
        except Exception:
            # A failed round must still leave the storage-tier numbers behind:
            # they are what tells a sizing problem from a pool one.
            if evidence is not None:
                evidence.report(tag=case.case_name)
            raise
        summary["hit_outputs"] = summary["hit_outputs"][:1]
        if evidence is not None:
            evidence.check(tag=case.case_name)
        return summary

    with _ControlServer(
        case.control_port,
        host=config.cluster_ips[node_index],
        expected_clients=config.num_nodes - 1,
    ) as control:
        # After the followers are connected a skip exits both nodes cleanly
        # (the context exit broadcasts the follower exit) instead of leaving
        # them blocked on the control port until the readiness timeout.
        _require_mooncake_ssd_offload(config)

        def build_leg(use_pool: bool, case_name: str):
            return _driver_leg(
                config,
                control,
                ranks=ranks,
                node_index=node_index,
                use_pool=use_pool,
                case_name=case_name,
            )

        def after_perf(runner: Any) -> None:
            if case.after_perf is None:
                return
            previous_session = getattr(runner, "session_id_override", None)
            if hasattr(runner, "session_id_override"):
                # Keep post-perf pressure and readback on the same prefill rank.
                runner.session_id_override = _session_id(prefix)
            try:
                case.after_perf(runner)
            finally:
                if hasattr(runner, "session_id_override"):
                    runner.session_id_override = previous_session

        run_pool_ab(
            case_name=case.case_name,
            pool_first=case.pool_first,
            build_leg=build_leg,
            accuracy=accuracy,
            hit=hit,
            prompt_ids=prefix,
            # DSpark: A/B output identity is diagnostic; answers and hits gate.
            token_identity=case.token_identity,
            acceptance_ratio=case.acceptance_ratio,
            perf_prompt_tokens=case.perf_prompt_tokens or case.prompt_tokens,
            perf_shared_tokens=case.perf_shared_tokens,
            perf_seed_block_tokens=case.perf_seed_block_tokens,
            perf_reset_local=case.reset_pool_leg_local_cache,
            reset_control_local=case.reset_pool_leg_local_cache,
            perf_assert_equal_hits=case.perf_shared_tokens is not None,
            trim_perf_waves=case.trim_perf_waves,
            # Tier-3 legs loosen the throughput gate: spilled pages reload
            # through the storage tier, which costs throughput without being a
            # pool defect (TIER3_THROUGHPUT_LIMIT in kv_pool_watch).
            throughput_ratio=AB_THROUGHPUT_LIMIT if case.throughput_limit is None else case.throughput_limit,
            after_perf=after_perf if case.after_perf is not None else None,
        )
