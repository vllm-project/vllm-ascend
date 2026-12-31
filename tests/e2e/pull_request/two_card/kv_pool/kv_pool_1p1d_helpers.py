# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Ascend project
"""Shared implementation for the A2 Qwen3.8-27B 1P1D mooncake KV-pool cases.

Two A2 cards run one prefill (P) and one decode (D) instance, TP1 each
(``a2-2`` runner). The pool is a mooncake store the prefill writes to and the
decode reads from; the P->D handoff goes through ``MooncakeConnectorV2`` while
the pool traffic goes through ``AscendStoreConnector``. Two scenarios share
this module, one per driver file:

- bulk tier-2 (``use_layerwise=False``): DRAM-only pool, A/B comparison with the
  pool on and off (``run_pool_ab``);
- layerwise tier-3 (``use_layerwise=True``): store-side layerwise plus SSD
  offload on a per-run directory, with the three-level write / read-back
  assertions (R1 cold write, pressure overflow, tier-3 write, R2/R3 read-back,
  R4 isolation).

Both engine-local prefix caches are cleared before every measured request on
the pool leg, so a hit can only come from the pool.

Topology follows the single-node PD pool cases
(``four_card/test_qwen38_pd_pool.py``) with TP1 per instance instead of TP2.
"""

from __future__ import annotations

import inspect
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack, contextmanager
from pathlib import Path
from typing import Any
from unittest.mock import patch

import pytest
import requests
from transformers import AutoTokenizer
from vllm.utils.network_utils import get_open_port

from tests.e2e.common.kv_pool.config import MooncakeKVPoolConfig
from tests.e2e.common.multi_node.external_dp.utils import (
    terminate_process_tree,
    wait_http_ready,
)
from tests.e2e.common.single_node.kv_pool_runtime import SingleNodeMooncakeManager
from tests.e2e.conftest import RemotePDServer
from tests.e2e.pull_request.kv_pool_watch import (
    POOL_PROMPT_TOKEN_BASE,
    POOL_PROMPT_TOKEN_SPAN,
    POOL_SECRET,
    assert_hit_tokens,
    assert_no_hit,
    build_pool_accuracy_prompt,
    build_pool_prompts,
    expected_hit_token_count,
    extract_pool_answer,
    run_pool_ab,
    run_pool_hit_sequence,
    snapshot_metrics,
)

POOL_MODEL = os.environ.get("QWEN38_PD_MODEL_PATH", "Eco-Tech/Qwen3.8-27B-w8a8")
SERVED_MODEL = "qwen38-27b"

TP_SIZE = 1
BLOCK_SIZE = 896
LCM_BLOCK_SIZE = 896
PROMPT_TOKENS = 16388
PERF_PROMPT_TOKENS = 10 * LCM_BLOCK_SIZE
MAX_MODEL_LEN = max(PROMPT_TOKENS, PERF_PROMPT_TOKENS) + 128
PREFILL_MAX_NUM_SEQS = 16
PREFILL_MAX_NUM_BATCHED_TOKENS = 4096
DECODE_MAX_NUM_SEQS = 32
DECODE_MAX_NUM_BATCHED_TOKENS = 512

READY_TIMEOUT_S = float(os.environ.get("KV_POOL_PD_READY_TIMEOUT_S", "2800"))
REQUEST_TIMEOUT_S = float(os.environ.get("KV_POOL_PD_REQUEST_TIMEOUT_S", "1800"))
PROXY_READY_TIMEOUT_S = 600
# Ranks turn healthy before the KV transfer backend finishes mounting its host
# segment; the first request sent earlier than this can read a partial transfer.
LEG_SETTLE_S = float(os.environ.get("KV_POOL_PD_LEG_SETTLE_S", "60"))
METRIC_SETTLE_INTERVAL_S = 0.5
METRIC_SETTLE_TIMEOUT_S = 8.0
# tests/e2e/pull_request/two_card/kv_pool/ -> repository root
PROXY_SCRIPT = (
    Path(__file__).resolve().parents[5]
    / "examples"
    / "disaggregated_prefill_v1"
    / "load_balance_proxy_layerwise_server_example.py"
)

COMPILATION_CONFIG = {"cudagraph_mode": "FULL_DECODE_ONLY"}

SERVER_ENV = {
    "VLLM_SERVER_DEV_MODE": "1",
    "VLLM_KV_CACHE_LAYOUT": "HND",
    "PYTORCH_NPU_ALLOC_CONF": "expandable_segments:True",
    "VLLM_WORKER_MULTIPROC_METHOD": "spawn",
    "VLLM_RPC_TIMEOUT": "3600000",
    "VLLM_ENGINE_READY_TIMEOUT_S": "36000",
    "VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS": "30000",
    "VLLM_MOONCAKE_CONNECTOR_TIMEOUT": "1800",
    # Cover the Ascend write budget (33s per attempt, retried twice) so a batch
    # transfer cannot report completion while the target buffer is still being
    # written.
    "MC_TRANSFER_TIMEOUT": "120",
    "HCCL_BUFFSIZE": "1024",
    "HCCL_OP_EXPANSION_MODE": "AIV",
    "OMP_PROC_BIND": "false",
    "OMP_NUM_THREADS": "10",
}

# --- Tier sizing ------------------------------------------------------------
# Tier-2: the A2 pool DRAM tier that keeps one 16K prefix resident (the value
# the single-card A2 mooncake cases run with).
DRAM_TIER = os.environ.get("QWEN38_PD_DRAM_TIER", "4GB")
# Tier-3: a 16K prompt holds roughly 600MB of KV per rank. The DRAM tier is 4GB
# so a single request's KV fits comfortably: every put succeeds and the write
# path stays healthy. Overflow is forced by CUMULATIVE pressure, not by starving
# a single request: enough fresh prefixes to exceed 4GB evict the oldest (the
# shared target prefix, LRU) onto the SSD medium.
SSD_DRAM_TIER = os.environ.get("QWEN38_PD_SSD_DRAM_TIER", "4GB")
# Fresh 16K pressure prefixes written after R1. ~600MB/rank each, so 12 of them
# (~7.2GB/rank) overflow the 4GB tier and evict the shared target prefix to SSD
# while each individual request still fits in DRAM (healthy write).
SSD_PRESSURE_PROMPTS = int(os.environ.get("QWEN38_PD_SSD_PRESSURE_PROMPTS", "12"))
# Let the offload heartbeat (10s default) drain queued writes to the medium.
SSD_OFFLOAD_DRAIN_S = float(os.environ.get("QWEN38_PD_SSD_DRAIN_S", "30"))
# Offload root: defaults to the system tempdir; point QWEN38_PD_SSD_ROOT at a
# host-visible NVMe mount to inspect what lands on the device. Each run creates
# a fresh subdirectory under this root and only that subdirectory is cleaned up.
SSD_OFFLOAD_ROOT = os.environ.get("QWEN38_PD_SSD_ROOT", "")
# Mooncake's bucket backend defaults to a 256MiB bucket that fails to persist
# silently on this stack; 64MiB is the largest bucket observed to write reliably.
OFFLOAD_BUCKET_BYTES = int(os.environ.get("QWEN38_PD_OFFLOAD_BUCKET_BYTES", str(64 * 1024 * 1024)))
GIBIBYTE = 1024**3
# The master must advertise offload availability or every worker's disk-segment
# mount fails with UNABLE_OFFLOAD and store init aborts. offload_on_evict moves
# evicted DRAM objects to the SSD medium; force_evict stays off (the official
# three-level recipe). client_ttl keeps the slow-compiling 27B engine ranks
# registered during the multi-minute startup.
MASTER_OFFLOAD_ARGS = (
    "--enable_offload=true",
    "--offload_on_evict=true",
    "--offload_force_evict=false",
    "--client_ttl=120",
)


def _ssd_supported() -> tuple[bool, str]:
    """Gate on the installed mooncake exposing SSD offload + ExistOptions prefetch."""
    try:
        from mooncake.store import MooncakeDistributedStore  # type: ignore
    except Exception as exc:  # pragma: no cover - runner-only import
        return False, f"mooncake.store unavailable: {exc}"
    setup = MooncakeDistributedStore.setup
    try:
        has_offload = "enable_ssd_offload" in inspect.signature(setup).parameters
    except (TypeError, ValueError):
        has_offload = "enable_ssd_offload" in (setup.__doc__ or "")
    if not has_offload:
        return False, "installed mooncake setup() lacks enable_ssd_offload (need v0.3.11+)"
    try:
        from mooncake.store import ExistOptions  # type: ignore

        has_prefetch = hasattr(ExistOptions(), "prefetch_to_memory")
    except Exception:
        has_prefetch = False
    if not has_prefetch:
        return False, "installed mooncake lacks ExistOptions.prefetch_to_memory (Mooncake#4272); SSD read-back unusable"
    return True, ""


def _ssd_offload_env() -> dict[str, str]:
    return {
        "MOONCAKE_OFFLOAD_LOCAL_BUFFER_SIZE_BYTES": str(GIBIBYTE),
        "MOONCAKE_OFFLOAD_BUCKET_SIZE_LIMIT_BYTES": str(OFFLOAD_BUCKET_BYTES),
        "MOONCAKE_OFFLOAD_BUCKET_MAX_TOTAL_SIZE": str(16 * GIBIBYTE),
        "MOONCAKE_OFFLOAD_TOTAL_SIZE_LIMIT_BYTES": str(16 * GIBIBYTE),
        "MOONCAKE_OFFLOAD_BUCKET_EVICTION_POLICY": "lru",
    }


def _build_pool_config(
    *, contribute: bool, master_port: int, case_name: str, tier3: bool
) -> tuple[MooncakeKVPoolConfig, str | None]:
    """One master, two configs: the prefiller contributes DRAM (+ SSD on tier-3),
    the decoder is a zero-capacity consumer.

    The decoder must not enable SSD offload: LOCAL_DISK requires one client per
    storage_path, and the PD prefiller/decoder ranks share global_rank
    numbering, so a decoder SSD client would collide with the prefiller's
    ``rank_*`` directory and fail with FILE_OPEN_FAIL.
    """
    cfg: dict[str, Any] = {
        "metadata_server": "P2PHANDSHAKE",
        "protocol": "ascend",
        "preferred_segment": False,
        "prefer_alloc_in_same_node": True,
    }
    ssd_root: str | None = None
    if contribute:
        if tier3:
            base_root = SSD_OFFLOAD_ROOT or tempfile.gettempdir()
            os.makedirs(base_root, exist_ok=True)
            ssd_root = tempfile.mkdtemp(prefix=f"{case_name}_mooncake_ssd_", dir=base_root)
            cfg.update(
                {
                    "global_segment_size": SSD_DRAM_TIER,
                    "local_buffer_size": "1GB",
                    "enable_ssd_offload": True,
                    "ssd_offload_path": ssd_root,
                    "enable_ssd_prefetch": True,
                    "ssd_prefetch_cooldown_sec": 5,
                    "ssd_prefetch_dedup_ttl_sec": 30,
                }
            )
        else:
            cfg["global_segment_size"] = DRAM_TIER
            cfg["local_buffer_size"] = "1GB"
    else:
        cfg["global_segment_size"] = "0"
        cfg["local_buffer_size"] = "0"
    config = MooncakeKVPoolConfig(
        config=cfg,
        master_port=master_port,
        metrics_port=get_open_port(),
        master_extra_args=MASTER_OFFLOAD_ARGS if tier3 else (),
    )
    return config, ssd_root


def _store_connector(role: str, use_layerwise: bool) -> dict[str, Any]:
    return {
        "kv_connector": "AscendStoreConnector",
        "kv_role": role,
        "kv_connector_extra_config": {
            "backend": "mooncake",
            "lookup_rpc_port": "1",
            "use_layerwise": use_layerwise,
        },
    }


def _transfer_config(role: str, kv_port: str, *, use_pool: bool, use_layerwise: bool) -> str:
    handoff = {
        "kv_connector": "MooncakeConnectorV2",
        "kv_role": role,
        "kv_port": kv_port,
        "kv_connector_extra_config": {"use_layerwise": True},
    }
    if not use_pool:
        return json.dumps(handoff)
    return json.dumps(
        {
            "kv_connector": "MultiConnector",
            "kv_role": role,
            "kv_port": kv_port,
            "kv_connector_extra_config": {"connectors": [handoff, _store_connector(role, use_layerwise)]},
        }
    )


def _common_args(port: int, role: str, *, use_pool: bool, kv_port: str, use_layerwise: bool) -> list[str]:
    return [
        POOL_MODEL,
        "--host",
        "0.0.0.0",
        "--port",
        str(port),
        "--served-model-name",
        SERVED_MODEL,
        "--trust-remote-code",
        "--tensor-parallel-size",
        str(TP_SIZE),
        "--quantization",
        "ascend",
        "--max-model-len",
        str(MAX_MODEL_LEN),
        "--gpu-memory-utilization",
        "0.9",
        "--kv-transfer-config",
        _transfer_config(role, kv_port, use_pool=use_pool, use_layerwise=use_layerwise),
    ]


def _prefill_args(port: int, *, use_pool: bool, kv_port: str, use_layerwise: bool) -> list[str]:
    """Prefill node: eager, wide chunks.

    Both legs keep the local prefix cache on because the hybrid Mamba state
    only aligns with the KV block size when prefix caching is enabled. The
    pool leg clears it before every measured request instead.
    """
    return [
        *_common_args(port, "kv_producer", use_pool=use_pool, kv_port=kv_port, use_layerwise=use_layerwise),
        "--max-num-seqs",
        str(PREFILL_MAX_NUM_SEQS),
        "--max-num-batched-tokens",
        str(PREFILL_MAX_NUM_BATCHED_TOKENS),
        "--enforce-eager",
        "--enable-prefix-caching",
    ]


def _decode_args(port: int, *, use_pool: bool, kv_port: str, use_layerwise: bool) -> list[str]:
    """Decode node: FULL_DECODE_ONLY graphs.

    Both legs keep the decode local prefix cache on so the hybrid Mamba state
    uses the attention block size. The case clears it before every measured
    request, so a decode-side hit cannot stand in for the prefill or pool hit.
    """
    return [
        *_common_args(port, "kv_consumer", use_pool=use_pool, kv_port=kv_port, use_layerwise=use_layerwise),
        "--max-num-seqs",
        str(DECODE_MAX_NUM_SEQS),
        "--max-num-batched-tokens",
        str(DECODE_MAX_NUM_BATCHED_TOKENS),
        "--async-scheduling",
        "--compilation-config",
        json.dumps(COMPILATION_CONFIG),
        "--enable-prefix-caching",
    ]


class _PDRunner:
    """Greedy generation through the PD proxy plus engine counters."""

    def __init__(
        self,
        proxy_url: str,
        prefill_port: int,
        decode_port: int,
        *,
        reset_prefill: bool,
        reset_decode: bool,
    ) -> None:
        self._url = f"{proxy_url}/v1/completions"
        self._prefill = f"http://127.0.0.1:{prefill_port}"
        self._decode = f"http://127.0.0.1:{decode_port}"
        self._reset_prefill = reset_prefill
        self._reset_decode = reset_decode

    def _request(self, prompt: Any, max_tokens: int) -> tuple[list[int], str]:
        response = requests.post(
            self._url,
            json={
                "model": SERVED_MODEL,
                "prompt": prompt,
                "temperature": 0.0,
                "ignore_eos": True,
                "return_token_ids": True,
                "max_tokens": max_tokens,
            },
            timeout=REQUEST_TIMEOUT_S,
        )
        response.raise_for_status()
        choice = response.json()["choices"][0]
        return list(choice["prompt_token_ids"]) + list(choice["token_ids"]), choice["text"]

    def generate_greedy(self, prompts: list[Any], max_tokens: int) -> list[tuple[list[int], str]]:
        if self._reset_decode and not self._reset_engine(self._decode):
            print("[kv_pool] decode local prefix cache reset failed; D hits may pollute this leg", flush=True)
        with ThreadPoolExecutor(max_workers=min(len(prompts), 16)) as executor:
            return list(executor.map(lambda prompt: self._request(prompt, max_tokens), prompts))

    @staticmethod
    def _reset_engine(base_url: str) -> bool:
        response = requests.post(
            f"{base_url}/reset_prefix_cache",
            params={"reset_running_requests": True, "reset_external": False},
            timeout=60,
        )
        response.raise_for_status()
        return bool(response.json().get("success"))

    def reset_prefix_cache(self, *, reset_running_requests: bool = False, reset_connector: bool = False) -> bool:
        """Reset the prefill node's local cache, never the pool or the decode cache."""
        if not self._reset_prefill:
            return True
        response = requests.post(
            f"{self._prefill}/reset_prefix_cache",
            params={
                "reset_running_requests": reset_running_requests,
                "reset_external": reset_connector,
            },
            timeout=60,
        )
        response.raise_for_status()
        return bool(response.json().get("success"))

    @staticmethod
    def _scrape(base_url: str) -> dict[str, float]:
        text = requests.get(f"{base_url}/metrics", timeout=60).text
        metrics: dict[str, float] = {}
        for line in text.splitlines():
            if not line or line.startswith("#"):
                continue
            name, _, value = line.rpartition(" ")
            name = name.split("{", 1)[0]
            if name.endswith("_total"):
                name = name[: -len("_total")]
            try:
                metrics[name] = metrics.get(name, 0.0) + float(value)
            except ValueError:
                continue
        return metrics

    def _snapshot(self) -> dict[str, float]:
        metrics = self._scrape(self._prefill)
        decode = self._scrape(self._decode)
        name = "vllm:prefix_cache_hits"
        metrics[name] = metrics.get(name, 0.0) + decode.get(name, 0.0)
        return metrics

    def get_metrics(self) -> dict[str, float]:
        counters = ("vllm:prefix_cache_hits", "vllm:prefix_cache_queries", "vllm:external_prefix_cache_hits")
        previous = self._snapshot()
        deadline = time.monotonic() + METRIC_SETTLE_TIMEOUT_S
        while time.monotonic() < deadline:
            time.sleep(METRIC_SETTLE_INTERVAL_S)
            current = self._snapshot()
            if all(current.get(name) == previous.get(name) for name in counters):
                return current
            previous = current
        return previous


@contextmanager
def _layerwise_proxy(prefill_port: int, decode_port: int):
    """The push connector is decoder-first and dispatches prefill by metaserver."""
    port = get_open_port()
    command = [
        sys.executable,
        str(PROXY_SCRIPT),
        "--host",
        "127.0.0.1",
        "--port",
        str(port),
        "--prefiller-hosts",
        "127.0.0.1",
        "--prefiller-ports",
        str(prefill_port),
        "--decoder-hosts",
        "127.0.0.1",
        "--decoder-ports",
        str(decode_port),
    ]
    process = subprocess.Popen(command, start_new_session=True)
    try:
        wait_http_ready(f"http://127.0.0.1:{port}/healthcheck", timeout=PROXY_READY_TIMEOUT_S)
        yield f"http://127.0.0.1:{port}"
    finally:
        terminate_process_tree(process.pid)


@contextmanager
def _leg(use_pool: bool, use_layerwise: bool, case_name: str):
    """One PD leg: P and D instances (TP1 each) plus an optional mooncake pool."""
    with ExitStack() as stack:
        env_p = dict(SERVER_ENV)
        env_d = dict(SERVER_ENV)
        ssd_root: str | None = None
        if use_pool:
            offload_env: dict[str, str] = {}
            if use_layerwise:
                offload_env = _ssd_offload_env()
                # The master inherits os.environ at spawn; the engine workers
                # inherit it too. Set the offload environment before either
                # starts so master and workers agree on bucket layout.
                stack.enter_context(patch.dict(os.environ, offload_env))
            master_port = get_open_port()
            p_config, ssd_root = _build_pool_config(
                contribute=True, master_port=master_port, case_name=f"{case_name}_p", tier3=use_layerwise
            )
            d_config, _ = _build_pool_config(
                contribute=False, master_port=master_port, case_name=f"{case_name}_d", tier3=use_layerwise
            )
            if ssd_root:
                # Remove only this run's fresh subdirectory on exit so repeated
                # CI runs do not leak disk space and caller files stay intact.
                stack.callback(shutil.rmtree, ssd_root, ignore_errors=True)
            pool_p = stack.enter_context(SingleNodeMooncakeManager(p_config, f"{case_name}_p"))
            # Decoder: config-only client of the SAME master. Entering a second
            # SingleNodeMooncakeManager would launch another mooncake_master on
            # the same port and fail to bind, so write D's zero-capacity config
            # to its own mooncake.json and point the decoder env at it instead.
            d_config_path = pool_p.runtime_dir / "mooncake_d.json"
            d_store_config = {**d_config.config, "master_server_address": pool_p.master_address}
            d_config_path.write_text(json.dumps(d_store_config, indent=2, ensure_ascii=False), encoding="utf-8")
            env_p.update(pool_p.server_envs)
            env_p.update(offload_env)
            env_d.update(
                {
                    "MOONCAKE_CONFIG_PATH": str(d_config_path),
                    "MOONCAKE_MASTER": pool_p.master_address,
                }
            )
        kv_port = str(get_open_port())
        prefill_port, decode_port = get_open_port(), get_open_port()
        stack.enter_context(
            RemotePDServer(
                [
                    _prefill_args(prefill_port, use_pool=use_pool, kv_port=kv_port, use_layerwise=use_layerwise),
                    _decode_args(decode_port, use_pool=use_pool, kv_port=kv_port, use_layerwise=use_layerwise),
                ],
                env_dict={"VLLM_SERVER_DEV_MODE": "1"},
                env_dicts=[env_p, env_d],
                max_wait_seconds=READY_TIMEOUT_S,
            )
        )
        proxy_url = stack.enter_context(_layerwise_proxy(prefill_port, decode_port))
        time.sleep(LEG_SETTLE_S)
        yield (
            _PDRunner(
                proxy_url,
                prefill_port,
                decode_port,
                reset_prefill=use_pool,
                reset_decode=True,
            ),
            ssd_root,
        )


def _ssd_bytes_on_disk(ssd_root: str) -> int:
    """Total bytes the connector actually persisted under this run's offload dir."""
    total = 0
    for dirpath, _dirnames, filenames in os.walk(ssd_root):
        for filename in filenames:
            try:
                total += os.path.getsize(os.path.join(dirpath, filename))
            except OSError:
                continue
    return total


def _pressure_prompt(index: int, tokens: int) -> list[int]:
    """A fresh, distinct 16K token-id prefix (model-independent pool key)."""
    seed = (index + 1) * 1013
    return [POOL_PROMPT_TOKEN_BASE + (seed + i * 7) % POOL_PROMPT_TOKEN_SPAN for i in range(tokens)]


def _hit_sequence_ssd(runner: _PDRunner, ssd_root: str, prompt_ids: list[int], *, tag: str) -> None:
    expected = expected_hit_token_count(len(prompt_ids), BLOCK_SIZE, LCM_BLOCK_SIZE)
    assert expected > 0, f"[{tag}] prompt cannot hit with block={BLOCK_SIZE} lcm={LCM_BLOCK_SIZE}"

    # R1: cold write of the shared fact prefix into the pool.
    runner.reset_prefix_cache()
    cold = runner.generate_greedy([prompt_ids], 32)
    assert extract_pool_answer(cold[0][1]) == POOL_SECRET, f"[{tag} R1] cold answer wrong"
    print(f"[{tag}] R1 cold write done; expected read-back hits={expected}", flush=True)

    # Pressure: cumulatively overflow the 4GB DRAM tier so the shared prefix is
    # evicted (LRU) to the SSD medium. Each prefix is a fresh distinct 16K key
    # that fits in DRAM on its own, so every put succeeds (healthy write path).
    print(f"[{tag}] pressure: {SSD_PRESSURE_PROMPTS} prompts dram_tier={SSD_DRAM_TIER}", flush=True)
    for index in range(SSD_PRESSURE_PROMPTS):
        runner.generate_greedy([_pressure_prompt(index, PROMPT_TOKENS)], 1)
        if (index + 1) % 4 == 0:
            print(f"[{tag}] pressure {index + 1}/{SSD_PRESSURE_PROMPTS}", flush=True)
    time.sleep(SSD_OFFLOAD_DRAIN_S)

    # Tier-3 WRITE: bucket files must actually be on the SSD medium.
    ssd_bytes = _ssd_bytes_on_disk(ssd_root)
    assert ssd_bytes > 0, (
        f"[{tag}] tier-3 WRITE failed: no bytes persisted under {ssd_root} "
        f"after {SSD_PRESSURE_PROMPTS} pressure prefixes (DRAM tier {SSD_DRAM_TIER}); "
        "the SSD offload path never landed data on the medium"
    )
    print(f"[{tag}] tier-3 WRITE confirmed: {ssd_bytes} bytes under {ssd_root}", flush=True)

    # Tier-3 READ-BACK: clear the engine-local cache so the hit can only come
    # from the pool, and the DRAM tier was overflowed, so it must come from SSD.
    runner.reset_prefix_cache()
    before_r2 = snapshot_metrics(runner)
    r2 = runner.generate_greedy([prompt_ids], 32)
    after_r2 = snapshot_metrics(runner)
    assert_hit_tokens(before_r2, after_r2, expected=expected, tag=f"{tag} R2 read-back")
    assert extract_pool_answer(r2[0][1]) == POOL_SECRET, f"[{tag} R2] read-back answer wrong (SSD KV corrupt)"
    print(f"[{tag}] tier-3 READ-BACK R2 confirmed: {expected} hits + correct answer", flush=True)

    runner.reset_prefix_cache()
    before_r3 = snapshot_metrics(runner)
    r3 = runner.generate_greedy([prompt_ids], 32)
    after_r3 = snapshot_metrics(runner)
    assert_hit_tokens(before_r3, after_r3, expected=expected, tag=f"{tag} R3 read-back")
    assert extract_pool_answer(r3[0][1]) == POOL_SECRET, f"[{tag} R3] read-back answer wrong"

    # R4: a disjoint prompt must not hit (key isolation).
    runner.reset_prefix_cache()
    before_r4 = snapshot_metrics(runner)
    runner.generate_greedy([build_pool_prompts(PROMPT_TOKENS)[1]], 16)
    after_r4 = snapshot_metrics(runner)
    assert_no_hit(before_r4, after_r4, tag=f"{tag} R4")
    print(f"[{tag}] tier-3 sequence PASS: write={ssd_bytes}B read-back={expected}x2 isolation=0", flush=True)


def _build_leg_tier2(use_pool: bool, leg_name: str):
    @contextmanager
    def _ctx():
        with _leg(use_pool, False, leg_name) as (runner, _ssd_root):
            yield runner

    return _ctx()


def run_pd(use_layerwise: bool) -> None:
    """Run one A2 1P1D mooncake pool scenario (bulk tier-2 or layerwise tier-3)."""
    tier = "tier3" if use_layerwise else "tier2"
    mode = "layerwise" if use_layerwise else "bulk"
    case_name = f"qwen38_tp{TP_SIZE}_1p1d_mooncake_{mode}_{tier}_a2"
    tokenizer = AutoTokenizer.from_pretrained(POOL_MODEL, trust_remote_code=True)
    prompt_ids = build_pool_accuracy_prompt(tokenizer, PROMPT_TOKENS, MAX_MODEL_LEN)

    if use_layerwise:
        supported, reason = _ssd_supported()
        if not supported:
            pytest.skip(f"three-level SSD pool unsupported on this mooncake build: {reason}")
        with _leg(True, True, case_name) as (runner, ssd_root):
            assert ssd_root, "tier-3 leg did not create an SSD offload directory"
            _hit_sequence_ssd(runner, ssd_root, prompt_ids, tag=case_name)
        return

    def _accuracy(runner: _PDRunner) -> None:
        outputs = runner.generate_greedy([prompt_ids], 32)
        answer = extract_pool_answer(outputs[0][1])
        assert answer == POOL_SECRET, answer

    def _hit(runner: _PDRunner) -> dict[str, Any]:
        return run_pool_hit_sequence(
            runner,
            block_size=BLOCK_SIZE,
            prompt_tokens=PROMPT_TOKENS,
            prompt_ids=prompt_ids,
            lcm_block_size=LCM_BLOCK_SIZE,
            reset_local_cache=True,
            answer_secret=POOL_SECRET,
            check_output=False,
            tag="qwen38-a2-1p1d-mooncake",
        )

    run_pool_ab(
        case_name=case_name,
        build_leg=_build_leg_tier2,
        accuracy=_accuracy,
        hit=_hit,
        prompt_ids=prompt_ids,
        perf_prompt_tokens=PERF_PROMPT_TOKENS,
        token_identity=False,
        trim_perf_waves=True,
        # The pool leg clears the prefill local cache before every measured
        # request, and both legs clear the decode local cache, so A hits can
        # only come from the pool and B hits only from the prefill cache.
        perf_reset_local=True,
        perf_seed_concurrency=True,
        perf_assert_equal_hits=True,
        pool_first=True,
    )
