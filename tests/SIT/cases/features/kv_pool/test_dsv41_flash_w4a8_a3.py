# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Ascend project
"""DSV4.1-Flash A3 KV pool cases: two-node PD memcache and single-node DP4 x TP4 colocation."""

from __future__ import annotations

import json
import os
import random
import shutil
import time
import urllib.request
from contextlib import ExitStack, contextmanager
from typing import Any
from unittest.mock import patch

import pytest
from transformers import AutoTokenizer
from vllm.utils.network_utils import get_open_port

from tests.e2e.common.kv_pool.config import MemcacheKVPoolConfig
from tests.e2e.common.multi_node.external_dp.external_dp_config import (
    ExternalDPConfigLoader,
)
from tests.e2e.common.multi_node.external_dp.pool_ab import (
    PoolABCase,
    run_pool_ab_case,
)
from tests.e2e.common.single_node.kv_pool_runtime import SingleNodeMemcacheManager
from tests.e2e.conftest import DPVllmRunner, wait_until_npu_memory_free
from tests.e2e.pull_request.kv_pool_watch import (
    POOL_PROMPT_TOKEN_BASE,
    POOL_PROMPT_TOKEN_SPAN,
    POOL_SECRET,
    assert_hit_tokens_at_least,
    build_pool_accuracy_prompt,
    expected_hit_token_count,
    expected_pool_hit_tokens,
    extract_pool_answer,
    resolve_model_path,
    run_pool_ab,
    run_pool_hit_sequence,
    snapshot_metrics,
)

DSV41_MODEL = os.environ.get("DEEPSEEK_V41_MODEL_PATH", "Eco-Tech/DeepSeek-V4.1-Flash-1017-w4a8")

PD_MODEL = os.environ.get("DEEPSEEK_V41_PD_MODEL_PATH", DSV41_MODEL)
PD_BLOCK_SIZE = 128
PD_LCM_BLOCK_SIZE = 16384
# Accuracy/hit input: one lcm page plus a 4-token tail.
PD_ACCURACY_TOKENS = PD_LCM_BLOCK_SIZE + 4  # 16,388
# Perf reuses four whole lcm pages (65,536 of 72,817 tokens, 90%).
PD_PERF_SHARED_TOKENS = 4 * PD_LCM_BLOCK_SIZE  # 65,536
PD_PERF_TAIL_TOKENS = PD_PERF_SHARED_TOKENS // 9  # 7,281
PD_PERF_PROMPT_TOKENS = PD_PERF_SHARED_TOKENS + PD_PERF_TAIL_TOKENS  # 72,817
PD_PERF_SEED_BLOCK_TOKENS = PD_BLOCK_SIZE
PD_MAX_MODEL_LEN = max(PD_ACCURACY_TOKENS, PD_PERF_PROMPT_TOKENS) + 128  # 72,945
PD_CONTROL_PORT = 19555

# 1 GiB DRAM per node; the 8-wave perf workload (~2.8 GiB total) overflows it to SSD.
PD_SSD_DRAM_TIER = "1GB"
PD_SSD_UBSIO_MEM_GB = 10
PD_SSD_ROOT = "/tmp/kv_pool_dsv41_pd_memcache_ssd"
PD_SSD_EVICT_HIGH = 70
PD_SSD_EVICT_LOW = 60
# Extra post-perf pressure prompts; perf overflow is asserted in verify_tier3.
PD_SSD_PRESSURE_PROMPTS = 16
PD_SSD_PRESSURE_BATCH = 4
PD_SSD_PRESSURE_TIMEOUT_SECONDS = 600.0
PD_SSD_POLL_SECONDS = 5.0
PD_SSD_SETTLE_SECONDS = 30.0
PD_SSD_FLUSH_TIMEOUT_SECONDS = 120.0
PD_SSD_PERF_EVICT_TIMEOUT_SECONDS = 120.0
PD_SSD_UNDERFS_TIMEOUT_SECONDS = 120.0
# Scheduler lookup waits for SSD -> DRAM prefetch/rewarm before serving.
PD_SSD_PREFETCH_ENABLED = True
PD_SSD_PENDING_WAIT_TIMEOUT_MS = 30000

PD_ENV_COMMON = {
    "VLLM_USE_V2_MODEL_RUNNER": "1",
    "VLLM_USE_MODELSCOPE": "true",
    "VLLM_ENGINE_READY_TIMEOUT_S": "36000",
    "PYTORCH_NPU_ALLOC_CONF": "expandable_segments:True",
    "PYTHONHASHSEED": "0",
    # Dev mode exposes /reset_prefix_cache for the A/B watch.
    "VLLM_SERVER_DEV_MODE": "1",
    "VLLM_HOST_IP": "${LOCAL_IP}",
    "ASCEND_RT_VISIBLE_DEVICES": "${VISIBLE_DEVICES}",
}

PD_PREFILL_ARGS = [
    "--host",
    "0.0.0.0",
    "--port",
    "${PORT}",
    "--data-parallel-size",
    "${DP_SIZE}",
    "--data-parallel-rank",
    "${DP_RANK}",
    "--data-parallel-address",
    "${DP_ADDRESS}",
    "--data-parallel-rpc-port",
    "${DP_RPC_PORT}",
    "--tensor-parallel-size",
    "${TP_SIZE}",
    "--prefill-context-parallel-size",
    "${CP_SIZE}",
    "--enable-expert-parallel",
    "--distributed-executor-backend",
    "${DISTRIBUTED_EXECUTOR_BACKEND}",
    "--seed",
    "1024",
    "--served-model-name",
    "dsv41",
    "--max-model-len",
    str(PD_MAX_MODEL_LEN),
    "--max-num-batched-tokens",
    "16384",
    "--max-num-seqs",
    "16",
    "--speculative-config",
    '{"num_speculative_tokens": 5, "method": "dspark"}',
    "--trust-remote-code",
    "--block-size",
    str(PD_BLOCK_SIZE),
    "--tokenizer-mode",
    "deepseek_v41",
    "--reasoning-parser",
    "deepseek_v41",
    "--tool-call-parser",
    "deepseek_v41",
    "--enable-auto-tool-choice",
    "--safetensors-load-strategy",
    "lazy",
    "--gpu-memory-utilization",
    "0.9",
    "--quantization",
    "ascend",
    "--enforce-eager",
    "--swa-bounded-replay",
    "--no-enable-prefix-caching",
    "--engram-config",
    '{"cpu_offload": true, "dp_shared_memory": true}',
    "--additional-config",
    '{"enable_cpu_binding": true, "enable_fused_mc2": 0, "enable_flashcomm1": false, '
    '"enable_shared_expert_dp": true, "multistream_overlap_shared_expert": false}',
]

PD_DECODE_ARGS = [
    "--host",
    "0.0.0.0",
    "--port",
    "${PORT}",
    "--data-parallel-size",
    "${DP_SIZE}",
    "--data-parallel-rank",
    "${DP_RANK}",
    "--data-parallel-address",
    "${DP_ADDRESS}",
    "--data-parallel-rpc-port",
    "${DP_RPC_PORT}",
    "--tensor-parallel-size",
    "${TP_SIZE}",
    "--prefill-context-parallel-size",
    "${CP_SIZE}",
    "--enable-expert-parallel",
    "--distributed-executor-backend",
    "${DISTRIBUTED_EXECUTOR_BACKEND}",
    "--seed",
    "1024",
    "--served-model-name",
    "dsv41",
    "--max-model-len",
    str(PD_MAX_MODEL_LEN),
    "--max-num-batched-tokens",
    "512",
    "--max-num-seqs",
    "72",
    "--async-scheduling",
    "--speculative-config",
    '{"num_speculative_tokens": 5, "method": "dspark"}',
    "--trust-remote-code",
    "--block-size",
    str(PD_BLOCK_SIZE),
    "--tokenizer-mode",
    "deepseek_v41",
    "--reasoning-parser",
    "deepseek_v41",
    "--tool-call-parser",
    "deepseek_v41",
    "--enable-auto-tool-choice",
    "--safetensors-load-strategy",
    "lazy",
    "--gpu-memory-utilization",
    "0.95",
    "--quantization",
    "ascend",
    "--no-enable-prefix-caching",
    "--no-swa-bounded-replay",
    "--compilation-config",
    '{"cudagraph_mode": "FULL_DECODE_ONLY"}',
    "--engram-config",
    '{"cpu_offload": true, "dp_shared_memory": true}',
    "--additional-config",
    '{"ascend_compilation_config": {"enable_npugraph_ex": true, "enable_static_kernel": false}, '
    '"enable_cpu_binding": true, "multistream_overlap_shared_expert": true, '
    '"recompute_scheduler_enable": true}',
]


def _transfer_config(role: str, kv_port: str, *, attach_store: bool = True) -> str:
    """Keep the P->D layerwise push connector plus an optional memcache pool store."""
    connectors: list[dict[str, Any]] = [
        {
            "kv_connector": "MooncakeConnectorV2",
            "kv_role": role,
            "kv_port": kv_port,
            "kv_connector_extra_config": {"use_layerwise": True},
        }
    ]
    if attach_store:
        connectors.append(
            {
                "kv_connector": "AscendStoreConnector",
                "kv_role": role,
                "kv_connector_extra_config": {
                    "backend": "memcache",
                    "lookup_rpc_port": "0",
                    "use_layerwise": True,
                    "use_scheduler_lookup": True,
                },
            }
        )
    return json.dumps(
        {
            "kv_connector": "MultiConnector",
            "kv_role": role,
            "engine_id": "0" if role == "kv_producer" else "1",
            "kv_load_failure_policy": "fail",
            "kv_connector_extra_config": {"connectors": connectors},
        }
    )


def _pd_commands() -> tuple[list[str], list[str]]:
    prefill = [
        *PD_PREFILL_ARGS,
        "--kv-transfer-config",
        _transfer_config("kv_producer", "30000"),
    ]
    decode = [
        *PD_DECODE_ARGS,
        "--kv-transfer-config",
        # Decode intentionally has no AscendStoreConnector: P opens the pool.
        _transfer_config("kv_consumer", "31100", attach_store=False),
    ]
    return prefill, decode


def _pd_kv_pool() -> dict[str, Any]:
    return {
        "type": "memcache",
        "meta_service_port": 5007,
        "config_store_port": 6007,
        "standalone_dram_size": PD_SSD_DRAM_TIER,
        "config": {
            "meta": {
                "ock.mmc.log_level": "error",
                "ock.mmc.meta_service.metrics_url": f"http://127.0.0.1:{get_open_port()}",
                "ock.mmc.evict_threshold_high": PD_SSD_EVICT_HIGH,
                "ock.mmc.evict_threshold_low": PD_SSD_EVICT_LOW,
                "ock.mmc.storage.prefetch.enabled": PD_SSD_PREFETCH_ENABLED,
                "ock.mmc.storage.pending_wait.timeout": PD_SSD_PENDING_WAIT_TIMEOUT_MS,
            },
            "local": {
                "ock.mmc.log_level": "error",
                "ock.mmc.local_service.world_size": 256,
                "ock.mmc.local_service.protocol": "device_sdma",
                "ock.mmc.local_service.dram.size": "0GB",
                "ock.mmc.local_service.max.dram.size": "1024GB",
                "ock.mmc.local_service.storage.enabled": True,
                "ubsio.mem.size_in_gb": PD_SSD_UBSIO_MEM_GB,
                "ubsio.underfs.file_system_type": "local",
                "ubsio.underfs.root_path": PD_SSD_ROOT,
            },
        },
    }


def _memcache_summary(metrics_url: str) -> dict[str, str]:
    """Parse the MetaService /metrics/summary key=value line."""
    with urllib.request.urlopen(f"{metrics_url}/metrics/summary", timeout=10) as response:
        text = response.read().decode("utf-8", errors="replace").strip()
    fields: dict[str, str] = {}
    for part in text.split():
        key, separator, value = part.partition("=")
        if separator:
            fields[key] = value
    return fields


def _memcache_summary_int(summary: dict[str, str], key: str) -> int:
    return int(float(summary.get(key, "0")))


def _underfs_files(root: str) -> tuple[int, int]:
    """Count files and bytes persisted under the driver's local UnderFS directory."""
    file_count = 0
    total_bytes = 0
    for dirpath, _dirnames, filenames in os.walk(root):
        for filename in filenames:
            try:
                total_bytes += os.path.getsize(os.path.join(dirpath, filename))
            except OSError:
                continue
            file_count += 1
    return file_count, total_bytes


def _ssd_pressure_prompt(index: int) -> list[int]:
    rng = random.Random(f"dsv41-pd-memcache-ssd-pressure-{index}")
    return [POOL_PROMPT_TOKEN_BASE + rng.randrange(POOL_PROMPT_TOKEN_SPAN) for _ in range(PD_PERF_PROMPT_TOKENS)]


def _pd_config_mapping() -> dict[str, Any]:
    """Two-node PD deployment: node 0 prefill (DP2 x TP2 x CP4), node 1 decode (DP8 x TP2)."""
    hosts = os.environ.get("KV_POOL_CLUSTER_HOSTS", "")
    cluster_hosts = [host.strip() for host in hosts.split(",") if host.strip()] or None
    prefill_envs = {
        **PD_ENV_COMMON,
        "HCCL_BUFFSIZE": "1024",
        "HCCL_OP_EXPANSION_MODE": "AIV",
    }
    decode_envs = {**PD_ENV_COMMON, "HCCL_BUFFSIZE": "4096"}
    prefill_cmd, decode_cmd = _pd_commands()
    return {
        "test_name": "DSv41-Flash-PD-Memcache-KVPool",
        "model": PD_MODEL,
        "num_nodes": 2,
        "npu_per_node": 16,
        "cluster_hosts": cluster_hosts,
        "routing": {
            "type": "disaggregated_prefill",
            "proxy_script": ("examples/disaggregated_prefill_v1/load_balance_proxy_layerwise_server_example.py"),
            "groups": {"prefiller": [0], "decoder": [1]},
        },
        "config": [
            {
                "node_index": 0,
                "port_start": 17100,
                "dp_rpc_port": 19321,
                "dp_size": 2,
                "dp_size_local": 2,
                "dp_rank_start": 0,
                "tp_size": 2,
                "cp_size": 4,
                "distributed_executor_backend": "mp",
                "dp_address": "${NODE_0_IP}",
            },
            {
                "node_index": 1,
                "port_start": 17100,
                "dp_rpc_port": 19321,
                "dp_size": 8,
                "dp_size_local": 8,
                "dp_rank_start": 0,
                "tp_size": 2,
                "cp_size": 1,
                "distributed_executor_backend": "mp",
                "dp_address": "${NODE_1_IP}",
            },
        ],
        "kv_pool": _pd_kv_pool(),
        "templates": [
            {"node_index": 0, "envs": prefill_envs, "server_cmd_template": prefill_cmd},
            {"node_index": 1, "envs": decode_envs, "server_cmd_template": decode_cmd},
        ],
        "benchmarks": {},
    }


def _run_pd_case(case_name: str) -> None:
    # Both nodes run this helper: materialize the per-node SSD directory before
    # the standalone provider reads it (UBSIO rejects a missing root_path).
    shutil.rmtree(PD_SSD_ROOT, ignore_errors=True)
    os.makedirs(PD_SSD_ROOT, exist_ok=True)
    config = ExternalDPConfigLoader.from_mapping(_pd_config_mapping())
    kv_pool = config.kv_pool
    assert kv_pool is not None, "the PD memcache case requires a kv_pool block"
    metrics_url = str(kv_pool.config["meta"]["ock.mmc.meta_service.metrics_url"])
    secret = POOL_SECRET

    def verify_tier3(runner: Any) -> None:
        """Prove the perf workload overflowed DRAM and the accuracy prefix is served from SSD."""
        before = _memcache_summary(metrics_url)
        evict_before = _memcache_summary_int(before, "evict")
        flush_before = _memcache_summary_int(before, "flush_bytes")
        perf_evict_deadline = time.monotonic() + PD_SSD_PERF_EVICT_TIMEOUT_SECONDS
        while evict_before == 0 and time.monotonic() < perf_evict_deadline:
            time.sleep(PD_SSD_POLL_SECONDS)
            before = _memcache_summary(metrics_url)
            evict_before = _memcache_summary_int(before, "evict")
            flush_before = _memcache_summary_int(before, "flush_bytes")
        assert evict_before > 0, (
            f"[kv_pool_tier3] case={case_name} the 8-wave perf workload did not overflow the "
            f"{PD_SSD_DRAM_TIER} DRAM tier (evict={evict_before}, dram_used={before.get('dram_used')}, "
            f"keys={before.get('keys')}); no DRAM eviction happened before the tier-3 pressure"
        )
        sent = 0
        deadline = time.monotonic() + PD_SSD_PRESSURE_TIMEOUT_SECONDS
        summary = before
        while sent < PD_SSD_PRESSURE_PROMPTS and time.monotonic() < deadline:
            for _ in range(PD_SSD_PRESSURE_BATCH):
                runner.generate_greedy([_ssd_pressure_prompt(sent)], 1)
                sent += 1
            settle_until = time.monotonic() + PD_SSD_SETTLE_SECONDS
            while time.monotonic() < settle_until:
                summary = _memcache_summary(metrics_url)
                if _memcache_summary_int(summary, "evict") > evict_before:
                    break
                time.sleep(PD_SSD_POLL_SECONDS)
            if _memcache_summary_int(summary, "evict") > evict_before:
                break
        evicted = _memcache_summary_int(summary, "evict") - evict_before
        print(
            f"[kv_pool_tier3] case={case_name} after pressure prompts={sent} evict_delta={evicted} "
            f"keys={summary.get('keys')} dram_used={summary.get('dram_used')} ssd_used={summary.get('ssd_used')}",
            flush=True,
        )
        assert evicted > 0, (
            f"[kv_pool_tier3] case={case_name} no DRAM eviction after {sent} pressure prompts "
            f"(dram_tier={PD_SSD_DRAM_TIER} per node, dram_used={summary.get('dram_used')}, "
            f"keys={summary.get('keys')}); the working set never crossed the eviction watermark"
        )
        flush_deadline = time.monotonic() + PD_SSD_FLUSH_TIMEOUT_SECONDS
        while _memcache_summary_int(summary, "flush_bytes") <= flush_before and time.monotonic() < flush_deadline:
            time.sleep(PD_SSD_POLL_SECONDS)
            summary = _memcache_summary(metrics_url)
        flushed = _memcache_summary_int(summary, "flush_bytes") - flush_before
        assert flushed > 0, (
            f"[kv_pool_tier3] case={case_name} eviction happened but no SSD flush: "
            f"flush_bytes did not grow (summary={summary})"
        )
        print(
            f"[kv_pool_tier3] case={case_name} tier-3 WRITE confirmed flush_bytes_delta={flushed} "
            f"dram_used={summary.get('dram_used')} ssd_used={summary.get('ssd_used')}",
            flush=True,
        )
        # Only the prefill driver writes the pool; check its local UnderFS directory.
        underfs_deadline = time.monotonic() + PD_SSD_UNDERFS_TIMEOUT_SECONDS
        file_count, bytes_on_disk = _underfs_files(PD_SSD_ROOT)
        while time.monotonic() < underfs_deadline and (file_count <= 0 or bytes_on_disk <= 0):
            time.sleep(PD_SSD_POLL_SECONDS)
            file_count, bytes_on_disk = _underfs_files(PD_SSD_ROOT)
        assert file_count > 0 and bytes_on_disk > 0, (
            f"[kv_pool_tier3] case={case_name} the driver UnderFS directory {PD_SSD_ROOT} "
            f"has no flushed data (files={file_count}, bytes={bytes_on_disk}); "
            "only the prefill node writes the pool"
        )
        print(
            f"[kv_pool_tier3] case={case_name} UnderFS confirmed files={file_count} "
            f"bytes={bytes_on_disk} root={PD_SSD_ROOT}",
            flush=True,
        )
        # The accuracy prefix was the first block written to the pool, so LRU
        # eviction moved it to SSD. A fresh request may only hit via rewarm.
        tokenizer = AutoTokenizer.from_pretrained(resolve_model_path(PD_MODEL), trust_remote_code=True)
        prompt_ids = build_pool_accuracy_prompt(tokenizer, PD_ACCURACY_TOKENS, PD_MAX_MODEL_LEN, secret=secret)
        expected = expected_hit_token_count(len(prompt_ids), PD_BLOCK_SIZE, PD_LCM_BLOCK_SIZE)
        hits_before = snapshot_metrics(runner)
        outputs = runner.generate_greedy([prompt_ids], max_tokens=SECRET_ACC_MAX_TOKENS)
        hits_after = snapshot_metrics(runner)
        hits = assert_hit_tokens_at_least(
            hits_before,
            hits_after,
            minimum=expected,
            tag=f"{case_name} tier3-readback",
        )
        answer = extract_pool_answer(outputs[0][1])
        assert answer == secret, f"[kv_pool_tier3] case={case_name} readback answer {answer!r} != {secret}"
        after = _memcache_summary(metrics_url)
        rewarm_before = _memcache_summary_int(summary, "rewarm_bytes_total")
        rewarm_after = _memcache_summary_int(after, "rewarm_bytes_total")
        rewarm_failed = _memcache_summary_int(after, "rewarm_fail") - _memcache_summary_int(summary, "rewarm_fail")
        print(
            f"[kv_pool_tier3] case={case_name} readback hits={hits:.0f} answer={answer} "
            f"rewarm_bytes_delta={rewarm_after - rewarm_before} rewarm_fail_delta={rewarm_failed} "
            f"get_hit_dram={after.get('get_hit_dram')} get_hit_ssd={after.get('get_hit_ssd')} "
            f"ssd_used={after.get('ssd_used')}",
            flush=True,
        )
        assert rewarm_after > rewarm_before, (
            f"[kv_pool_tier3] case={case_name} readback hit {hits:.0f} tokens but rewarm_bytes_total "
            f"did not grow (before={rewarm_before}, after={rewarm_after}); the hit was not served from SSD"
        )
        assert rewarm_failed == 0, (
            f"[kv_pool_tier3] case={case_name} rewarm_fail grew by {rewarm_failed} during SSD read-back"
        )
        print(
            f"[kv_pool_tier3] case={case_name} PASS dram_tier={PD_SSD_DRAM_TIER} prompts={sent} "
            f"perf_evict={evict_before} evicted={evicted} flushed={flushed} "
            f"readback_hits={hits:.0f} answer={answer}",
            flush=True,
        )

    case = PoolABCase(
        case_name=case_name,
        # Accuracy/hit uses the natural-language prompt; perf is constructed.
        prompt_tokens=PD_ACCURACY_TOKENS,
        lcm_block_size=PD_LCM_BLOCK_SIZE,
        control_port=PD_CONTROL_PORT,
        block_size=PD_BLOCK_SIZE,
        accuracy_max_tokens=SECRET_ACC_MAX_TOKENS,
        secret=secret,
        # DSpark cold/hit generation is not bit-identical across legs.
        check_output=False,
        token_identity=False,
        perf_prompt_tokens=PD_PERF_PROMPT_TOKENS,
        perf_shared_tokens=PD_PERF_SHARED_TOKENS,
        perf_seed_block_tokens=PD_PERF_SEED_BLOCK_TOKENS,
        trim_perf_waves=True,
        pool_first=False,
        perf_wave_hits=True,
        after_perf=verify_tier3,
    )
    run_pool_ab_case(config, case)


@pytest.mark.e2e_model(PD_MODEL)
@pytest.mark.e2e_coverage(
    arch="moe",
    feature="prefix_caching,chunked_prefill,long_sequence",
    parallel="DP,TP",
    deploy="pd_disaggregation",
    hardware="A3",
    quantization="W4A8",
    graph_mode="full_decode_only",
)
@wait_until_npu_memory_free(target_free_percentage=0.8)
def test_dsv41_flash_pd_memcache_64k() -> None:
    _run_pd_case("nightly_dsv41_flash_pd_memcache_64k")


COLOCATION_LCM_BLOCK_SIZE = 128
COLOCATION_SEED_BLOCK_TOKENS = 128

# Accuracy/hit input: 64K tokens plus a 4-token tail, DP4 x TP4 colocation.
COLOCATION_PROMPT_TOKENS = 64 * 1024 + 4
# Perf input: 64K tokens per request at a 90% prefix hit. 461 of 512 pages are
# shared (59,008 = 90.04%) and every request recomputes its own 51-page tail.
COLOCATION_PERF_PROMPT_TOKENS = 64 * 1024
COLOCATION_PERF_SHARED_TOKENS = 461 * 128  # 59,008
COLOCATION_MAX_NUM_BATCHED_TOKENS = 16384
COLOCATION_MAX_MODEL_LEN = max(COLOCATION_PROMPT_TOKENS, COLOCATION_PERF_PROMPT_TOKENS) + 128
COLOCATION_REPLICAS = 4
SECRET_ACC_MAX_TOKENS = 32

MEMCACHE_ENV = {
    "meta": {"ock.mmc.log_level": "error"},
    "local": {
        "ock.mmc.log_level": "error",
        "ock.mmc.local_service.world_size": 256,
        "ock.mmc.local_service.protocol": "device_sdma",
        "ock.mmc.local_service.dram.size": "6GB",
    },
}


def _build_memcache_config() -> MemcacheKVPoolConfig:
    return MemcacheKVPoolConfig(
        meta_service_port=get_open_port(),
        config_store_port=get_open_port(),
        config=MEMCACHE_ENV,
        standalone_dram_size="96GB",  # 16 workers x 6GB
    )


@contextmanager
def _colocation_leg(use_pool: bool, case_name: str):
    with ExitStack() as stack:
        kwargs: dict[str, Any] = dict(
            data_parallel_size=4,
            tensor_parallel_size=4,
            enforce_eager=False,
            max_model_len=COLOCATION_MAX_MODEL_LEN,
            max_num_seqs=16,
            max_num_batched_tokens=COLOCATION_MAX_NUM_BATCHED_TOKENS,
            gpu_memory_utilization=0.92,
            enable_expert_parallel=True,
            quantization="ascend",
            tokenizer_mode="deepseek_v41",
            block_size=128,
            attention_config={"indexer_kv_dtype": "int8"},
            enable_prefix_caching=not use_pool,
            disable_log_stats=False,
            compilation_config={"cudagraph_mode": "FULL_DECODE_ONLY"},
            swa_bounded_replay=False,
            engram_config={"cpu_offload": True, "dp_shared_memory": True},
        )
        if use_pool:
            manager = stack.enter_context(SingleNodeMemcacheManager(_build_memcache_config(), case_name))
            stack.enter_context(patch.dict(os.environ, manager.server_envs))
            kwargs["kv_transfer_config"] = {
                "kv_connector": "AscendStoreConnector",
                "kv_role": "kv_both",
                "kv_connector_extra_config": {
                    "backend": "memcache",
                    "lookup_rpc_port": "1",
                    "use_layerwise": False,
                },
            }
        yield stack.enter_context(
            DPVllmRunner(
                DSV41_MODEL,
                dp_start_timeout=float(os.environ.get("KV_POOL_DP_START_TIMEOUT", "1800")),
                **kwargs,
            )
        )


@pytest.mark.e2e_model(DSV41_MODEL)
@pytest.mark.e2e_coverage(
    arch="moe",
    feature="prefix_caching,chunked_prefill,long_sequence",
    parallel="DP,TP,EP",
    deploy="pd_mix",
    hardware="A3",
    quantization="W4A8",
    graph_mode="full_decode_only",
)
@patch.dict(
    os.environ,
    {
        "VLLM_USE_V2_MODEL_RUNNER": "1",
        "PYTORCH_NPU_ALLOC_CONF": "expandable_segments:True",
        "HCCL_BUFFSIZE": "1024",
        "TASK_QUEUE_ENABLE": "1",
    },
)
@wait_until_npu_memory_free(target_free_percentage=0.8)
def test_dsv41_flash_memcache_colocation() -> None:
    tokenizer = AutoTokenizer.from_pretrained(resolve_model_path(DSV41_MODEL), trust_remote_code=True)
    prefix = build_pool_accuracy_prompt(tokenizer, COLOCATION_PROMPT_TOKENS, COLOCATION_MAX_MODEL_LEN, secret="7391")

    def accuracy(runner: Any) -> list[float]:
        outputs = runner.generate_greedy([prefix], max_tokens=SECRET_ACC_MAX_TOKENS)
        answer = extract_pool_answer(outputs[0][1])
        assert answer == "7391", answer
        print(f"[kv_pool_acc] secret answer={answer}", flush=True)
        return [1.0]

    def hit(runner: Any) -> dict[str, Any]:
        summary = run_pool_hit_sequence(
            runner,
            block_size=128,
            prompt_tokens=len(prefix),
            prompt_ids=prefix,
            replicas=COLOCATION_REPLICAS,
            lcm_block_size=COLOCATION_LCM_BLOCK_SIZE,
            # Pool-side reusable tokens: whole pages minus the trailing page the
            # engine never exposes.
            min_hit_tokens=expected_pool_hit_tokens(len(prefix), COLOCATION_LCM_BLOCK_SIZE),
            answer_secret="7391",
            tag="nightly-dsv41-flash-colocation",
        )
        summary["hit_outputs"] = summary["hit_outputs"][:1]
        return summary

    run_pool_ab(
        case_name="nightly_dsv41_flash_memcache_colocation",
        pool_first=True,
        build_leg=_colocation_leg,
        accuracy=accuracy,
        hit=hit,
        prompt_ids=prefix,
        token_identity=False,
        acceptance_ratio=None,
        # Perf: 64K tokens per request, both legs reuse the same 59,008-token
        # prefix (90.04%) and recompute the same unique tail. The seed ends one
        # page after the prefix so the pool's last reusable page sits at the
        # shared boundary.
        perf_prompt_tokens=COLOCATION_PERF_PROMPT_TOKENS,
        perf_shared_tokens=COLOCATION_PERF_SHARED_TOKENS,
        perf_seed_block_tokens=COLOCATION_SEED_BLOCK_TOKENS,
        perf_assert_equal_hits=True,
    )
