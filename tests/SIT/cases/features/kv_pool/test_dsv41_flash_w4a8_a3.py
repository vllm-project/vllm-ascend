# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Ascend project
"""DSV4.1-Flash A3 KV pool cases: two-node PD and single-node DP4 x TP4 colocation."""

from __future__ import annotations

import json
import os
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
    build_pool_accuracy_prompt,
    expected_pool_hit_tokens,
    extract_pool_answer,
    resolve_model_path,
    run_pool_ab,
    run_pool_hit_sequence,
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
# A memcache and a mooncake variant run as separate CI jobs; keep their
# control ports distinct so a local two-case run does not collide.
PD_CONTROL_PORTS = {"memcache": 19555, "mooncake": 19556}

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

# Mooncake needs fabric memory on A3; memcache runs without it.
PD_MOONCAKE_ENVS = {
    "ASCEND_ENABLE_USE_FABRIC_MEM": "1",
    "ASCEND_AUTO_CONNECT": "1",
    "ASCEND_GLOBAL_RESOURCE_CONFIG": '{"fabric_memory.max_capacity": "1"}',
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


def _store_connector(backend: str, role: str, *, use_layerwise: bool) -> dict[str, Any]:
    """AscendStore connector; only the backend name and lookup RPC port differ."""
    extra_config: dict[str, Any] = {
        "backend": backend,
        "lookup_rpc_port": "1" if backend == "mooncake" else "0",
        "use_layerwise": use_layerwise,
    }
    if role == "kv_consumer":
        extra_config["enable_lookup"] = False
    return {
        "kv_connector": "AscendStoreConnector",
        "kv_role": role,
        "kv_connector_extra_config": extra_config,
    }


def _transfer_config(backend: str, role: str, kv_port: str, *, store_layerwise: bool) -> str:
    """Keep the P->D layerwise push connector plus the pool store connector."""
    handoff = {
        "kv_connector": "MooncakeConnectorV2",
        "kv_role": role,
        "kv_port": kv_port,
        "kv_connector_extra_config": {"use_layerwise": True},
    }
    return json.dumps(
        {
            "kv_connector": "MultiConnector",
            "kv_role": role,
            "engine_id": "0" if role == "kv_producer" else "1",
            "kv_connector_extra_config": {
                "connectors": [
                    handoff,
                    _store_connector(backend, role, use_layerwise=store_layerwise),
                ]
            },
        }
    )


def _pd_commands(backend: str) -> tuple[list[str], list[str]]:
    # The mooncake pool runs with layerwise storage off; memcache keeps the
    # layerwise producer used by the validated memcache case.
    store_layerwise = backend != "mooncake"
    prefill = [
        *PD_PREFILL_ARGS,
        "--kv-transfer-config",
        _transfer_config(backend, "kv_producer", "30000", store_layerwise=store_layerwise),
    ]
    decode = [
        *PD_DECODE_ARGS,
        "--kv-transfer-config",
        _transfer_config(backend, "kv_consumer", "31100", store_layerwise=False),
    ]
    return prefill, decode


def _pd_kv_pool(backend: str) -> dict[str, Any]:
    if backend == "mooncake":
        return {
            "type": "mooncake",
            "master_port": 5007,
            "metrics_port": 8007,
            "config": {
                "metadata_server": "P2PHANDSHAKE",
                "protocol": "ascend",
                "global_segment_size": "8GB",
            },
        }
    return {
        "type": "memcache",
        "meta_service_port": 5007,
        "config_store_port": 6007,
        "standalone_dram_size": "20GB",
        "config": {
            "meta": {"ock.mmc.log_level": "error"},
            "local": {
                "ock.mmc.log_level": "error",
                "ock.mmc.local_service.world_size": 256,
                "ock.mmc.local_service.protocol": "device_sdma",
                "ock.mmc.local_service.dram.size": "0GB",
                "ock.mmc.local_service.max.dram.size": "1024GB",
            },
        },
    }


def _pd_config_mapping(backend: str = "memcache") -> dict[str, Any]:
    """Two-node PD deployment: node 0 prefill (DP2 x TP2 x CP4), node 1 decode (DP8 x TP2).

    The memcache and mooncake variants share every flag and only differ in the
    pool block, the AscendStore backend name, the lookup RPC port and the
    fabric-memory envs mooncake requires.
    """
    hosts = os.environ.get("KV_POOL_CLUSTER_HOSTS", "")
    cluster_hosts = [host for host in hosts.split(",") if host] or None
    extra_envs = PD_MOONCAKE_ENVS if backend == "mooncake" else {}
    prefill_envs = {
        **PD_ENV_COMMON,
        **extra_envs,
        "HCCL_BUFFSIZE": "1024",
        "HCCL_OP_EXPANSION_MODE": "AIV",
    }
    decode_envs = {**PD_ENV_COMMON, **extra_envs, "HCCL_BUFFSIZE": "4096"}
    prefill_cmd, decode_cmd = _pd_commands(backend)
    return {
        "test_name": f"DSv41-Flash-PD-{backend.title()}-KVPool",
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
                "dp_address": "${NODE_1_IP}",
            },
        ],
        "kv_pool": _pd_kv_pool(backend),
        "templates": [
            {"node_index": 0, "envs": prefill_envs, "server_cmd_template": prefill_cmd},
            {"node_index": 1, "envs": decode_envs, "server_cmd_template": decode_cmd},
        ],
        "benchmarks": {},
    }


def _run_pd_case(backend: str, case_name: str) -> None:
    config = ExternalDPConfigLoader.from_mapping(_pd_config_mapping(backend))
    case = PoolABCase(
        case_name=case_name,
        # Accuracy/hit uses the natural-language prompt; perf is constructed.
        prompt_tokens=PD_ACCURACY_TOKENS,
        lcm_block_size=PD_LCM_BLOCK_SIZE,
        control_port=PD_CONTROL_PORTS[backend],
        block_size=PD_BLOCK_SIZE,
        accuracy_max_tokens=SECRET_ACC_MAX_TOKENS,
        # DSpark cold/hit generation is not bit-identical across legs.
        check_output=False,
        token_identity=False,
        perf_prompt_tokens=PD_PERF_PROMPT_TOKENS,
        perf_shared_tokens=PD_PERF_SHARED_TOKENS,
        perf_seed_block_tokens=PD_PERF_SEED_BLOCK_TOKENS,
        # The pool leg drops its local prefill blocks before every measured request.
        reset_pool_leg_local_cache=True,
        trim_perf_waves=True,
        # Diagnostic order: start the no-pool control leg first so an engine
        # that cannot come up without the pool is isolated from pool failures.
        pool_first=False,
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
    _run_pd_case("memcache", "nightly_dsv41_flash_pd_memcache_64k")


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
def test_dsv41_flash_pd_mooncake_64k() -> None:
    _run_pd_case("mooncake", "nightly_dsv41_flash_pd_mooncake_64k")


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
