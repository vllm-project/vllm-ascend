# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Ascend project
"""DeepSeek-V4-Flash-0731 W8A8 A3 KV pool cases: single-node DP4 colocation and two-node PD."""

from __future__ import annotations

import json
import os
from contextlib import ExitStack, contextmanager
from typing import Any
from unittest.mock import patch

import pytest
from transformers import AutoTokenizer
from vllm.utils.network_utils import get_open_port

from tests.e2e.common.kv_pool.config import MooncakeKVPoolConfig
from tests.e2e.common.multi_node.external_dp.external_dp_config import (
    ExternalDPConfigLoader,
)
from tests.e2e.common.multi_node.external_dp.pool_ab import (
    PoolABCase,
    run_pool_ab_case,
)
from tests.e2e.common.single_node.kv_pool_runtime import SingleNodeMooncakeManager
from tests.e2e.conftest import DPVllmRunner, wait_until_npu_memory_free
from tests.e2e.pull_request.kv_pool_watch import (
    build_pool_accuracy_prompt,
    extract_pool_answer,
    resolve_model_path,
    run_pool_ab,
    run_pool_hit_sequence,
)

DSV4_0731_MODEL = os.environ.get("DEEPSEEK_V4_0731_MODEL_PATH", "Eco-Tech/DeepSeek-V4-Flash-0731-w8a8")

DSV4_LCM_BLOCK_SIZE = 16384
DSV4_BLOCK_SIZE = 32
# Accuracy/hit input: eight whole lcm blocks plus a 4-token tail.
DSV4_PROMPT_TOKENS = 8 * DSV4_LCM_BLOCK_SIZE + 4  # 131,076
# Perf input: the pre-hit prefix is 64K (four whole lcm blocks) and every
# request keeps a unique 7,281-token tail, so 90% of the 72,817-token prompt is
# reused. Single-node cases may stay at 64K; only the two-node cases need 128K.
DSV4_PERF_SHARED_TOKENS = 64 * 1024  # 65,536
DSV4_PERF_PROMPT_TOKENS = DSV4_PERF_SHARED_TOKENS + DSV4_PERF_SHARED_TOKENS // 9
DSV4_PERF_SEED_BLOCK_TOKENS = DSV4_BLOCK_SIZE
DSV4_MAX_MODEL_LEN = max(DSV4_PROMPT_TOKENS, DSV4_PERF_PROMPT_TOKENS) + 128
DSV4_MAX_NUM_BATCHED_TOKENS = 16384
DSV4_REPLICAS = 4
SECRET_ACC_MAX_TOKENS = 128

MOONCAKE_CONFIG = {
    "metadata_server": "P2PHANDSHAKE",
    "protocol": "ascend",
    "device_name": "",
    "global_segment_size": "16GB",
    "preferred_segment": False,
    "prefer_alloc_in_same_node": True,
    "enable_ssd_offload": False,
    "tenant_id": "default",
}

MOONCAKE_ENVS = {
    "VLLM_USE_V2_MODEL_RUNNER": "1",
    "VLLM_WORKER_MULTIPROC_METHOD": "spawn",
    "HCCL_BUFFSIZE": "1024",
    "PYTORCH_NPU_ALLOC_CONF": "expandable_segments:True",
    "ASCEND_GLOBAL_RESOURCE_CONFIG": '{"fabric_memory.max_capacity": "1"}',
    "ASCEND_ENABLE_USE_FABRIC_MEM": "1",
    "ASCEND_AUTO_CONNECT": "1",
}


def _build_mooncake_config() -> MooncakeKVPoolConfig:
    return MooncakeKVPoolConfig(
        config=dict(MOONCAKE_CONFIG),
        master_port=get_open_port(),
        metrics_port=get_open_port(),
    )


@contextmanager
def _dp4_leg(use_pool: bool, case_name: str):
    with ExitStack() as stack:
        kwargs: dict[str, Any] = dict(
            data_parallel_size=4,
            tensor_parallel_size=4,
            distributed_executor_backend="mp",
            enforce_eager=False,
            max_model_len=DSV4_MAX_MODEL_LEN,
            max_num_seqs=32,
            max_num_batched_tokens=DSV4_MAX_NUM_BATCHED_TOKENS,
            gpu_memory_utilization=0.94,
            enable_expert_parallel=True,
            quantization="ascend",
            tokenizer_mode="deepseek_v4",
            block_size=DSV4_BLOCK_SIZE,
            attention_config={"indexer_kv_dtype": "int8"},
            # A leg keeps the pool only; B leg serves the same prefix locally.
            enable_prefix_caching=not use_pool,
            disable_log_stats=False,
            compilation_config={"cudagraph_mode": "FULL_DECODE_ONLY"},
        )
        if use_pool:
            manager = stack.enter_context(SingleNodeMooncakeManager(_build_mooncake_config(), case_name))
            stack.enter_context(patch.dict(os.environ, manager.server_envs))
            kwargs["kv_transfer_config"] = {
                "kv_connector": "AscendStoreConnector",
                "kv_role": "kv_both",
                "kv_connector_extra_config": {
                    "backend": "mooncake",
                    "lookup_rpc_port": "1",
                    "use_layerwise": False,
                },
            }
        yield stack.enter_context(
            DPVllmRunner(
                DSV4_0731_MODEL,
                dp_start_timeout=float(os.environ.get("KV_POOL_DP_START_TIMEOUT", "900")),
                **kwargs,
            )
        )


@pytest.mark.e2e_model(DSV4_0731_MODEL)
@pytest.mark.e2e_coverage(
    arch="moe",
    feature="prefix_caching,chunked_prefill,mixed_lengths",
    parallel="DP,TP,EP",
    deploy="pd_mix",
    hardware="A3",
    quantization="W8A8",
    graph_mode="full_decode_only",
)
@patch.dict(os.environ, MOONCAKE_ENVS)
@wait_until_npu_memory_free(target_free_percentage=0.8)
def test_dsv4_flash_0731_mooncake_dp4_colocation() -> None:
    tokenizer = AutoTokenizer.from_pretrained(resolve_model_path(DSV4_0731_MODEL), trust_remote_code=True)
    prefix = build_pool_accuracy_prompt(tokenizer, DSV4_PROMPT_TOKENS, DSV4_MAX_MODEL_LEN, secret="7391")

    def accuracy(runner: Any) -> list[float]:
        prompts = [prefix] * DSV4_REPLICAS
        outputs = runner.generate_greedy(prompts, max_tokens=SECRET_ACC_MAX_TOKENS)
        assert len(outputs) == len(prompts)
        answers = [extract_pool_answer(text) for _, text in outputs]
        expected = ["7391"] * DSV4_REPLICAS
        assert answers == expected, answers
        print(f"[kv_pool_acc] secret answers={answers}", flush=True)
        return [1.0]

    def hit(runner: Any) -> dict[str, Any]:
        summary = run_pool_hit_sequence(
            runner,
            block_size=DSV4_BLOCK_SIZE,
            prompt_tokens=len(prefix),
            prompt_ids=prefix,
            replicas=DSV4_REPLICAS,
            lcm_block_size=DSV4_LCM_BLOCK_SIZE,
            max_tokens=SECRET_ACC_MAX_TOKENS,
            check_output=False,
            answer_secret="7391",
            tag="nightly-dsv4-flash-0731-dp4-mooncake",
        )
        summary["hit_outputs"] = summary["hit_outputs"][:1]
        return summary

    run_pool_ab(
        case_name="nightly_dsv4_flash_0731_mooncake_dp4_colocation",
        pool_first=True,
        build_leg=_dp4_leg,
        accuracy=accuracy,
        hit=hit,
        prompt_ids=prefix,
        token_identity=False,
        max_tokens=SECRET_ACC_MAX_TOKENS,
        acceptance_ratio=None,
        # Perf: 72,817 tokens per request with a 64K shared prefix (90.0%) and a
        # unique tail. The seed ends one cache page after the prefix so the
        # pool's last reusable block sits at the shared boundary.
        perf_prompt_tokens=DSV4_PERF_PROMPT_TOKENS,
        perf_shared_tokens=DSV4_PERF_SHARED_TOKENS,
        perf_seed_block_tokens=DSV4_PERF_SEED_BLOCK_TOKENS,
        perf_assert_equal_hits=True,
    )


# ---------------------------------------------------------------------------
# Two-node disaggregated PD following the A3 1P1D recipe: node 0 prefill
# (DP2 x TP1 x PCP8), node 1 decode (DP16 x TP1).
# ---------------------------------------------------------------------------
PD_LCM_BLOCK_SIZE = 16384
# Accuracy/hit input: four whole lcm pages plus a 4-token tail.
PD_ACCURACY_TOKENS = 4 * PD_LCM_BLOCK_SIZE + 4  # 65,540
# Perf input: the pool stores whole lcm pages only, so the shared prefix is
# four pages and the unique tail stays inside the fifth, which the store skips.
# 65,536 of 72,817 tokens (90.0%) are reused and both legs recompute the same
# 7,281-token tail.
PD_PERF_SHARED_TOKENS = 4 * PD_LCM_BLOCK_SIZE  # 65,536
PD_PERF_PROMPT_TOKENS = PD_PERF_SHARED_TOKENS + PD_PERF_SHARED_TOKENS // 9  # 72,817
PD_PERF_SEED_BLOCK_TOKENS = DSV4_BLOCK_SIZE  # 32
PD_MAX_MODEL_LEN = max(PD_ACCURACY_TOKENS, PD_PERF_PROMPT_TOKENS) + 128  # 72,945
# Control port for the PD A/B driver.
PD_CONTROL_PORT = 19555
# Layout from the A3 1P1D recipe. The hybrid P->D connector must be configured
# with the same DP/TP numbers as the launcher mapping below.
PD_PREFILL_DP = 2
PD_PREFILL_TP = 1
PD_PREFILL_PCP = 8
PD_DECODE_DP = 16
PD_DECODE_TP = 1

PD_ENV_COMMON = {
    "VLLM_USE_V2_MODEL_RUNNER": "1",
    "VLLM_USE_MODELSCOPE": "true",
    "VLLM_ENGINE_READY_TIMEOUT_S": "36000",
    "PYTORCH_NPU_ALLOC_CONF": "expandable_segments:True",
    "PYTHONHASHSEED": "0",
    "VLLM_HOST_IP": "${LOCAL_IP}",
    "ASCEND_RT_VISIBLE_DEVICES": "${VISIBLE_DEVICES}",
}

# Environment from the A3 1P1D recipe.
PD_ENVS = {
    "VLLM_RPC_TIMEOUT": "3600000",
    "VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS": "30000",
    "HCCL_EXEC_TIMEOUT": "3600",
    "HCCL_CONNECT_TIMEOUT": "120",
    "OMP_PROC_BIND": "false",
    "OMP_NUM_THREADS": "10",
    "TASK_QUEUE_ENABLE": "1",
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
    "--enable-expert-parallel",
    "--seed",
    "1024",
    "--served-model-name",
    "dsv4",
    "--max-model-len",
    str(PD_MAX_MODEL_LEN),
    # Keep prefill chunks on the pool page boundary: the store saves whole lcm
    # pages, and matching chunk boundaries keeps the cold and pool-hit runs
    # computing the same pages.
    "--max-num-batched-tokens",
    str(PD_LCM_BLOCK_SIZE),
    "--max-num-seqs",
    "16",
    "--no-disable-hybrid-kv-cache-manager",
    # A (pool) leg keeps the local prefix cache off; the B leg swaps this for
    # --enable-prefix-caching so it serves the shared prefix from local cache.
    "--no-enable-prefix-caching",
    "--model-loader-extra-config",
    '{"enable_multithread_load": true, "num_threads": 128}',
    "--trust-remote-code",
    "--block-size",
    "32",
    "--attention-config.indexer_kv_dtype",
    "int8",
    "--tokenizer-mode",
    "deepseek_v4",
    "--tool-call-parser",
    "deepseek_v4",
    "--enable-auto-tool-choice",
    "--reasoning-parser",
    "deepseek_v4",
    "--gpu-memory-utilization",
    "0.94",
    "--quantization",
    "ascend",
    "--enforce-eager",
]

# Prefill extras from the A3 1P1D recipe: PCP8, DSpark speculation and fused
# MC2. ${PCP_SIZE} comes from the node mapping.
PD_PREFILL_EXTRA_ARGS = [
    "--prefill-context-parallel-size",
    "${PCP_SIZE}",
    "--speculative-config",
    '{"num_speculative_tokens": 5, "method": "dspark", "enforce_eager": true}',
    "--additional-config",
    '{"enable_cpu_binding": true, "enable_fused_mc2": 0}',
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
    "--enable-expert-parallel",
    "--seed",
    "1024",
    "--served-model-name",
    "dsv4",
    "--max-model-len",
    str(PD_MAX_MODEL_LEN),
    # This case keeps its own budget instead of the recipe's 480/60. With
    # DSpark enabled the scheduler caps a step at 128 tokens, so fewer
    # sequences are scheduled per step; revisit if perf regresses.
    "--max-num-batched-tokens",
    "128",
    "--max-num-seqs",
    "32",
    "--async-scheduling",
    "--block-size",
    "32",
    "--attention-config.indexer_kv_dtype",
    "int8",
    "--no-disable-hybrid-kv-cache-manager",
    "--no-enable-prefix-caching",
    "--trust-remote-code",
    "--tokenizer-mode",
    "deepseek_v4",
    "--model-loader-extra-config",
    '{"enable_multithread_load": true, "num_threads": 128}',
    "--tool-call-parser",
    "deepseek_v4",
    "--enable-auto-tool-choice",
    "--reasoning-parser",
    "deepseek_v4",
    "--gpu-memory-utilization",
    "0.95",
    "--quantization",
    "ascend",
    "--compilation-config",
    '{"cudagraph_mode": "FULL_DECODE_ONLY"}',
]

# Decode extras from the A3 1P1D recipe: DSpark speculation and the A3 decoder
# config.
PD_DECODE_EXTRA_ARGS = [
    "--speculative-config",
    '{"num_speculative_tokens": 5, "method": "dspark"}',
    "--additional-config",
    '{"ascend_compilation_config": {"enable_npugraph_ex": true, "enable_static_kernel": false}, '
    '"enable_cpu_binding": true, "multistream_overlap_shared_expert": true, '
    '"scheduler_config": {"recompute_scheduler_enable": true}}',
]


def _store_connector(role: str, *, use_layerwise: bool) -> dict[str, Any]:
    """AscendStore connector backed by the Memcache pool."""
    extra: dict[str, Any] = {
        "backend": "memcache",
        "lookup_rpc_port": "0",
        "use_layerwise": use_layerwise,
    }
    if role == "kv_consumer":
        extra["enable_lookup"] = False
    return {
        "kv_connector": "AscendStoreConnector",
        "kv_role": role,
        "kv_connector_extra_config": extra,
    }


def _transfer_config(role: str, kv_port: str, *, store_layerwise: bool) -> str:
    """Keep the P->D handoff connector plus the pool store connector.

    The A3 1P1D recipe hands off through MooncakeHybridConnector, which needs the
    global Prefill and Decode DP/TP sizes.
    """
    handoff = {
        "kv_connector": "MooncakeHybridConnector",
        "kv_role": role,
        "kv_port": kv_port,
        "kv_connector_extra_config": {
            "prefill": {"dp_size": PD_PREFILL_DP, "tp_size": PD_PREFILL_TP},
            "decode": {"dp_size": PD_DECODE_DP, "tp_size": PD_DECODE_TP},
        },
    }
    transfer: dict[str, Any] = {
        "kv_connector": "MultiConnector",
        "kv_role": role,
        "kv_port": kv_port,
        "kv_load_failure_policy": "fail",
        "kv_connector_extra_config": {
            "connectors": [
                handoff,
                _store_connector(role, use_layerwise=store_layerwise),
            ]
        },
    }
    return json.dumps(transfer)


def _pd_commands() -> tuple[list[str], list[str]]:
    # The A3 1P1D KV pool recipe keeps the store in whole-block mode. A
    # layerwise store starts its transfer threads during engine startup, which
    # calls store.init() before the pool is ready and stalls prefill.
    store_layerwise = False
    prefill = [
        *PD_PREFILL_ARGS,
        *PD_PREFILL_EXTRA_ARGS,
        "--kv-transfer-config",
        _transfer_config("kv_producer", "30000", store_layerwise=store_layerwise),
    ]
    decode = [
        *PD_DECODE_ARGS,
        *PD_DECODE_EXTRA_ARGS,
        "--kv-transfer-config",
        _transfer_config("kv_consumer", "30100", store_layerwise=False),
    ]
    return prefill, decode


def _pd_kv_pool() -> dict[str, Any]:
    return {
        "type": "memcache",
        "meta_service_port": 5007,
        "config_store_port": 6007,
        "config": {
            "meta": {"ock.mmc.log_level": "info"},
            "local": {
                "ock.mmc.log_level": "info",
                "ock.mmc.local_service.world_size": 256,
                "ock.mmc.local_service.protocol": "device_sdma",
                "ock.mmc.local_service.dram.size": "0GB",
                "ock.mmc.local_service.max.dram.size": "1024GB",
                "ock.mmc.local_service.storage.enabled": False,
            },
        },
    }


def _pd_config_mapping() -> dict[str, Any]:
    """Two-node PD following the A3 1P1D Memcache recipe.

    Prefill DP2 x TP1 x PCP8, decode DP16 x TP1, hybrid P->D handoff,
    whole-block pool storage and the non-layerwise proxy.
    """
    hosts = os.environ.get("KV_POOL_CLUSTER_HOSTS", "")
    cluster_hosts = [host for host in hosts.split(",") if host] or None
    prefill_envs = {
        **PD_ENV_COMMON,
        **PD_ENVS,
        # The A3 recipe uses 1800 on prefill and 2400 on decode.
        "HCCL_BUFFSIZE": "1800",
        "HCCL_OP_EXPANSION_MODE": "AIV",
    }
    decode_envs = {
        **PD_ENV_COMMON,
        **PD_ENVS,
        "HCCL_BUFFSIZE": "2400",
    }
    prefill_cmd, decode_cmd = _pd_commands()
    mapping = {
        "test_name": "DSV4-Flash-0731-PD-Memcache-KVPool",
        "model": DSV4_0731_MODEL,
        "num_nodes": 2,
        "npu_per_node": 16,
        "cluster_hosts": cluster_hosts,
        "routing": {
            "type": "disaggregated_prefill",
            # The hybrid handoff is not layerwise push, so it uses the plain proxy.
            "proxy_script": "examples/disaggregated_prefill_v1/load_balance_proxy_server_example.py",
            "groups": {"prefiller": [0], "decoder": [1]},
        },
        "config": [
            {
                "node_index": 0,
                "port_start": 7100,
                "dp_rpc_port": 12321,
                "dp_size": PD_PREFILL_DP,
                "dp_size_local": PD_PREFILL_DP,
                "dp_rank_start": 0,
                "tp_size": PD_PREFILL_TP,
                "pcp_size": PD_PREFILL_PCP,
                "dp_address": "${NODE_0_IP}",
            },
            {
                "node_index": 1,
                "port_start": 7100,
                "dp_rpc_port": 12321,
                "dp_size": PD_DECODE_DP,
                "dp_size_local": PD_DECODE_DP,
                "dp_rank_start": 0,
                "tp_size": PD_DECODE_TP,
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
    # TEMPORARY CI diagnostics: remove before submitting. Print the complete
    # launch payload on every node so a queued CI run is diagnosable from the
    # uploaded logs alone.
    print(f"[kv_pool_diag] mapping:\n{json.dumps(mapping, indent=2, default=str)}", flush=True)
    return mapping


def _run_pd_case(case_name: str) -> None:
    config = ExternalDPConfigLoader.from_mapping(_pd_config_mapping())
    case = PoolABCase(
        case_name=case_name,
        # Accuracy/hit uses the natural-language prompt; perf is constructed.
        prompt_tokens=PD_ACCURACY_TOKENS,
        lcm_block_size=PD_LCM_BLOCK_SIZE,
        control_port=PD_CONTROL_PORT,
        block_size=DSV4_BLOCK_SIZE,
        accuracy_max_tokens=SECRET_ACC_MAX_TOKENS,
        token_identity=False,
        perf_prompt_tokens=PD_PERF_PROMPT_TOKENS,
        perf_shared_tokens=PD_PERF_SHARED_TOKENS,
        perf_seed_block_tokens=PD_PERF_SEED_BLOCK_TOKENS,
        # Trim the highest and lowest per-wave throughput before averaging.
        trim_perf_waves=True,
    )
    run_pool_ab_case(config, case)


@pytest.mark.e2e_model(DSV4_0731_MODEL)
@pytest.mark.e2e_coverage(
    arch="moe",
    feature="prefix_caching,chunked_prefill,long_sequence",
    parallel="DP,TP,PCP",
    deploy="pd_disaggregation",
    hardware="A3",
    quantization="W8A8",
    graph_mode="full_decode_only",
)
@wait_until_npu_memory_free(target_free_percentage=0.8)
def test_dsv4_flash_0731_pd_memcache_64k() -> None:
    _run_pd_case("nightly_dsv4_flash_0731_pd_memcache_64k")
