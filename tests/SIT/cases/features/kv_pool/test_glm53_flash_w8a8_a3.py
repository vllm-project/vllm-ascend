# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Ascend project
"""GLM-5.3-Flash W8A8 A3 KV pool case: two-node PD with the mooncake backend."""

from __future__ import annotations

import json
import os
from typing import Any

import pytest

from tests.e2e.common.multi_node.external_dp.external_dp_config import (
    ExternalDPConfigLoader,
)
from tests.e2e.common.multi_node.external_dp.pool_ab import (
    PoolABCase,
    run_pool_ab_case,
)
from tests.e2e.conftest import wait_until_npu_memory_free

GLM53_MODEL = os.environ.get("GLM53_FLASH_PD_MODEL_PATH", "Eco-Tech/GLM-5.3-Flash-w8a8")

# C8 prefill attention and recurrent states use 640-token pages on A3.
GLM53_LCM_BLOCK_SIZE = 640
# Accuracy/hit input: ~130K tokens aligned to the prefill chunk.
GLM53_PROMPT_TOKENS = 130180
GLM53_CONTROL_PORT = 19558

# Perf input: 128K per request with a 90% prefix hit. 184 whole blocks
# (117,760 = 89.8%) are shared; the seed ends one block past the prefix.
GLM53_PERF_PROMPT_TOKENS = 128 * 1024
GLM53_PERF_SHARED_TOKENS = 184 * GLM53_LCM_BLOCK_SIZE  # 117,760
GLM53_PERF_SEED_BLOCK_TOKENS = GLM53_LCM_BLOCK_SIZE

GLM53_ENV_COMMON = {
    "VLLM_SERVER_DEV_MODE": "1",  # Expose the local prefix-cache reset endpoint for the pool leg.
    "VLLM_USE_MODELSCOPE": "true",
    "VLLM_ENGINE_READY_TIMEOUT_S": "36000",
    "PYTORCH_NPU_ALLOC_CONF": "expandable_segments:True",
    "PYTHONHASHSEED": "0",
    "TORCH_EXTENSIONS_DIR": "/tmp/torch_extensions/glm53",
    "VLLM_HOST_IP": "${LOCAL_IP}",
    "ASCEND_RT_VISIBLE_DEVICES": "${VISIBLE_DEVICES}",
    "HCCL_OP_EXPANSION_MODE": "AIV",
    "HCCL_BUFFSIZE": "1024",
}

# Mooncake needs fabric memory on A3.
GLM53_MOONCAKE_ENVS = {
    "ASCEND_ENABLE_USE_FABRIC_MEM": "1",
    "ASCEND_AUTO_CONNECT": "1",
    "ASCEND_GLOBAL_RESOURCE_CONFIG": '{"fabric_memory.max_capacity": "1"}',
}

GLM53_PREFILL_ARGS = [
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
    "glm",
    "--safetensors-load-strategy",
    "prefetch",
    "--max-num-seqs",
    "32",
    "--max-model-len",
    "132096",
    # 25 x 640: aligned prefill chunks keep the cold/hit outputs identical.
    "--max-num-batched-tokens",
    "16000",
    "--trust-remote-code",
    "--quantization",
    "ascend",
    "--limit-mm-per-prompt",
    '{"image":1}',
    "--gpu-memory-utilization",
    "0.92",
    "--tool-call-parser",
    "glm47",
    "--reasoning-parser",
    "glm47",
    "--enable-auto-tool-choice",
    "--kv-cache-dtype",
    "int8",
    "--prefix-cache-retention-interval",
    "None",
    "--enforce-eager",
    "--mamba-ssm-cache-dtype",
    "bfloat16",
    "--enable-prefix-caching",
    "--additional-config",
    '{"enable_shared_expert_dp": true, "enable_fused_mc2": 0}',
]

GLM53_DECODE_ARGS = [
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
    "glm",
    "--safetensors-load-strategy",
    "prefetch",
    "--max-num-seqs",
    "40",
    "--max-model-len",
    "132096",
    "--max-num-batched-tokens",
    "240",
    "--trust-remote-code",
    "--quantization",
    "ascend",
    "--limit-mm-per-prompt",
    '{"image":1}',
    "--gpu-memory-utilization",
    "0.92",
    "--tool-call-parser",
    "glm47",
    "--reasoning-parser",
    "glm47",
    "--enable-auto-tool-choice",
    "--kv-cache-dtype",
    "int8",
    "--mamba-ssm-cache-dtype",
    "bfloat16",
    "--compilation-config",
    '{"cudagraph_mode": "FULL_DECODE_ONLY"}',
    "--enable-prefix-caching",
    "--additional-config",
    '{"multistream_overlap_shared_expert": true, '
    '"scheduler_config": {"recompute_scheduler_enable": true}, '
    '"enable_shared_expert_dp": true}',
]


def _store_connector(role: str) -> dict[str, Any]:
    """AscendStore connector with the mooncake backend; pool layerwise stays off."""
    extra: dict[str, Any] = {
        "backend": "mooncake",
        "use_layerwise": False,
        "lookup_rpc_port": "1",
    }
    if role == "kv_consumer":
        extra["enable_lookup"] = False
    return {
        "kv_connector": "AscendStoreConnector",
        "kv_role": role,
        "kv_connector_extra_config": extra,
    }


def _transfer_config(role: str, kv_port: str) -> str:
    """Keep the P->D layerwise push connector plus the mooncake pool store."""
    return json.dumps(
        {
            "kv_connector": "MultiConnector",
            "kv_role": role,
            "engine_id": "0" if role == "kv_producer" else "1",
            "kv_connector_extra_config": {
                "connectors": [
                    {
                        "kv_connector": "MooncakeConnectorV2",
                        "kv_role": role,
                        "kv_port": kv_port,
                        "kv_connector_extra_config": {"use_layerwise": True},
                    },
                    _store_connector(role),
                ]
            },
        }
    )


def _config_mapping() -> dict[str, Any]:
    """Two-node PD: node 0 prefill (DP2 x CP8), node 1 decode (DP8 x TP2)."""
    hosts = os.environ.get("KV_POOL_CLUSTER_HOSTS", "")
    cluster_hosts = [host for host in hosts.split(",") if host] or None
    envs = {**GLM53_ENV_COMMON, **GLM53_MOONCAKE_ENVS}
    return {
        "test_name": "GLM53-Flash-PD-Mooncake-KVPool",
        "model": GLM53_MODEL,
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
                "port_start": 9081,
                "dp_rpc_port": 12325,
                "dp_size": 2,
                "dp_size_local": 2,
                "dp_rank_start": 0,
                "tp_size": 1,
                "cp_size": 8,
                "dp_address": "${NODE_0_IP}",
            },
            {
                "node_index": 1,
                "port_start": 9900,
                "dp_rpc_port": 12325,
                "dp_size": 8,
                "dp_size_local": 8,
                "dp_rank_start": 0,
                "tp_size": 2,
                "cp_size": 1,
                "dp_address": "${NODE_1_IP}",
            },
        ],
        "kv_pool": {
            "type": "mooncake",
            "master_port": 5007,
            "metrics_port": 8007,
            "config": {
                "metadata_server": "P2PHANDSHAKE",
                "protocol": "ascend",
                "global_segment_size": "16GB",
            },
        },
        "templates": [
            {
                "node_index": 0,
                "envs": dict(envs),
                "server_cmd_template": [
                    *GLM53_PREFILL_ARGS,
                    "--kv-transfer-config",
                    _transfer_config("kv_producer", "26680"),
                ],
            },
            {
                "node_index": 1,
                "envs": dict(envs),
                "server_cmd_template": [
                    *GLM53_DECODE_ARGS,
                    "--kv-transfer-config",
                    _transfer_config("kv_consumer", "26580"),
                ],
            },
        ],
        "benchmarks": {},
    }


@pytest.mark.e2e_model(GLM53_MODEL)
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
def test_glm53_flash_pd_mooncake_128k() -> None:
    config = ExternalDPConfigLoader.from_mapping(_config_mapping())
    case = PoolABCase(
        case_name="nightly_glm53_flash_pd_mooncake_128k",
        # Accuracy/hit uses the natural-language prompt; perf is constructed.
        prompt_tokens=GLM53_PROMPT_TOKENS,
        lcm_block_size=GLM53_LCM_BLOCK_SIZE,
        control_port=GLM53_CONTROL_PORT,
        # Hybrid checkpoints exist only at block boundaries, so gate the floor.
        hit_lower_bound=True,
        reset_pool_leg_local_cache=True,
        # H3 is exempt; accuracy, hit and perf gates stay on.
        check_output=False,
        token_identity=False,
        perf_prompt_tokens=GLM53_PERF_PROMPT_TOKENS,
        perf_shared_tokens=GLM53_PERF_SHARED_TOKENS,
        perf_seed_block_tokens=GLM53_PERF_SEED_BLOCK_TOKENS,
        # Trim the highest and lowest per-wave throughput before averaging.
        trim_perf_waves=True,
    )
    run_pool_ab_case(config, case)
