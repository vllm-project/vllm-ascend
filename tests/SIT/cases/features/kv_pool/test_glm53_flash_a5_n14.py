# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Ascend project
"""A5 N14: GLM-5.3-Flash TP8 single-node mooncake pool, 130K prefix watch.

Single-node A5 (8x Ascend950DT). The out-of-frame UB CLOS plane is not wired
on this pod, so HIXL is pinned to the in-board full mesh with
``comm_resource_config.link_priority=PEER2PEER`` (same recipe as N10). TP8 is
an 8-rank group and therefore does not enter the HCCL 4/2-rank Concur path.

Coverage: GLM-5.3-Flash hybrid Mamba, 130K natural-language prompt and the
pool hit sequence (R1 cold write -> R2/R3 repeat hits -> R4 disjoint miss),
with the local prefix cache off so every hit is an external pool hit.

Scope: mooncake only. The original memcache variant (``device_uboe``) cannot
start on this runner (no ``/etc/hccn.conf`` and the memcache 1.5.0 HYBM init
hangs on HDK 25.6), and the SSD tier is intentionally left out of this
nightly scope.
"""

from __future__ import annotations

import os
from contextlib import ExitStack, contextmanager
from typing import Any
from unittest.mock import patch

import pytest
from transformers import AutoTokenizer
from vllm.utils.network_utils import get_open_port

from tests.e2e.common.kv_pool.config import MooncakeKVPoolConfig
from tests.e2e.common.single_node.kv_pool_runtime import SingleNodeMooncakeManager
from tests.e2e.conftest import VllmRunner, wait_until_npu_memory_free
from tests.e2e.pull_request.kv_pool_watch import (
    build_pool_accuracy_prompt,
    extract_pool_answer,
    resolve_model_path,
    run_pool_hit_sequence,
)

MODEL = os.environ.get(
    "GLM_5_3_FLASH_MODEL_PATH",
    "Eco-Tech/GLM-5.3-Flash-W8A8-MXFP8",
)

TENSOR_PARALLEL_SIZE = 8
POOL_BLOCK_SIZE = 128
POOL_LCM_BLOCK_SIZE = 128
POOL_PROMPT_TOKENS = 130 * 1024
POOL_MAX_MODEL_LEN = POOL_PROMPT_TOKENS + 256
POOL_BATCHED_TOKENS = 4096
MIN_POOL_HIT_TOKENS = POOL_BLOCK_SIZE
CASE_NAME = "a5_glm53_flash_tp8_mooncake_130k"

POOL_ENV = {
    "VLLM_WORKER_MULTIPROC_METHOD": "spawn",
    "PYTHONHASHSEED": "0",
    # Single-node A5 pod: no usable out-of-frame CLOS plane.
    "ASCEND_GLOBAL_RESOURCE_CONFIG": '{"comm_resource_config.link_priority":"PEER2PEER"}',
    "ASCEND_LOCAL_COMM_RES": '{"version":"1.3"}',
    "HCCL_OP_EXPANSION_MODE": "CCU_SCHED",
    "HCCL_BUFFSIZE": "1600",
    "HCCL_CONNECT_TIMEOUT": "1200",
    "HCCL_EXEC_TIMEOUT": "2040",
    "VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS": "3000",
    "OMP_PROC_BIND": "false",
    "OMP_NUM_THREADS": "10",
    "PYTORCH_NPU_ALLOC_CONF": "expandable_segments:True",
}

POOL_KV_TRANSFER_CONFIG = {
    "kv_connector": "AscendStoreConnector",
    "kv_role": "kv_both",
    "kv_connector_extra_config": {
        "backend": "mooncake",
        "lookup_rpc_port": "1",
        "use_layerwise": False,
    },
}


def _build_mooncake_config() -> MooncakeKVPoolConfig:
    return MooncakeKVPoolConfig(
        master_port=get_open_port(),
        metrics_port=get_open_port(),
        config={
            "metadata_server": "P2PHANDSHAKE",
            "protocol": "ascend",
            "device_name": "",
            # Hold the 130K working set in DRAM without eviction.
            "global_segment_size": os.environ.get("A5_MOONCAKE_DRAM_TIER", "16GB"),
            "local_buffer_size": "1GB",
            "preferred_segment": False,
            "prefer_alloc_in_same_node": True,
            "enable_ssd_offload": False,
        },
    )


@contextmanager
def _pool_runner(case_name: str):
    with ExitStack() as stack:
        kwargs: dict[str, Any] = dict(
            tensor_parallel_size=TENSOR_PARALLEL_SIZE,
            dtype="bfloat16",
            distributed_executor_backend="mp",
            max_model_len=POOL_MAX_MODEL_LEN,
            max_num_seqs=32,
            max_num_batched_tokens=POOL_BATCHED_TOKENS,
            gpu_memory_utilization=0.85,
            quantization="ascend",
            # The pool connector is the only external cache; keep the scheduler
            # local prefix cache off so every R2/R3 hit is a pool hit.
            enable_prefix_caching=False,
            enable_chunked_prefill=True,
            async_scheduling=True,
            enforce_eager=True,
            disable_log_stats=False,
            seed=1024,
        )
        manager = stack.enter_context(SingleNodeMooncakeManager(_build_mooncake_config(), case_name))
        stack.enter_context(patch.dict(os.environ, manager.server_envs))
        kwargs["kv_transfer_config"] = POOL_KV_TRANSFER_CONFIG
        yield stack.enter_context(VllmRunner(MODEL, **kwargs))


@pytest.mark.e2e_model(MODEL)
@pytest.mark.e2e_coverage(
    arch="moe",
    feature="prefix_caching,hybrid_mamba,long_sequence",
    parallel="TP",
    deploy="pd_mix",
    hardware="A5",
    quantization="W8A8",
    graph_mode="eager",
)
@patch.dict(os.environ, POOL_ENV)
@wait_until_npu_memory_free(target_free_percentage=0.8)
def test_glm53_flash_a5_mooncake_130k() -> None:
    tokenizer = AutoTokenizer.from_pretrained(resolve_model_path(MODEL), trust_remote_code=True)
    prompt_ids = build_pool_accuracy_prompt(tokenizer, POOL_PROMPT_TOKENS, POOL_MAX_MODEL_LEN, secret="7391")

    with _pool_runner(CASE_NAME) as runner:
        outputs = runner.generate_greedy([prompt_ids], max_tokens=32)
        answer = extract_pool_answer(outputs[0][1])
        assert answer == "7391", answer
        print("[kv_pool_acc] glm53-a5 mooncake secret answer=7391", flush=True)

        run_pool_hit_sequence(
            runner,
            block_size=POOL_BLOCK_SIZE,
            prompt_tokens=POOL_PROMPT_TOKENS,
            prompt_ids=prompt_ids,
            replicas=1,
            lcm_block_size=POOL_LCM_BLOCK_SIZE,
            min_hit_tokens=MIN_POOL_HIT_TOKENS,
            # MoE greedy output is not token-identical across cold/hit rounds.
            check_output=False,
            tag="nightly-a5-n14",
        )
