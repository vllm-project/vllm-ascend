# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Ascend project
"""A5 N14: GLM-5.3-Flash TP8 single-node memcache + SSD, 130K prefix watch.

Single-node A5 (8x Ascend950DT). memcache runs the official MetaService recipe
with ``device_uboe``, so it does not depend on rootinfo or the missing
out-of-frame UB CLOS plane. TP8 is an 8-rank group and therefore does not enter
the HCCL 4/2-rank Concur path.

Coverage: GLM-5.3-Flash hybrid Mamba, 130K natural-language prompt, pool hit
and A/B throughput sampling. The pool leg disables the local prefix cache so
every R2/R3 hit is an external pool hit; the control leg serves the prefix from
the local cache. The SSD tier is opt-in (``KV_POOL_SSD_ENABLE=1``); the default
DRAM tier is sized to hold the 130K working set without eviction.
"""

from __future__ import annotations

import os
from contextlib import ExitStack, contextmanager
from typing import Any
from unittest.mock import patch

import pytest
from transformers import AutoTokenizer
from vllm.utils.network_utils import get_open_port

from tests.e2e.common.kv_pool.config import MemcacheKVPoolConfig
from tests.e2e.common.single_node.kv_pool_runtime import SingleNodeMemcacheManager
from tests.e2e.conftest import VllmRunner, wait_until_npu_memory_free
from tests.e2e.pull_request.kv_pool_watch import (
    build_pool_accuracy_prompt,
    extract_pool_answer,
    resolve_model_path,
    run_pool_ab,
    run_pool_hit_sequence,
)

MODEL = os.environ.get(
    "GLM_5_3_FLASH_MODEL_PATH",
    "Eco-Tech/GLM-5.3-Flash-W8A8-MXFP8",
)
SSD_ENABLED = os.environ.get("KV_POOL_SSD_ENABLE", "0").lower() in ("1", "true", "yes", "on")
SSD_DEV = os.environ.get("KV_POOL_SSD_DEV", "/dev/loop0")

TENSOR_PARALLEL_SIZE = 8
POOL_BLOCK_SIZE = 128
POOL_LCM_BLOCK_SIZE = 128
POOL_PROMPT_TOKENS = 130 * 1024
POOL_PERF_PROMPT_TOKENS = 130 * 1024
POOL_PERF_SHARED_TOKENS = 128 * 1024
POOL_MAX_MODEL_LEN = POOL_PROMPT_TOKENS + 256
POOL_BATCHED_TOKENS = 4096
MIN_POOL_HIT_TOKENS = POOL_BLOCK_SIZE
CASE_NAME = "a5_glm53_flash_tp8_memcache_ssd_130k"

POOL_ENV = {
    "VLLM_WORKER_MULTIPROC_METHOD": "spawn",
    "PYTHONHASHSEED": "0",
    "ASCEND_GLOBAL_RESOURCE_CONFIG": '{"comm_resource_config.protocol_desc":["uboe:device"]}',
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
        "backend": "memcache",
        "lookup_rpc_port": "1",
        "use_layerwise": False,
    },
}


def _build_memcache_config() -> MemcacheKVPoolConfig:
    local: dict[str, Any] = {
        "ock.mmc.log_level": "error",
        "ock.mmc.local_service.world_size": 256,
        "ock.mmc.local_service.protocol": "device_uboe",
        "ock.mmc.local_service.dram.size": os.environ.get("A5_MEMCACHE_DRAM_TIER", "16GB"),
    }
    meta: dict[str, Any] = {
        "ock.mmc.log_level": "error",
        "ock.mmc.meta_service.metrics_url": f"http://127.0.0.1:{get_open_port()}",
    }
    if SSD_ENABLED:
        local.update(
            {
                "ock.mmc.local_service.storage.enabled": True,
                "ock.mmc.local_service.dram.size": os.environ.get("A5_MEMCACHE_SSD_DRAM_TIER", "16GB"),
                "ubsio.disk.path": SSD_DEV,
                "ubsio.mem.size_in_gb": int(os.environ.get("A5_MEMCACHE_UBSIO_MEM_GB", "8")),
                "ubsio.standalone.device_count": int(os.environ.get("A5_MEMCACHE_UBSIO_DEVICES", "8")),
            }
        )
    return MemcacheKVPoolConfig(
        meta_service_port=get_open_port(),
        config_store_port=get_open_port(),
        config={"meta": meta, "local": local},
    )


@contextmanager
def _leg(use_pool: bool, case_name: str):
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
            # Pool leg keeps the local prefix cache off so every R2/R3 hit is
            # an external pool hit; the control leg serves the prefix locally.
            enable_prefix_caching=not use_pool,
            enable_chunked_prefill=True,
            async_scheduling=True,
            enforce_eager=True,
            disable_log_stats=False,
            seed=1024,
        )
        if use_pool:
            manager = stack.enter_context(SingleNodeMemcacheManager(_build_memcache_config(), case_name))
            stack.enter_context(patch.dict(os.environ, manager.server_envs))
            kwargs["kv_transfer_config"] = POOL_KV_TRANSFER_CONFIG
        yield stack.enter_context(VllmRunner(MODEL, **kwargs))


@pytest.mark.e2e_model(MODEL)
@pytest.mark.e2e_coverage(
    arch="moe",
    feature="prefix_caching,hybrid_mamba,long_sequence,ssd_offload",
    parallel="TP",
    deploy="pd_mix",
    hardware="A5",
    quantization="W8A8",
    graph_mode="eager",
)
@patch.dict(os.environ, POOL_ENV)
@wait_until_npu_memory_free(target_free_percentage=0.8)
def test_glm53_flash_a5_memcache_ssd_130k() -> None:
    tokenizer = AutoTokenizer.from_pretrained(resolve_model_path(MODEL), trust_remote_code=True)
    prompt_ids = build_pool_accuracy_prompt(tokenizer, POOL_PROMPT_TOKENS, POOL_MAX_MODEL_LEN, secret="7391")

    def accuracy(runner: Any) -> list[float]:
        outputs = runner.generate_greedy([prompt_ids], max_tokens=32)
        answer = extract_pool_answer(outputs[0][1])
        assert answer == "7391", answer
        print(f"[kv_pool_acc] secret answer={answer} ssd={SSD_ENABLED}", flush=True)
        return [1.0]

    def hit(runner: Any) -> dict[str, Any]:
        summary = run_pool_hit_sequence(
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
        summary["hit_outputs"] = summary["hit_outputs"][:1]
        return summary

    run_pool_ab(
        case_name=CASE_NAME,
        build_leg=_leg,
        accuracy=accuracy,
        hit=hit,
        prompt_ids=prompt_ids,
        token_identity=False,
        pool_first=True,
        perf_prompt_tokens=POOL_PERF_PROMPT_TOKENS,
        perf_shared_tokens=POOL_PERF_SHARED_TOKENS,
        perf_seed_block_tokens=POOL_LCM_BLOCK_SIZE,
        perf_assert_equal_hits=True,
        # A 131,072-token pool hit is a DRAM-tier read over the UB data plane,
        # while the control leg hits HBM prefix cache, so the throughput ratio
        # is not comparable at this prefix length. Keep the sampling for trend
        # but do not fail on it; N10 owns the throughput gate.
        gate=False,
    )
