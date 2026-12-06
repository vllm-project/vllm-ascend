# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Ascend project
"""A5 N5: DeepSeek-V4-Flash DP8 x TP1 memcache + SSD evict/rewarm watch.

Single-node A5 (8x Ascend950DT). memcache runs the official MetaService
recipe with ``device_uboe`` so it does not depend on rootinfo or the missing
out-of-frame UB CLOS plane. DP8 x TP1 / EP8 keeps every collective group at
8 ranks; the HCCL 4/2-rank ``AicpuAllGatherSoleMeshConcur`` hang is therefore
not entered.

Coverage: DSV4-Flash, 8 DP replicas, long-prefix pool hit + A/B throughput.
The SSD tier is opt-in (``KV_POOL_SSD_ENABLE=1``); with it armed,
``A5_MEMCACHE_PRESSURE_PROMPTS`` can force the working set past the DRAM tier
and assert that the original prefix is still answered (evict/rewarm path).
The default run keeps the DRAM tier large enough to be eviction-free, matching
the known-good A5 memcache configuration.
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
from tests.e2e.conftest import DPVllmRunner, wait_until_npu_memory_free
from tests.e2e.pull_request.kv_pool_watch import (
    build_pool_accuracy_prompt,
    extract_pool_answer,
    resolve_model_path,
    run_pool_ab,
    run_pool_hit_sequence,
)

MODEL = os.environ.get(
    "DEEPSEEK_V4_FLASH_MODEL_PATH",
    "Eco-Tech/DeepSeek-V4-Flash-0731-w8a8",
)
SSD_ENABLED = os.environ.get("KV_POOL_SSD_ENABLE", "0").lower() in ("1", "true", "yes", "on")
SSD_PRESSURE_PROMPTS = int(os.environ.get("A5_MEMCACHE_PRESSURE_PROMPTS", "0"))
SSD_DEV = os.environ.get("KV_POOL_SSD_DEV", "/dev/loop0")

DATA_PARALLEL_SIZE = 8
TENSOR_PARALLEL_SIZE = 1
POOL_BLOCK_SIZE = 32
POOL_LCM_BLOCK_SIZE = 16384
POOL_PROMPT_TOKENS = 8 * POOL_LCM_BLOCK_SIZE + 4
POOL_PERF_SHARED_TOKENS = 64 * 1024
POOL_PERF_PROMPT_TOKENS = POOL_PERF_SHARED_TOKENS + POOL_PERF_SHARED_TOKENS // 9
POOL_MAX_MODEL_LEN = max(POOL_PROMPT_TOKENS, POOL_PERF_PROMPT_TOKENS) + 128
POOL_BATCHED_TOKENS = 16384
CASE_NAME = "a5_dsv4_flash_dp8_memcache_ssd"

POOL_ENV = {
    "VLLM_WORKER_MULTIPROC_METHOD": "spawn",
    "PYTHONHASHSEED": "0",
    # memcache uses the UBoE endpoint path; no rootinfo / CLOS dependency.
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
        "ock.mmc.local_service.dram.size": os.environ.get("A5_MEMCACHE_DRAM_TIER", "8GB"),
    }
    meta: dict[str, Any] = {
        "ock.mmc.log_level": "error",
        # The MetaService metrics endpoint defaults to 8000; pin it to a free
        # port so it cannot collide with host services under --network=host.
        "ock.mmc.meta_service.metrics_url": f"http://127.0.0.1:{get_open_port()}",
    }
    if SSD_ENABLED:
        local.update(
            {
                "ock.mmc.local_service.storage.enabled": True,
                "ock.mmc.local_service.dram.size": os.environ.get("A5_MEMCACHE_SSD_DRAM_TIER", "8GB"),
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
            data_parallel_size=DATA_PARALLEL_SIZE,
            tensor_parallel_size=TENSOR_PARALLEL_SIZE,
            enable_expert_parallel=True,
            max_model_len=POOL_MAX_MODEL_LEN,
            max_num_batched_tokens=POOL_BATCHED_TOKENS,
            max_num_seqs=32,
            tokenizer_mode="deepseek_v4",
            block_size=POOL_BLOCK_SIZE,
            gpu_memory_utilization=0.94,
            quantization="ascend",
            attention_config={"indexer_kv_dtype": "int8"},
            compilation_config={"cudagraph_mode": "FULL_DECODE_ONLY"},
            enable_prefix_caching=not use_pool,
            disable_log_stats=False,
            dp_start_timeout=float(os.environ.get("A5_POOL_DP_START_TIMEOUT", "1800")),
            dp_request_timeout=float(os.environ.get("A5_POOL_DP_REQUEST_TIMEOUT", "900")),
        )
        if use_pool:
            manager = stack.enter_context(SingleNodeMemcacheManager(_build_memcache_config(), case_name))
            stack.enter_context(patch.dict(os.environ, manager.server_envs))
            kwargs["kv_transfer_config"] = POOL_KV_TRANSFER_CONFIG
        yield stack.enter_context(DPVllmRunner(MODEL, **kwargs))


@pytest.mark.e2e_model(MODEL)
@pytest.mark.e2e_coverage(
    arch="moe",
    feature="prefix_caching,chunked_prefill,ssd_offload",
    parallel="DP,TP,EP",
    deploy="pd_mix",
    hardware="A5",
    quantization="W8A8",
    graph_mode="full_decode_only",
)
@patch.dict(os.environ, POOL_ENV)
@wait_until_npu_memory_free(target_free_percentage=0.8)
def test_dsv4_flash_a5_memcache_ssd_evict_rewarm() -> None:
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
            replicas=DATA_PARALLEL_SIZE,
            lcm_block_size=POOL_LCM_BLOCK_SIZE,
            # MoE greedy output is not token-identical across cold/hit rounds;
            # the semantic answer, exact hit-token count and R4 carry the signal.
            check_output=False,
            answer_secret="7391",
            tag="nightly-a5-n5",
        )
        summary["hit_outputs"] = summary["hit_outputs"][:1]

        if SSD_ENABLED and SSD_PRESSURE_PROMPTS > 0:
            for index in range(SSD_PRESSURE_PROMPTS):
                pressure = build_pool_accuracy_prompt(
                    tokenizer,
                    POOL_PROMPT_TOKENS,
                    POOL_MAX_MODEL_LEN,
                    secret=str(1000 + index),
                )
                runner.generate_greedy([pressure], max_tokens=32)
            readback = runner.generate_greedy([prompt_ids], max_tokens=32)
            answer = extract_pool_answer(readback[0][1])
            assert answer == "7391", f"evict/rewarm read-back answer={answer}"
            print(
                f"[kv_pool_evict] pressure={SSD_PRESSURE_PROMPTS} read-back answer={answer}",
                flush=True,
            )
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
        perf_seed_block_tokens=POOL_BLOCK_SIZE,
        perf_assert_equal_hits=True,
    )
