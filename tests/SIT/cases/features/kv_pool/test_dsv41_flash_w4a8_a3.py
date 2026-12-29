# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Ascend project
"""DSV4.1-Flash A3 KV pool case: single-node DP4 x TP4 memcache colocation on the HBM -> DRAM -> SSD pool."""

from __future__ import annotations

import os
import shutil
from contextlib import ExitStack, contextmanager
from pathlib import Path
from typing import Any
from unittest.mock import patch

import pytest
from transformers import AutoTokenizer
from vllm.utils.network_utils import get_open_port

from tests.e2e.common.kv_pool.config import MemcacheKVPoolConfig
from tests.e2e.common.single_node.kv_pool_runtime import SingleNodeMemcacheManager
from tests.e2e.conftest import DPVllmRunner, wait_until_npu_memory_free
from tests.e2e.pull_request.kv_pool_watch import (
    assert_memcache_ssd_tier3,
    build_pool_accuracy_prompt,
    expected_pool_hit_tokens,
    extract_pool_answer,
    resolve_model_path,
    run_pool_ab,
    run_pool_hit_sequence,
)

DSV41_MODEL = os.environ.get("DEEPSEEK_V41_MODEL_PATH", "Eco-Tech/DeepSeek-V4.1-Flash-1017-w4a8")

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

# Host DRAM reserved for the UBSIO write cache in front of the local-disk SSD tier.
MEMCACHE_UBSIO_MEM_GB = 5


def _build_memcache_config(underfs_root: str, metrics_url: str) -> MemcacheKVPoolConfig:
    config = {
        "meta": {
            **MEMCACHE_ENV["meta"],
            "ock.mmc.meta_service.metrics_url": metrics_url,
            # Promote SSD-only keys back to DRAM before the load returns.
            "ock.mmc.storage.prefetch.enabled": True,
            "ock.mmc.storage.pending_wait.timeout": 30000,
        },
        "local": {
            **MEMCACHE_ENV["local"],
            "ock.mmc.local_service.storage.enabled": True,
            "ubsio.mem.size_in_gb": MEMCACHE_UBSIO_MEM_GB,
            "ubsio.wcache.evict_water_level": 0,
            "ubsio.underfs.file_system_type": "local",
            "ubsio.underfs.root_path": underfs_root,
        },
    }
    return MemcacheKVPoolConfig(
        meta_service_port=get_open_port(),
        config_store_port=get_open_port(),
        config=config,
        # DSV4.1's measured 64K pool payload is a few hundred MiB, so this tier
        # leaves the perf working set resident while the pressure loop can still
        # overflow it to SSD.
        standalone_dram_size="16GB",
    )


@contextmanager
def _colocation_leg(use_pool: bool, case_name: str, underfs_root: str, metrics_url: str):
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
            manager = stack.enter_context(
                SingleNodeMemcacheManager(_build_memcache_config(underfs_root, metrics_url), case_name)
            )
            stack.enter_context(patch.dict(os.environ, manager.server_envs))
            kwargs["kv_transfer_config"] = {
                "kv_connector": "AscendStoreConnector",
                "kv_role": "kv_both",
                "kv_load_failure_policy": "fail",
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
def test_dsv41_flash_memcache_colocation(tmp_path: Path) -> None:
    underfs_root = str(tmp_path / "underfs")
    os.makedirs(underfs_root, exist_ok=True)
    metrics_url = f"http://127.0.0.1:{get_open_port()}"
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
            max_tokens=SECRET_ACC_MAX_TOKENS,
            answer_secret="7391",
            tag="nightly-dsv41-flash-colocation",
        )
        summary["hit_outputs"] = summary["hit_outputs"][:1]
        return summary

    def verify_tier3(runner: Any) -> None:
        assert_memcache_ssd_tier3(
            runner,
            metrics_url=metrics_url,
            underfs_root=underfs_root,
            prompt_tokens=COLOCATION_PROMPT_TOKENS,
            readback_prompt_ids=prefix,
            expected_hit_tokens=expected_pool_hit_tokens(len(prefix), COLOCATION_LCM_BLOCK_SIZE),
            replicas=COLOCATION_REPLICAS,
            answer_secret="7391",
            max_tokens=SECRET_ACC_MAX_TOKENS,
            max_pressure_prompts=64,
            tag="nightly-dsv41-flash-colocation",
        )

    try:
        run_pool_ab(
            case_name="nightly_dsv41_flash_memcache_colocation",
            pool_first=True,
            build_leg=lambda use_pool, name: _colocation_leg(use_pool, name, underfs_root, metrics_url),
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
            wave_hits=True,
            perf_assert_equal_hits=True,
            after_perf=verify_tier3,
        )
    finally:
        shutil.rmtree(underfs_root, ignore_errors=True)
