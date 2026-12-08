# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Ascend project
"""GLM5.3 A5 TP8 real-weight Memcache A/B watch; Mooncake is not run."""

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
    expected_pool_hit_tokens,
    extract_pool_answer,
    resolve_model_path,
    run_pool_ab,
    run_pool_hit_sequence,
)

MODEL = "/home/weight/GLM-5.3-Flash-w8a8-mxfp8"
BLOCK_SIZE = 128
# Engine config on A5 TP8 FP8 selects 1,152-token hybrid cache pages.
CACHE_ALIGNMENT_TOKENS = 1152
PROMPT_TOKENS = 64 * 1024 + 4
PERF_PROMPT_TOKENS = 64 * 1024
# MTP local-cache hashes include one token after the reusable boundary.
# Share that token in both legs while keeping the target hit at 51 blocks.
PERF_HASH_LOOKAHEAD_TOKENS = 1
PERF_SHARED_TOKENS = 51 * CACHE_ALIGNMENT_TOKENS + PERF_HASH_LOOKAHEAD_TOKENS
# Keep the seed at 52 blocks so its last reusable state stays at block 51.
PERF_SEED_TAIL_TOKENS = CACHE_ALIGNMENT_TOKENS - PERF_HASH_LOOKAHEAD_TOKENS
MAX_MODEL_LEN = 133120
MAX_OUTPUT_TOKENS = 64
SECRET = "7391"


@contextmanager
def _memcache_leg(use_pool: bool, case_name: str):
    with ExitStack() as stack:
        kwargs: dict[str, Any] = {
            "data_parallel_size": 1,
            "tensor_parallel_size": 8,
            "enable_expert_parallel": True,
            "quantization": "ascend",
            "kv_cache_dtype": "fp8",
            "attention_config": {"indexer_kv_dtype": "fp8"},
            "seed": 1024,
            "max_model_len": MAX_MODEL_LEN,
            "max_num_seqs": 32,
            "max_num_batched_tokens": 8192,
            "gpu_memory_utilization": 0.7,
            "block_size": BLOCK_SIZE,
            "enable_chunked_prefill": True,
            # Hybrid align state needs local caching in both legs. The pool
            # leg resets local cache before hit rounds and timed perf waves.
            "enable_prefix_caching": True,
            "mamba_cache_mode": "align",
            "use_replayssm": False,
            "disable_log_stats": False,
            "enforce_eager": False,
            "limit_mm_per_prompt": {"image": 1, "video": 0},
            "compilation_config": {"cudagraph_mode": "FULL_DECODE_ONLY"},
            "speculative_config": {"method": "deepseek_mtp", "num_speculative_tokens": 5},
        }
        if use_pool:
            config = MemcacheKVPoolConfig(
                meta_service_port=get_open_port(),
                config_store_port=get_open_port(),
                config={
                    "meta": {"ock.mmc.log_level": "info"},
                    "local": {
                        "ock.mmc.log_level": "info",
                        "ock.mmc.local_service.world_size": 256,
                        "ock.mmc.local_service.protocol": "device_urma",
                        "ock.mmc.local_service.dram.size": "10GB",
                        "ock.mmc.local_service.max.dram.size": "10GB",
                    },
                },
            )
            manager = stack.enter_context(SingleNodeMemcacheManager(config, case_name))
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
        runner = stack.enter_context(VllmRunner(MODEL, **kwargs))
        actual_alignment = runner.model.llm_engine.vllm_config.cache_config.block_size
        assert actual_alignment == CACHE_ALIGNMENT_TOKENS, (
            f"Revalidate hybrid hit/perf alignment: expected {CACHE_ALIGNMENT_TOKENS}, got {actual_alignment}"
        )
        yield runner


@pytest.mark.e2e_model(MODEL)
@pytest.mark.e2e_coverage(
    arch="moe",
    feature="prefix_caching,chunked_prefill,long_sequence",
    parallel="TP,EP",
    deploy="pd_mix",
    hardware="A5",
    quantization="W8A8",
    graph_mode="full_decode_only",
)
@patch.dict(
    os.environ,
    {
        "VLLM_USE_MODELSCOPE": "true",
        "VLLM_USE_V2_MODEL_RUNNER": "1",
        "VLLM_WORKER_MULTIPROC_METHOD": "spawn",
        "PYTORCH_NPU_ALLOC_CONF": "expandable_segments:True",
        "PYTHONHASHSEED": "0",
        "HCCL_BUFFSIZE": "1024",
        "ASCEND_LOCAL_COMM_RES": '{"version":"1.3"}',
        "HCCL_OP_EXPANSION_MODE": "CCU_SCHED",
        "ASCEND_RT_VISIBLE_DEVICES": "0,1,2,3,4,5,6,7",
        # The prepared A5 host requires die1 full-mesh transport.
        "TEST_MF_TRANSPORT_FULL_MESH": "1",
    },
)
@wait_until_npu_memory_free(target_free_percentage=0.8)
def test_glm53_flash_w8a8_mxfp8_memcache_tp8() -> None:
    tokenizer = AutoTokenizer.from_pretrained(resolve_model_path(MODEL), trust_remote_code=True)
    prompt_ids = build_pool_accuracy_prompt(tokenizer, PROMPT_TOKENS, MAX_MODEL_LEN, secret=SECRET)

    def accuracy(runner: Any) -> None:
        outputs = runner.generate_greedy([prompt_ids], max_tokens=MAX_OUTPUT_TOKENS)
        answer = extract_pool_answer(outputs[0][1])
        assert answer == SECRET, answer
        print(f"[kv_pool_acc] glm53-a5 memcache answer={answer}", flush=True)

    def hit(runner: Any) -> dict[str, Any]:
        return run_pool_hit_sequence(
            runner,
            block_size=BLOCK_SIZE,
            prompt_tokens=len(prompt_ids),
            prompt_ids=prompt_ids,
            max_tokens=MAX_OUTPUT_TOKENS,
            lcm_block_size=CACHE_ALIGNMENT_TOKENS,
            min_hit_tokens=expected_pool_hit_tokens(len(prompt_ids), CACHE_ALIGNMENT_TOKENS),
            reset_local_cache=True,
            # MTP remains enabled; require the semantic answer in every round.
            check_output=False,
            answer_secret=SECRET,
            tag="a5-glm53-w8a8-mxfp8-memcache-tp8",
        )

    run_pool_ab(
        case_name="a5_glm53_flash_w8a8_mxfp8_memcache_tp8",
        pool_first=True,
        build_leg=_memcache_leg,
        accuracy=accuracy,
        hit=hit,
        prompt_ids=prompt_ids,
        max_tokens=MAX_OUTPUT_TOKENS,
        token_identity=False,
        perf_prompt_tokens=PERF_PROMPT_TOKENS,
        perf_shared_tokens=PERF_SHARED_TOKENS,
        perf_seed_block_tokens=PERF_SEED_TAIL_TOKENS,
        perf_reset_local=True,
        perf_seed_concurrency=True,
        perf_assert_equal_hits=True,
        throughput_ratio=0.90,
        gate=True,
    )
