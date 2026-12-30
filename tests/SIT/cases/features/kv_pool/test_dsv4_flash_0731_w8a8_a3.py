# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Ascend project
"""DeepSeek-V4-Flash-0731 W8A8 A3 KV pool case: single-node DP4 mooncake colocation."""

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
