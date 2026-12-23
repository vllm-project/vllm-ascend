# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Ascend project
"""A5 TP1 Qwen3.8-27B W8A8-MXFP8 mooncake pool A/B nightly cases.

The e2e case covers the non-layerwise, non-speculative baseline. This nightly
file stacks the pool with the features it does not cover: the layerwise data
plane and qwen3_5_mtp speculative decoding.
"""

from __future__ import annotations

import os
from contextlib import ExitStack, contextmanager
from typing import Any
from unittest.mock import patch

import pytest
from transformers import AutoTokenizer
from vllm import SamplingParams
from vllm.utils.network_utils import get_open_port

from tests.e2e.common.kv_pool.config import MooncakeKVPoolConfig
from tests.e2e.common.single_node.kv_pool_runtime import SingleNodeMooncakeManager
from tests.e2e.conftest import VllmRunner, wait_until_npu_memory_free
from tests.e2e.pull_request.kv_pool_watch import (
    POOL_SECRET,
    build_pool_accuracy_prompt,
    expected_pool_hit_tokens,
    extract_pool_answer,
    resolve_model_path,
    run_pool_ab,
    run_pool_hit_sequence,
)

MODEL = "Eco-Tech/Qwen3.8-27B-w8a8-mxfp8"
# The A5 TP1 checkpoint reports hash/LCM granularity 896; revalidate this
# constant when the checkpoint or topology changes.
CACHE_ALIGNMENT_TOKENS = 896
ACCURACY_PROMPT_TOKENS = 64 * 1024 + 4
PERF_PROMPT_TOKENS = 64 * 1024
PERF_SHARED_TOKENS = 66 * CACHE_ALIGNMENT_TOKENS
MAX_MODEL_LEN = 133120
MAX_OUTPUT_TOKENS = 32
CONCURRENCY = 16
BOUNDARY_REQUESTS = 8
BOUNDARY_PROMPT_HEADROOM = 16
BOUNDARY_OUTPUT_TOKENS = 64
BOUNDARY_OUTPUT_STEP = 8
CASE_PREFIX = "a5_qwen38_w8a8_mxfp8_mooncake"
MTP_CONFIG = {"method": "qwen3_5_mtp", "num_speculative_tokens": 3}
THROUGHPUT_RATIO = {"layerwise": 0.95, "mtp": 0.85}


def _build_mooncake_pool_config() -> MooncakeKVPoolConfig:
    return MooncakeKVPoolConfig(
        master_port=get_open_port(),
        metrics_port=get_open_port(),
        config={
            "metadata_server": "P2PHANDSHAKE",
            "protocol": "ascend",
            "device_name": "",
            "global_segment_size": "16GB",
            "local_buffer_size": "1GB",
            "preferred_segment": False,
            "prefer_alloc_in_same_node": True,
            "enable_ssd_offload": False,
        },
    )


@contextmanager
def _leg(variant: str, use_pool: bool, case_name: str):
    """Leg A enables the mooncake pool; leg B keeps everything else identical."""
    with ExitStack() as stack:
        kwargs: dict[str, Any] = {
            "tensor_parallel_size": 1,
            "dtype": "bfloat16",
            "quantization": "ascend",
            "language_model_only": True,
            "gpu_memory_utilization": 0.85,
            "max_model_len": MAX_MODEL_LEN,
            "max_num_seqs": CONCURRENCY,
            "max_num_batched_tokens": 4096,
            "enable_prefix_caching": True,
            "disable_hybrid_kv_cache_manager": False,
            "disable_log_stats": False,
            "enable_chunked_prefill": True,
            "async_scheduling": True,
            "seed": 1024,
            "compilation_config": {"cudagraph_mode": "FULL_DECODE_ONLY"},
            "additional_config": {
                "enable_cpu_binding": True,
                "ascend_compilation_config": {"enable_static_kernel": False},
            },
        }
        if variant == "mtp":
            kwargs["speculative_config"] = MTP_CONFIG
        if use_pool:
            manager = stack.enter_context(SingleNodeMooncakeManager(_build_mooncake_pool_config(), case_name))
            stack.enter_context(patch.dict(os.environ, manager.server_envs))
            kwargs["kv_transfer_config"] = {
                "kv_connector": "AscendStoreConnector",
                "kv_role": "kv_both",
                "kv_load_failure_policy": "fail",
                "kv_connector_extra_config": {
                    "backend": "mooncake",
                    "lookup_rpc_port": "1",
                    "use_layerwise": variant == "layerwise",
                },
            }
        yield stack.enter_context(VllmRunner(MODEL, **kwargs))


def _run_case(variant: str) -> None:
    case_name = f"{CASE_PREFIX}_{variant}"
    strict_output = variant == "layerwise"
    tokenizer = AutoTokenizer.from_pretrained(resolve_model_path(MODEL), trust_remote_code=True)
    prompt_ids = build_pool_accuracy_prompt(tokenizer, ACCURACY_PROMPT_TOKENS, MAX_MODEL_LEN)
    state: dict[str, int] = {}

    def accuracy(runner: Any) -> None:
        block_size = runner.model.llm_engine.vllm_config.cache_config.block_size
        state["block_size"] = block_size
        assert CACHE_ALIGNMENT_TOKENS % block_size == 0, (
            f"Revalidate A5 cache alignment: block_size={block_size}, alignment={CACHE_ALIGNMENT_TOKENS}"
        )
        tokenizer = runner.model.get_tokenizer()
        prompts, params = [], []
        for index in range(BOUNDARY_REQUESTS):
            tokens = tokenizer.encode(f"Request {index}: continue counting 1, 2, 3, 4. ", add_special_tokens=False)
            prompt_len = block_size - BOUNDARY_PROMPT_HEADROOM - index
            assert prompt_len > 0
            prompts.append({"prompt_token_ids": (tokens * (prompt_len // len(tokens) + 1))[:prompt_len]})
            params.append(
                SamplingParams(
                    temperature=0,
                    max_tokens=BOUNDARY_OUTPUT_TOKENS + BOUNDARY_OUTPUT_STEP * index,
                    ignore_eos=True,
                    detokenize=False,
                )
            )
        for _ in range(2):
            outputs = runner.model.generate(prompts, params, use_tqdm=False)
            assert len(outputs) == len(prompts)
            for output, sampling in zip(outputs, params, strict=True):
                assert output.finished
                assert len(output.outputs[0].token_ids) == sampling.max_tokens

        question = tokenizer.apply_chat_template(
            [{"role": "user", "content": "What is 4242 + 1717? Reply with only the integer."}],
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=False,
        )
        answers = runner.model.generate([question], SamplingParams(temperature=0, max_tokens=MAX_OUTPUT_TOKENS))
        assert answers[0].outputs[0].text.strip() == "5959", answers
        secret_outputs = runner.generate_greedy([prompt_ids], max_tokens=MAX_OUTPUT_TOKENS)
        answer = extract_pool_answer(secret_outputs[0][1])
        assert answer == POOL_SECRET, answer
        print(f"[kv_pool_acc] case={case_name} secret answer={answer}", flush=True)

    def hit(runner: Any) -> dict[str, Any]:
        summary = run_pool_hit_sequence(
            runner,
            block_size=state["block_size"],
            prompt_tokens=len(prompt_ids),
            prompt_ids=prompt_ids,
            lcm_block_size=CACHE_ALIGNMENT_TOKENS,
            min_hit_tokens=expected_pool_hit_tokens(len(prompt_ids), CACHE_ALIGNMENT_TOKENS),
            reset_local_cache=True,
            check_output=strict_output,
            answer_secret=POOL_SECRET,
            tag=f"a5-qwen38-{variant}",
        )
        summary["hit_outputs"] = summary["hit_outputs"][:1]
        return summary

    run_pool_ab(
        case_name=case_name,
        pool_first=False,
        build_leg=lambda use_pool, leg_name: _leg(variant, use_pool, leg_name),
        accuracy=accuracy,
        hit=hit,
        prompt_ids=prompt_ids,
        token_identity=strict_output,
        perf_prompt_tokens=PERF_PROMPT_TOKENS,
        perf_shared_tokens=PERF_SHARED_TOKENS,
        perf_seed_block_tokens=CACHE_ALIGNMENT_TOKENS,
        perf_reset_local=True,
        perf_seed_concurrency=True,
        perf_assert_equal_hits=True,
        throughput_ratio=THROUGHPUT_RATIO[variant],
    )


@pytest.mark.e2e_model(MODEL)
@pytest.mark.e2e_coverage(
    arch="dense",
    feature="aclgraph,prefix_caching,chunked_prefill,long_sequence",
    parallel="TP",
    deploy="pd_mix",
    hardware="A5",
    quantization="W8A8",
    graph_mode="full_decode_only",
)
@patch.dict(
    os.environ,
    {
        "VLLM_WORKER_MULTIPROC_METHOD": "spawn",
        "PYTORCH_NPU_ALLOC_CONF": "expandable_segments:True",
        "PYTHONHASHSEED": "0",
        "HCCL_BUFFSIZE": "512",
        "OMP_NUM_THREADS": "1",
    },
)
@wait_until_npu_memory_free(target_free_percentage=0.8)
def test_qwen38_27b_w8a8_mxfp8_pool_ab_layerwise() -> None:
    _run_case("layerwise")


@pytest.mark.e2e_model(MODEL)
@pytest.mark.e2e_coverage(
    arch="dense",
    feature="aclgraph,prefix_caching,chunked_prefill,long_sequence,mtp",
    parallel="TP",
    deploy="pd_mix",
    hardware="A5",
    quantization="W8A8",
    graph_mode="full_decode_only",
)
@patch.dict(
    os.environ,
    {
        "VLLM_WORKER_MULTIPROC_METHOD": "spawn",
        "PYTORCH_NPU_ALLOC_CONF": "expandable_segments:True",
        "PYTHONHASHSEED": "0",
        "HCCL_BUFFSIZE": "512",
        "OMP_NUM_THREADS": "1",
    },
)
@wait_until_npu_memory_free(target_free_percentage=0.8)
def test_qwen38_27b_w8a8_mxfp8_pool_ab_mtp() -> None:
    _run_case("mtp")
