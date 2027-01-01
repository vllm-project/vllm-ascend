#
# Copyright (c) 2025 Huawei Technologies Co., Ltd. All Rights Reserved.
# Copyright 2023 The vLLM team.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
#
"""Speculative decoding under DP with Model Runner V2."""

import os
from unittest.mock import patch

import pytest
from vllm import SamplingParams

from tests.e2e.conftest import DPVllmRunner, wait_until_npu_memory_free

MTP_MODELS = ["wemaster/deepseek_mtp_main_random_bf16"]
DFLASH_TARGET_MODEL = "Qwen/Qwen3.6-35B-A3B"
DFLASH_DRAFT_MODEL = "rainney/AEON-DFlash-Qwen3.6-35B-A3B"

PROMPTS = [
    "Hello, my name is",
    "The president of the United States is",
    "The capital of France is",
    "The future of AI is",
]


@pytest.mark.parametrize("model", MTP_MODELS)
@pytest.mark.parametrize("max_tokens", [32])
@pytest.mark.parametrize("enforce_eager", [False])
@pytest.mark.parametrize(
    ("compilation_config", "num_redundant_experts"),
    [
        pytest.param(
            {"cudagraph_mode": "FULL_DECODE_ONLY", "cudagraph_capture_sizes": [4, 8]},
            0,
            id="full_decode_only",
        ),
        pytest.param({}, 0, id="default_full_and_piecewise"),
        pytest.param({}, 2, id="mtp_with_redundant_experts"),
    ],
)
@patch.dict(
    os.environ,
    {
        "HCCL_BUFFSIZE": "1024",
    },
)
@wait_until_npu_memory_free(target_free_percentage=0.7)
def test_mtp_spec_decoding_dp(
    model: str,
    max_tokens: int,
    enforce_eager: bool,
    compilation_config: dict,
    num_redundant_experts: int,
) -> None:
    num_speculative_tokens = 3
    sampling_params = SamplingParams(max_tokens=max_tokens, temperature=0.0)
    with DPVllmRunner(
        model,
        data_parallel_size=2,
        tensor_parallel_size=1,
        max_model_len=1024,
        enforce_eager=enforce_eager,
        async_scheduling=True,
        enable_expert_parallel=True,
        # Leave headroom for warmup and graph capture with EPLB on A3.
        gpu_memory_utilization=0.8 if num_redundant_experts else None,
        enable_eplb=num_redundant_experts > 0,
        eplb_config={"num_redundant_experts": num_redundant_experts},
        distributed_executor_backend="mp",
        speculative_config={
            "method": "mtp",
            "num_speculative_tokens": num_speculative_tokens,
        },
        compilation_config=compilation_config,
    ) as vllm_model:
        outputs = vllm_model.generate(PROMPTS, sampling_params=sampling_params)

    assert len(outputs) == len(PROMPTS)


@pytest.mark.spec_decode(hccl_buffsize=1024)
@patch.dict(
    os.environ,
    {
        "PYTORCH_NPU_ALLOC_CONF": "expandable_segments:True",
    },
)
@wait_until_npu_memory_free(target_free_percentage=0.7)
def test_dflash_vocab_tp_skip_drafts_dp() -> None:
    """Exercise DFlash + DP=2 + vocab TP (lmhead + embedding) across draft skipping and decode."""
    long_prompt = " ".join(
        f"Section {i}: Speculative decoding accelerates autoregressive inference across data parallel ranks."
        for i in range(40)
    )
    with DPVllmRunner(
        DFLASH_TARGET_MODEL,
        data_parallel_size=2,
        tensor_parallel_size=1,
        enable_expert_parallel=True,
        max_model_len=1024,
        max_num_seqs=8,
        max_num_batched_tokens=256,
        gpu_memory_utilization=0.9,
        language_model_only=True,
        enforce_eager=True,
        enable_prefix_caching=False,
        async_scheduling=True,
        generation_config="vllm",
        distributed_executor_backend="mp",
        speculative_config={
            "method": "dflash",
            "model": DFLASH_DRAFT_MODEL,
            "num_speculative_tokens": 3,
        },
        additional_config={
            "finegrained_tp_config": {
                "lmhead_tensor_parallel_size": 2,
                "embedding_tensor_parallel_size": 2,
            },
        },
    ) as vllm_model:
        # max_tokens=1 across both DP ranks negotiates skip_drafts=True (K=0).
        outputs_single = vllm_model.generate_greedy(PROMPTS[:2], max_tokens=1)
        # Asymmetric traffic: chunked prefill + early-finishing idle DP peer vs active decode peer.
        outputs_asymmetric = vllm_model.generate_greedy([long_prompt, PROMPTS[0]], max_tokens=16)

    for outputs in (outputs_single, outputs_asymmetric):
        assert len(outputs) == 2
        assert all(output_ids and output_text for output_ids, output_text in outputs)
