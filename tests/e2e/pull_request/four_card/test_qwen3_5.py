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
# This file is a part of the vllm-ascend project.
# Adapted from vllm/tests/basic_correctness/test_basic_correctness.py
#
import os

from tests.e2e.conftest import DPVllmRunner, VllmRunner

QWEN35_DENSE_MODEL = os.environ.get("QWEN35_DENSE_MODEL", "Qwen/Qwen3.5-27B")
QWEN35_MOE_MODEL = os.environ.get("QWEN35_MOE_MODEL", "Qwen/Qwen3.5-35B-A3B")


def test_qwen3_5_27b_distributed_mp_tp4():
    example_prompts = [
        "Hello, my name is",
    ] * 4
    max_tokens = 5
    with VllmRunner(
        QWEN35_DENSE_MODEL,
        tensor_parallel_size=4,
        cudagraph_capture_sizes=[1, 2, 4, 8],
        max_model_len=4096,
        gpu_memory_utilization=0.90,
        distributed_executor_backend="mp",
    ) as vllm_model:
        outputs = vllm_model.generate_greedy(example_prompts, max_tokens)
        assert len(outputs) == len(example_prompts)
        assert all(output_ids and output_str.strip() for output_ids, output_str in outputs)
        del vllm_model


def test_qwen3_5_35b_dp2_tp2_ep_sp_full_decode_only_mtp3():
    example_prompts = [
        "2 + 2 =",
        "The president of the United States is",
        "The capital of France is",
        "The future of AI is",
    ]

    max_tokens = 20
    with DPVllmRunner(
        QWEN35_MOE_MODEL,
        data_parallel_size=2,
        tensor_parallel_size=2,
        enable_expert_parallel=True,
        all2all_backend="allgather_reducescatter",
        max_model_len=4096,
        gpu_memory_utilization=0.90,
        distributed_executor_backend="mp",
        compilation_config={
            "cudagraph_mode": "FULL_DECODE_ONLY",
            "cudagraph_capture_sizes": [4, 8, 12, 16],
        },
        speculative_config={
            "method": "mtp",
            "num_speculative_tokens": 3,
        },
    ) as vllm_model:
        outputs = vllm_model.generate_greedy(example_prompts, max_tokens)
        assert len(outputs) == len(example_prompts)
        assert all(output_ids and output_str.strip() for output_ids, output_str in outputs)
        assert "4" in outputs[0][1], f"unexpected arithmetic output: {outputs[0][1]!r}"
        del vllm_model


def test_qwen3_5_35b_persistent_pp_with_chunked_prefill():
    prompts = ["A long context about token scheduling. " * 150 + "Answer: ", "The capital of France is"]
    with VllmRunner(
        QWEN35_MOE_MODEL,
        tensor_parallel_size=2,
        pipeline_parallel_size=2,
        distributed_executor_backend="mp",
        enable_expert_parallel=True,
        enforce_eager=True,
        enable_prefix_caching=False,
        async_scheduling=False,
        enable_chunked_prefill=True,
        max_model_len=4096,
        max_num_batched_tokens=256,
        additional_config={
            "enable_flashcomm1": False,
            "scheduler_config": {"enable_pp_boundary_overlap": True},
        },
    ) as vllm_model:
        outputs = vllm_model.generate_greedy(prompts, 4)
    assert len(outputs) == len(prompts)
    # VllmRunner prepends the input prompt to each completion.
    for prompt, (_, text) in zip(prompts, outputs):
        assert text.startswith(prompt)
        assert text[len(prompt) :].strip(), f"No completion for prompt ending in {prompt[-32:]!r}"
