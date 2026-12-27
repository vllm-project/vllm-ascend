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
import time

from vllm.logger import logger

from tests.e2e.conftest import DPVllmRunner, VllmRunner

QWEN35_DENSE_MODEL = os.environ.get("QWEN35_DENSE_MODEL", "Qwen/Qwen3.5-27B")
QWEN35_MOE_MODEL = os.environ.get("QWEN35_MOE_MODEL", "Qwen/Qwen3.5-35B-A3B")


def test_qwen3_5_27b_distributed_mp_tp4():
    example_prompts = [
        "Hello, my name is",
    ] * 4
    max_tokens = 5
    start = time.perf_counter()
    with VllmRunner(
        QWEN35_DENSE_MODEL,
        tensor_parallel_size=4,
        # Capture only the full decode batch for these equal-length prompts.
        cudagraph_capture_sizes=[len(example_prompts)],
        max_model_len=4096,
        gpu_memory_utilization=0.90,
        distributed_executor_backend="mp",
    ) as vllm_model:
        ready = time.perf_counter()
        outputs = vllm_model.generate_greedy(example_prompts, max_tokens)
        generated = time.perf_counter()
        assert len(outputs) == len(example_prompts)
        assert all(output_ids and output_str.strip() for output_ids, output_str in outputs)
        del vllm_model
    logger.info("Qwen3.5-27B TP4: startup=%.3fs generation=%.3fs", ready - start, generated - ready)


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
            # Each DP rank verifies two requests with three MTP drafts each.
            "cudagraph_capture_sizes": [8],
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
