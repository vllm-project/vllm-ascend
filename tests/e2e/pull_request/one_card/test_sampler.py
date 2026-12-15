#
# Copyright (c) 2025 Huawei Technologies Co., Ltd. All Rights Reserved.
# This file is a part of the vllm-ascend project.
# Adapted from vllm/tests/entrypoints/llm/test_guided_generate.py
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
import math
import os

import pytest
from vllm import SamplingParams

from tests.e2e.conftest import ModelName

os.environ["VLLM_BATCH_INVARIANT"] = "1"

pytestmark = [
    pytest.mark.timeout(1000),
    pytest.mark.model(
        model_name=ModelName.QWEN3_06B,
        quantization=None,
        max_model_len=8192,
        dtype="bfloat16",
        gpu_memory_utilization=0.9,
        enable_prefix_caching=False,
        max_num_seqs=32,
        tensor_parallel_size=1,
        distributed_executor_backend="mp",
        compilation_config={"cudagraph_mode": "FULL_DECODE_ONLY", "cudagraph_capture_sizes": [1, 32, 64]},
        extra_kwargs={"logprobs_mode": "processed_logprobs"},
    ),
]


def test_qwen3_topk(vllm_runner) -> None:
    # Request one score beyond the cutoff so a skipped filter is observable.
    k = 3
    params = SamplingParams(max_tokens=5, temperature=0.8, seed=42, top_k=k, top_p=0.9, logprobs=k + 1)
    (result,) = vllm_runner.model.generate(["Hello, my name is"], sampling_params=params)
    (sample,) = result.outputs
    assert sample.logprobs is not None
    assert len(sample.logprobs) == len(sample.token_ids) > 0
    for token_id, step in zip(sample.token_ids, sample.logprobs):
        assert math.isfinite(step[token_id].logprob)
        scores = sorted((entry.logprob for entry in step.values()), reverse=True)
        assert len(scores) >= k + 1
        # Threshold-based top-k can retain ties at the kth score.
        assert scores[k] == -math.inf or scores[k] == scores[k - 1]


def test_qwen3_prompt_logprobs(vllm_runner) -> None:
    params = SamplingParams(max_tokens=5, temperature=0.0, logprobs=1, prompt_logprobs=1)
    (result,) = vllm_runner.model.generate(["Hello, my name is"], sampling_params=params)
    token_ids = result.prompt_token_ids
    scores = result.prompt_logprobs
    assert token_ids is not None and scores is not None
    assert len(scores) == len(token_ids) > 1
    assert scores[0] is None
    for token_id, step in zip(token_ids[1:], scores[1:]):
        assert step is not None and math.isfinite(step[token_id].logprob)
