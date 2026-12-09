#
# Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.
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
#
"""Qwen3.8-27B BF16 DSPARK acceptance on MRV2 over two NPUs.

Run "pytest tests/e2e/pull_request/two_card/model_runner_v2/test_qwen3_8_dspark.py".
"""

import os
from unittest.mock import patch

import pytest
from vllm import SamplingParams
from vllm.config import CompilationConfig
from vllm.inputs import TokensPrompt
from vllm.v1.metrics.reader import Counter

from tests.e2e.conftest import VllmRunner
from tests.e2e.pull_request.utils import SPEC_DECODE_PROMPTS

QWEN38_DENSE_MODEL = os.getenv("QWEN38_DENSE_MODEL", "Qwen/Qwen3.8-27B")
# TODO(qwen3_8): a dedicated Qwen3.8-27B DSpark draft does not exist yet; this
# reuses the Qwen3.6 draft and is expected to be replaced once one is published.
QWEN38_DSPARK_DRAFT_MODEL = os.getenv("QWEN38_DSPARK_DRAFT_MODEL", "rainney/Qwen3.6-27B-DSpark")
MODELS = [QWEN38_DENSE_MODEL]
os.environ["VLLM_WORKER_MULTIPROC_METHOD"] = "spawn"

MAX_MODEL_LEN = 72320
MAX_NUM_BATCHED_TOKENS = 16384
GPU_MEMORY_UTILIZATION = 0.95
NUM_SPECULATIVE_TOKENS = 7
MAX_TOKENS = 8192
ADDITIONAL_CONFIG = {"ascend_compilation_config": {"enable_npugraph_ex": False}}


def _run_dspark_acceptance(model_name: str) -> None:
    prompts = list(SPEC_DECODE_PROMPTS)
    with VllmRunner(
        model_name,
        enable_expert_parallel=False,
        disable_log_stats=False,
        max_num_seqs=len(prompts),
        speculative_config={
            "method": "dspark",
            "model": QWEN38_DSPARK_DRAFT_MODEL,
            "num_speculative_tokens": NUM_SPECULATIVE_TOKENS,
        },
        tensor_parallel_size=2,
        max_model_len=MAX_MODEL_LEN,
        max_num_batched_tokens=MAX_NUM_BATCHED_TOKENS,
        gpu_memory_utilization=GPU_MEMORY_UTILIZATION,
        generation_config="vllm",
        compilation_config=CompilationConfig(cudagraph_mode="FULL_DECODE_ONLY"),
        additional_config=ADDITIONAL_CONFIG,
        enable_prefix_caching=False,
        async_scheduling=True,
    ) as vllm_model:
        tokenizer = vllm_model.model.get_tokenizer()
        prompt_ids = [
            tokenizer.encode(
                tokenizer.apply_chat_template(
                    [{"role": "user", "content": prompt}],
                    tokenize=False,
                    add_generation_prompt=True,
                ),
                add_special_tokens=False,
            )
            for prompt in prompts
        ]
        sampling_params = SamplingParams(temperature=0, max_tokens=MAX_TOKENS)
        vllm_model.model.generate(
            [TokensPrompt(prompt_token_ids=ids) for ids in prompt_ids],
            sampling_params=sampling_params,
        )
        metrics = vllm_model.model.get_metrics()

    num_drafts = 0
    num_accepted_tokens = 0
    for metric in metrics:
        if metric.name == "vllm:spec_decode_num_drafts":
            assert isinstance(metric, Counter)
            num_drafts += metric.value
        elif metric.name == "vllm:spec_decode_num_accepted_tokens":
            assert isinstance(metric, Counter)
            num_accepted_tokens += metric.value

    assert num_drafts > 0, f"{model_name}: no draft activity"
    assert num_accepted_tokens > 0, f"{model_name}: no accepted drafts"

    acceptance_length = 1 + num_accepted_tokens / num_drafts
    print(f"Model: {model_name}, Acceptance length: {acceptance_length:.3f}", flush=True)
    # TODO(qwen3_8): pin the acceptance-length golden once a dedicated
    # Qwen3.8-27B DSpark draft replaces the borrowed Qwen3.6 draft; a golden
    # measured with the borrowed draft would be invalidated by that swap, so
    # only draft/acceptance activity is asserted for now.


@pytest.mark.parametrize("model_name", MODELS, ids=["qwen3_8_27b_dspark"])
@patch.dict(
    os.environ,
    {
        "OMP_NUM_THREADS": "1",
        "PYTORCH_NPU_ALLOC_CONF": "expandable_segments:True",
        "HCCL_BUFFSIZE": "1024",
        "TASK_QUEUE_ENABLE": "1",
        "HCCL_OP_EXPANSION_MODE": "AIV",
        "LCCL_DETERMINISTIC": "1",
        "ATB_MATMUL_SHUFFLE_K_ENABLE": "0",
        "HCCL_DETERMINISTIC": "true",
        "CLOSE_MATMUL_K_SHIFT": "1",
    },
)
def test_qwen38_27b_dspark_acceptance_tp2(model_name: str) -> None:
    _run_dspark_acceptance(model_name)
