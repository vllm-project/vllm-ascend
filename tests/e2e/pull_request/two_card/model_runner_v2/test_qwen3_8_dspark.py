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
from vllm.config import CompilationConfig

from tests.e2e.pull_request.utils import ACCEPTANCE_LENGTH_RTOL, _run_speculative_decoding

QWEN38_DENSE_MODEL = os.getenv("QWEN38_DENSE_MODEL", "Qwen/Qwen3.8-27B")
QWEN38_DSPARK_DRAFT_MODEL = os.getenv("QWEN38_DSPARK_DRAFT_MODEL", "RedHatAI/Qwen3.8-27B-speculator.dspark")
MODELS = [QWEN38_DENSE_MODEL]
os.environ["VLLM_WORKER_MULTIPROC_METHOD"] = "spawn"

MAX_MODEL_LEN = 72320
MAX_NUM_BATCHED_TOKENS = 16384
GPU_MEMORY_UTILIZATION = 0.95
NUM_SPECULATIVE_TOKENS = 7
MAX_TOKENS = 8192
ADDITIONAL_CONFIG = {"ascend_compilation_config": {"enable_npugraph_ex": False}}
# TODO(qwen3_8): measure the acceptance-length golden on the CI A3 two-card
# runner with the dedicated Qwen3.8-27B DSpark draft and pin it here. Until
# then, only draft/acceptance activity is asserted.
QWEN38_DSPARK_EXPECTED_ACCEPTANCE_LENGTH: float | None = None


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
    _run_speculative_decoding(
        model_name=model_name,
        speculative_config={
            "method": "dspark",
            "model": QWEN38_DSPARK_DRAFT_MODEL,
            "num_speculative_tokens": NUM_SPECULATIVE_TOKENS,
        },
        expected_acceptance_length=(
            QWEN38_DSPARK_EXPECTED_ACCEPTANCE_LENGTH if QWEN38_DSPARK_EXPECTED_ACCEPTANCE_LENGTH is not None else 1.0
        ),
        acceptance_length_rtol=1e9 if QWEN38_DSPARK_EXPECTED_ACCEPTANCE_LENGTH is None else ACCEPTANCE_LENGTH_RTOL,
        runner_kwargs={
            "tensor_parallel_size": 2,
            "max_model_len": MAX_MODEL_LEN,
            "max_num_batched_tokens": MAX_NUM_BATCHED_TOKENS,
            "gpu_memory_utilization": GPU_MEMORY_UTILIZATION,
            "generation_config": "vllm",
            "compilation_config": CompilationConfig(cudagraph_mode="FULL_DECODE_ONLY"),
            "additional_config": ADDITIONAL_CONFIG,
            "enable_prefix_caching": False,
            "async_scheduling": True,
        },
        is_moe=False,
        max_tokens=MAX_TOKENS,
    )
