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
#
"""Qwen3.6-35B-A3B BF16 DFLASH acceptance on MRV2 over two NPUs.

Run "pytest tests/e2e/pull_request/two_card/model_runner_v2/test_qwen3_6_dflash.py".
"""

import os
from typing import Any
from unittest.mock import patch

import pytest
from vllm import SamplingParams
from vllm.config import CompilationConfig
from vllm.v1.core.single_type_kv_cache_manager import DFlashSlidingWindowManager

from tests.e2e.conftest import VllmRunner, wait_until_npu_memory_free
from tests.e2e.pull_request.utils import SPEC_DECODE_PROMPTS, _run_speculative_decoding

QWEN36_MOE_MODEL = "Qwen/Qwen3.6-35B-A3B"
QWEN36_DFLASH_DRAFT_MODEL = "rainney/AEON-DFlash-Qwen3.6-35B-A3B"
MODELS = [QWEN36_MOE_MODEL]
os.environ["VLLM_WORKER_MULTIPROC_METHOD"] = "spawn"

MAX_MODEL_LEN = 72320
MAX_NUM_BATCHED_TOKENS = 16384
GPU_MEMORY_UTILIZATION = 0.95


@pytest.mark.parametrize("model_name", MODELS)
@pytest.mark.parametrize(
    ("expected_acceptance_length", "num_speculative_tokens", "additional_config"),
    [
        pytest.param(
            4.0,
            7,
            {"ascend_compilation_config": {"enable_npugraph_ex": False}},
            id="dflash-qwen36-35b",
        ),
    ],
)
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
def test_qwen36_35b_dflash_acceptance_tp2(
    model_name,
    expected_acceptance_length,
    num_speculative_tokens,
    additional_config,
):
    _run_speculative_decoding(
        model_name=model_name,
        speculative_config={
            "method": "dflash",
            "model": QWEN36_DFLASH_DRAFT_MODEL,
            "num_speculative_tokens": num_speculative_tokens,
        },
        example_prompts=SPEC_DECODE_PROMPTS,
        expected_acceptance_length=expected_acceptance_length,
        runner_kwargs={
            "tensor_parallel_size": 2,
            "max_model_len": MAX_MODEL_LEN,
            "max_num_batched_tokens": MAX_NUM_BATCHED_TOKENS,
            "gpu_memory_utilization": GPU_MEMORY_UTILIZATION,
            "generation_config": "vllm",
            "compilation_config": CompilationConfig(cudagraph_mode="FULL_DECODE_ONLY"),
            "additional_config": additional_config,
            "enable_prefix_caching": False,
            "async_scheduling": True,
        },
        is_moe=True,
        max_tokens=8192,
    )


def _enable_dflash_swa(config):
    # The override runs for both target and draft. Only the draft has dflash_config.
    if getattr(config, "dflash_config", None) is not None:
        config.dflash_config.update(use_swa=True, swa_window_size=256)
    return config


class DFlashCacheWorker:
    model_runner: Any

    def has_dflash_window(self):
        groups = self.model_runner.kv_cache_config.kv_cache_groups
        return any(issubclass(group.manager_cls, DFlashSlidingWindowManager) for group in groups)


@wait_until_npu_memory_free(0.8)
def test_qwen36_dflash_prompt_tail_tp2():
    with VllmRunner(
        QWEN36_MOE_MODEL,
        tensor_parallel_size=2,
        distributed_executor_backend="mp",
        enforce_eager=True,
        max_model_len=4096,
        gpu_memory_utilization=GPU_MEMORY_UTILIZATION,
        enable_prefix_caching=True,
        prefix_match_unit=64,
        hf_overrides=_enable_dflash_swa,
        worker_extension_cls=f"{__name__}.DFlashCacheWorker",
        speculative_config={"method": "dflash", "model": QWEN36_DFLASH_DRAFT_MODEL, "num_speculative_tokens": 7},
    ) as runner:
        llm = runner.model
        assert llm.collective_rpc("has_dflash_window") == [True, True]
        prefix = llm.get_tokenizer().encode("The quick brown fox jumps over the lazy dog. " * 64)[:320]
        sampling = SamplingParams(temperature=0.0, max_tokens=8)
        llm.generate([{"prompt_token_ids": prefix + [13]}], sampling)
        (warm,) = llm.generate([{"prompt_token_ids": prefix + [42]}], sampling)
        assert warm.num_cached_tokens == 320
