# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Ascend project

import os

import pytest
from vllm import SamplingParams
from vllm.v1.metrics.reader import Counter

from tests.e2e.conftest import VllmRunner, wait_until_npu_memory_free
from tests.e2e.pull_request.utils import SPEC_DECODE_PROMPTS, assert_valid_generation_outputs

NUM_SPECULATIVE_TOKENS = 4
os.environ["VLLM_WORKER_MULTIPROC_METHOD"] = "spawn"


@pytest.mark.parametrize(
    ("model_name", "speculative_config"),
    [
        pytest.param(
            "Qwen/Qwen3-4B",
            {
                "method": "eagle3",
                "model": "AngelSlim/Qwen3-4B_eagle3",
                "num_speculative_tokens": NUM_SPECULATIVE_TOKENS,
                "enable_adaptive_verification": True,
                "draft_early_exit": True,
            },
            id="eagle3",
        ),
        pytest.param(
            "Qwen/Qwen3.5-0.8B",
            {
                "method": "qwen3_5_mtp",
                "num_speculative_tokens": NUM_SPECULATIVE_TOKENS,
                "enable_adaptive_verification": True,
                "draft_early_exit": True,
            },
            id="mtp",
        ),
    ],
)
@wait_until_npu_memory_free(target_free_percentage=0.8)
def test_draft_early_exit_smoke(model_name, speculative_config):
    prompts = SPEC_DECODE_PROMPTS[:4]
    with VllmRunner(
        model_name,
        dtype="bfloat16",
        max_model_len=1024,
        max_num_seqs=len(prompts),
        gpu_memory_utilization=0.8,
        enable_prefix_caching=False,
        async_scheduling=True,
        disable_log_stats=False,
        speculative_config=speculative_config,
        compilation_config={"cudagraph_mode": "FULL_DECODE_ONLY"},
    ) as vllm_model:
        model = vllm_model.model
        vocab_size = model.llm_engine.model_config.get_vocab_size()
        outputs = model.generate(prompts, SamplingParams(temperature=0.0, max_tokens=32))
        metrics = model.get_metrics()

    assert_valid_generation_outputs(outputs, len(prompts), vocab_size)
    num_drafts = 0
    for metric in metrics:
        if metric.name == "vllm:spec_decode_num_drafts":
            assert isinstance(metric, Counter)
            num_drafts += metric.value
    assert num_drafts > 0
