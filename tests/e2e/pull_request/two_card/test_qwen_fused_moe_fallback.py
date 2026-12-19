# SPDX-License-Identifier: Apache-2.0
"""Real-checkpoint collective fallback; requires two NPUs and model access."""

import pytest

from tests.e2e.conftest import VllmRunner, wait_until_npu_memory_free

MODEL = "Eco-Tech/Qwen3.6-35B-A3B-w4a8"
PROMPTS = ["The capital of France is", "1 + 1 ="]


def count_adapters(model):
    return sum(hasattr(layer, "_qwen_moe_adapter") for layer in model.modules())


@pytest.mark.parametrize("expert_parallel", [False, True])
@wait_until_npu_memory_free()
def test_collective_auto_fallback_matches_off(expert_parallel):
    results = []
    for mode in ("off", "auto"):
        with VllmRunner(
            MODEL,
            max_model_len=1024,
            max_num_batched_tokens=128,
            tensor_parallel_size=2,
            enable_expert_parallel=expert_parallel,
            quantization="ascend",
            enforce_eager=True,
            seed=1024,
            distributed_executor_backend="mp",
            additional_config={"ascend_fusion_config": {"qwen_add_rms_norm_moe": mode}},
        ) as runner:
            assert runner.model.apply_model(count_adapters) == [0, 0]
            results.append(runner.generate_greedy(PROMPTS, max_tokens=8))
    assert results[0] == results[1]
