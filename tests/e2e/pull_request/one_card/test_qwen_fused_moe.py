# SPDX-License-Identifier: Apache-2.0
"""Real-weight A3 eager/graph acceptance; the optional 910C FlashInfer wheel is required."""

import pytest

from tests.e2e.conftest import VllmRunner, wait_until_npu_memory_free

MODEL = "Eco-Tech/Qwen3.6-35B-A3B-w4a8"
PROMPTS = ["The capital of France is", "1 + 1 =", "请用一句话介绍北京。"]


def adapter_count(model):
    return sum(hasattr(layer, "_qwen_moe_adapter") for layer in model.modules())


@wait_until_npu_memory_free()
@pytest.mark.parametrize("enforce_eager", [True, False])
def test_qwen_real_weights_required_matches_off(enforce_eager):
    pytest.importorskip("flashinfer.fused_moe")
    results = []
    for mode in ("off", "required"):
        with VllmRunner(
            MODEL,
            max_model_len=1024,
            max_num_batched_tokens=128,
            tensor_parallel_size=1,
            enforce_eager=enforce_eager,
            compilation_config={"mode": 3, "cudagraph_mode": "PIECEWISE", "cudagraph_capture_sizes": [1, 4]},
            quantization="ascend",
            seed=1024,
            additional_config={"ascend_fusion_config": {"qwen_add_rms_norm_moe": mode}},
        ) as runner:
            assert runner.model.apply_model(adapter_count) == ([40] if mode == "required" else [0])
            results.append(runner.generate_greedy(PROMPTS, max_tokens=8))
    # Deliberately strict smoke: any divergence must be reviewed with the
    # teacher-forced layer/logit checks before enabling this backend.
    assert results[0] == results[1]
