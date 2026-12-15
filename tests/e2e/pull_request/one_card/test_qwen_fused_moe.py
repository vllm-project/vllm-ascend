# SPDX-License-Identifier: Apache-2.0
"""Real-weight P fusion / D original-path acceptance with Mooncake roles."""

import uuid

import pytest
from vllm.utils.network_utils import get_open_port

from tests.e2e.conftest import VllmRunner, wait_until_npu_memory_free

MODEL = "Eco-Tech/Qwen3.6-35B-A3B-w4a8"
PROMPTS = ["The capital of France is", "1 + 1 =", "请用一句话介绍北京。"]


def adapter_count(model):
    return sum(hasattr(layer, "_qwen_moe_adapter") for layer in model.modules())


@wait_until_npu_memory_free()
@pytest.mark.parametrize("enforce_eager", [True, False])
@pytest.mark.parametrize("role", ["kv_producer", "kv_consumer"])
def test_qwen_real_weights_p_fusion_and_d_original_match_off(enforce_eager, role):
    pytest.importorskip("mooncake")
    if role == "kv_producer":
        pytest.importorskip("flashinfer.fused_moe")
    results = []
    for mode in ("off", "required"):
        with VllmRunner(
            MODEL,
            max_model_len=1024,
            max_num_batched_tokens=128,
            tensor_parallel_size=1,
            enforce_eager=enforce_eager,
            compilation_config={
                "mode": 3,
                "cudagraph_mode": "PIECEWISE" if role == "kv_producer" else "FULL_DECODE_ONLY",
                "cudagraph_capture_sizes": [1, 4],
            },
            kv_transfer_config={
                "kv_connector": "MooncakeConnectorV2",
                "kv_role": role,
                "kv_buffer_device": "npu",
                "kv_port": get_open_port(),
                "engine_id": uuid.uuid4().hex,
                "kv_connector_extra_config": {
                    "use_ascend_direct": True,
                    "prefill": {"dp_size": 1, "tp_size": 1},
                    "decode": {"dp_size": 1, "tp_size": 1},
                },
            },
            quantization="ascend",
            seed=1024,
            additional_config={"ascend_fusion_config": {"qwen_add_rms_norm_moe": mode}},
        ) as runner:
            expected_count = 40 if role == "kv_producer" and mode == "required" else 0
            assert runner.model.apply_model(adapter_count) == [expected_count]
            results.append(runner.generate_greedy(PROMPTS, max_tokens=8))
    # Deliberately strict smoke: any divergence must be reviewed with the
    # teacher-forced layer/logit checks before enabling this backend.
    assert results[0] == results[1]
