# SPDX-License-Identifier: Apache-2.0
"""End-to-end batch invariance for DeepSeek-V3.2 sparse attention."""

import pytest

from tests.e2e.common.rlhf.batch_invariant.common import assert_bitwise_batch_invariance, model_kwargs

MODEL = "deepseek-ai/DeepSeek-V3.2"

# Keep the first MoE layer as well as the three dense layers. As in the
# Qwen3 case, use dummy weights; remove the checkpoint's FP8 metadata so
# the test exercises the BF16 Lightning Indexer and sparse attention.
OVERRIDES = {"num_hidden_layers": 4, "num_nextn_predict_layers": 0, "quantization_config": None}


@pytest.mark.e2e_model(MODEL)
@pytest.mark.e2e_coverage(
    arch="moe",
    feature="batch_invariant,logprobs",
    parallel="TP",
    deploy="pd_mix",
    hardware="A3",
    quantization="BF16",
    graph_mode="full_and_piecewise",
)
@pytest.mark.model(**model_kwargs(MODEL, overrides=OVERRIDES))
def test_deepseek_v32_bitwise_batch_invariance(vllm_runner):
    """Compare generated token IDs and every selected-token FP32 logprob at BS1 and BS32."""
    assert_bitwise_batch_invariance(vllm_runner)
