# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project

from types import SimpleNamespace

import pytest
from torch import nn

from vllm_ascend.models.deepseek_v41 import model as v41_model
from vllm_ascend.ops.fused_moe.deepgemm_mega_moe import DeepGemmPackedWeights


@pytest.mark.parametrize(
    ("description", "is_draft", "shared_experts", "mix_placement", "expected_shared"),
    [
        ({"model_quant_type": "W4A4_MXFP4"}, False, 1, False, 1),
        ({"model_quant_type": "W4A4_MXFP4"}, False, None, False, 0),
        ({"model_quant_type": "W4A4_MXFP4"}, True, 1, False, 1),
        ({"model_quant_type": "W4A4_MXFP4"}, False, 1, True, 0),
        ({"model_quant_type": "W4A8_MXFP"}, False, 1, False, None),
        (None, False, 1, False, None),
    ],
)
def test_deepseek_v41_moe_declares_packed_weights_for_native_w4a4(
    monkeypatch, description, is_draft, shared_experts, mix_placement, expected_shared
):
    monkeypatch.setattr(v41_model, "get_tensor_model_parallel_world_size", lambda: 1)
    monkeypatch.setattr(v41_model, "get_tensor_model_parallel_rank", lambda: 0)
    ep_group = SimpleNamespace(device_group=SimpleNamespace(size=lambda: 8), rank_in_group=0)
    monkeypatch.setattr(v41_model, "get_ep_group", lambda: ep_group)
    monkeypatch.setattr(
        v41_model,
        "get_ascend_config",
        lambda: SimpleNamespace(mix_placement=mix_placement, eplb_config=SimpleNamespace(mode="static")),
    )
    monkeypatch.setattr(v41_model, "is_deepgemm_mega_moe_requested", lambda: False)
    monkeypatch.setattr(v41_model, "GateLinear", lambda **_: SimpleNamespace())
    monkeypatch.setattr(v41_model, "DeepseekV41MLP", lambda **_: nn.Identity())
    captured = {}

    def fused_moe_factory(**kwargs):
        captured.update(kwargs)
        return nn.Module()

    monkeypatch.setattr(v41_model, "FusedMoEFactory", fused_moe_factory)
    config = SimpleNamespace(
        routed_scaling_factor=1.5,
        n_routed_experts=384,
        n_shared_experts=shared_experts,
        hidden_size=5120,
        moe_intermediate_size=2304,
        hidden_act="silu",
        swiglu_limit=10.0,
        num_hash_layers=0,
        num_experts_per_tok=6,
        norm_topk_prob=True,
        scoring_func="sqrtsoftplus",
        vocab_size=1024,
        vision_n_layers=0,
    )
    parallel_config = SimpleNamespace(
        use_sequence_parallel_moe=False,
        enable_eplb=False,
        eplb_config=SimpleNamespace(num_redundant_experts=0),
    )
    quant_config = None if description is None else SimpleNamespace(quant_description=description)
    prefix = "mtp.0.mlp" if is_draft else "model.layers.0.mlp"

    v41_model.DeepseekV41MoE(
        config=config,
        parallel_config=parallel_config,
        quant_config=quant_config,
        prefix=prefix,
        is_draft_layer=is_draft,
    )

    if expected_shared is None:
        assert "routed_experts_args" not in captured
    else:
        assert captured["routed_experts_args"] == {
            "deepgemm_packed_weights": DeepGemmPackedWeights(
                num_shared_experts=expected_shared,
                mma_type="fp4xfp4",
            )
        }
