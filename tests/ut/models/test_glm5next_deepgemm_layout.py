# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project

from types import SimpleNamespace

import pytest
from torch import nn

from vllm_ascend.models.glm5next import model as glm_model
from vllm_ascend.ops.fused_moe.deepgemm_mega_moe import DeepGemmPackedWeights


@pytest.mark.parametrize(("shared_experts", "expected"), [(1, 1), (None, 0)])
def test_glm5next_moe_declares_native_w4a4_packed_weights(monkeypatch, shared_experts, expected):
    monkeypatch.setattr(glm_model, "get_tensor_model_parallel_world_size", lambda: 1)
    monkeypatch.setattr(glm_model, "get_tensor_model_parallel_rank", lambda: 0)
    ep_group = SimpleNamespace(
        device_group=SimpleNamespace(size=lambda: 2),
        rank_in_group=0,
    )
    monkeypatch.setattr(glm_model, "get_ep_group", lambda: ep_group)
    monkeypatch.setattr(glm_model, "_get_moe_router_dtype", lambda _config: None)
    gate = SimpleNamespace(out_dtype=None, e_score_correction_bias=None)
    monkeypatch.setattr(glm_model, "GateLinear", lambda *args, **kwargs: gate)
    monkeypatch.setattr(glm_model, "Glm5NextMLP", lambda *args, **kwargs: nn.Identity())
    captured = {}

    def fused_moe_factory(**kwargs):
        captured.update(kwargs)
        return nn.Module()

    monkeypatch.setattr(glm_model, "FusedMoEFactory", fused_moe_factory)
    config = SimpleNamespace(
        routed_scaling_factor=1.0,
        n_routed_experts=4,
        n_shared_experts=shared_experts,
        hidden_act="silu",
        topk_method="greedy",
        n_group=1,
        topk_group=1,
        num_experts_per_tok=2,
        hidden_size=16,
        moe_intermediate_size=8,
        norm_topk_prob=True,
        scoring_func="softmax",
        swiglu_limit=None,
    )
    parallel_config = SimpleNamespace(
        use_sequence_parallel_moe=False,
        eplb_config=SimpleNamespace(num_redundant_experts=0),
        enable_eplb=False,
    )

    glm_model.Glm5NextMoE(
        config=config,
        parallel_config=parallel_config,
        quant_config=object(),
        prefix="layers.0.mlp",
    )

    assert captured["routed_experts_args"] == {
        "deepgemm_packed_weights": DeepGemmPackedWeights(num_shared_experts=expected, mma_type="fp4xfp4")
    }
