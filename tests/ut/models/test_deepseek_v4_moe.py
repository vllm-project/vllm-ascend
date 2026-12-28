# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project

from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
import torch
from torch import nn
from vllm.model_executor.layers.fused_moe.router.fused_topk_bias_router import (
    FusedTopKBiasRouter,
)
from vllm.model_executor.layers.fused_moe.router.router_factory import (
    create_fused_moe_router,
)

from vllm_ascend.models.deepseek_v4 import model as deepseek_v4_module
from vllm_ascend.models.deepseek_v4 import mtp as mtp_module
from vllm_ascend.models.deepseek_v41 import model as deepseek_v41_module
from vllm_ascend.models.deepseek_v41.model import DeepseekV41MoE
from vllm_ascend.ops.fused_moe.router.fused_topk_router import (
    select_deepseek_v4_vision_experts,
)


class _FakeGate(nn.Module):
    pass


class _FakeMoERunner(nn.Module):
    def __init__(self, router):
        super().__init__()
        self.router = router
        self.is_internal_router = True
        self.input_ids = None

    def forward(self, hidden_states, router_logits, input_ids=None):
        self.input_ids = input_ids
        return hidden_states


@pytest.mark.parametrize("moe_cls", [deepseek_v4_module.DeepseekV4MoE, DeepseekV41MoE])
@pytest.mark.parametrize("internal_router", [True, False])
def test_moe_routes_normalized_bf16_input(moe_cls, internal_router):
    hidden = torch.rand(3, 8, dtype=torch.bfloat16)
    logits = torch.rand(3, 4, dtype=torch.float32)
    moe = moe_cls.__new__(moe_cls)
    nn.Module.__init__(moe)
    moe.is_sequence_parallel = False
    moe.tp_size = 1
    moe.gate = MagicMock(return_value=logits, tid2eid=None)
    moe.experts = MagicMock(is_internal_router=internal_router, return_value=hidden)

    moe(hidden)

    expert_args = moe.experts.call_args.kwargs
    if internal_router:
        moe.gate.assert_not_called()
        assert expert_args["router_logits"] is expert_args["hidden_states"]
        torch.testing.assert_close(expert_args["router_logits"], hidden)
    else:
        assert moe.gate.call_args.args[0] is expert_args["hidden_states"]
        assert moe.gate.call_args.args[0].dtype == torch.bfloat16
        assert expert_args["router_logits"] is logits


def test_deepseek_v4_hash_layer_uses_upstream_hash_router(monkeypatch):
    gate = _FakeGate()

    def build_runner(**kwargs):
        router = create_fused_moe_router(
            top_k=kwargs["top_k"],
            global_num_experts=kwargs["num_experts"],
            renormalize=kwargs["renormalize"],
            use_grouped_topk=kwargs.get("use_grouped_topk", False),
            num_expert_group=kwargs.get("num_expert_group"),
            topk_group=kwargs.get("topk_group"),
            scoring_func=kwargs["scoring_func"],
            routed_scaling_factor=kwargs["routed_scaling_factor"],
            e_score_correction_bias=kwargs["e_score_correction_bias"],
            hash_indices_table=kwargs["hash_indices_table"],
        )
        return _FakeMoERunner(router)

    fused_moe = MagicMock(side_effect=build_runner)
    ep_group = SimpleNamespace(
        device_group=SimpleNamespace(size=lambda: 1),
        rank_in_group=0,
    )
    config = SimpleNamespace(
        hidden_act="silu",
        hidden_size=8,
        moe_intermediate_size=16,
        n_routed_experts=4,
        n_shared_experts=None,
        norm_topk_prob=True,
        num_experts_per_tok=2,
        num_hash_layers=1,
        routed_scaling_factor=1.5,
        scoring_func="sqrtsoftplus",
        swiglu_limit=10.0,
        vocab_size=32,
    )
    parallel_config = SimpleNamespace(
        enable_eplb=False,
        eplb_config=SimpleNamespace(num_redundant_experts=0),
        use_sequence_parallel_moe=False,
    )

    monkeypatch.setattr(deepseek_v4_module, "FusedMoEFactory", fused_moe)
    monkeypatch.setattr(deepseek_v4_module, "GateLinear", lambda *args, **kwargs: gate)
    monkeypatch.setattr(deepseek_v4_module, "get_ep_group", lambda: ep_group)
    monkeypatch.setattr(deepseek_v4_module, "get_tensor_model_parallel_rank", lambda: 0)
    monkeypatch.setattr(deepseek_v4_module, "get_tensor_model_parallel_world_size", lambda: 1)
    monkeypatch.setattr(
        deepseek_v4_module,
        "get_ascend_config",
        lambda: SimpleNamespace(mix_placement=False),
    )
    monkeypatch.setattr(deepseek_v4_module.rocm_aiter_ops, "is_fused_moe_enabled", lambda: False)
    monkeypatch.setattr(
        deepseek_v4_module.rocm_aiter_ops,
        "is_fusion_moe_shared_experts_enabled",
        lambda: False,
    )

    moe = deepseek_v4_module.DeepseekV4MoE(
        config=config,
        parallel_config=parallel_config,
        prefix="model.layers.0.mlp",
    )

    kwargs = fused_moe.call_args.kwargs
    assert "use_grouped_topk" not in kwargs
    assert "num_expert_group" not in kwargs
    assert "topk_group" not in kwargs
    assert kwargs["hash_indices_table"] is moe.gate.tid2eid
    assert isinstance(moe.experts.router, FusedTopKBiasRouter)
    assert moe.experts.router._hash_indices_table is moe.gate.tid2eid

    input_ids = torch.tensor([11, 22])
    moe(torch.randn(2, config.hidden_size), input_ids=input_ids)
    assert moe.experts.input_ids is input_ids

    with pytest.raises(ValueError, match="hash MoE routing requires input_ids"):
        moe(torch.randn(2, config.hidden_size))


def test_deepseek_v4_hash_tid2eid_has_unique_experts_per_row(monkeypatch):
    gate = _FakeGate()
    fused_moe = MagicMock(return_value=_FakeMoERunner(MagicMock()))
    ep_group = SimpleNamespace(
        device_group=SimpleNamespace(size=lambda: 1),
        rank_in_group=0,
    )
    config = SimpleNamespace(
        hidden_act="silu",
        hidden_size=8,
        moe_intermediate_size=16,
        n_routed_experts=16,
        n_shared_experts=None,
        norm_topk_prob=True,
        num_experts_per_tok=4,
        num_hash_layers=1,
        routed_scaling_factor=1.5,
        scoring_func="sqrtsoftplus",
        swiglu_limit=10.0,
        vocab_size=128,
    )
    parallel_config = SimpleNamespace(
        enable_eplb=False,
        eplb_config=SimpleNamespace(num_redundant_experts=0),
        use_sequence_parallel_moe=False,
    )

    monkeypatch.setattr(deepseek_v4_module, "FusedMoEFactory", fused_moe)
    monkeypatch.setattr(deepseek_v4_module, "GateLinear", lambda *args, **kwargs: gate)
    monkeypatch.setattr(deepseek_v4_module, "get_ep_group", lambda: ep_group)
    monkeypatch.setattr(deepseek_v4_module, "get_tensor_model_parallel_rank", lambda: 0)
    monkeypatch.setattr(deepseek_v4_module, "get_tensor_model_parallel_world_size", lambda: 1)
    monkeypatch.setattr(
        deepseek_v4_module,
        "get_ascend_config",
        lambda: SimpleNamespace(mix_placement=False),
    )
    monkeypatch.setattr(deepseek_v4_module.rocm_aiter_ops, "is_fused_moe_enabled", lambda: False)
    monkeypatch.setattr(
        deepseek_v4_module.rocm_aiter_ops,
        "is_fusion_moe_shared_experts_enabled",
        lambda: False,
    )

    moe = deepseek_v4_module.DeepseekV4MoE(
        config=config,
        parallel_config=parallel_config,
        prefix="model.layers.0.mlp",
    )

    tid2eid = moe.gate.tid2eid
    assert tid2eid is not None
    assert tid2eid.dtype == torch.int32
    assert tid2eid.shape == (config.vocab_size, config.num_experts_per_tok)
    assert tid2eid.min() >= 0
    assert tid2eid.max() < config.n_routed_experts
    for row in tid2eid:
        assert torch.unique(row).numel() == config.num_experts_per_tok


def test_deepseek_v4_vision_router_keeps_text_hash_and_applies_bias_vl():
    router_logits = torch.tensor(
        [
            [0.0, 1.0, 2.0, 3.0],
            [3.0, 2.0, 1.0, 0.0],
            [0.0, 1.0, 2.0, 3.0],
        ]
    )
    input_ids = torch.tensor([7, 129257, 129259])
    tid2eid = torch.zeros(32, 2, dtype=torch.long)
    tid2eid[7] = torch.tensor([1, 3])
    bias_vl = torch.tensor([0.0, 0.0, 10.0, 0.0])

    weights, expert_ids = select_deepseek_v4_vision_experts(
        router_logits=router_logits,
        input_ids=input_ids,
        tid2eid=tid2eid,
        bias_vl=bias_vl,
        text_bias=None,
        top_k=2,
        renormalize=True,
    )

    # In-vocabulary text keeps the checkpoint's deterministic hash route.
    assert expert_ids[0].tolist() == [1, 3]
    # All five sentinel ids use the dynamic vision route.
    assert expert_ids[1].tolist() == [2, 0]
    assert expert_ids[2].tolist() == [2, 3]
    assert torch.allclose(weights.sum(dim=-1), torch.ones(3))


def test_deepseek_v4_hash_vision_layer_exposes_bias_vl(monkeypatch):
    gate = _FakeGate()
    fused_moe = MagicMock(return_value=_FakeMoERunner(MagicMock()))
    ep_group = SimpleNamespace(
        device_group=SimpleNamespace(size=lambda: 1),
        rank_in_group=0,
    )
    config = SimpleNamespace(
        hidden_act="silu",
        hidden_size=8,
        moe_intermediate_size=16,
        n_routed_experts=4,
        n_shared_experts=None,
        norm_topk_prob=True,
        num_experts_per_tok=2,
        num_hash_layers=1,
        routed_scaling_factor=1.5,
        scoring_func="sqrtsoftplus",
        swiglu_limit=10.0,
        vision_n_layers=2,
        vocab_size=32,
    )
    parallel_config = SimpleNamespace(
        enable_eplb=False,
        eplb_config=SimpleNamespace(num_redundant_experts=0),
        use_sequence_parallel_moe=False,
    )

    monkeypatch.setattr(deepseek_v4_module, "FusedMoEFactory", fused_moe)
    monkeypatch.setattr(deepseek_v4_module, "GateLinear", lambda *args, **kwargs: gate)
    monkeypatch.setattr(deepseek_v4_module, "get_ep_group", lambda: ep_group)
    monkeypatch.setattr(deepseek_v4_module, "get_tensor_model_parallel_rank", lambda: 0)
    monkeypatch.setattr(deepseek_v4_module, "get_tensor_model_parallel_world_size", lambda: 1)
    monkeypatch.setattr(
        deepseek_v4_module,
        "get_ascend_config",
        lambda: SimpleNamespace(mix_placement=False),
    )
    monkeypatch.setattr(deepseek_v4_module.rocm_aiter_ops, "is_fused_moe_enabled", lambda: False)
    monkeypatch.setattr(
        deepseek_v4_module.rocm_aiter_ops,
        "is_fusion_moe_shared_experts_enabled",
        lambda: False,
    )

    moe = deepseek_v4_module.DeepseekV4MoE(
        config=config,
        parallel_config=parallel_config,
        prefix="model.layers.0.mlp",
    )

    assert moe.gate.bias_vl.shape == (config.n_routed_experts,)
    assert fused_moe.call_args.kwargs["bias_vl"] is moe.gate.bias_vl
    assert fused_moe.call_args.kwargs["e_score_correction_bias"] is None


def _make_gate_owner(with_correction_bias: bool, num_experts: int) -> nn.Module:
    gate = nn.Module()
    if with_correction_bias:
        gate.e_score_correction_bias = nn.Parameter(torch.zeros(num_experts))
    mlp = nn.Module()
    mlp.gate = gate
    layer = nn.Module()
    layer.mlp = mlp
    return layer


def test_hash_layer_router_bias_is_skipped_when_unused(monkeypatch):
    """Hash-router layers ship a router bias the Ascend model does not own.

    ``DeepseekV4MoE`` gives hash layers ``tid2eid`` and leaves
    ``e_score_correction_bias`` unset, while native DeepSeek-V4 checkpoints
    still store ``gate.bias`` for those layers. Loading it must be skipped
    rather than raising ``KeyError``.
    """
    num_experts = 4
    hash_layer = _make_gate_owner(with_correction_bias=False, num_experts=num_experts)
    dense_layer = _make_gate_owner(with_correction_bias=True, num_experts=num_experts)

    inner = nn.Module()
    inner.layers = nn.ModuleList([hash_layer, dense_layer])

    model = deepseek_v4_module.AscendDeepseekV4ForCausalLM.__new__(deepseek_v4_module.AscendDeepseekV4ForCausalLM)
    nn.Module.__init__(model)
    model.model = inner
    model.config = SimpleNamespace(
        n_routed_experts=num_experts,
        n_shared_experts=None,
        num_attention_heads=8,
    )
    model.num_redundant_experts = 0

    monkeypatch.setattr(deepseek_v4_module, "fused_moe_make_expert_params_mapping", lambda *a, **k: [])
    monkeypatch.setattr(deepseek_v4_module, "get_spec_layer_idx_from_weight_name", lambda *a, **k: None)
    monkeypatch.setattr(deepseek_v4_module, "is_pp_missing_parameter", lambda *a, **k: False)
    monkeypatch.setattr(deepseek_v4_module, "get_tensor_model_parallel_rank", lambda: 0)
    monkeypatch.setattr(deepseek_v4_module, "get_tensor_model_parallel_world_size", lambda: 1)
    monkeypatch.setattr(
        deepseek_v4_module,
        "get_ascend_config",
        lambda: SimpleNamespace(mix_placement=False),
    )
    monkeypatch.setattr(
        deepseek_v4_module.rocm_aiter_ops,
        "is_fusion_moe_shared_experts_enabled",
        lambda: False,
    )

    dense_bias = torch.full((num_experts,), 2.0)
    loaded_params = model.load_weights(
        [
            ("layers.0.ffn.gate.bias", torch.ones(num_experts)),
            ("layers.1.ffn.gate.bias", dense_bias),
        ]
    )

    assert "model.layers.0.mlp.gate.e_score_correction_bias" not in loaded_params
    assert "model.layers.1.mlp.gate.e_score_correction_bias" in loaded_params
    assert torch.allclose(dense_layer.mlp.gate.e_score_correction_bias, dense_bias)


@pytest.fixture(
    params=[
        (deepseek_v4_module, deepseek_v4_module.AscendDeepseekV4ForCausalLM),
        (mtp_module, mtp_module.DeepSeekV4MTP),
        (deepseek_v41_module, deepseek_v41_module.AscendDeepseekV41LLMForCausalLM),
    ],
    ids=["v4", "v4-mtp", "v4.1"],
)
def weight_loader_case(request, monkeypatch):
    module, model_cls = request.param
    config = SimpleNamespace(mix_placement=False)
    monkeypatch.setattr(module, "get_tensor_model_parallel_rank", lambda: 0)
    monkeypatch.setattr(module, "get_tensor_model_parallel_world_size", lambda: 1)
    monkeypatch.setattr(module, "get_ascend_config", lambda: config)
    model = model_cls.__new__(model_cls)
    nn.Module.__init__(model)
    model.config = SimpleNamespace(n_routed_experts=2, n_shared_experts=2, num_attention_heads=8)
    model.num_redundant_experts = 0
    model.quant_config = None
    model.use_flashmla = False
    model.model = nn.Module()
    model.model.has_engram = False
    layer = nn.Module()
    model.model.layers = nn.ModuleList([layer])
    prefix = "layers.0"
    if module is mtp_module:
        prefix = "mtp.0"
        layer.mtp_block = nn.Module()
        layer = layer.mtp_block
    layer.mlp = nn.Module()
    return model, layer.mlp, f"{prefix}.ffn", config


def test_load_weights_reports_only_local_experts(weight_loader_case):
    model, mlp, prefix, config = weight_loader_case
    mlp.experts = nn.Module()
    routed = mlp.experts.routed_experts = nn.Module()
    routed.w13_weight = nn.Parameter(torch.zeros(1), requires_grad=False)
    local_ids = {0}

    def load_expert(param, value, name, *, expert_id, shard_id, return_success):
        assert return_success and shard_id == "w1"
        if expert_id not in local_ids:
            return False
        param.copy_(value.reshape_as(param))
        return True

    routed.w13_weight.weight_loader = load_expert
    local = (f"{prefix}.experts.0.w1.weight", torch.tensor([1.0]))
    remote = (f"{prefix}.experts.1.w1.weight", torch.tensor([2.0]))
    expected = set(dict(model.named_parameters()))
    assert model.load_weights([remote]) == set()
    assert model.load_weights([local, remote]) == expected
    torch.testing.assert_close(routed.w13_weight, local[1])
    assert model.load_weights([remote, local]) == expected

    config.mix_placement = True
    shared = (f"{prefix}.shared_experts.w1.weight", torch.tensor([[3.0], [4.0]]))
    assert model.load_weights([shared]) == set()
    local_ids.add(3)
    assert model.load_weights([shared]) == expected
    torch.testing.assert_close(routed.w13_weight, shared[1][1])

    routed.w13_weight.weight_loader = MagicMock(side_effect=RuntimeError("expert load failed"))
    with pytest.raises(RuntimeError, match="expert load failed"):
        model.load_weights([local])


def test_load_weights_reports_plain_and_stacked_weights(weight_loader_case):
    model, mlp, prefix, _ = weight_loader_case
    mlp.down_proj = nn.Linear(1, 1, bias=False).requires_grad_(False)
    mlp.gate_up_proj = nn.Linear(1, 2, bias=False).requires_grad_(False)

    def load_shard(param, value, shard_id):
        param[shard_id].copy_(value[0])

    mlp.gate_up_proj.weight.weight_loader = load_shard
    plain = (f"{prefix}.down_proj.weight", torch.tensor([[3.0]]))
    stacked = (f"{prefix}.w3.weight", torch.tensor([[7.0]]))
    extra_bias = (f"{prefix}.down_proj.bias", torch.ones(1))
    assert model.load_weights([extra_bias]) == set()
    assert model.load_weights([plain, stacked]) == set(dict(model.named_parameters()))
    torch.testing.assert_close(mlp.down_proj.weight, plain[1])
    torch.testing.assert_close(mlp.gate_up_proj.weight[1], stacked[1][0])
