# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Numerical routing regressions using actual router methods on CPU tensors.

Native CANN operators and hardware availability are substituted. These tests
do not validate device implementations or claim NPU performance.
"""

import ast
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[3]


def router_class(filename, name, base=object):
    path = ROOT / "vllm_ascend/ops/fused_moe/router" / filename
    tree = ast.parse(path.read_text(encoding="utf-8"))
    cls = next(node for node in tree.body if isinstance(node, ast.ClassDef) and node.name == name)
    cls.bases = [ast.Name(id="Base", ctx=ast.Load())]
    cls.body = [
        node
        for node in cls.body
        if isinstance(node, ast.FunctionDef)
        and node.name
        in (
            "_compute_routing",
            "_compute_native_routing",
            "_renormalize_topk_weights",
            "_native_grouped_topk",
            "_can_fuse_gating_map",
            "_get_gating_map_table",
        )
    ]
    scope = {
        "torch": torch,
        "F": F,
        "Base": base,
        "DEEPSEEK_V4_IMAGE_SENTINEL_COUNT": 5,
        "enable_custom_op": lambda: True,
        "use_allgather_eplb": lambda: False,
    }
    exec(compile(ast.fix_missing_locations(ast.Module(body=[cls], type_ignores=[])), str(path), "exec"), scope)
    return scope[name]


def router(scoring, *, fused=False, renormalize=True):
    cls = router_class("grouped_topk_router.py", "AscendGroupedTopKRouter")
    if fused:
        cls = router_class("fused_topk_router.py", "AscendFusedTopKRouter", cls)
    owner = cls()
    owner.scoring_func = scoring
    owner.top_k = 2
    owner.renormalize = renormalize
    owner.routed_scaling_factor = 1.75
    owner.use_grouped_topk = False
    owner.num_expert_group = owner.topk_group = 1
    owner.e_score_correction_bias = None
    owner.tid2eid = None
    owner.bias_vl = None
    owner.image_sentinel_lo = 129257
    owner.is_fused_supported = lambda _: True
    owner._expert_pool_binding = None
    owner._use_gating_top_k_with_map = None
    owner.eplb_state = None
    owner.capture_fn = None
    return owner


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32])
@pytest.mark.parametrize("renormalize", [False, True])
def test_sqrtsoftplus_preserves_fp32_scores_bias_selection_and_tie_order(dtype, renormalize):
    logits = torch.tensor([[0, 0, -3, -4], [-3, 2, 1, 0]], dtype=dtype)
    owner = router("sqrtsoftplus", renormalize=renormalize)
    owner.e_score_correction_bias = torch.tensor([0.0, 0.0, 0.1, 0.0])
    weights, ids = owner._compute_routing(logits, logits, torch.int64)
    expected_ids = torch.tensor([[0, 1], [1, 2]])
    scores = F.softplus(logits.float()).sqrt().gather(1, expected_ids)
    if renormalize:
        scores /= scores.sum(dim=-1, keepdim=True)
    assert weights.dtype == torch.float32 and ids.dtype == torch.int64
    torch.testing.assert_close(ids, expected_ids, rtol=0, atol=0)
    torch.testing.assert_close(weights, scores * owner.routed_scaling_factor, rtol=0, atol=0)


def test_hash_fallback_reads_token_table_and_masks_dummy_token_id():
    owner = router("sqrtsoftplus")
    owner.tid2eid = torch.tensor([[3, 1], [0, 2]])
    logits = torch.tensor([[1, 2, 3, 4], [4, 3, 2, 1]], dtype=torch.bfloat16)
    weights, ids = owner._compute_routing(logits, logits, torch.int32, input_ids=torch.tensor([-1, 1]))
    expected_ids = torch.tensor([[3, 1], [0, 2]])
    scores = F.softplus(logits.float()).sqrt().gather(1, expected_ids)
    torch.testing.assert_close(ids, expected_ids.to(torch.int32), rtol=0, atol=0)
    torch.testing.assert_close(weights, scores / scores.sum(-1, keepdim=True) * 1.75, rtol=0, atol=0)


@pytest.mark.parametrize("fused_fallback", [False, True])
@pytest.mark.parametrize("with_bias", [False, True])
def test_sqrtsoftplus_preserves_general_grouped_routing(fused_fallback, with_bias):
    owner = router("sqrtsoftplus", fused=fused_fallback)
    owner.use_grouped_topk = True
    owner.num_expert_group = 2
    owner.topk_group = 1
    owner.is_fused_supported = lambda _: False
    logits = torch.tensor([[1.0, 2.0, 3.0, 4.0], [4.0, 3.0, 2.0, 1.0]])
    if with_bias:
        owner.e_score_correction_bias = torch.tensor([4.0, 4.0, 0.0, 0.0])
    weights, ids = owner._compute_routing(logits, logits, torch.int32)
    expected_ids = torch.tensor([[0, 1], [0, 1]] if with_bias else [[2, 3], [0, 1]])
    torch.testing.assert_close(ids.long().sort(dim=-1).values, expected_ids)
    scores = F.softplus(logits).sqrt().gather(1, ids.long())
    torch.testing.assert_close(weights, scores / scores.sum(-1, keepdim=True) * owner.routed_scaling_factor)


@pytest.mark.parametrize("renormalize", [False, True])
def test_fused_sqrtsoftplus_normalizes_then_scales_once(monkeypatch, renormalize):
    owner = router("sqrtsoftplus", fused=True, renormalize=renormalize)
    logits = torch.tensor([[-1, 0, 2, 3]], dtype=torch.bfloat16)
    selected = torch.tensor([[2, 3]], dtype=torch.int32)
    scores = F.softplus(logits.float()).sqrt().gather(1, selected.long())
    calls = []

    def native(**kwargs):
        calls.append(kwargs)
        return scores / scores.sum(-1, keepdim=True) * kwargs["routed_scaling_factor"], selected, None

    monkeypatch.setattr(torch.ops._C_ascend, "moe_gating_top_k_hash", native, raising=False)
    weights, ids = owner._compute_routing(logits, logits, torch.int32)
    assert calls[0]["x"].dtype == torch.float32
    assert calls[0]["renorm"] == 0 and calls[0]["routed_scaling_factor"] == owner.routed_scaling_factor
    expected = scores / scores.sum(-1, keepdim=True) if renormalize else scores
    torch.testing.assert_close(weights, expected * 1.75, rtol=0, atol=0)
    torch.testing.assert_close(ids, selected, rtol=0, atol=0)


@pytest.mark.parametrize("physical_first", [2, 4], ids=["reordered", "redundant"])
@pytest.mark.parametrize(
    "scoring,renormalize",
    [("sqrtsoftplus", False), ("sqrtsoftplus", True), ("softmax", False), ("softmax", True), ("sigmoid", True)],
)
def test_fused_eplb_weights_use_logical_expert_ids(monkeypatch, physical_first, scoring, renormalize):
    owner = router(scoring, fused=True, renormalize=renormalize)
    logits = torch.tensor([[4.0, 3.0, 2.0, 1.0]])
    logical_ids = torch.tensor([[0, 1]], dtype=torch.int32)
    table = torch.tensor([[physical_first, 1, 0, 3]], dtype=torch.int32)
    physical_ids = table[0, logical_ids.long()]
    owner.eplb_state = SimpleNamespace(expert_replica_routing_table=table)
    owner._validate_eplb_state = Mock()
    scores = {
        "sqrtsoftplus": lambda x: F.softplus(x).sqrt(),
        "softmax": lambda x: x.softmax(-1),
        "sigmoid": lambda x: x.sigmoid(),
    }[scoring](logits).gather(1, logical_ids.long())
    expected = scores / scores.sum(-1, keepdim=True) if renormalize else scores
    expected = expected * owner.routed_scaling_factor

    def native(**kwargs):
        # The hash kernel normalizes sqrtsoftplus weights even for renorm=0.
        native_scores = scores / scores.sum(-1, keepdim=True) if scoring == "sqrtsoftplus" or renormalize else scores
        native_weights = native_scores * kwargs["routed_scaling_factor"]
        ids = physical_ids if kwargs["expert_replica_routing_table"] is not None else logical_ids
        return native_weights, ids, None

    native_op = Mock(side_effect=native)
    standalone_map = Mock(side_effect=lambda ids, mapping: mapping[0, ids.long()])
    monkeypatch.setattr(torch.ops._C_ascend, "moe_gating_top_k_hash", native_op, raising=False)
    monkeypatch.setattr(torch.ops.vllm, "ascend_eplb_map_to_physical", standalone_map, raising=False)
    apply_mapping = source_method(
        "vllm_ascend/patch/platform/patch_fused_moe.py",
        None,
        "_ascend_apply_eplb_mapping",
        use_allgather_eplb=lambda: False,
    )

    weights, selected = owner._compute_routing(logits, logits, torch.int32)
    mapped = apply_mapping(owner, selected)

    torch.testing.assert_close(weights, expected)
    torch.testing.assert_close(mapped, physical_ids)
    fused_mapping = scoring != "sqrtsoftplus" or renormalize
    assert owner._use_gating_top_k_with_map is fused_mapping
    assert (native_op.call_args.kwargs["expert_replica_routing_table"] is table) is fused_mapping
    if fused_mapping:
        standalone_map.assert_not_called()
    else:
        torch.testing.assert_close(selected, logical_ids)
        standalone_map.assert_called_once_with(selected, table)
        owner._validate_eplb_state.assert_called_once()


@pytest.mark.parametrize("scoring", ["softmax", "sigmoid"])
def test_other_unfused_scoring_paths_preserve_weights_and_indices(scoring):
    owner = router(scoring)
    logits = torch.tensor([[-2.0, 0.25, 1.5, 3.0]])
    weights, ids = owner._compute_routing(logits, logits, torch.int32)
    probabilities = logits.softmax(-1) if scoring == "softmax" else logits.sigmoid()
    values, indices = probabilities.topk(2, dim=-1)
    torch.testing.assert_close(ids, indices.to(torch.int32), rtol=0, atol=0)
    torch.testing.assert_close(weights, values / values.sum(-1, keepdim=True) * 1.75, rtol=0, atol=0)


def source_method(relative, class_name, method_name, **scope):
    path = ROOT / relative
    tree = ast.parse(path.read_text(encoding="utf-8"))
    body = tree.body
    if class_name is not None:
        body = next(node.body for node in body if isinstance(node, ast.ClassDef) and node.name == class_name)
    method = next(node for node in body if isinstance(node, ast.FunctionDef) and node.name == method_name)
    namespace = {"torch": torch, "F": F, **scope}
    exec(compile(ast.Module(body=[method], type_ignores=[]), str(path), "exec"), namespace)
    return namespace[method_name]


@pytest.mark.parametrize("quantization", ["ascend", "deepseek_v4_fp8", None])
def test_gate_constructor_preserves_bf16_parameters_and_fp32_logits(quantization):
    path = ROOT / "vllm_ascend/models/deepseek_v4/model.py"
    cls = next(
        node
        for node in ast.parse(path.read_text(encoding="utf-8")).body
        if isinstance(node, ast.ClassDef) and node.name == "DeepseekV4MoE"
    )
    init = next(node for node in cls.body if isinstance(node, ast.FunctionDef) and node.name == "__init__")
    first = next(
        i
        for i, node in enumerate(init.body)
        if isinstance(node, ast.Assign) and ast.unparse(node.targets[0]) == "self.gate"
    )
    owner = SimpleNamespace(n_routed_experts=2)
    scope = {
        "torch": torch,
        "self": owner,
        "quant_config": None if quantization is None else SimpleNamespace(get_name=lambda: quantization),
        "config": SimpleNamespace(hidden_size=2),
        "prefix": "model.layers.0.mlp",
        "GateLinear": lambda **kwargs: SimpleNamespace(**kwargs),
    }
    exec(compile(ast.Module(body=[init.body[first]], type_ignores=[]), str(path), "exec"), scope)
    assert owner.gate.out_dtype == torch.float32
    assert owner.gate.return_bias is False
    assert owner.gate.params_dtype is None
    assert not hasattr(owner.gate, "precast_fp32_weight")


@pytest.mark.parametrize("quantization", ["ascend", "deepseek_v4_fp8", None])
def test_decoder_uses_bf16_norm_output_for_all_quantizations(quantization):
    path = ROOT / "vllm_ascend/models/deepseek_v4/model.py"
    cls = next(
        node
        for node in ast.parse(path.read_text(encoding="utf-8")).body
        if isinstance(node, ast.ClassDef) and node.name == "DeepseekV4DecoderLayer"
    )
    hidden = torch.ones(1, 2, dtype=torch.bfloat16)
    fp32 = torch.tensor([[1.001, 1.002]])
    owner = SimpleNamespace(
        hc_pre=lambda x, *_: (x, None, None),
        hc_post=lambda x, *_: x,
        hc_attn_fn=None,
        hc_attn_scale=None,
        hc_attn_base=None,
        hc_ffn_fn=None,
        hc_ffn_scale=None,
        hc_ffn_base=None,
        input_layernorm=lambda x: x,
        use_sequence_parallel_moe=False,
        self_attn=lambda **kwargs: kwargs["hidden_states"],
        rms_norm_cast=Mock(return_value=(hidden, fp32)),
        post_attention_layernorm=Mock(return_value=hidden),
        mlp=Mock(return_value=hidden),
    )
    output, _ = source_method("vllm_ascend/models/deepseek_v4/model.py", cls.name, "forward")(
        owner, torch.tensor([0]), hidden, None
    )
    assert output is hidden
    owner.rms_norm_cast.assert_not_called()
    owner.post_attention_layernorm.assert_called_once()
    assert "hidden_states_fp32" not in owner.mlp.call_args.kwargs
