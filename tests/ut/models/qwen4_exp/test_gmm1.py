# SPDX-License-Identifier: Apache-2.0
from types import SimpleNamespace
from typing import Any
from unittest.mock import Mock

import pytest
import torch

from vllm_ascend.models.qwen4_exp import gmm1
from vllm_ascend.ops.fused_moe import moe_mlp
from vllm_ascend.ops.fused_moe.dataclass.moe_mlp import MoEMlpComputeInput
from vllm_ascend.quantization.methods.w4a8 import w4a8


def _make_moe_layer(use_expert_weight_list: bool = False, wrapped: bool = True):
    layer: Any = torch.nn.Module()
    method = w4a8.AscendW4A8DynamicFusedMoEMethod.__new__(w4a8.AscendW4A8DynamicFusedMoEMethod)
    method.tp_size = 1
    method.use_expert_weight_list = use_expert_weight_list
    layer.quant_method = SimpleNamespace(quant_method=method) if wrapped else method
    layer.w13_weight = torch.ones(2, 16, 8, dtype=torch.int32)
    layer.w2_weight = torch.ones(2, 32, 2, dtype=torch.int32)
    layer.w13_weight_scale = torch.ones(2, 64, dtype=torch.int64)
    layer.w2_weight_scale = torch.ones(2, 64, dtype=torch.int64)
    layer.w13_scale_bias = torch.ones(2, 64, dtype=torch.float32)
    return layer, method


def _setup_mocks(
    monkeypatch,
    *,
    fusion: bool = True,
    cann_available: bool = True,
    npu_format: int = w4a8.ACL_FORMAT_FRACTAL_NZ_C0_16,
):
    ops = Mock(**{"is_cann_weight_nz_v2_available.return_value": cann_available})
    fusion_fn = Mock(return_value=fusion)
    for target, attr, val in (
        (torch.ops, "_C_ascend", ops),
        (gmm1.torch_npu, "get_npu_format", Mock(return_value=npu_format)),
        (gmm1, "enable_fusion_gmmswigluquant", fusion_fn),
        (w4a8, "enable_fusion_gmmswigluquant", fusion_fn),
        (w4a8.torch_npu, "npu_grouped_matmul", ops.npu_grouped_matmul),
        (moe_mlp, "maybe_record_event", Mock()),
    ):
        monkeypatch.setattr(target, attr, val)
    return ops, fusion_fn


def test_binding_idempotency_reset_and_mtp_isolation(monkeypatch):
    ops, fusion_fn = _setup_mocks(monkeypatch)
    main_layer, main_method = _make_moe_layer()
    _, mtp_method = _make_moe_layer(wrapped=False)
    model = torch.nn.ModuleList([main_layer])

    assert gmm1.refresh_cann_weight_nz_gmm1_bindings(model) == 1
    assert gmm1.refresh_cann_weight_nz_gmm1_bindings(model) == 1
    assert getattr(main_method.apply_gmm1_act_quant, "__func__", None) is gmm1._apply_cann_weight_nz_gmm1
    assert "apply_gmm1_act_quant" not in mtp_method.__dict__

    for target, attr, val in (
        (fusion_fn, "return_value", False),
        (ops.is_cann_weight_nz_v2_available, "return_value", False),
        (main_method, "use_expert_weight_list", True),
    ):
        with monkeypatch.context() as ctx:
            ctx.setattr(target, attr, val)
            assert gmm1.refresh_cann_weight_nz_gmm1_bindings(model) == 0
            assert "apply_gmm1_act_quant" not in main_method.__dict__


@pytest.mark.parametrize(
    "group_list_type,raw_counts,expected_counts,swiglu_limit,npu_format,expect_cann",
    [
        (1, [0, 0], [0, 0], 0.0, w4a8.ACL_FORMAT_FRACTAL_NZ_C0_16, True),
        (0, [1, 3], [1, 2], 0.0, w4a8.ACL_FORMAT_FRACTAL_NZ_C0_16, True),
        (1, [1, 2], [1, 2], 0.0, w4a8.ACL_FORMAT_FRACTAL_NZ_C0_16, True),
        (1, [1, 2], [1, 2], 7.0, w4a8.ACL_FORMAT_FRACTAL_NZ_C0_16, False),
        (1, [1, 2], [1, 2], 0.0, 2, False),
    ],
)
def test_apply_moe_mlp_dispatch_and_fallback(
    monkeypatch, group_list_type, raw_counts, expected_counts, swiglu_limit, npu_format, expect_cann
):
    ops, _ = _setup_mocks(monkeypatch, npu_format=npu_format)
    layer, method = _make_moe_layer()
    assert gmm1.refresh_cann_weight_nz_gmm1_bindings(torch.nn.ModuleList([layer])) == 1

    num_tokens = sum(expected_counts)
    hidden = torch.zeros(num_tokens, 16, dtype=torch.int8)
    x_scale = torch.ones(num_tokens, dtype=torch.float32)
    quant_out = torch.ones(num_tokens, 32, dtype=torch.int8)
    quant_scale = torch.full((num_tokens,), 2.5, dtype=torch.float32)
    gmm2_out = torch.ones(num_tokens, dtype=torch.bfloat16)
    ops.grouped_matmul_swiglu_quant_weight_nz_v2_cann.return_value = (quant_out, quant_scale)
    ops.grouped_matmul_swiglu_quant_v2.return_value = (quant_out, quant_scale)
    ops.npu_grouped_matmul.return_value = [gmm2_out]

    mlp_input = MoEMlpComputeInput(
        hidden_states=hidden,
        group_list=torch.tensor(raw_counts, dtype=torch.int32),
        group_list_type=group_list_type,
        dynamic_scale=x_scale,
        topk_scales=None,
        weights=None,  # type: ignore[arg-type]
        quant=SimpleNamespace(is_quant=False),  # type: ignore[arg-type]
        fusion=True,
        layer=layer,
        swiglu_limit=swiglu_limit,
    )
    output = moe_mlp.apply_moe_mlp(mlp_input, method)[0]

    assert output is gmm2_out
    assert ops.npu_grouped_matmul.call_args.kwargs["x"] == [quant_out]
    assert ops.npu_grouped_matmul.call_args.kwargs["per_token_scale"] == [quant_scale]
    if expect_cann:
        kwargs = ops.grouped_matmul_swiglu_quant_weight_nz_v2_cann.call_args.kwargs
        assert kwargs["x"] is hidden
        assert kwargs["weight_assist_matrix"] == [layer.w13_scale_bias]
        assert kwargs["group_list_type"] == 1
        assert torch.equal(kwargs["group_list"], torch.tensor(expected_counts, dtype=torch.int64))
        assert not ops.grouped_matmul_swiglu_quant_v2.called
    else:
        assert not ops.grouped_matmul_swiglu_quant_weight_nz_v2_cann.called
        assert ops.grouped_matmul_swiglu_quant_v2.call_args.kwargs["swiglu_limit"] == swiglu_limit
