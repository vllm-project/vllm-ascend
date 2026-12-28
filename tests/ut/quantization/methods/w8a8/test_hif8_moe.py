# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch
import torch_npu

from vllm_ascend.ops.fused_moe import moe_mlp
from vllm_ascend.ops.fused_moe.dataclass.moe_quant import MoEQuantParams
from vllm_ascend.ops.fused_moe.shared_experts import AscendSharedExperts, SharedExpertMLPPath
from vllm_ascend.quantization.method_adapters import AscendLinearMethod
from vllm_ascend.quantization.methods.w8a8 import w8a8_dynamic, w8a8_hif8
from vllm_ascend.quantization.quant_type import QuantType
from vllm_ascend.worker.sentinel.eplb_quant_schemes import _cast_weights_to_nz, _find_reload_definition


@pytest.fixture
def config(monkeypatch):
    runtime = SimpleNamespace(
        parallel_config=SimpleNamespace(enable_eplb=False),
        model_config=SimpleNamespace(dtype=torch.bfloat16),
        quant_config=SimpleNamespace(quant_description={}),
    )
    ascend = SimpleNamespace(enable_fused_mc2=0, combine_quant_mode=0)
    for module in (w8a8_dynamic, w8a8_hif8):
        monkeypatch.setattr(module, "get_current_vllm_config", lambda: runtime)
        monkeypatch.setattr(module, "get_ascend_config", lambda: ascend)
    monkeypatch.setattr(w8a8_hif8, "require_hif8_weight_format", lambda: None)
    monkeypatch.setattr(w8a8_dynamic, "get_mc2_group", lambda: None)
    monkeypatch.setattr(w8a8_dynamic, "use_cann_megamoe", lambda config: False)
    return runtime, ascend


def test_hif8_shared_experts_do_not_inherit_routed_int8(config):
    def projection():
        return SimpleNamespace(
            quant_method=AscendLinearMethod(w8a8_hif8.AscendW8A8HIF8LinearMethod()),
            weight_scale=torch.ones(512),
            output_size_per_partition=512,
        )

    shared = AscendSharedExperts.__new__(AscendSharedExperts)
    shared.layer = SimpleNamespace(gate_up_proj=projection(), down_proj=projection())
    shared.quant_type = QuantType.W8A8
    shared.lora_context = None
    shared.enable_block_fp8_swiglu_mx = False
    assert shared._select_mlp_path() is SharedExpertMLPPath.LINEAR_WRAPPER


@pytest.mark.parametrize("mode", ["cast", "dynamic_pertensor"])
def test_hif8_moe_mlp(config, monkeypatch, mode):
    runtime, _ = config
    runtime.quant_config.quant_description["hif8_act_quant_mode"] = mode
    method = w8a8_hif8.AscendW8A8HIF8FusedMoEMethod()
    quant = MoEQuantParams(quant_type=method.quant_type)
    assert quant.quant_type == QuantType.W8A8_HIF8 and quant.is_quant and not quant.dispatch_with_quant
    assert not method.supports_fused_activation("silu")
    layer = torch.nn.Module()
    args = (3, 4, 8, torch.bfloat16)
    params = method.get_dynamic_quant_param(*args)
    assert set(params) == {"w13_weight_scale", "w2_weight_scale"}
    for key, value in {**method.get_weight(*args), **params}.items():
        layer.register_parameter(key, torch.nn.Parameter(value.fill_(1), requires_grad=False))
    assert layer.w13_weight.dtype == layer.w2_weight.dtype == torch.uint8
    layer.w2_weight_scale.data.fill_(2)
    method.process_weights_after_loading(layer)
    assert layer.w13_weight.shape == (3, 8, 8)
    assert layer.w2_weight.shape == (3, 4, 8)
    assert layer.w13_weight_scale_fp32.shape == layer.w2_weight_scale.shape == (3, 8)
    assert layer.w2_weight_scale.dtype == torch.float32
    layer.quant_method = method
    definition = _find_reload_definition(layer)
    assert _cast_weights_to_nz(definition, layer.w2_weight) is layer.w2_weight
    inputs = SimpleNamespace(
        layer=layer,
        hidden_states=torch.ones(5, 8, dtype=torch.bfloat16),
        group_list=torch.tensor([2, 2, 5]),
        group_list_type=0,
        activation="silu",
        swiglu_limit=0,
        quant=quant,
        lora_context=None,
    )
    scales = iter([3.0, 5.0])
    dynamic = Mock(side_effect=lambda x, **kwargs: (x.to(torch.uint8), torch.tensor(next(scales))))
    cast = Mock(side_effect=lambda x, dtype: x.to(torch.uint8))
    gmm = Mock(side_effect=[inputs.hidden_states, inputs.hidden_states])
    monkeypatch.setattr(torch_npu, "npu_dynamic_quant", dynamic, raising=False)
    monkeypatch.setattr(torch_npu, "npu_dtype_cast", cast, raising=False)
    monkeypatch.setattr(torch_npu, "npu_grouped_matmul", Mock(side_effect=lambda **kw: [gmm(**kw)]), raising=False)
    monkeypatch.setattr(torch_npu, "npu_swiglu", lambda x: x[:, :4], raising=False)
    monkeypatch.setattr(moe_mlp, "maybe_record_event", lambda: None)
    output, _ = moe_mlp.apply_moe_mlp(inputs, method)
    assert output.dtype == torch.bfloat16
    assert (dynamic.call_count, cast.call_count) == ((2, 0) if mode == "dynamic_pertensor" else (0, 2))
    assert gmm.call_count == 2
    for idx, call in enumerate(gmm.call_args_list):
        kw = call.kwargs
        assert kw["x_dtype"] == kw["weight_dtype"] == torch_npu.hifloat8
        assert kw["output_dtype"] == torch.bfloat16 and kw["group_list"] is inputs.group_list
        assert kw["x"][0].dtype == torch.uint8 and kw["x"][0].shape == (5, (8, 4)[idx])
        assert kw["weight"][0] is (layer.w13_weight, layer.w2_weight)[idx]
        expected = (3.0, 10.0) if mode == "dynamic_pertensor" else (1.0, 2.0)
        torch.testing.assert_close(kw["scale"][0], torch.full((3, 8), expected[idx]))
        assert "per_token_scale" not in kw
    inputs.hidden_states = inputs.hidden_states[:0]
    assert moe_mlp.apply_moe_mlp(inputs, method)[0].shape == (0, 8)
    assert gmm.call_count == 2
    inputs.hidden_states = torch.ones(2, 8, dtype=torch.int8)
    with pytest.raises(ValueError, match="unquantized"):
        method.apply_gmm1(inputs)


@pytest.mark.parametrize("mode", ["cast", "dynamic_pertensor"])
@pytest.mark.parametrize("group_type,groups,valid", [(0, [1, 1, 3], 3), (1, [1, 0, 2], 3), (0, [0, 0, 0], 0)])
def test_hif8_moe_padded_rows(config, monkeypatch, mode, group_type, groups, valid):
    runtime, _ = config
    runtime.quant_config.quant_description["hif8_act_quant_mode"] = mode
    method = w8a8_hif8.AscendW8A8HIF8FusedMoEMethod()
    x = torch.full((32, 8), float("nan"), dtype=torch.bfloat16)
    x[:valid] = 1
    act = torch.full((32, 4), 65536.0, dtype=torch.bfloat16)
    act[:valid] = 2
    inputs = SimpleNamespace(
        hidden_states=x,
        layer=SimpleNamespace(w13_weight=None, w13_weight_scale_fp32=None),
        group_list=torch.tensor(groups),
        group_list_type=group_type,
    )
    monkeypatch.setattr(torch_npu, "npu_dynamic_quant", lambda t, **kw: (t, t.abs().amax()), raising=False)
    monkeypatch.setattr(torch_npu, "npu_dtype_cast", lambda t, dtype: t, raising=False)
    monkeypatch.setattr(method, "_gmm", lambda inputs, codes, weight, scale, act_scale: (codes, act_scale))
    first = method.apply_gmm1(inputs)
    second = method.apply_act_quant(inputs, act)
    for original, (quant_input, scale) in ((x, first), (act, second)):
        if mode == "cast":
            assert quant_input is original and scale is None
        else:
            expected = torch.zeros_like(original)
            expected[:valid] = original[:valid]
            torch.testing.assert_close(quant_input, expected)
            torch.testing.assert_close(scale, expected.abs().amax())
    assert torch.isnan(x[valid:]).all() and (act[valid:] == 65536).all()


@pytest.mark.parametrize("option", ["enable_eplb", "enable_fused_mc2", "combine_quant_mode"])
def test_hif8_rejects_unsupported_paths(config, option):
    runtime, ascend = config
    setattr(runtime.parallel_config if option == "enable_eplb" else ascend, option, True)
    with pytest.raises(ValueError, match="HiF8 MoE"):
        w8a8_hif8.AscendW8A8HIF8FusedMoEMethod()
