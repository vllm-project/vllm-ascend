# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch
import torch_npu
from safetensors.torch import load, save
from vllm.model_executor.layers.fused_moe.activation import MoEActivation
from vllm.model_executor.layers.fused_moe.config import FusedMoEConfig

from vllm_ascend.ops.fused_moe.dataclass.fused_experts import MoEWeights
from vllm_ascend.ops.fused_moe.dataclass.moe_mlp import MoEMlpComputeInput
from vllm_ascend.ops.fused_moe.dataclass.moe_quant import MoEQuantParams
from vllm_ascend.ops.fused_moe.moe_mlp import apply_moe_mlp
from vllm_ascend.ops.fused_moe.routed_experts import AscendRoutedExperts
from vllm_ascend.quantization.configs.modelopt_mxfp8_config import AscendModelOptMxFp8Config
from vllm_ascend.quantization.method_adapters import AscendFusedMoEMethod
from vllm_ascend.quantization.methods.w8a8 import w8a8_mxfp8
from vllm_ascend.quantization.methods.w8a8.w8a8_dynamic import AscendW8A8DynamicFusedMoEMethod
from vllm_ascend.quantization.quant_type import QuantType
from vllm_ascend.quantization.utils import DynamicMXQuantScaleAlg


@pytest.mark.parametrize(
    "activation, expected_rows",
    [(MoEActivation.RELU2_NO_MUL, 64), (MoEActivation.SILU, 128)],
)
def test_modelopt_mxfp8_w13_layout(activation, expected_rows):
    """ModelOpt must allocate one up projection or both gate and up, including their scales."""
    quant_config = AscendModelOptMxFp8Config(
        is_checkpoint_mxfp8_serialized=True, kv_cache_quant_algo=None, exclude_modules=[]
    )
    config = SimpleNamespace(quant_config=quant_config, parallel_config=SimpleNamespace(enable_eplb=False))
    layer = AscendRoutedExperts.__new__(AscendRoutedExperts)
    torch.nn.Module.__init__(layer)
    layer.moe_config = FusedMoEConfig.__new__(FusedMoEConfig)
    layer.moe_config.activation = activation
    with (
        patch.object(w8a8_mxfp8, "get_current_vllm_config", return_value=config),
        patch.object(w8a8_mxfp8, "require_mx_weight_format"),
        patch.object(w8a8_mxfp8, "get_dynamic_mx_quant_scale_alg", return_value=DynamicMXQuantScaleAlg.CEIL),
    ):
        method = layer._get_quant_method("model.layers.1.feed_forward.experts", quant_config, layer.moe_config)

    assert isinstance(method, AscendFusedMoEMethod)
    method.create_weights(
        layer, num_experts=3, hidden_size=128, intermediate_size_per_partition=64, params_dtype=torch.bfloat16
    )
    assert layer.w13_weight.shape == (3, expected_rows, 128)
    assert layer.w13_weight_scale.shape == (3, expected_rows, 4)
    assert layer.w2_weight.shape == (3, 128, 64)
    assert layer.w2_weight_scale.shape == (3, 128, 2)


@pytest.mark.parametrize("mxfp8", [False, True])
def test_nongated_moe_rejects_two_shard_backend(mxfp8):
    config = SimpleNamespace(quant_config=None, parallel_config=SimpleNamespace(enable_eplb=False))
    layer = AscendRoutedExperts.__new__(AscendRoutedExperts)
    torch.nn.Module.__init__(layer)
    layer.moe_config = FusedMoEConfig.__new__(FusedMoEConfig)
    layer.moe_config.activation = MoEActivation.RELU2_NO_MUL
    if mxfp8:
        with (
            patch.object(w8a8_mxfp8, "get_current_vllm_config", return_value=config),
            patch.object(w8a8_mxfp8, "require_mx_weight_format"),
            patch.object(w8a8_mxfp8, "get_dynamic_mx_quant_scale_alg", return_value=DynamicMXQuantScaleAlg.CEIL),
        ):
            scheme = w8a8_mxfp8.AscendW8A8MXFP8DynamicFusedMoEMethod()
    else:
        scheme = AscendW8A8DynamicFusedMoEMethod.__new__(AscendW8A8DynamicFusedMoEMethod)
    method = AscendFusedMoEMethod(scheme, layer.moe_config)
    quant_config = SimpleNamespace(online_quantization_config=None, get_quant_method=lambda *_: method)

    with pytest.raises(NotImplementedError, match="does not support non-gated activation relu2_no_mul"):
        layer._get_quant_method("experts", quant_config, layer.moe_config)


@pytest.mark.parametrize("prequantized", [True, False])
def test_ergo_checkpoint_and_staged_expert_forward(prequantized):
    """Run the native weight loader and dispatch-local MLP with CPU GEMM substitutes."""
    pytest.importorskip("vllm.models.ergo", reason="requires the vLLM Ergo model and stacked non-gated loader")
    config = SimpleNamespace(
        quant_config=None,
        parallel_config=SimpleNamespace(enable_eplb=False),
        model_config=SimpleNamespace(hf_text_config=SimpleNamespace(model_type="ergo")),
    )
    with (
        patch.object(w8a8_mxfp8, "get_current_vllm_config", return_value=config),
        patch.object(w8a8_mxfp8, "require_mx_weight_format"),
        patch.object(w8a8_mxfp8, "get_dynamic_mx_quant_scale_alg", return_value=DynamicMXQuantScaleAlg.CEIL),
    ):
        scheme = w8a8_mxfp8.AscendW8A8MXFP8DynamicFusedMoEMethod(w13_num_shards=1)
    layer = AscendRoutedExperts.__new__(AscendRoutedExperts)
    torch.nn.Module.__init__(layer)
    layer.layer_name = "model.layers.1.feed_forward.experts"
    layer.moe_config = SimpleNamespace(
        num_experts=6,
        num_logical_experts=6,
        is_act_and_mul=False,
        tp_size=1,
        tp_rank=0,
        ep_size=2,
        tp_shard_with_padding=False,
        moe_parallel_config=SimpleNamespace(tp_size=1),
    )
    layer.expert_map_manager = SimpleNamespace(
        num_fused_shared_experts=0,
        map_global_to_local=lambda expert_id: expert_id - 3 if expert_id >= 3 else -1,
    )
    layer.ckpt_gate_proj_name = "up_proj"
    layer.ckpt_down_proj_name = "down_proj"
    layer.ckpt_up_proj_name = None
    layer.lora_base_layer_prefix = ""
    layer.is_fused_checkpoint_transposed = False
    layer.shared_expert_online_loader = None
    layer.quant_config = None
    layer.quant_method = AscendFusedMoEMethod(scheme, layer.moe_config)
    layer.quant_method.create_weights(
        layer,
        num_experts=3,
        hidden_size=128,
        intermediate_size_per_partition=64,
        params_dtype=torch.bfloat16,
        weight_loader=layer.weight_loader,
    )

    # Checkpoint experts 0–2 belong to another EP rank. Each local expert
    # has distinct block scales so incorrect slicing or layout is visible.
    scale_bytes = torch.arange(124, 130, dtype=torch.uint8)
    checkpoint = load(
        save(
            {
                "up_proj": torch.ones(6, 64, 128).to(torch.float8_e4m3fn),
                "down_proj": torch.ones(6, 128, 64).to(torch.float8_e4m3fn),
                "up_proj_scale": scale_bytes[:, None, None].expand(6, 64, 4).contiguous(),
                "down_proj_scale": scale_bytes[:, None, None].expand(6, 128, 2).contiguous(),
            }
        )
    )
    assert set(layer.load_weights(checkpoint.items())) == {
        "w13_weight",
        "w2_weight",
        "w13_weight_scale",
        "w2_weight_scale",
    }
    assert layer.w13_weight.shape == (3, 64, 128)
    assert layer.w2_weight.shape == (3, 128, 64)
    assert torch.equal(layer.w13_weight_scale[:, 0, 0], scale_bytes[3:])
    assert torch.equal(layer.w2_weight_scale[:, 0, 0], scale_bytes[3:])
    with (
        patch.object(w8a8_mxfp8, "get_current_vllm_config", return_value=config),
        patch.object(w8a8_mxfp8, "use_cann_megamoe", return_value=False),
        patch("vllm_ascend.utils._should_trans_nz", return_value=False),
    ):
        layer.quant_method.process_weights_after_loading(layer)
    assert layer.w13_weight.dtype == layer.w2_weight.dtype == torch.float8_e4m3fn
    assert layer.w13_weight_scale.shape == (3, 2, 64, 2)
    assert layer.w2_weight_scale.shape == (3, 1, 128, 2)

    layer.expert_output_norm_scale = torch.arange(1, 4).float().unsqueeze(1).expand(3, 128).contiguous()
    layer.expert_output_norm_eps = 1e-12
    quantized_input = torch.ones(4, 128).to(torch.float8_e4m3fn)
    input_scale = torch.full((4, 2, 2), 127, dtype=torch.uint8)
    inputs = MoEMlpComputeInput(
        hidden_states=quantized_input if prequantized else quantized_input.to(torch.bfloat16),
        dynamic_scale=input_scale if prequantized else None,
        group_list=torch.tensor([1, 0, 2]),
        group_list_type=1,
        topk_scales=None,
        weights=MoEWeights(w1=None, w2=None),
        quant=MoEQuantParams(quant_type=QuantType.W8A8MXFP),
        fusion=False,
        activation=MoEActivation.RELU2_NO_MUL,
        layer=layer,
    )
    gmm1_output = torch.tensor([1, 2, -1, 0], dtype=torch.bfloat16)[:, None].expand(4, 64).contiguous()
    gmm2_output = torch.tensor([2, 4, 0, 6], dtype=torch.bfloat16)[:, None].expand(4, 128).contiguous()
    act_scale = torch.full((4, 1, 2), 127, dtype=torch.uint8)
    quant_outputs = [(gmm1_output, act_scale)]
    if not prequantized:
        quant_outputs.insert(0, (quantized_input, input_scale.reshape(4, 4)))
    with (
        patch("vllm_ascend.ops.fused_moe.moe_mlp.maybe_record_event", return_value=None),
        patch.object(torch_npu, "npu_grouped_matmul", side_effect=[[gmm1_output], [gmm2_output]], create=True) as gmm,
        patch.object(torch_npu, "npu_dynamic_mx_quant", side_effect=quant_outputs, create=True) as act_quant,
    ):
        output, _ = apply_moe_mlp(inputs, scheme)

    torch.testing.assert_close(act_quant.call_args.args[0][:, 0], torch.tensor([1, 4, 0, 0], dtype=torch.bfloat16))
    assert act_quant.call_count == len(quant_outputs)
    for call in act_quant.call_args_list:
        assert call.kwargs["dst_type"] == torch.float8_e4m3fn
        assert call.kwargs["scale_alg"] == DynamicMXQuantScaleAlg.CEIL
    torch.testing.assert_close(gmm.call_args_list[0].kwargs["per_token_scale"][0], input_scale)
    for call, scale in zip(gmm.call_args_list, (layer.w13_weight_scale, layer.w2_weight_scale)):
        assert call.kwargs["scale"][0] is scale
        assert call.kwargs["scale_dtype"] == torch_npu.float8_e8m0fnu
    # Leave expert normalization and padding to the token combine.
    torch.testing.assert_close(output[:, 0], torch.tensor([2, 4, 0, 6], dtype=torch.bfloat16))
