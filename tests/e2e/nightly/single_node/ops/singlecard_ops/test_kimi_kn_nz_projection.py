# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch
import torch_npu
from torch import nn

from vllm_ascend.device.hardware_profile import HardwareCapability, get_current_hardware_profile
from vllm_ascend.ops.linear import AscendKNLinearMethod
from vllm_ascend.quantization.methods.w8a8.w8a8_mxfp8 import AscendW8A8MXFP8DynamicLinearMethod
from vllm_ascend.utils import is_internal_npu_format

pytestmark = pytest.mark.skipif(
    not get_current_hardware_profile().supports(HardwareCapability.DYNAMIC_MX_QUANT_FUSION),
    reason="Kimi KN NZ projections require Ascend A5",
)


@torch.no_grad()
def test_gate_kn_nz_graph_and_reload():
    torch.npu.set_device(0)
    weight = torch.randn(1536, 7168, device="npu", dtype=torch.bfloat16) / 84
    x = torch.randn(64, 7168, device="npu", dtype=torch.bfloat16)
    layer = nn.Module()
    layer.weight = nn.Parameter(weight.clone(), requires_grad=False)
    layer.bias = None
    layer.prefix = "model.layers.2.self_attn.g_proj"
    parameter = layer.weight
    method = AscendKNLinearMethod()
    with patch("vllm_ascend.utils.get_ascend_config", return_value=SimpleNamespace(weight_nz_mode=2)):
        method.process_weights_after_loading(layer)
        assert layer.weight.shape == weight.shape and layer.weight.stride(0) == 1
        assert is_internal_npu_format(layer._kn_nz_weight_buf)
        pointer = layer._kn_nz_weight_buf.data_ptr()
        method.apply(layer, x)
        torch.npu.synchronize()
        graph = torch.npu.NPUGraph()
        with torch.npu.graph(graph):
            actual = method.apply(layer, x)
        for index in range(4):
            if index:
                method.restore_weights_for_rl_loading(layer)
                weight = torch.randn_like(weight) / 84
                layer.weight.copy_(weight)
                method.process_weights_after_loading(layer)
            graph.replay()
            torch.npu.synchronize()
            torch.testing.assert_close(actual, torch.nn.functional.linear(x, weight), rtol=0.02, atol=0.02)
            assert layer.weight is parameter and layer._kn_nz_weight_buf.data_ptr() == pointer


@pytest.mark.parametrize("output_size,input_size", [(64, 256), (4608, 7168)])
@torch.no_grad()
def test_qkv_matrix_kn_nz_matches_grouped_weight_and_reloads(output_size, input_size):
    torch.npu.set_device(0)
    scheme = AscendW8A8MXFP8DynamicLinearMethod.__new__(AscendW8A8MXFP8DynamicLinearMethod)
    scheme.group_size, scheme.dynamic_mx_quant_scale_alg = 32, 0
    x = torch.randn(64, input_size, device="npu", dtype=torch.bfloat16)
    prepared = scheme._quantize_input(SimpleNamespace(), x)

    def checkpoint():
        raw = torch.randn(output_size, input_size, device="npu", dtype=torch.bfloat16) / input_size**0.5
        weight, scale = torch_npu.npu_dynamic_mx_quant(raw, dst_type=torch.float8_e4m3fn)
        return weight, scale.reshape(output_size, -1)

    def create(weight, scale, grouped):
        layer = nn.Module()
        layer.weight = nn.Parameter(weight.clone(), requires_grad=False)
        layer.weight_scale = nn.Parameter(scale.clone(), requires_grad=False)
        layer._single_group_gmm_nz = grouped
        scheme.process_weights_after_loading(layer)
        return layer

    with patch("vllm_ascend.utils.get_ascend_config", return_value=SimpleNamespace(weight_nz_mode=2)):
        weight, scale = checkpoint()
        candidate = create(weight, scale, False)
        pointers = candidate.weight.data_ptr(), candidate.weight_scale.data_ptr()
        assert candidate.weight.ndim == 2 and is_internal_npu_format(candidate.weight)
        scheme.apply(candidate, prepared)
        torch.npu.synchronize()
        graph = torch.npu.NPUGraph()
        with torch.npu.graph(graph):
            actual = scheme.apply(candidate, prepared)
        for index in range(4):
            if index:
                scheme.restore_weights_for_rl_loading(candidate)
                torch.testing.assert_close(candidate.weight.float(), weight.float(), rtol=0, atol=0)
                torch.testing.assert_close(candidate.weight_scale, scale, rtol=0, atol=0)
                weight, scale = checkpoint()
                candidate.weight.copy_(weight)
                candidate.weight_scale.copy_(scale)
                scheme.process_weights_after_loading(candidate)
            reference = create(weight, scale, True)
            expected = scheme.apply(reference, prepared).reshape(64, output_size)
            graph.replay()
            torch.npu.synchronize()
            torch.testing.assert_close(actual, expected, rtol=0.02, atol=0.02)
            assert pointers == (candidate.weight.data_ptr(), candidate.weight_scale.data_ptr())
