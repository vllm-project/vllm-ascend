# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from unittest.mock import patch

import pytest
import torch
import torch.nn.functional as F
from vllm.config import VllmConfig, set_current_vllm_config
from vllm.model_executor.layers.layernorm import LayerNorm

from vllm_ascend.ops.layernorm import AscendLayerNorm


def _make_layer(dtype=torch.float32, *, bias=True, affine=True):
    with set_current_vllm_config(VllmConfig()):
        layer = AscendLayerNorm(128, eps=1e-6, dtype=dtype, bias=bias, elementwise_affine=affine)
    if affine:
        with torch.no_grad():
            layer.weight.copy_(torch.linspace(0.25, 1.75, 128))
            if bias:
                layer.bias.copy_(torch.linspace(-0.5, 0.5, 128))
    return layer


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize("rows,strided", [(0, False), (1, False), (33, True), (1328, True), (2048, False)])
@pytest.mark.parametrize("bias", [False, True])
@torch.inference_mode()
def test_mixed_layer_norm_keeps_input_and_parameter_dtypes(dtype, rows, strided, bias):
    torch.manual_seed(17)
    packed = torch.randn(rows, 160 if strided else 128).to(dtype)
    x = packed[:, :128]
    before = packed.clone()
    layer = _make_layer(bias=bias)
    expected = LayerNorm.forward_native(layer, x)
    native = F.layer_norm
    with patch("vllm_ascend.ops.layernorm.F.layer_norm", wraps=native) as call:
        actual = layer.forward_oot(x)
    assert call.call_count == 1
    assert call.call_args.args[0] is x
    assert call.call_args.args[2] is layer.weight
    assert call.call_args.args[3] is layer.bias
    assert actual.dtype == dtype and actual.shape == x.shape
    # Mixed-input kernels can round differently from a separate FP32 kernel.
    torch.testing.assert_close(actual, expected, rtol=1e-2 if dtype == torch.bfloat16 else 1e-3, atol=1e-5)
    torch.testing.assert_close(packed, before, rtol=0, atol=0)


@pytest.mark.parametrize(
    "input_dtype,weight_dtype,affine",
    [
        (torch.float32, torch.float32, True),
        (torch.float16, torch.float16, True),
        (torch.float16, torch.float64, True),
        (torch.bfloat16, torch.float32, False),
    ],
)
def test_other_dtype_combinations_keep_native_fallback(input_dtype, weight_dtype, affine):
    x = torch.randn(3, 128).to(input_dtype)
    layer = _make_layer(weight_dtype, affine=affine)
    expected = LayerNorm.forward_native(layer, x)
    with patch.object(LayerNorm, "forward_native", autospec=True, return_value=expected) as fallback:
        actual = layer.forward_oot(x)
    fallback.assert_called_once_with(layer, x)
    assert actual is expected


def test_mixed_layer_norm_keeps_module_forward_hooks():
    layer = _make_layer()
    layer._forward_method = layer.forward_oot
    x = torch.randn(2, 128, dtype=torch.bfloat16)
    expected = layer.forward_oot(x) + 1
    handle = layer.register_forward_hook(lambda _module, _args, result: result + 1)
    try:
        torch.testing.assert_close(layer(x), expected, rtol=0, atol=0)
    finally:
        handle.remove()


@pytest.mark.parametrize("shape", [(128,), (2, 768), (2, 3, 1024)])
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@torch.inference_mode()
def test_mixed_layer_norm_general_shapes(shape, dtype):
    with set_current_vllm_config(VllmConfig()):
        norm = AscendLayerNorm(shape[-1], eps=1e-5, dtype=torch.float32)
    x = torch.randn(shape, dtype=dtype)
    expected = LayerNorm.forward_native(norm, x)
    actual = norm.forward_oot(x)
    torch.testing.assert_close(actual, expected, rtol=1e-2 if dtype == torch.bfloat16 else 1e-3, atol=1e-5)
