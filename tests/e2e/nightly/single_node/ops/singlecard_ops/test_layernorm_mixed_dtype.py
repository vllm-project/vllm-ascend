# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import pytest
import torch
from vllm.config import VllmConfig, set_current_vllm_config
from vllm.model_executor.layers.layernorm import LayerNorm

from vllm_ascend.device.device_config import get_ascend_device_type
from vllm_ascend.device.hardware import AscendDeviceType
from vllm_ascend.ops.layernorm import AscendLayerNorm

pytestmark = pytest.mark.skipif(
    get_ascend_device_type() not in (AscendDeviceType.A2, AscendDeviceType.A3, AscendDeviceType.A5),
    reason="requires an NPU with mixed BF16/FP32 LayerNorm support",
)


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize("rows,pitch", [(0, 128), (1, 128), (33, 160), (1328, 160), (2048, 160)])
@pytest.mark.parametrize("bias", [False, True])
@torch.inference_mode()
def test_mixed_dtype_layer_norm_matches_promoted_reference(dtype, rows, pitch, bias):
    torch.manual_seed(17)
    packed = torch.randn(rows, pitch, device="npu", dtype=dtype)
    x = packed[:, :128]
    before = packed.clone()
    with set_current_vllm_config(VllmConfig()):
        layer = AscendLayerNorm(128, eps=1e-6, dtype=torch.float32, bias=bias).to("npu")
    layer.weight.copy_(torch.randn_like(layer.weight) * 0.2 + 1)
    if bias:
        layer.bias.copy_(torch.randn_like(layer.bias) * 0.1)
    expected = LayerNorm.forward_native(layer, x)
    actual = layer.forward_oot(x)
    assert actual.dtype == dtype and actual.shape == x.shape
    rtol, atol = (2**-6, 2**-6) if dtype == torch.bfloat16 else (2**-9, 2**-9)
    torch.testing.assert_close(actual, expected, rtol=rtol, atol=atol)
    torch.testing.assert_close(packed, before, rtol=0, atol=0)


@pytest.mark.parametrize("shape", [(128,), (2, 768), (2, 3, 1024)])
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@torch.inference_mode()
def test_mixed_dtype_layer_norm_general_shapes(shape, dtype):
    with set_current_vllm_config(VllmConfig()):
        norm = AscendLayerNorm(shape[-1], eps=1e-5, dtype=torch.float32).to("npu")
    x = torch.randn(shape, device="npu", dtype=dtype)
    expected = LayerNorm.forward_native(norm, x)
    actual = norm.forward_oot(x)
    tolerance = 2**-6 if dtype == torch.bfloat16 else 2**-9
    torch.testing.assert_close(actual, expected, rtol=tolerance, atol=tolerance)
