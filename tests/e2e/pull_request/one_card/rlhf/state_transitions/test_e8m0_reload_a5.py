# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project

import pytest
import torch
from vllm.model_executor.model_loader.reload import layerwise

from vllm_ascend.device.device_op import A5DeviceAdaptor, DeviceOperator
from vllm_ascend.utils import adapt_patch


@torch.inference_mode()
def test_e8m0_layerwise_reload():
    if DeviceOperator is not A5DeviceAdaptor:
        pytest.skip("E8M0 reload requires Ascend 950")
    torch.npu.set_device(0)
    adapt_patch()

    def load_scale(param, loaded_weight):
        # Only the first row has checkpoint data. Materialization must clear the rest.
        param.view(torch.uint8)[0].copy_(loaded_weight)

    device = torch.device("npu:0")
    with device:
        layer = torch.nn.Module()
        scale = torch.full((2, 32), 127, dtype=torch.uint8).view(torch.float8_e8m0fnu)
        layer.scale = torch.nn.Parameter(scale, requires_grad=False)
        layer.scale.weight_loader = load_scale
        layer.scale.weight_loader_numel = 32
        layerwise.record_metadata_for_reloading(layer)

    original = layer.scale
    layerwise.initialize_layerwise_reload(layer)
    assert layer.scale.is_meta
    codes = torch.arange(32, dtype=torch.uint8, device="cpu")
    layer.scale.weight_loader(layer.scale, codes.to(device))

    assert layer.scale is original
    assert layer.scale.device == device
    actual = layer.scale.view(torch.uint8).cpu()
    assert torch.equal(actual[0], codes)
    assert torch.equal(actual[1], torch.zeros_like(codes))
