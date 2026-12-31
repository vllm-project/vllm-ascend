# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project
"""Verify that an already captured norm sees the reloaded scale."""

import pytest
import torch
import torch_npu
from vllm.config import VllmConfig, set_current_vllm_config
from vllm.model_executor.model_loader.weight_utils import finalize_model_weights

from vllm_ascend.device.hardware_profile import DeviceAdaptorFamily, get_current_hardware_profile
from vllm_ascend.ops.layernorm import AscendGemmaRMSNorm


@pytest.mark.skipif(
    get_current_hardware_profile().device_adaptor_family != DeviceAdaptorFamily.FP8_OPTIMIZED,
    reason="Only the FP8-optimized adaptor precomputes the Gemma scale.",
)
@pytest.mark.parametrize("with_residual", [False, True])
@torch.inference_mode()
def test_gemma_norm_graph_replay_after_weight_reload(with_residual):
    x = torch.randn(160, 2048, dtype=torch.bfloat16, device="npu")
    residual = torch.randn_like(x) if with_residual else None
    with set_current_vllm_config(VllmConfig()):
        layer = AscendGemmaRMSNorm(x.size(-1)).to(x)
    layer.weight.copy_(torch.randn_like(layer.weight))
    finalize_model_weights(layer)
    assert layer._rms_gamma is not None
    for _ in range(3):
        layer.forward_oot(x, residual)
    graph = torch.npu.NPUGraph()
    with torch.npu.graph(graph):
        output = layer.forward_oot(x, residual)

    for reload_weights in (False, True):
        if reload_weights:
            layer.weight.copy_(torch.randn_like(layer.weight))
            finalize_model_weights(layer)
        graph.replay()
        gamma = 1.0 + layer.weight
        if residual is None:
            expected, _ = torch_npu.npu_rms_norm(x, gamma, layer.variance_epsilon)
        else:
            norm, _, skip = torch_npu.npu_add_rms_norm(x, residual, gamma, layer.variance_epsilon)
            expected = (norm, skip)
        torch.testing.assert_close(output, expected, rtol=0, atol=0)
