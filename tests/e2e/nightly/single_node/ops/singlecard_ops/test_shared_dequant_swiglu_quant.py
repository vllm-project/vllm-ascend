# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project

import pytest
import torch
import torch_npu
from torch.nn import functional as F

from vllm_ascend.device.hardware_profile import HardwareCapability, get_current_hardware_profile
from vllm_ascend.ops.fused_moe.dequant_swiglu_quant import shared_dequant_swiglu_quant


@torch.inference_mode()
@pytest.mark.parametrize("num_tokens", [1, 2, 7, 8, 64])
@pytest.mark.parametrize("width", [192, 256, 384, 4096, 6144])
@pytest.mark.parametrize("limit", [0.0, 1.0, 10.0, 100.0])
def test_shared_clipped_swiglu_graph(num_tokens, width, limit):
    if not get_current_hardware_profile().supports(HardwareCapability.DEQUANT_SWIGLU_GATE_UP_MODE):
        pytest.skip("This test exercises the official A2/A3 concatenated gate/up mode.")

    rng = torch.Generator().manual_seed(20261021)
    x = torch.randint(-10000, 10000, (num_tokens, width), dtype=torch.int32, generator=rng).npu()
    weight = (torch.rand(width, generator=rng) * 0.5 + 0.01).npu()
    activation = (torch.rand(num_tokens, generator=rng) * 0.5 + 0.01).npu()

    def call():
        return shared_dequant_swiglu_quant(
            x, weight, activation, limit, use_gate_up_mode=True, glu_alpha=1.0, glu_bias=0.0
        )

    gate, up = (x.float() * weight * activation.unsqueeze(-1)).chunk(2, dim=-1)
    if limit > 0.0:
        gate = gate.clamp(max=limit)
        up = up.clamp(-limit, limit)
    expected, scale = torch_npu.npu_dynamic_quant((F.silu(gate) * up).bfloat16())
    eager, eager_scale = call()
    torch.testing.assert_close(eager.cpu(), expected.cpu(), atol=1, rtol=0.1)
    torch.testing.assert_close(eager_scale.cpu(), scale.cpu(), atol=1e-4, rtol=5e-3)

    graph = torch.npu.NPUGraph()
    with torch.npu.graph(graph, capture_error_mode="thread_local", auto_dispatch_capture=True):
        captured = call()
    x.neg_()
    activation.mul_(0.5)
    updated = call()
    graph.replay()
    for replayed, actual in zip(captured, updated, strict=True):
        torch.testing.assert_close(replayed.cpu(), actual.cpu(), atol=0, rtol=0)
