# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch
from torch import nn

from vllm_ascend.device.hardware_profile import HardwareCapability, get_current_hardware_profile
from vllm_ascend.ops.linear import AscendUnquantizedLinearMethod, _pack_transposed_nz_weight, unquantized_gemm


@pytest.mark.skipif(
    not get_current_hardware_profile().supports(HardwareCapability.DYNAMIC_MX_QUANT_FUSION),
    reason="MXFP8 KDA projection layouts require Ascend A5",
)
@pytest.mark.parametrize("output_size,alignment", [(12, 16), (1536, 1)])
@pytest.mark.parametrize("batch_size", [pytest.param(48, id="decode"), pytest.param(192, id="speculative-verify")])
@torch.no_grad()
def test_bf16_projection_graph_replay_after_reload(output_size, alignment, batch_size):
    torch.npu.set_device(0)
    weight = torch.randn(output_size, 7168, device="npu", dtype=torch.bfloat16) / 84
    x = torch.randn(batch_size, 7168, device="npu", dtype=torch.bfloat16)
    layer = SimpleNamespace(
        weight=nn.Parameter(weight.clone(), requires_grad=False), output_projection_alignment=alignment
    )
    with patch("vllm_ascend.utils.get_ascend_config", return_value=SimpleNamespace(weight_nz_mode=2)):
        _pack_transposed_nz_weight(layer)
        pointer = layer._transposed_nz_weight_buf.data_ptr()
        unquantized_gemm(x, layer.weight)
        torch.npu.synchronize()
        graph = torch.npu.NPUGraph()
        with torch.npu.graph(graph):
            result = unquantized_gemm(x, layer.weight)
        for _ in range(3):
            graph.replay()
            torch.npu.synchronize()
            expected = torch.nn.functional.linear(x, weight)
            torch.testing.assert_close(result, expected, rtol=0.02, atol=0.02)
            assert pointer == layer._transposed_nz_weight_buf.data_ptr()
            AscendUnquantizedLinearMethod.restore_weights_for_rl_loading(None, layer)
            weight = torch.randn_like(weight) / 84
            layer.weight.copy_(weight)
            _pack_transposed_nz_weight(layer)
