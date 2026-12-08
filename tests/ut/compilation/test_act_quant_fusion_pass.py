# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project

from unittest.mock import MagicMock, patch

import torch
import torch._inductor.pattern_matcher as pm
from torch._subclasses.fake_tensor import FakeTensorMode
from vllm.config.compilation import Range

from vllm_ascend.compilation.passes.act_quant_fusion_pass import (
    ActivationQuantFusionPass,
    QuantMatmulDequantSwigluQuantPattern,
)


def test_registers_pattern_once():
    config = MagicMock()
    config.model_config.dtype = torch.bfloat16
    with patch.object(QuantMatmulDequantSwigluQuantPattern, "register", autospec=True) as register:
        ActivationQuantFusionPass(config)
    register.assert_called_once()


def test_fuses_dense_w8a8_decode_chain():
    config = MagicMock()
    config.model_config.dtype = torch.bfloat16
    pattern = QuantMatmulDequantSwigluQuantPattern(config)
    matcher = pm.PatternMatcherPass()
    pattern.register(matcher)

    def forward(quantized_x, weight, weight_scale, activation_scale):
        gate_up = torch.ops.npu.npu_quant_matmul(
            quantized_x,
            weight,
            weight_scale,
            offset=None,
            pertoken_scale=activation_scale,
            bias=None,
            output_dtype=torch.bfloat16,
        )
        activated = torch.ops.npu.npu_swiglu(gate_up, dim=-1)
        return torch.ops.npu.npu_dynamic_quant(activated, dst_type=torch.int8)

    with FakeTensorMode():
        graph = pm.fwd_only(forward, pattern.get_inputs())
        assert matcher.apply(graph.graph) == 1

    graph.recompile()
    targets = {node.target for node in graph.graph.nodes if node.op == "call_function"}
    assert torch.ops.npu.npu_dequant_swiglu_quant.default in targets
    assert torch.ops.npu.npu_swiglu.default not in targets
    assert torch.ops.npu.npu_dynamic_quant.default not in targets


def test_only_applies_to_decode_range():
    with patch.object(QuantMatmulDequantSwigluQuantPattern, "register"):
        pass_ = ActivationQuantFusionPass(MagicMock(model_config=MagicMock(dtype=torch.bfloat16)))

    assert pass_.is_applicable_for_range(Range(1, 128))
    assert not pass_.is_applicable_for_range(Range(1, 129))
