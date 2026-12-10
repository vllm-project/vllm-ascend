# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project

import importlib
import importlib.util
import sys
from unittest.mock import MagicMock, patch

import pytest
import torch
import torch._inductor.pattern_matcher as pm
from torch._subclasses.fake_tensor import FakeTensorMode
from vllm.config.compilation import Range


@pytest.fixture(scope="module")
def pass_module():
    # base_pattern imports npugraph_ex (or torchair) at module import time. The
    # CPU CI image intentionally has neither, but constructing the pass does
    # not need either package.
    stubbed = importlib.util.find_spec("npugraph_ex") is None and importlib.util.find_spec("torchair") is None
    if stubbed:
        sys.modules["npugraph_ex"] = MagicMock()
    try:
        return importlib.import_module("vllm_ascend.compilation.passes.act_quant_fusion_pass")
    finally:
        if stubbed:
            del sys.modules["npugraph_ex"]


def test_fuses_dense_w8a8_decode_chain(pass_module):
    config = MagicMock()
    config.model_config.dtype = torch.bfloat16
    pattern = pass_module.QuantMatmulDequantSwigluQuantPattern(config)
    matcher = pm.PatternMatcherPass()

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
        inputs = [
            torch.empty((2, 128), dtype=torch.int8),
            torch.empty((128, 512), dtype=torch.int8),
            torch.empty((512,), dtype=torch.bfloat16),
            torch.empty((2,), dtype=torch.float32),
        ]
        with (
            patch.object(pattern, "get_inputs", return_value=inputs),
            patch("vllm_ascend.compilation.passes.base_pattern.nge.register_replacement"),
        ):
            pattern.register(matcher)
        graph = pm.fwd_only(forward, inputs)
        assert matcher.apply(graph.graph) == 1

    graph.recompile()
    targets = {node.target for node in graph.graph.nodes if node.op == "call_function"}
    assert torch.ops.npu.npu_dequant_swiglu_quant.default in targets
    assert torch.ops.npu.npu_swiglu.default not in targets
    assert torch.ops.npu.npu_dynamic_quant.default not in targets
    quant_matmul_nodes = [
        node
        for node in graph.graph.nodes
        if node.op == "call_function" and node.target == torch.ops.npu.npu_quant_matmul.default
    ]
    assert quant_matmul_nodes
    assert all(node.kwargs.get("output_dtype") in (torch.bfloat16, 15) for node in quant_matmul_nodes)

    fused_nodes = [
        node
        for node in graph.graph.nodes
        if node.op == "call_function" and node.target == torch.ops.npu.npu_dequant_swiglu_quant.default
    ]
    assert fused_nodes
    assert all(node.kwargs.get("weight_scale") is None for node in fused_nodes)
    assert all(node.kwargs.get("activation_scale") is None for node in fused_nodes)


def test_registers_pattern_and_only_applies_to_decode_range(pass_module):
    with patch.object(
        pass_module.QuantMatmulDequantSwigluQuantPattern,
        "register",
        autospec=True,
    ) as register:
        pass_ = pass_module.ActivationQuantFusionPass(MagicMock(model_config=MagicMock(dtype=torch.bfloat16)))

    register.assert_called_once()
    assert pass_.is_applicable_for_range(Range(1, 128))
    assert not pass_.is_applicable_for_range(Range(1, 129))


@pytest.mark.parametrize(
    ("shape", "expected"),
    [
        ((128, 128), True),
        ((2, 64, 128), True),
        ((129, 128), False),
        ((2, 65, 128), False),
        ((), False),
    ],
)
def test_npugraph_ex_check_uses_decode_token_budget(pass_module, shape, expected):
    assert pass_module._shape_within_decode_budget(shape) is expected
