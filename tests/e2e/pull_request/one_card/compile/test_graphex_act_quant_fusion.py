from __future__ import annotations

import copy
import sys
from types import SimpleNamespace

import pytest
import torch
import torch_npu
from torch._inductor.pattern_matcher import PatternMatcherPass

try:
    import npugraph_ex as nge
except ImportError:
    import torch_npu.dynamo.npugraph_ex as nge

# base_pattern imports the backend at module import time.
sys.modules.setdefault("npugraph_ex", nge)

from vllm_ascend.compilation.passes.act_quant_fusion_pass import (  # noqa: E402, I001
    QuantMatmulDequantSwigluQuantPattern,
)


K = 128
N = 24576
FUSED_OP = torch.ops.npu.npu_dequant_swiglu_quant.default
QUANT_MATMUL_OP = torch.ops.npu.npu_quant_matmul.default
SWIGLU_OP = torch.ops.npu.npu_swiglu.default
DYNAMIC_QUANT_OP = torch.ops.npu.npu_dynamic_quant.default


def _make_inputs(tokens: int) -> list[torch.Tensor]:
    x = torch.randn((tokens, K), dtype=torch.bfloat16, device="npu")
    quantized_x, activation_scale = torch_npu.npu_dynamic_quant(x, dst_type=torch.int8)
    activation_scale = activation_scale.reshape(tokens)
    weight = torch.randint(-127, 128, (K, N), dtype=torch.int8, device="npu")
    weight = torch_npu.npu_format_cast(weight, 29)
    weight_scale = torch.rand((N,), dtype=torch.bfloat16, device="npu") * 0.02
    return [quantized_x, weight, weight_scale, activation_scale]


def _chain(quantized_x, weight, weight_scale, activation_scale):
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


def _op_targets(graph: torch.fx.Graph) -> set:
    return {node.target for node in graph.nodes if node.op == "call_function"}


def _compile_and_capture(tokens: int, pattern: QuantMatmulDequantSwigluQuantPattern) -> list[set]:
    inputs = _make_inputs(tokens)
    captured: list[set] = []
    original_optimize = nge.npu_fx_compiler._optimize_fx

    def wrapper(gm, example_inputs=None, config=None):
        result = original_optimize(gm, example_inputs, config)
        captured.append(_op_targets(copy.deepcopy(gm).graph))
        return result

    nge.npu_fx_compiler._optimize_fx = wrapper
    try:
        torch._dynamo.reset()
        compiled = torch.compile(
            _chain,
            backend="npugraph_ex",
            fullgraph=True,
            dynamic=True,
        )
        with torch.no_grad():
            compiled(*inputs)
        torch.npu.synchronize()
    finally:
        nge.npu_fx_compiler._optimize_fx = original_optimize
    return captured


@pytest.mark.skipif(not torch.npu.is_available(), reason="requires an Ascend NPU")
def test_activation_quant_fusion_is_decode_only() -> None:
    torch.npu.set_device(0)
    torch.npu.config.allow_internal_format = True
    config = SimpleNamespace(model_config=SimpleNamespace(dtype=torch.bfloat16))
    pattern = QuantMatmulDequantSwigluQuantPattern(config)
    pattern.register(PatternMatcherPass())

    decode_graphs = _compile_and_capture(128, pattern)
    assert decode_graphs
    assert any(FUSED_OP in targets for targets in decode_graphs)
    assert any(QUANT_MATMUL_OP in targets for targets in decode_graphs)
    assert all(SWIGLU_OP not in targets and DYNAMIC_QUANT_OP not in targets for targets in decode_graphs)

    prefill_graphs = _compile_and_capture(129, pattern)
    assert prefill_graphs
    assert all(FUSED_OP not in targets for targets in prefill_graphs)
    assert all(QUANT_MATMUL_OP in targets for targets in prefill_graphs)
    assert all(SWIGLU_OP in targets and DYNAMIC_QUANT_OP in targets for targets in prefill_graphs)
