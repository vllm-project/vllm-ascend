# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Ascend project
"""Prepared shared-expert inputs must not enter Tensor-only flattening."""

from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

from vllm_ascend.ops import linear_op
from vllm_ascend.ops.fused_moe.shared_experts import AscendSharedExperts
from vllm_ascend.quantization.prepared_linear_input import PreparedLinearInput


class TensorOnlyLinear:
    def __init__(self, kind="column", tp_size=1, tp_rank=0):
        self.custom_op = None
        self.bias = torch.ones(4)
        self.skip_bias_add = False
        self.return_bias = True
        self.tp_size = tp_size
        self.tp_rank = tp_rank
        self.gather_output = True
        if kind == "row":
            self.input_is_parallel = True
            self.reduce_results = True
        self.output = torch.full((3, 4), 2.0)
        self.quant_method = SimpleNamespace(apply=Mock(return_value=self.output))
        self.forward = Mock(side_effect=self._forward)

    def _forward(self, value):
        if self.custom_op is None:
            # This is the upstream contract that failed during model warmup.
            _ = value.ndim
        return value

    def __call__(self, value):
        return self.forward(value)


def packet(prepared):
    quantized = torch.ones(3, 8, dtype=torch.int8)
    scale = torch.ones(3, 1)
    return PreparedLinearInput(quantized, scale, torch.bfloat16) if prepared else (quantized, scale)


@pytest.mark.parametrize("prepared", [False, True])
@pytest.mark.parametrize(
    "kind,tp_size,tp_rank,skip_bias,return_bias",
    [
        ("column", 1, 0, False, True),
        ("column", 1, 0, True, False),
        ("column", 2, 0, False, False),
        ("column", 2, 0, True, True),
        ("row", 1, 0, False, False),
        ("row", 1, 0, True, True),
        ("row", 2, 0, False, True),
        ("row", 2, 0, True, False),
        ("row", 2, 1, False, False),
        ("row", 2, 1, True, True),
    ],
)
def test_packet_preserves_parallel_and_bias_contract(
    monkeypatch, prepared, kind, tp_size, tp_rank, skip_bias, return_bias
):
    layer = TensorOnlyLinear(kind, tp_size, tp_rank)
    layer.skip_bias_add = skip_bias
    layer.return_bias = return_bias
    value = packet(prepared)
    gather = Mock(side_effect=lambda x: torch.cat((x, x), dim=-1))
    reduce = Mock(side_effect=lambda x: x * tp_size)
    monkeypatch.setattr(linear_op, "tensor_model_parallel_all_gather", gather)
    monkeypatch.setattr(linear_op, "tensor_model_parallel_all_reduce", reduce)
    result = linear_op.apply_prepared_linear(layer, value)
    expected_bias = layer.bias if not skip_bias and (kind == "column" or tp_rank == 0) else None
    layer.quant_method.apply.assert_called_once_with(layer, value, expected_bias)
    layer.forward.assert_not_called()
    expected = layer.output
    if kind == "row" and tp_size > 1:
        expected = expected * tp_size
        reduce.assert_called_once()
    else:
        reduce.assert_not_called()
    if kind == "column" and tp_size > 1:
        expected = torch.cat((expected, expected), dim=-1)
        gather.assert_called_once()
    else:
        gather.assert_not_called()
    if return_bias:
        actual, bias = result
        assert bias is (layer.bias if skip_bias else None)
    else:
        actual = result
    torch.testing.assert_close(actual, expected)


def test_tensor_retains_nd_forward_and_custom_op_owns_packets():
    layer = TensorOnlyLinear()
    value = torch.randn(2, 3, 8)
    assert linear_op.apply_prepared_linear(layer, value) is value
    layer.quant_method.apply.assert_not_called()
    layer.custom_op = object()
    value = packet(True)
    assert linear_op.apply_prepared_linear(layer, value) is value
    layer.quant_method.apply.assert_not_called()


def test_unpartitioned_packet_rejected_before_quant_or_collective():
    layer = TensorOnlyLinear("row", 2)
    layer.input_is_parallel = False
    with pytest.raises(ValueError, match="already be partitioned"):
        linear_op.apply_prepared_linear(layer, packet(False))
    layer.quant_method.apply.assert_not_called()
    layer.forward.assert_not_called()


@pytest.mark.parametrize("prepared", [False, True])
def test_shared_mlp_stages_route_packets_to_quantization(prepared):
    expert = AscendSharedExperts.__new__(AscendSharedExperts)
    gate_up = TensorOnlyLinear()
    down = TensorOnlyLinear("row")
    expert.layer = SimpleNamespace(gate_up_proj=gate_up, down_proj=down)
    expert._apply_output_gate = Mock(side_effect=lambda hidden, output: output)
    value = packet(prepared)
    assert expert.part1(value) is gate_up.output
    hidden = torch.randn(3, 8)
    assert expert.part2(hidden, value) is down.output
    gate_up.quant_method.apply.assert_called_once()
    down.quant_method.apply.assert_called_once()
    expert._apply_output_gate.assert_called_once_with(hidden, down.output)
