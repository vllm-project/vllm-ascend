# SPDX-License-Identifier: Apache-2.0
import ast
import inspect
import textwrap
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

from vllm_ascend.models.qwen4_exp import qsa


@pytest.mark.parametrize("rows, live", [(0, 0), (1, 1), (29, 23), (32, 29)])
def test_gate_consumed_inside_transaction_with_runtime_live_rows(monkeypatch, rows, live):
    hidden, positions, output = torch.zeros(rows, 16), torch.arange(rows), torch.zeros(rows, 2, 8)
    gate = torch.ones(rows, 16)
    layer = SimpleNamespace(
        _forward_dualstream_with_gate=Mock(return_value=gate), _num_actual_tokens=Mock(return_value=live)
    )
    monkeypatch.setattr(qsa, "get_forward_context", lambda: SimpleNamespace(no_compile_layers={"layer": layer}))
    monkeypatch.setattr(qsa, "_resolve_layer_name", lambda name: name)
    consume = Mock()
    monkeypatch.setattr(torch.ops.vllm, "qwen4_exp_ascend_qsa_sigmoid_mul_", consume)
    assert qsa.qwen4_exp_ascend_qsa_gated_with_output(hidden, positions, output, "layer") is None
    layer._forward_dualstream_with_gate.assert_called_once_with(hidden, positions, output)
    layer._num_actual_tokens.assert_called_once_with()
    args = consume.call_args.args
    assert args[0].shape == args[1].shape == (rows, 16) and args[2] == live
    assert args[0].untyped_storage().data_ptr() == output.untyped_storage().data_ptr()
    assert args[1].untyped_storage().data_ptr() == gate.untyped_storage().data_ptr()
    assert qsa.qwen4_exp_ascend_qsa_gated_with_output_fake(hidden, positions, output, "layer") is None


def test_model_trace_does_not_freeze_host_live_rows():
    tree = ast.parse(textwrap.dedent(inspect.getsource(qsa.AscendQwen4ExpQSAAttention.forward)))
    assert not any(isinstance(n, ast.Attribute) and n.attr == "_num_actual_tokens" for n in ast.walk(tree))
