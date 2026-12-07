# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Exercise rank-local SFA gate dispatch without importing an NPU backend."""

import ast
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch


@pytest.fixture
def setup():
    path = Path(__file__).resolve().parents[3] / "vllm_ascend/attention/sfa_v1.py"
    tree = ast.parse(path.read_text(encoding="utf-8"))
    selector = next(
        node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name == "_apply_rank_local_sfa_gate"
    )
    fused = Mock()
    fallback = Mock()
    ops = SimpleNamespace(mega_post_sfa_gate=fused)
    runtime = SimpleNamespace(Tensor=torch.Tensor, bfloat16=torch.bfloat16, ops=SimpleNamespace(_C_ascend=ops))
    scope = {"torch": runtime, "flash_attention_gate": fallback}
    exec(compile(ast.Module(body=[selector], type_ignores=[]), str(path), "exec"), scope)
    x = SimpleNamespace(
        device=SimpleNamespace(type="npu"), dtype=torch.bfloat16, ndim=2, shape=(4, 126), numel=lambda: 504
    )
    gate = torch.ones(x.shape, dtype=torch.bfloat16)
    return SimpleNamespace(run=scope[selector.name], fused=fused, fallback=fallback, ops=ops, x=x, gate=gate)


def test_supported_gate_passes_physical_rows_and_restores_shape(setup):
    assert setup.run(setup.x, setup.gate) is setup.fused.return_value.view_as.return_value
    setup.fused.assert_called_once_with(setup.x, setup.gate, 4, 1, 126, 4, 4)
    setup.fused.return_value.view_as.assert_called_once_with(setup.x)
    setup.fallback.assert_not_called()


@pytest.mark.parametrize("reason", ["operator unavailable", "device", "dtype", "shape", "empty"])
def test_unsupported_gate_uses_fallback(setup, reason):
    if reason == "operator unavailable":
        del setup.ops.mega_post_sfa_gate
    elif reason == "device":
        setup.x.device.type = "cpu"
    elif reason == "dtype":
        setup.gate = setup.gate.float()
    elif reason == "shape":
        setup.gate = setup.gate[:, :-1]
    else:
        setup.x.numel = lambda: 0

    assert setup.run(setup.x, setup.gate) is setup.fallback.return_value
    setup.fused.assert_not_called()
    setup.fallback.assert_called_once_with(setup.x, setup.gate)
